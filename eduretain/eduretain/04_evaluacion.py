"""FASE 5 · Evaluación sobre el HOLDOUT: métricas, calibración, lift por nivel de riesgo y explicabilidad.
Uso: python 04_evaluacion.py [--etapa S1|S2|both]"""
import argparse, json, os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sqlalchemy import text

import config
from common import (PlattCalibratedClassifier, get_engine, grupos_etapa, load_split, load_students,
                    nivel_riesgo, split_xy, stage_raw_columns, to_jsonable)

N_REPEATS = int(os.getenv("EDU_PERM_REPEATS", "5"))


def quantile_calibration_curve(y_true, y_prob, n_bins=8):
    """Equivalente exacto a calibration_curve(..., n_bins=8, strategy='quantile') sin sklearn.calibration."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.percentile(y_prob, quantiles * 100)
    bins[0], bins[-1] = 0.0, 1.0
    binids = np.digitize(y_prob, bins[1:-1])
    prob_true, prob_pred = [], []
    for b in range(n_bins):
        mask = binids == b
        if np.any(mask):
            prob_true.append(float(np.mean(y_true[mask])))
            prob_pred.append(float(np.mean(y_prob[mask])))
    return np.array(prob_true), np.array(prob_pred)


def brier_multi(y, p):
    Y = np.eye(3)[y]
    return float(((p - Y) ** 2).sum(1).mean())


def ece(yb, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(yb[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def resumen(y, p):
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    return {
        "n": int(len(y)), "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "auc_ovr_macro": roc_auc_score(y, p, multi_class="ovr", average="macro"),
        "log_loss": log_loss(y, p, labels=[0, 1, 2]), "brier_multiclass": brier_multi(y, p),
        "por_clase": {c: {"precision": pr[i], "recall": rc[i], "f1": f1[i], "soporte": int(sup[i])}
                      for i, c in enumerate(config.CLASSES)},
        "matriz_confusion": confusion_matrix(y, pred, labels=[0, 1, 2]), "clases": config.CLASSES,
    }


def perm_importance(model, X, y, cols, rng):
    base = f1_score(y, model.predict(X), average="macro")
    drops = []
    for _ in range(N_REPEATS):
        Xp = X.copy()
        Xp[cols] = X[cols].iloc[rng.permutation(len(X))].values   # las columnas del grupo se permutan juntas
        drops.append(base - f1_score(y, model.predict(Xp), average="macro"))
    return float(np.mean(drops)), float(np.std(drops))


def evaluar_etapa(etapa):
    print(f"\n=== Evaluación {etapa} ===")
    info = json.loads((config.ARTEFACTOS / "ultima_ejecucion.json").read_text())[etapa]
    art = joblib.load(info["ruta"])
    df, split = load_students(), load_split()
    mask = (split.set_index("id").loc[df["id"], "particion"] == "test").values
    X, y = split_xy(df)
    Xte, yte = X[mask], y[mask].values
    base, cal = art["base"], art["calibrado"]
    p_base, p_cal = base.predict_proba(Xte), cal.predict_proba(Xte)
    m = {"holdout": resumen(yte, p_cal if config.USE_CALIBRATED else p_base)}
    rb = resumen(yte, p_base)
    m["holdout_base"] = {k: rb[k] for k in ("f1_macro", "log_loss", "brier_multiclass", "auc_ovr_macro")}
    print(f"  Holdout (calibrado): F1m={m['holdout']['f1_macro']:.3f} AUC={m['holdout']['auc_ovr_macro']:.3f} "
          f"Brier={m['holdout']['brier_multiclass']:.3f} (base: {rb['brier_multiclass']:.3f})")

    # Calibración por clase
    cal_json = {}
    for i, c in enumerate(config.CLASSES):
        yb = (yte == i).astype(int)
        d = {}
        for nom, p in (("base", p_base), ("calibrado", p_cal)):
            fy, fx = quantile_calibration_curve(yb, p[:, i], n_bins=8)
            d[nom] = {"x": fx, "y": fy}
            d[f"ece_{nom}"] = ece(yb, p[:, i])
        cal_json[c] = d
    m["calibracion"] = cal_json

    # Lift: ¿el nivel de riesgo realmente separa a quienes desertan?
    p_use = p_cal if config.USE_CALIBRATED else p_base
    niv = nivel_riesgo(p_use[:, 0]); real = (yte == 0); tot = max(real.sum(), 1)
    m["lift_riesgo"] = [{"nivel": n, "n": int((niv == n).sum()),
                         "tasa_dropout_real": float(real[niv == n].mean()) if (niv == n).any() else None,
                         "pct_dropouts_capturados": float(real[niv == n].sum() / tot)} for n in ("Bajo", "Medio", "Alto")]
    m["umbrales"] = {"medio": config.UMBRAL_MEDIO, "alto": config.UMBRAL_ALTO}
    print("  Lift:", [(r["nivel"], r["n"], None if r["tasa_dropout_real"] is None else round(r["tasa_dropout_real"], 2))
                      for r in m["lift_riesgo"]])

    # Explicabilidad global: importancia por permutación (caída de F1 macro) en holdout
    rng = np.random.default_rng(config.RANDOM_STATE)
    model = base   # la calibración no cambia qué variables importan; el modelo base es ~5x más rápido
    filas = []
    for g, cols in grupos_etapa(etapa).items():
        mu, sd = perm_importance(model, Xte, pd.Series(yte, index=Xte.index), cols, rng)
        filas.append(("grupo", g, mu, sd))
    for c in stage_raw_columns(etapa):
        mu, sd = perm_importance(model, Xte, pd.Series(yte, index=Xte.index), [c], rng)
        filas.append(("variable", c, mu, sd))

    eng = get_engine()
    with eng.begin() as con:
        old = con.execute(text("SELECT metricas FROM ejecuciones_modelo WHERE ejecucion_id=:i"),
                          {"i": info["ejecucion_id"]}).scalar()
        old = json.loads(old) if isinstance(old, str) else (old or {})
        old.update(to_jsonable(m))
        con.execute(text("UPDATE ejecuciones_modelo SET metricas=:m, estado='Evaluado' WHERE ejecucion_id=:i"),
                    {"m": json.dumps(old), "i": info["ejecucion_id"]})
        con.execute(text("DELETE FROM importancia_variables WHERE ejecucion_id=:i"), {"i": info["ejecucion_id"]})
        for t, n, mu, sd in filas:
            con.execute(text("INSERT INTO importancia_variables (ejecucion_id,tipo,nombre,importancia,desviacion)"
                             " VALUES (:i,:t,:n,:mu,:sd)"), {"i": info["ejecucion_id"], "t": t, "n": n, "mu": mu, "sd": sd})
    top = sorted([f for f in filas if f[0] == "grupo"], key=lambda f: -f[2])[:4]
    print("  Grupos más influyentes:", [(f[1], round(f[2], 3)) for f in top])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--etapa", default="both", choices=["S1", "S2", "both"])
    a = ap.parse_args()
    for e in (config.ETAPAS if a.etapa == "both" else [a.etapa]):
        evaluar_etapa(e)