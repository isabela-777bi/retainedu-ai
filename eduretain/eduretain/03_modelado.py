"""FASE 4 · Modelado: compara algoritmos con CV (solo train), elige ganador, calibra y registra en MySQL.
Uso: python 03_modelado.py [--etapa S1|S2|both] [--tune]"""
import argparse, json, time
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sqlalchemy import text

import config
from common import PlattCalibratedClassifier, build_pipeline, get_engine, load_split, load_students, split_xy, to_jsonable

RS = config.RANDOM_STATE


def candidatos():
    return {
        "Baseline (prior)": DummyClassifier(strategy="prior"),
        "Regresión logística": LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1,
                                                class_weight="balanced_subsample", random_state=RS),
        "Extra Trees": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1,
                                            class_weight="balanced_subsample", random_state=RS),
        "Gradient Boosting (Hist)": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
            class_weight="balanced", early_stopping=False, random_state=RS),
    }


GRIDS = {
    "Regresión logística": {"clf__C": [0.05, 0.1, 0.5, 1, 5]},
    "Random Forest": {"clf__n_estimators": [300, 500, 800], "clf__min_samples_leaf": [1, 3, 5, 8],
                      "clf__max_features": ["sqrt", 0.3, 0.5]},
    "Extra Trees": {"clf__n_estimators": [300, 500, 800], "clf__min_samples_leaf": [1, 3, 5, 8],
                    "clf__max_features": ["sqrt", 0.3, 0.5]},
    "Gradient Boosting (Hist)": {"clf__learning_rate": [0.03, 0.05, 0.1], "clf__max_iter": [150, 300, 500],
                                 "clf__max_leaf_nodes": [8, 15, 31], "clf__l2_regularization": [0, 1, 5],
                                 "clf__min_samples_leaf": [10, 20, 40]},
}


def metricas_fold(y, p):
    pred = p.argmax(1)
    return {
        "f1_macro": f1_score(y, pred, average="macro"),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "auc_ovr": roc_auc_score(y, p, multi_class="ovr", average="macro"),
        "recall_dropout": recall_score(y, pred, labels=[0], average=None, zero_division=0)[0],
        "precision_dropout": precision_score(y, pred, labels=[0], average=None, zero_division=0)[0],
        "logloss": log_loss(y, p, labels=[0, 1, 2]),
    }


def cv_eval(etapa, clf, X, y):
    skf = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=RS)
    filas, t0 = [], time.time()
    for tr, va in skf.split(X, y):
        pipe = build_pipeline(etapa, clone(clf)).fit(X.iloc[tr], y.iloc[tr])
        filas.append(metricas_fold(y.iloc[va].values, pipe.predict_proba(X.iloc[va])))
    d = pd.DataFrame(filas)
    out = {f"{k}_mean": d[k].mean() for k in d} | {f"{k}_std": d[k].std() for k in d}
    out["seg"] = time.time() - t0
    return out


def entrenar_etapa(etapa, tune):
    print(f"\n{'=' * 70}\nETAPA {etapa}\n{'=' * 70}")
    df, split = load_students(), load_split()
    mask = (split.set_index("id").loc[df["id"], "particion"] == "train").values
    X, y = split_xy(df)
    Xtr, ytr, Xte = X[mask], y[mask], X[~mask]
    print(f"train={len(Xtr)}  holdout={len(Xte)}")

    # 1) Comparación de algoritmos (CV sobre train; el holdout NO se toca aquí)
    cands, filas = candidatos(), []
    for nombre, clf in cands.items():
        r = cv_eval(etapa, clf, Xtr, ytr)
        filas.append({"algoritmo": nombre, **r})
        print(f"  {nombre:28s} F1m={r['f1_macro_mean']:.3f}±{r['f1_macro_std']:.3f} "
              f"AUC={r['auc_ovr_mean']:.3f} RecDrop={r['recall_dropout_mean']:.3f} ({r['seg']:.0f}s)")
    comp = pd.DataFrame(filas)
    cand = comp[comp["algoritmo"] != "Baseline (prior)"].sort_values(
        ["f1_macro_mean", "recall_dropout_mean"], ascending=False)
    ganador = cand.iloc[0]["algoritmo"]
    print(f"\n  >> Ganador: {ganador}")

    # 2) Ajuste de hiperparámetros (opcional)
    pipe = build_pipeline(etapa, clone(cands[ganador]))
    if tune and ganador in GRIDS:
        skf = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=RS)
        s = RandomizedSearchCV(pipe, GRIDS[ganador], n_iter=15, scoring="f1_macro", cv=skf,
                               random_state=RS, n_jobs=1, refit=False).fit(Xtr, ytr)
        print(f"  Tuning: mejor F1m CV={s.best_score_:.3f}  params={s.best_params_}")
        pipe.set_params(**s.best_params_)

    # 3) Ajuste final + calibración (las clases balanceadas distorsionan las probabilidades)
    base = clone(pipe).fit(Xtr, ytr)
    cal = PlattCalibratedClassifier(estimator=clone(pipe), cv=5, random_state=RS).fit(Xtr, ytr)

    # 4) Registro en MySQL y artefacto
    version = f"v1-{datetime.now():%Y%m%d-%H%M}"
    ruta = config.ARTEFACTOS / f"modelo_{etapa}_{version}.joblib"
    joblib.dump({"etapa": etapa, "version": version, "algoritmo": ganador, "base": base, "calibrado": cal,
                 "clases": config.CLASSES}, ruta)
    hp = to_jsonable(base.named_steps["clf"].get_params())
    cv_json = to_jsonable({r["algoritmo"]: {k: v for k, v in r.items() if k != "algoritmo"} for r in filas})
    eng = get_engine()
    with eng.begin() as con:
        res = con.execute(text(
            "INSERT INTO ejecuciones_modelo (etapa_academica, algoritmo, version_modelo, estado, n_train, n_test,"
            " hiperparametros, metricas, ruta_artefacto) VALUES (:e,:a,:v,'Entrenado',:ntr,:nte,:hp,:m,:r)"),
            {"e": etapa, "a": ganador, "v": version, "ntr": int(mask.sum()), "nte": int((~mask).sum()),
             "hp": json.dumps(hp), "m": json.dumps({"cv": cv_json}), "r": str(ruta)})
        ej_id = res.lastrowid
        for r in filas:
            con.execute(text(
                "INSERT INTO comparacion_algoritmos (ejecucion_id, algoritmo, f1_macro_mean, f1_macro_std,"
                " balanced_acc_mean, auc_ovr_mean, recall_dropout_mean, precision_dropout_mean, logloss_mean,"
                " seleccionado) VALUES (:i,:a,:f,:fs,:b,:u,:rd,:pd,:ll,:s)"),
                {"i": ej_id, "a": r["algoritmo"], "f": float(r["f1_macro_mean"]), "fs": float(r["f1_macro_std"]),
                 "b": float(r["balanced_acc_mean"]), "u": float(r["auc_ovr_mean"]),
                 "rd": float(r["recall_dropout_mean"]), "pd": float(r["precision_dropout_mean"]),
                 "ll": float(r["logloss_mean"]), "s": int(r["algoritmo"] == ganador)})

    ult = config.ARTEFACTOS / "ultima_ejecucion.json"
    estado = json.loads(ult.read_text()) if ult.exists() else {}
    estado[etapa] = {"ejecucion_id": ej_id, "ruta": str(ruta), "version": version}
    ult.write_text(json.dumps(estado, indent=2))
    print(f"  Guardado: ejecucion_id={ej_id}  {ruta.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", default="both", choices=["S1", "S2", "both"])
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    for e in (config.ETAPAS if a.etapa == "both" else [a.etapa]):
        entrenar_etapa(e, a.tune)