"""Genera predicciones + motivos para todos los estudiantes y las publica en MySQL (alimenta el dashboard).
Motivos = oclusión por grupo: cuánto baja P(Dropout) si ese grupo de variables se reemplaza por el
estudiante "típico" del train. Impacto positivo => ese grupo AUMENTA el riesgo de este estudiante."""
import argparse, json
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text

import config
from common import get_engine, grupos_etapa, load_split, load_students, nivel_riesgo, split_xy, CAT


def referencia(Xtr: pd.DataFrame) -> dict:
    ref = {}
    for c in Xtr.columns:
        ref[c] = Xtr[c].mode().iloc[0] if c in CAT else Xtr[c].median()
    return ref


def puntuar_etapa(etapa):
    print(f"Scoring {etapa} ...")
    info = json.loads((config.ARTEFACTOS / "ultima_ejecucion.json").read_text())[etapa]
    art = joblib.load(info["ruta"])
    model = art["calibrado"] if config.USE_CALIBRATED else art["base"]
    df, split = load_students(), load_split()
    part = split.set_index("id").loc[df["id"], "particion"].values
    X, _ = split_xy(df)
    P = model.predict_proba(X)
    P = np.clip(P, 0, 1); P = P / P.sum(1, keepdims=True)
    p_drop = P[:, 0]

    ref = referencia(X[part == "train"])
    impactos = {}
    for g, cols in grupos_etapa(etapa).items():
        Xo = X.copy()
        for c in cols:
            Xo[c] = ref[c]
        impactos[g] = p_drop - model.predict_proba(Xo)[:, 0]
    imp = pd.DataFrame(impactos)

    def top(row, k):
        s = row.sort_values(ascending=False)
        s = s[s >= config.MIN_IMPACTO_MOTIVO]
        return s.index[k] if len(s) > k else None

    out = pd.DataFrame({
        "ejecucion_id": info["ejecucion_id"], "estudiante_id": df["id"].values, "etapa_academica": etapa,
        "prob_dropout": p_drop.round(6), "prob_enrolled": P[:, 1].round(6), "prob_graduate": P[:, 2].round(6),
        "clase_predicha": np.array(config.CLASSES)[P.argmax(1)], "nivel_riesgo": nivel_riesgo(p_drop),
        "motivo_principal": imp.apply(lambda r: top(r, 0), axis=1),
        "motivo_secundario": imp.apply(lambda r: top(r, 1), axis=1),
        "detalle_motivos": [json.dumps({k: round(float(v), 4) for k, v in r.items()}, ensure_ascii=False)
                            for _, r in imp.iterrows()],
        "particion": part,
    })
    out["motivo_principal"] = out["motivo_principal"].fillna("Sin factores de riesgo destacados")
    # normaliza redondeo para cumplir el CHECK (suma ≈ 1)
    out["prob_graduate"] = (1 - out["prob_dropout"] - out["prob_enrolled"]).clip(0, 1).round(6)

    eng = get_engine()
    with eng.begin() as con:
        con.execute(text("DELETE FROM predicciones_riesgo_v2 WHERE ejecucion_id=:i"), {"i": info["ejecucion_id"]})
    out.to_sql("predicciones_riesgo_v2", eng, if_exists="append", index=False, chunksize=500, method="multi")
    with eng.begin() as con:
        con.execute(text("UPDATE ejecuciones_modelo SET es_activo=0 WHERE etapa_academica=:e"), {"e": etapa})
        con.execute(text("UPDATE ejecuciones_modelo SET es_activo=1, estado='Finalizado' WHERE ejecucion_id=:i"),
                    {"i": info["ejecucion_id"]})
    print(f"  {len(out)} predicciones publicadas. Niveles:", out["nivel_riesgo"].value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--etapa", default="both", choices=["S1", "S2", "both"])
    a = ap.parse_args()
    for e in (config.ETAPAS if a.etapa == "both" else [a.etapa]):
        puntuar_etapa(e)
