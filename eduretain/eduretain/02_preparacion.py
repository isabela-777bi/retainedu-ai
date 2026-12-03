"""FASE 3 · Preparación de datos: auditoría, ingeniería de variables y separación train/holdout."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from common import (CAT, NUM_BASE, SEM1, SEM2, add_features, load_students, split_xy, to_jsonable)


def auditoria(df: pd.DataFrame) -> dict:
    a = {}
    feats = df.drop(columns=["id"])
    a["filas"], a["columnas"] = int(df.shape[0]), int(df.shape[1] - 1)
    a["nulos_total"] = int(df.isna().sum().sum())
    a["duplicados"] = int(feats.duplicated().sum())
    a["target_conteo"] = df["target"].value_counts().to_dict()
    a["target_pct"] = (df["target"].value_counts(normalize=True) * 100).round(2).to_dict()
    a["columnas_constantes"] = [c for c in feats.columns if feats[c].nunique() <= 1]
    a["cardinalidad_categoricas"] = {c: int(df[c].nunique()) for c in CAT}

    inc = {}
    for s in ("1st", "2nd"):
        p = f"curricular_units_{s}_sem_"
        inc[f"{s}: aprobadas > inscritas"] = int((df[p + "approved"] > df[p + "enrolled"]).sum())
        inc[f"{s}: nota>0 sin inscritas"] = int(((df[p + "grade"] > 0) & (df[p + "enrolled"] == 0)).sum())
        inc[f"{s}: nota fuera de 0-20"] = int((~df[p + "grade"].between(0, 20)).sum())
    inc["nota admisión fuera de 0-200"] = int((~df["admission_grade"].between(0, 200)).sum())
    inc["edad < 17"] = int((df["age_at_enrollment"] < 17).sum())
    a["inconsistencias"] = inc

    cont = ["previous_qualification_grade", "admission_grade", "age_at_enrollment",
            "curricular_units_1st_sem_grade", "curricular_units_2nd_sem_grade"]
    out = {}
    for c in cont:
        q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
        out[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    a["outliers_iqr"] = out

    # Alerta de casi-fuga: sin inscripción en S2 => ¿ya desertó?
    z = df[df["curricular_units_2nd_sem_enrolled"] == 0]
    a["s2_sin_inscripcion"] = {"n": int(len(z)),
                               "pct_dropout": round(float((z["target"] == "Dropout").mean() * 100), 1) if len(z) else None}
    z1 = df[df["curricular_units_1st_sem_enrolled"] == 0]
    a["s1_sin_inscripcion"] = {"n": int(len(z1)),
                               "pct_dropout": round(float((z1["target"] == "Dropout").mean() * 100), 1) if len(z1) else None}

    corr = df[NUM_BASE + SEM1 + SEM2].corr().abs()
    pares = [(i, j, round(float(corr.loc[i, j]), 3)) for k, i in enumerate(corr.columns)
             for j in corr.columns[k + 1:] if corr.loc[i, j] > 0.85]
    a["pares_correlacion_>0.85"] = pares
    return a


def main():
    df = load_students()
    a = auditoria(df)
    print(json.dumps(to_jsonable(a), indent=2, ensure_ascii=False))
    (config.ARTEFACTOS / "auditoria.json").write_text(json.dumps(to_jsonable(a), indent=2, ensure_ascii=False))

    # Validar ingeniería de variables
    fe = add_features(df.drop(columns=["id", "target"]))
    assert not fe.isna().any().any() and np.isfinite(fe.select_dtypes("number")).all().all()

    # Separación: el CSV NO trae fechas → no hay corte temporal real.
    # La separación "temporal" se implementa por DISPONIBILIDAD de información:
    #   S1 solo ve matrícula + 1er semestre; S2 añade el 2do semestre (ver common.stage_raw_columns).
    # El holdout es estratificado y es el MISMO para S1 y S2.
    _, y = split_xy(df)
    tr, te = train_test_split(df["id"], test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    split = pd.DataFrame({"id": df["id"]})
    split["particion"] = np.where(split["id"].isin(te), "test", "train")
    split.to_csv(config.ARTEFACTOS / "split.csv", index=False)
    print("\nPartición:\n", pd.crosstab(split["particion"], df["target"], normalize="index").round(3))
    print(split["particion"].value_counts().to_dict())


if __name__ == "__main__":
    main()
