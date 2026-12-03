"""Carga el CSV original en MySQL (tabla estudiantes). Uso: python 01_carga_csv_mysql.py [--reset]"""
import sys
import pandas as pd
from sqlalchemy import text
import config
from common import get_engine

DB_COLS = [
    "marital_status", "application_mode", "application_order", "course", "daytime_evening_attendance",
    "previous_qualification", "previous_qualification_grade", "nacionality", "mother_qualification",
    "father_qualification", "mother_occupation", "father_occupation", "admission_grade", "displaced",
    "educational_special_needs", "debtor", "tuition_fees_up_to_date", "gender", "scholarship_holder",
    "age_at_enrollment", "international",
    "curricular_units_1st_sem_credited", "curricular_units_1st_sem_enrolled",
    "curricular_units_1st_sem_evaluations", "curricular_units_1st_sem_approved",
    "curricular_units_1st_sem_grade", "curricular_units_1st_sem_without_evaluations",
    "curricular_units_2nd_sem_credited", "curricular_units_2nd_sem_enrolled",
    "curricular_units_2nd_sem_evaluations", "curricular_units_2nd_sem_approved",
    "curricular_units_2nd_sem_grade", "curricular_units_2nd_sem_without_evaluations",
    "unemployment_rate", "inflation_rate", "gdp", "target",
]


def main():
    # El CSV usa ';', trae BOM y una columna con tabulador: se renombra por POSICIÓN.
    df = pd.read_csv(config.CSV_PATH, sep=";", encoding="utf-8-sig")
    assert df.shape[1] == len(DB_COLS), f"Se esperaban {len(DB_COLS)} columnas, hay {df.shape[1]}"
    df.columns = DB_COLS
    df["target"] = df["target"].str.strip()
    assert set(df["target"]) == {"Dropout", "Enrolled", "Graduate"}

    eng = get_engine()
    with eng.begin() as con:
        n = con.execute(text("SELECT COUNT(*) FROM estudiantes")).scalar()
        if n and "--reset" not in sys.argv:
            sys.exit(f"La tabla ya tiene {n} filas. Usa --reset para recargarla (borra también las predicciones).")
        if n:
            if eng.dialect.name == "mysql":
                con.execute(text("SET FOREIGN_KEY_CHECKS=0"))
                con.execute(text("TRUNCATE TABLE predicciones_riesgo_v2"))
                con.execute(text("TRUNCATE TABLE estudiantes"))
                con.execute(text("SET FOREIGN_KEY_CHECKS=1"))
            else:
                con.execute(text("DELETE FROM predicciones_riesgo_v2"))
                con.execute(text("DELETE FROM estudiantes"))
    df.to_sql("estudiantes", eng, if_exists="append", index=False, chunksize=500, method="multi")
    with eng.connect() as con:
        print("Filas cargadas:", con.execute(text("SELECT COUNT(*) FROM estudiantes")).scalar())
        print(pd.read_sql("SELECT target, COUNT(*) n FROM estudiantes GROUP BY target", con))


if __name__ == "__main__":
    main()
