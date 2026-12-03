"""Utilidades compartidas: acceso a MySQL, ingeniería de variables y pipelines."""
import json
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config
# ------------------------------------------------------------------ DB
def get_engine():
    return create_engine(config.DB_URL, pool_pre_ping=True)


def load_students(engine=None) -> pd.DataFrame:
    engine = engine or get_engine()
    return pd.read_sql("SELECT * FROM estudiantes ORDER BY id", engine)


def load_split() -> pd.DataFrame:
    path = config.ARTEFACTOS / "split.csv"
    if not path.exists():
        raise FileNotFoundError("Falta artefactos/split.csv. Ejecuta primero 02_preparacion.py")
    return pd.read_csv(path)


def to_jsonable(o):
    """Convierte tipos numpy/NaN a JSON válido."""
    return json.loads(json.dumps(o, default=_default, allow_nan=True).replace("NaN", "null"))


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


# ------------------------------------------------------------------ Columnas
def _sem(n):
    return [f"curricular_units_{n}_sem_{s}" for s in
            ("credited", "enrolled", "evaluations", "approved", "grade", "without_evaluations")]

CAT = ["marital_status", "application_mode", "course", "daytime_evening_attendance",
       "previous_qualification", "nacionality", "mother_qualification", "father_qualification",
       "mother_occupation", "father_occupation"]
NUM_BASE = ["application_order", "previous_qualification_grade", "admission_grade", "displaced",
            "educational_special_needs", "debtor", "tuition_fees_up_to_date", "gender",
            "scholarship_holder", "age_at_enrollment", "international",
            "unemployment_rate", "inflation_rate", "gdp"]
SEM1, SEM2 = _sem("1st"), _sem("2nd")
ENG_S1 = [f"s1_{k}" for k in ("tasa_aprob", "tasa_eval", "tasa_sin_eval", "aprob_sobre_eval", "sin_inscripcion")]
ENG_S2 = [f"s2_{k}" for k in ("tasa_aprob", "tasa_eval", "tasa_sin_eval", "aprob_sobre_eval", "sin_inscripcion")] \
         + ["delta_tasa_aprob", "delta_nota", "delta_inscritas"]


def stage_raw_columns(etapa):
    """Columnas crudas que el modelo de cada etapa PUEDE ver (control de fuga de información)."""
    return CAT + NUM_BASE + SEM1 + (SEM2 if etapa == "S2" else [])


def stage_columns(etapa):
    num = NUM_BASE + SEM1 + ENG_S1
    if etapa == "S2":
        num = num + SEM2 + ENG_S2
    return CAT, num


# Grupos temáticos: se usan para explicar riesgo en lenguaje institucional
GRUPOS = {
    "Rendimiento académico 1er semestre": SEM1,
    "Rendimiento académico 2do semestre": SEM2,
    "Situación financiera (deuda / pagos)": ["debtor", "tuition_fees_up_to_date"],
    "Beca": ["scholarship_holder"],
    "Edad al ingresar": ["age_at_enrollment"],
    "Desempeño previo y nota de admisión": ["previous_qualification", "previous_qualification_grade", "admission_grade"],
    "Programa y turno": ["course", "daytime_evening_attendance"],
    "Modo y orden de postulación": ["application_mode", "application_order"],
    "Entorno familiar": ["mother_qualification", "father_qualification", "mother_occupation", "father_occupation"],
    "Perfil demográfico": ["marital_status", "gender", "nacionality", "international", "displaced", "educational_special_needs"],
    "Contexto macroeconómico": ["unemployment_rate", "inflation_rate", "gdp"],
}


def grupos_etapa(etapa):
    raw = set(stage_raw_columns(etapa))
    return {g: [c for c in cols if c in raw] for g, cols in GRUPOS.items() if all(c in raw for c in cols)}


# ------------------------------------------------------------------ Ingeniería de variables
def _div(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for s, k in (("1st", "s1"), ("2nd", "s2")):
        enr = d[f"curricular_units_{s}_sem_enrolled"]
        ev = d[f"curricular_units_{s}_sem_evaluations"]
        ap = d[f"curricular_units_{s}_sem_approved"]
        sin = d[f"curricular_units_{s}_sem_without_evaluations"]
        d[f"{k}_tasa_aprob"] = _div(ap, enr)
        d[f"{k}_tasa_eval"] = _div(ev, enr)
        d[f"{k}_tasa_sin_eval"] = _div(sin, enr)
        d[f"{k}_aprob_sobre_eval"] = _div(ap, ev)
        d[f"{k}_sin_inscripcion"] = (enr == 0).astype(int)
    d["delta_tasa_aprob"] = d["s2_tasa_aprob"] - d["s1_tasa_aprob"]
    d["delta_nota"] = d["curricular_units_2nd_sem_grade"] - d["curricular_units_1st_sem_grade"]
    d["delta_inscritas"] = d["curricular_units_2nd_sem_enrolled"] - d["curricular_units_1st_sem_enrolled"]
    return d


def build_pipeline(etapa, clf) -> Pipeline:
    cat, num = stage_columns(etapa)
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=15,
                               sparse_output=False), cat),
         ("num", StandardScaler(), num)],
        remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("fe", FunctionTransformer(add_features, validate=False)),
                     ("prep", prep), ("clf", clf)])


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=["id", "target"])
    y = df["target"].map(config.CLASS_IDX)
    return X, y


def nivel_riesgo(p):
    p = np.asarray(p)
    return np.where(p >= config.UMBRAL_ALTO, "Alto", np.where(p >= config.UMBRAL_MEDIO, "Medio", "Bajo"))


class PlattCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Calibración sigmoide (Platt Scaling) con CV sin depender de sklearn.calibration (_isotonic)."""
    def __init__(self, estimator, cv=5, random_state=42):
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        oof_probs = np.zeros((len(y_arr), len(self.classes_)), dtype=float)
        self.estimators_ = []

        for tr, va in skf.split(X, y_arr):
            est = clone(self.estimator).fit(X.iloc[tr], y_arr[tr])
            oof_probs[va] = est.predict_proba(X.iloc[va])
            self.estimators_.append(est)

        eps = 1e-15
        logits = np.log(np.clip(oof_probs, eps, 1 - eps))
        self.calibrator_ = LogisticRegression(C=1e5, max_iter=1000)
        self.calibrator_.fit(logits, y_arr)
        return self

    def predict_proba(self, X):
        probs = np.mean([est.predict_proba(X) for est in self.estimators_], axis=0)
        eps = 1e-15
        logits = np.log(np.clip(probs, eps, 1 - eps))
        return self.calibrator_.predict_proba(logits)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]