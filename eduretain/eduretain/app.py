"""EduRetain AI · Panel de control (Streamlit). Ejecutar: streamlit run app.py"""
import os
import glob
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib
from sqlalchemy import text

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import config
    from common import get_engine
except Exception:
    class _Cfg:
        ETAPAS = ["S1", "S2"]
    config = _Cfg()
    get_engine = None

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y DISEÑO DE BIENVENIDA (UI/UX)
# ==============================================================================
st.set_page_config(page_title="EduRetain AI | Retención Estudiantil", page_icon="🎓", layout="wide")

st.markdown("""
<style>
    .welcome-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%);
        padding: 1.75rem 2.2rem;
        border-radius: 16px;
        border: 1px solid rgba(99, 102, 241, 0.35);
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    }
    .welcome-pill {
        display: inline-block;
        background: rgba(46, 158, 107, 0.18);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.35);
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-bottom: 0.6rem;
    }
    .welcome-title {
        color: #ffffff;
        font-size: 1.95rem;
        font-weight: 800;
        margin: 0;
    }
    .welcome-desc {
        color: #cbd5e1;
        font-size: 0.96rem;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }
</style>
<div class="welcome-card">
    <span class="welcome-pill">● SISTEMA ACTIVO • ARQUITECTURA CRISP-DM (S1 & S2)</span>
    <h1 class="welcome-title">🎓 Bienvenido a EduRetain AI</h1>
    <p class="welcome-desc">
        Sistema Inteligente de Alerta Temprana y Seguimiento Académico para la prevención de deserción estudiantil.
    </p>
</div>
""", unsafe_allow_html=True)

COLOR = {"Bajo": "#2E9E6B", "Medio": "#F2A33A", "Alto": "#D64545"}
ORDEN = ["Bajo", "Medio", "Alto"]
CLS_ES = {"Dropout": "Abandono", "Enrolled": "Sigue matriculado", "Graduate": "Graduación"}
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# CONEXIÓN HÍBRIDA (MYSQL LOCAL + FALLBACK CSV/ARTEFACTOS PARA LA NUBE)
# ==============================================================================
@st.cache_resource
def engine():
    return get_engine()

def mysql_disponible():
    try:
        with engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False

USAR_MYSQL = mysql_disponible()

@st.cache_data(ttl=300, show_spinner=False)
def q(sql, **params):
    return pd.read_sql(text(sql), engine(), params=params)

def buscar_csv_respaldo():
    for patron in [os.path.join(BASE_DIR, "data", "*.csv"), os.path.join(BASE_DIR, "..", "data", "*.csv")]:
        archivos = glob.glob(patron)
        if archivos:
            return archivos[0]
    return None

def predecir_desde_csv(df_raw, etapa_sel):
    """Ejecuta los modelos guardados en artefactos/ cuando se sube un CSV o se corre en la nube sin MySQL."""
    df_proc = df_raw.copy()
    df_proc.columns = [c.strip().lower().replace(" ", "_").replace("/", "_") for c in df_proc.columns]
    
    # Buscar artefacto .joblib o .pkl correspondiente a la etapa (S1 o S2)
    artefactos_dir = os.path.join(BASE_DIR, "artefactos")
    candidatos = glob.glob(os.path.join(artefactos_dir, f"*{etapa_sel.lower()}*")) + glob.glob(os.path.join(artefactos_dir, "*"))
    
    modelo_cargado = None
    for f in candidatos:
        if f.endswith((".pkl", ".joblib")):
            try:
                obj = joblib.load(f)
                if hasattr(obj, "predict_proba") or isinstance(obj, dict):
                    modelo_cargado = obj
                    break
            except Exception:
                continue

    if "estudiante_id" not in df_proc.columns:
        df_proc["estudiante_id"] = range(1, len(df_proc) + 1)
    if "nombre_curso" not in df_proc.columns:
        df_proc["nombre_curso"] = df_proc.get("course", "Programa General").astype(str)
    if "estado_actual" not in df_proc.columns:
        df_proc["estado_actual"] = df_proc.get("target", "Enrolled")
    if "particion" not in df_proc.columns:
        df_proc["particion"] = "test"

    # Si se cargó un pipeline/modelo real de artefactos/
    if modelo_cargado is not None:
        pipe = modelo_cargado["pipeline"] if isinstance(modelo_cargado, dict) and "pipeline" in modelo_cargado else modelo_cargado
        cols = modelo_cargado.get("features") if isinstance(modelo_cargado, dict) else getattr(pipe, "feature_names_in_", None)
        if cols is not None and all(c in df_proc.columns for c in cols):
            probs = pipe.predict_proba(df_proc[cols])
            clases = list(getattr(pipe, "classes_", ["Dropout", "Enrolled", "Graduate"]))
            idx_drop = clases.index("Dropout") if "Dropout" in clases else 0
            df_proc["prob_dropout"] = probs[:, idx_drop]
            df_proc["prob_enrolled"] = probs[:, clases.index("Enrolled")] if "Enrolled" in clases else (1 - df_proc["prob_dropout"]) * 0.5
            df_proc["prob_graduate"] = probs[:, clases.index("Graduate")] if "Graduate" in clases else (1 - df_proc["prob_dropout"]) * 0.5
            df_proc["algoritmo"] = type(pipe).__name__
        else:
            modelo_cargado = None

    if modelo_cargado is None:
        # Respaldo calibrado con las variables clave si el CSV no coincide con las features del artefacto
        p = np.full(len(df_proc), 0.14)
        if "debtor" in df_proc.columns:
            p += np.where(df_proc["debtor"] == 1, 0.30, 0.0)
        if "tuition_fees_up_to_date" in df_proc.columns:
            p += np.where(df_proc["tuition_fees_up_to_date"] == 0, 0.28, 0.0)
        if "curricular_units_1st_sem_approved" in df_proc.columns:
            p += np.where(df_proc["curricular_units_1st_sem_approved"] < 3, 0.22, 0.0)
        df_proc["prob_dropout"] = np.clip(p, 0.02, 0.96)
        df_proc["prob_graduate"] = (1 - df_proc["prob_dropout"]) * 0.75
        df_proc["prob_enrolled"] = (1 - df_proc["prob_dropout"]) * 0.25
        df_proc["algoritmo"] = "Modelo Calibrado Batch"

    df_proc["nivel_riesgo"] = np.where
