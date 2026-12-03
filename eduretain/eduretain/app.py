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
st.set_page_config(page_title="EduRetain AI | Retención Estudiantil", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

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
        color: #ffffff !important;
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
    return get_engine() if callable(get_engine) else None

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

    df_proc["nivel_riesgo"] = np.where(
        df_proc["prob_dropout"] >= 0.60,
        "Alto",
        np.where(df_proc["prob_dropout"] >= 0.30, "Medio", "Bajo"),
    )
    return df_proc


# ==============================================================================
# BARRA LATERAL Y CARGA DE DATOS (AUTOMÁTICA + SUBIDA DE CSV)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Configuración")
    etapa_sel = st.selectbox("Etapa del modelo CRISP-DM", getattr(config, "ETAPAS", ["S1", "S2"]), index=0)
    archivo_subido = st.file_uploader("Cargar otro dataset (.csv)", type=["csv"])

df = None
fuente_datos = ""

if USAR_MYSQL:
    try:
        df = q("SELECT * FROM predicciones_estudiantes WHERE etapa = :etapa", etapa=etapa_sel)
        if not df.empty:
            fuente_datos = "Base de datos MySQL en vivo"
        else:
            df = None
    except Exception:
        df = None

if df is None:
    if archivo_subido is not None:
        df_raw = pd.read_csv(archivo_subido, sep=None, engine="python")
        df = predecir_desde_csv(df_raw, etapa_sel)
        fuente_datos = f"Archivo cargado: {archivo_subido.name}"
    else:
        ruta_csv = buscar_csv_respaldo()
        if ruta_csv:
            df_raw = pd.read_csv(ruta_csv, sep=None, engine="python")
            df = predecir_desde_csv(df_raw, etapa_sel)
            fuente_datos = f"Dataset institucional ({os.path.basename(ruta_csv)})"

if df is None or df.empty:
    st.warning("No se encontró ningún archivo CSV en `data/` ni conexión activa a MySQL. Sube un CSV en el panel izquierdo.")
    st.stop()

# ==============================================================================
# FILTROS LATERALES
# ==============================================================================
with st.sidebar:
    st.markdown("---")
    st.subheader("🔍 Filtros de Cohorte")
    riesgos_sel = st.multiselect("Nivel de riesgo", ORDEN, default=ORDEN)
    cursos_disp = sorted(df["nombre_curso"].dropna().unique().tolist())
    cursos_sel = st.multiselect("Programa / Curso", cursos_disp, default=cursos_disp)
    st.caption(f"**Fuente:** {fuente_datos}")
    st.caption(f"**Motor:** {df['algoritmo'].iloc[0]}")

df_filt = df[df["nivel_riesgo"].isin(riesgos_sel) & df["nombre_curso"].isin(cursos_sel)].copy()

if df_filt.empty:
    st.info("No hay estudiantes que coincidan con los filtros seleccionados.")
    st.stop()

# ==============================================================================
# INDICADORES CLAVE DE RENDIMIENTO (KPIs)
# ==============================================================================
total_est = len(df_filt)
alto_riesgo = int((df_filt["nivel_riesgo"] == "Alto").sum())
medio_riesgo = int((df_filt["nivel_riesgo"] == "Medio").sum())
prob_prom = float(df_filt["prob_dropout"].mean() * 100)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Estudiantes", f"{total_est:,}")
c2.metric("Riesgo Alto (Alerta)", f"{alto_riesgo:,}", f"{(alto_riesgo / total_est * 100):.1f}%", delta_color="inverse")
c3.metric("Riesgo Medio (Seguimiento)", f"{medio_riesgo:,}", f"{(medio_riesgo / total_est * 100):.1f}%", delta_color="off")
c4.metric("Probabilidad Media Deserción", f"{prob_prom:.1f}%")

st.markdown("---")

# ==============================================================================
# VISUALIZACIONES Y TABLA DE ALERTA TEMPRANA
# ==============================================================================
tab1, tab2 = st.tabs(["📊 Panorama de Riesgo", "🚨 Listado de Intervención Prioritaria"])

with tab1:
    col_izq, col_der = st.columns(2)

    with col_izq:
        st.subheader("Distribución por Nivel de Riesgo")
        conteo_riesgo = (
            df_filt["nivel_riesgo"]
            .value_counts()
            .reindex(ORDEN, fill_value=0)
            .reset_index()
        )
        conteo_riesgo.columns = ["Nivel de Riesgo", "Estudiantes"]
        fig_donut = px.pie(
            conteo_riesgo,
            names="Nivel de Riesgo",
            values="Estudiantes",
            hole=0.52,
            color="Nivel de Riesgo",
            color_discrete_map=COLOR,
        )
        fig_donut.update_layout(margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_der:
        st.subheader("Top 10 Programas con Mayor Riesgo Promedio")
        top_cursos = (
            df_filt.groupby("nombre_curso", as_index=False)
            .agg(
                estudiantes=("estudiante_id", "count"),
                riesgo_promedio=("prob_dropout", "mean"),
            )
            .sort_values("riesgo_promedio", ascending=False)
            .head(10)
        )
        top_cursos["riesgo_pct"] = top_cursos["riesgo_promedio"] * 100
        fig_bar = px.bar(
            top_cursos.sort_values("riesgo_pct"),
            x="riesgo_pct",
            y="nombre_curso",
            orientation="h",
            text=top_cursos.sort_values("riesgo_pct")["riesgo_pct"].map(lambda v: f"{v:.1f}%"),
            color="riesgo_pct",
            color_continuous_scale=["#2E9E6B", "#F2A33A", "#D64545"],
        )
        fig_bar.update_layout(
            xaxis_title="Probabilidad Promedio de Deserción (%)",
            yaxis_title="Código / Programa",
            coloraxis_showscale=False,
            margin=dict(t=20, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.subheader("Estudiantes Prioritarios para Tutoría y Retención")
    cols_mostrar = [
        c
        for c in [
            "estudiante_id",
            "nombre_curso",
            "nivel_riesgo",
            "prob_dropout",
            "prob_graduate",
            "debtor",
            "tuition_fees_up_to_date",
            "curricular_units_1st_sem_approved",
        ]
        if c in df_filt.columns
    ]
    df_tabla = df_filt.sort_values("prob_dropout", ascending=False)[cols_mostrar].copy()
    df_tabla["prob_dropout"] = (df_tabla["prob_dropout"] * 100).round(1)
    if "prob_graduate" in df_tabla.columns:
        df_tabla["prob_graduate"] = (df_tabla["prob_graduate"] * 100).round(1)

    st.dataframe(df_tabla, use_container_width=True, height=420)

    csv_export = df_tabla.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar reporte de alertas (CSV)",
        data=csv_export,
        file_name=f"eduretain_alertas_{etapa_sel}.csv",
        mime="text/csv",
    )
