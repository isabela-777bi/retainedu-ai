"""Configuración central de EduRetain AI."""
import os
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
ARTEFACTOS = BASE_DIR / "artefactos"
ARTEFACTOS.mkdir(exist_ok=True)
CSV_PATH = BASE_DIR / "data" / "data.csv"

DB_URL = os.getenv("DATABASE_URL") or (
    f"mysql+pymysql://{os.getenv('DB_USER', 'root')}:{quote_plus(os.getenv('DB_PASSWORD', ''))}"
    f"@{os.getenv('DB_HOST', 'localhost')}:{os.getenv('DB_PORT', '3306')}"
    f"/{os.getenv('DB_NAME', 'retencion_estudiantil')}"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
ETAPAS = ["S1", "S2"]
CLASSES = ["Dropout", "Enrolled", "Graduate"]      # índice 0, 1, 2
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}

SELECTION_METRIC = "f1_macro"      # criterio para elegir algoritmo ganador
USE_CALIBRATED = True              # probabilidades calibradas en producción

# Niveles de riesgo según P(Dropout). Revísalos con la tabla "lift" de la Fase 5.
UMBRAL_MEDIO = 0.30
UMBRAL_ALTO = 0.60
MIN_IMPACTO_MOTIVO = 0.02          # impacto mínimo (en prob.) para listar un motivo
