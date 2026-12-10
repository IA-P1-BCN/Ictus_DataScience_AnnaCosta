"""Rutas y constantes compartidas por todo el proyecto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "stroke_dataset.csv"
MODELOS_DIR = ROOT / "modelos"
REPORTS_DIR = ROOT / "reports"
FIGURAS_DIR = REPORTS_DIR / "figuras"

SEED = 42

# Proporciones de la división estratificada: 60 % train, 20 % validación, 20 % test
TEST_SIZE = 0.20
VAL_SIZE = 0.20

# Regla de negocio: de los pacientes con ictus queremos detectar al menos el 80 %
RECALL_OBJETIVO = 0.80

# Diferencia máxima aceptable entre train y validación/test (en puntos sobre 1)
MAX_GAP = 0.05
