"""Rutas y constantes del proyecto."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
KAGGLE_DIR = DATA_DIR / "kaggle"
FOLDS_DIR = DATA_DIR / "folds"
PREDS_DIR = DATA_DIR / "preds"
EMB_DIR = DATA_DIR / "emb"
SUBMISSIONS_DIR = ROOT / "submissions"

SLUG = "utad-dl-2026-intenciones"
N_FOLDS = 5
SEED = 42

# Columnas. Si train.csv no trae una columna «text», data.py busca la única columna de texto
# que no sea id ni intent y la renombra a «text».
ID_COL = "id"
TEXT_COL = "text"
# Nombres de la columna de texto en los CSV de Kaggle (train.csv: id,texto,escenario,intent; test.csv: id,texto).
# «escenario» sólo está en train: no se usa como feature.
TEXT_ALIASES = ("texto",)
TARGET_COL = "intent"

_EXP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


def check_exp_name(exp: str) -> str:
    """Un nombre de experimento es también un nombre de carpeta y de fichero: nada de rutas."""
    if not _EXP_RE.match(exp) or ".." in exp:
        raise ValueError(f"nombre de experimento no válido: {exp!r} (usa letras, números, _ . + -)")
    return exp


def utf8_output() -> None:
    """Salida en UTF-8 también cuando va a un fichero o a una tubería (en Windows sería cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
