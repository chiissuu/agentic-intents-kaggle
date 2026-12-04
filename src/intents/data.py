"""Carga de datos y normalización de textos.

Todos los CSV se leen con keep_default_na=False: frases como «None», «NA» o «null» son texto, no nulos.
Los ids se leen como texto para que el envío los reproduzca tal cual.
"""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from . import config


def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no existe {path}: descarga los datos con /kaggle-setup")
    return pd.read_csv(path, keep_default_na=False, na_values=[], dtype=str, encoding="utf-8")


def _standardize_text(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    if config.TEXT_COL in df.columns:
        return df
    for alias in config.TEXT_ALIASES:
        if alias in df.columns:
            return df.rename(columns={alias: config.TEXT_COL})
    candidates = [c for c in df.columns if c not in (config.ID_COL, config.TARGET_COL)]
    if len(candidates) == 1:
        return df.rename(columns={candidates[0]: config.TEXT_COL})
    raise ValueError(
        f"{path.name}: no encuentro la columna de texto (columnas: {list(df.columns)}). "
        f"Fija TEXT_COL en src/intents/config.py."
    )


def _require(df: pd.DataFrame, cols: Iterable[str], path: Path) -> pd.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: faltan columnas {missing} (hay {list(df.columns)})")
    return df


def load_train(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or config.KAGGLE_DIR / "train.csv")
    df = _standardize_text(read_csv(path), path)
    return _require(df, [config.ID_COL, config.TEXT_COL, config.TARGET_COL], path)


def load_test(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or config.KAGGLE_DIR / "test.csv")
    df = _standardize_text(read_csv(path), path)
    return _require(df, [config.ID_COL, config.TEXT_COL], path)


def load_sample(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or config.KAGGLE_DIR / "sample_submission.csv")
    return _require(read_csv(path), [config.ID_COL, config.TARGET_COL], path)


def labels(train: pd.DataFrame | None = None) -> list[str]:
    """Intents de train en orden alfabético: es el orden de las columnas de probabilidad."""
    if train is None:
        train = load_train()
    return sorted(train[config.TARGET_COL].unique().tolist())


def normalize(text: str) -> str:
    """Forma canónica para detectar frases repetidas: minúsculas, sin tildes, sin puntuación, espacios simples."""
    s = unicodedata.normalize("NFKD", str(text).lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def ids_digest(ids: Iterable[str]) -> str:
    """Huella del orden de los ids: sirve para comprobar que unas predicciones corresponden a estas filas."""
    return hashlib.sha256("\x1f".join(map(str, ids)).encode("utf-8")).hexdigest()
