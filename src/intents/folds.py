"""Folds congelados: StratifiedGroupKFold por intent, agrupado por texto normalizado.

Se generan una sola vez (`python -m intents.folds`) en data/folds/folds.csv con su manifest.json.
El hash es el SHA-256 de folds.csv; load_folds() lo comprueba y para si no coincide.
Para regenerarlos hay que borrar data/folds/ a mano: las filas previas de EXPERIMENTS.md dejan de ser comparables.
"""

import argparse
import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config
from .data import load_train, normalize

FOLDS_FILE = "folds.csv"
MANIFEST_FILE = "manifest.json"


class FoldsError(RuntimeError):
    """Folds ausentes, alterados o que no corresponden a train."""


def groups_of(texts) -> np.ndarray:
    return pd.factorize(pd.Series(list(texts)).map(normalize))[0]


def make_folds(train: pd.DataFrame, n_folds: int = config.N_FOLDS, seed: int = config.SEED) -> np.ndarray:
    y = train[config.TARGET_COL].to_numpy()
    groups = groups_of(train[config.TEXT_COL])
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(train), -1, dtype=int)
    for k, (_, va) in enumerate(sgkf.split(np.zeros(len(train)), y, groups)):
        fold[va] = k
    if (fold < 0).any():
        raise FoldsError("hay filas sin fold")
    return fold


def _csv_bytes(ids, fold) -> bytes:
    lines = ["id,fold", *(f"{i},{f}" for i, f in zip(ids, fold, strict=True))]
    return ("\n".join(lines) + "\n").encode("utf-8")


def folds_exist(folds_dir: Path | None = None) -> bool:
    """True si hay cualquier rastro de folds (aunque sea incompleto): en ese caso no se regeneran."""
    folds_dir = Path(folds_dir or config.FOLDS_DIR)
    return (folds_dir / MANIFEST_FILE).exists() or (folds_dir / FOLDS_FILE).exists()


def save_folds(train: pd.DataFrame, folds_dir: Path | None = None) -> dict:
    """Genera y congela los folds. Se niega si ya existe folds.csv o manifest.json: para regenerar a propósito hay
    que borrar data/folds/ entero a mano, sabiendo que las filas previas de EXPERIMENTS.md dejan de ser comparables."""
    folds_dir = Path(folds_dir or config.FOLDS_DIR)
    if folds_exist(folds_dir):
        raise FoldsError(f"ya hay folds en {folds_dir} (completos o no); no se regeneran")
    ids = train[config.ID_COL].astype(str)
    if ids.duplicated().any():
        raise FoldsError("train tiene ids duplicados")
    fold = make_folds(train)
    content = _csv_bytes(ids, fold)
    manifest = {
        "hash": hashlib.sha256(content).hexdigest(),
        "method": "StratifiedGroupKFold(y=intent, groups=normalize(text), shuffle=True)",
        "n_folds": config.N_FOLDS,
        "seed": config.SEED,
        "n_rows": int(len(train)),
        "n_groups": int(groups_of(train[config.TEXT_COL]).max() + 1),
        "fold_sizes": [int((fold == k).sum()) for k in range(config.N_FOLDS)],
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    folds_dir.mkdir(parents=True, exist_ok=True)
    (folds_dir / FOLDS_FILE).write_bytes(content)
    (folds_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def read_manifest(folds_dir: Path | None = None) -> dict:
    folds_dir = Path(folds_dir or config.FOLDS_DIR)
    path = folds_dir / MANIFEST_FILE
    has_csv = (folds_dir / FOLDS_FILE).exists()
    if not path.exists() and has_csv:
        raise FoldsError(
            f"existe {FOLDS_FILE} pero falta {MANIFEST_FILE} en {folds_dir}: los folds están incompletos y no se "
            "regeneran solos. Restaura manifest.json; si de verdad quieres regenerarlos, borra data/folds/ entero."
        )
    if not path.exists():
        raise FoldsError(f"no hay folds en {folds_dir}: ejecuta /kaggle-setup (python -m intents.folds)")
    if not has_csv:
        raise FoldsError(f"existe {MANIFEST_FILE} pero falta {FOLDS_FILE} en {folds_dir}: restaura folds.csv")
    return json.loads(path.read_text(encoding="utf-8"))


def load_folds(train: pd.DataFrame | None = None, folds_dir: Path | None = None):
    """Devuelve el fold de cada fila de `train` (emparejado por id) o, sin train, la tabla id,fold."""
    folds_dir = Path(folds_dir or config.FOLDS_DIR)
    manifest = read_manifest(folds_dir)
    content = (folds_dir / FOLDS_FILE).read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != manifest["hash"]:
        raise FoldsError(
            f"el hash de {FOLDS_FILE} ({actual[:12]}) no coincide con manifest.json "
            f"({manifest['hash'][:12]}): los folds se han modificado"
        )
    table = pd.read_csv(io.BytesIO(content), dtype={"id": str}, keep_default_na=False)
    sizes = [int((table["fold"] == k).sum()) for k in range(manifest["n_folds"])]
    if (
        len(table) != manifest["n_rows"]
        or sorted(table["fold"].unique().tolist()) != list(range(manifest["n_folds"]))
        or sizes != manifest["fold_sizes"]
    ):
        raise FoldsError(f"{MANIFEST_FILE} no cuadra con {FOLDS_FILE} (filas, número de folds o tamaños)")
    if train is None:
        return table
    by_id = table.set_index("id")["fold"]
    ids = train[config.ID_COL].astype(str)
    if len(ids) != len(by_id) or set(ids) != set(by_id.index):
        raise FoldsError("los ids de train no coinciden con los de los folds congelados")
    return by_id.loc[ids].to_numpy()


def current_hash(folds_dir: Path | None = None) -> str:
    load_folds(folds_dir=folds_dir)  # comprueba el hash
    return read_manifest(folds_dir)["hash"]


def main(argv=None) -> None:
    config.utf8_output()
    argparse.ArgumentParser(description="Genera (una vez) o comprueba los folds congelados.").parse_args(argv)
    if folds_exist():
        load_folds(load_train())  # comprueba; si están incompletos o alterados, para con el motivo
        print(f"Folds ya congelados y verificados. Hash: {read_manifest()['hash']}")
        return
    manifest = save_folds(load_train())
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
