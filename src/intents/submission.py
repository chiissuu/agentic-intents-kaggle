"""Fichero de envío y su validación.

    uv run python -m intents.submission <exp>

Genera submissions/<exp>.csv (id,intent) a partir de data/preds/<exp>/test.npy, emparejando por id con test.csv,
lo valida e imprime su SHA-256.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import ids_digest, labels, load_test, load_train
from .folds import current_hash

COLUMNS = [config.ID_COL, config.TARGET_COL]


class SubmissionError(ValueError):
    """El envío no cumple el formato."""


def validate_submission(sub: pd.DataFrame, test: pd.DataFrame, allowed_labels) -> None:
    """Columnas id,intent; mismos ids que test (como conjunto); sin duplicados ni nulos; sólo intents de train."""
    problems = []
    if list(sub.columns) != COLUMNS:
        raise SubmissionError(f"columnas {list(sub.columns)}; se esperaban {COLUMNS}")
    ids = sub[config.ID_COL]
    intents = sub[config.TARGET_COL]
    if ids.isna().any() or (ids.astype(str).str.strip() == "").any():
        problems.append("hay ids nulos o vacíos")
    if intents.isna().any() or (intents.astype(str).str.strip() == "").any():
        problems.append("hay intents nulos o vacíos")
    dup = ids.astype(str).duplicated()
    if dup.any():
        problems.append(f"{int(dup.sum())} ids duplicados (p. ej. {ids[dup].iloc[0]!r})")
    test_ids = set(test[config.ID_COL].astype(str))
    sub_ids = set(ids.astype(str))
    if missing := test_ids - sub_ids:
        problems.append(f"faltan {len(missing)} ids de test (p. ej. {sorted(missing)[0]!r})")
    if extra := sub_ids - test_ids:
        problems.append(f"sobran {len(extra)} ids que no están en test (p. ej. {sorted(extra)[0]!r})")
    if len(sub) != len(test):
        problems.append(f"{len(sub)} filas; test tiene {len(test)}")
    if unknown := set(intents.dropna().astype(str)) - set(allowed_labels):
        problems.append(f"{len(unknown)} intents que no están en train (p. ej. {sorted(unknown)[0]!r})")
    if problems:
        raise SubmissionError("envío no válido:\n  - " + "\n  - ".join(problems))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_submission(exp: str) -> Path:
    exp = config.check_exp_name(exp)
    d = config.PREDS_DIR / exp
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    test_proba = np.load(d / "test.npy")
    test = load_test()
    train_labels = labels(load_train())

    if meta["labels"] != train_labels:
        raise SubmissionError("las columnas de probabilidad no están en el orden alfabético de los intents de train")
    if meta["folds_hash"] != current_hash():
        raise SubmissionError(
            f"el experimento usa folds {meta['folds_hash'][:12]}, distintos de los vigentes: su CV no es comparable"
        )
    if meta["test_ids_digest"] != ids_digest(test[config.ID_COL]):
        raise SubmissionError("las predicciones de test no siguen el orden de filas de test.csv")
    if test_proba.shape != (len(test), len(train_labels)):
        raise SubmissionError(
            f"test.npy tiene forma {test_proba.shape}; se esperaba ({len(test)}, {len(train_labels)})"
        )
    if not np.isfinite(test_proba).all():
        raise SubmissionError("test.npy tiene probabilidades no finitas (NaN o infinito)")

    pred = np.asarray(meta["labels"])[test_proba.argmax(1)]
    sub = pd.DataFrame({config.ID_COL: test[config.ID_COL].astype(str).to_numpy(), config.TARGET_COL: pred})
    validate_submission(sub, test, train_labels)

    config.SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SUBMISSIONS_DIR / f"{exp}.csv"
    sub.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")
    validate_submission(pd.read_csv(path, dtype=str, keep_default_na=False), test, train_labels)
    print(f"{path.relative_to(config.ROOT)}: {len(sub)} filas, válido. SHA-256 {sha256_file(path)}")
    print(f"CV OOF del experimento: {meta['cv']:.4f}")
    return path


def main(argv=None) -> None:
    config.utf8_output()
    parser = argparse.ArgumentParser(description="Genera y valida submissions/<exp>.csv.")
    parser.add_argument("exp")
    make_submission(parser.parse_args(argv).exp)


if __name__ == "__main__":
    main()
