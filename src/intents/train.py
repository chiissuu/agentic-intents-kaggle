"""Entrena un modelo del catálogo en los 5 folds congelados.

    uv run python -m intents.train <modelo> [--exp NOMBRE] [--force]

Guarda en data/preds/<exp>/:
- oof.npy: probabilidades OOF (filas de train en el orden de train.csv, columnas en el orden de labels()).
- test.npy: media de las probabilidades de los 5 modelos de fold sobre test.
- meta.json: CV, accuracy por fold, media, desviación, hash de folds, tiempo y huellas de ids.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime

import numpy as np

from . import config
from .data import ids_digest, labels, load_test, load_train
from .folds import current_hash, load_folds
from .metric import accuracy, summarize
from .models import CATALOG, align_proba, describe, featurize, get_model


def experiment_row(meta: dict) -> str:
    """Fila sugerida para EXPERIMENTS.md (Enviable la decide /run-experiment)."""
    return (
        f"| {meta['created_utc'][:10]} | {meta['exp']} | {meta.get('members_text', meta['model'])} | "
        f"{meta['params'][:80]} | {meta['time_s']:.0f} s | {meta['folds_hash'][:12]} | {meta['cv']:.4f} | "
        f"{meta['mean']:.4f} ± {meta['std']:.4f} | pendiente | |"
    )


def run(model: str, exp: str | None = None, force: bool = False) -> dict:
    spec = get_model(model)
    exp = config.check_exp_name(exp or model)
    out = config.PREDS_DIR / exp
    if (out / "meta.json").exists() and not force:
        raise SystemExit(f"ya existe {out}; usa otro --exp o --force para sobrescribir")

    train, test = load_train(), load_test()
    labs = labels(train)
    folds = load_folds(train)
    folds_hash = current_hash()
    y = train[config.TARGET_COL].to_numpy()

    t0 = time.perf_counter()
    x_train, x_test = featurize(spec, train[config.TEXT_COL], test[config.TEXT_COL])
    oof = np.zeros((len(train), len(labs)))
    test_proba = np.zeros((len(test), len(labs)))
    for k in range(config.N_FOLDS):
        tr, va = folds != k, folds == k
        est = spec.make()
        est.fit(x_train[tr], y[tr])
        oof[va] = align_proba(est.predict_proba(x_train[va]), est.classes_, labs)
        test_proba += align_proba(est.predict_proba(x_test), est.classes_, labs) / config.N_FOLDS
        fold_acc = accuracy(y[va], np.asarray(labs)[oof[va].argmax(1)])
        print(f"fold {k}: accuracy {fold_acc:.4f} ({va.sum()} filas)", flush=True)
    elapsed = time.perf_counter() - t0

    pred = np.asarray(labs)[oof.argmax(1)]
    scores = summarize(y, pred, folds)
    meta = {
        "exp": exp,
        "kind": "model",
        "model": model,
        "features": spec.features,
        "params": describe(spec),
        "labels": labs,
        "folds_hash": folds_hash,
        "n_folds": config.N_FOLDS,
        **scores,
        "time_s": round(elapsed, 1),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_ids_digest": ids_digest(train[config.ID_COL]),
        "test_ids_digest": ids_digest(test[config.ID_COL]),
        "command": " ".join(["python -m intents.train", *sys.argv[1:]]),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof.astype(np.float32))
    np.save(out / "test.npy", test_proba.astype(np.float32))
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n{exp}: CV OOF {scores['cv']:.4f} | media {scores['mean']:.4f} ± {scores['std']:.4f} | "
        f"{elapsed:.0f} s | folds {folds_hash[:12]}"
    )
    print("Fila para EXPERIMENTS.md:\n" + experiment_row(meta))
    return meta


def main(argv=None) -> None:
    config.utf8_output()
    parser = argparse.ArgumentParser(description="Entrena un modelo en los 5 folds congelados.")
    parser.add_argument("model", help=f"uno de: {', '.join(sorted(CATALOG))}")
    parser.add_argument("--exp", help="nombre del experimento (por defecto, el del modelo)")
    parser.add_argument("--force", action="store_true", help="sobrescribe data/preds/<exp>/ si existe")
    args = parser.parse_args(argv)
    run(args.model, args.exp, args.force)


if __name__ == "__main__":
    main()
