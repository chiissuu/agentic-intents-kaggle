"""Métrica de la competición: accuracy."""

import numpy as np


def accuracy(y_true, y_pred) -> float:
    t, p = np.asarray(y_true), np.asarray(y_pred)
    if t.shape != p.shape:
        raise ValueError(f"tamaños distintos: {t.shape} y {p.shape}")
    if t.size == 0:
        raise ValueError("no hay filas")
    return float(np.mean(t == p))


def accuracy_per_fold(y_true, y_pred, folds) -> list[float]:
    t, p, f = np.asarray(y_true), np.asarray(y_pred), np.asarray(folds)
    return [accuracy(t[f == k], p[f == k]) for k in np.unique(f)]


def summarize(y_true, y_pred, folds) -> dict:
    """CV OOF global, accuracy por fold, media y desviación (poblacional) por fold."""
    per_fold = accuracy_per_fold(y_true, y_pred, folds)
    return {
        "cv": accuracy(y_true, y_pred),
        "folds": per_fold,
        "mean": float(np.mean(per_fold)),
        "std": float(np.std(per_fold)),
    }
