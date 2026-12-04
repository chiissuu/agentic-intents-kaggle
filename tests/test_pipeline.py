"""Entrenamiento, ensemble y envío de extremo a extremo sobre un proyecto temporal."""

import json

import numpy as np
import pandas as pd
import pytest

from intents import ensemble, folds, submission, train
from intents.submission import SubmissionError


@pytest.fixture
def trained(project):
    folds.main([])
    train.run("tfidf_lr_word")
    train.run("tfidf_nb_char")
    return project


def _edit_meta(config, exp, **changes):
    path = config.PREDS_DIR / exp / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(changes)
    path.write_text(json.dumps(meta), encoding="utf-8")


# --- Riesgo 3: ensemble con filas en otro orden ----------------------------------------------------------------


def test_ensemble_valido(trained):
    meta = ensemble.run(["tfidf_lr_word", "tfidf_nb_char"], name="ens_ok")
    assert meta["method"] in {"mean", "hill", "stack"}


def test_ensemble_rechaza_train_reordenado(trained):
    path = trained.KAGGLE_DIR / "train.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.sample(frac=1, random_state=0).to_csv(path, index=False)
    with pytest.raises(SystemExit, match="orden de filas del train.csv"):
        ensemble.run(["tfidf_lr_word", "tfidf_nb_char"], name="ens_mal")


def test_ensemble_rechaza_test_reordenado(trained):
    path = trained.KAGGLE_DIR / "test.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(SystemExit, match="orden de filas del test.csv"):
        ensemble.run(["tfidf_lr_word", "tfidf_nb_char"], name="ens_mal")


def test_ensemble_rechaza_otros_folds(trained):
    _edit_meta(trained, "tfidf_nb_char", folds_hash="0" * 64)
    with pytest.raises(SystemExit, match="hash de folds"):
        ensemble.run(["tfidf_lr_word", "tfidf_nb_char"], name="ens_mal")


def test_ensemble_rechaza_oof_con_nan(trained):
    path = trained.PREDS_DIR / "tfidf_nb_char" / "oof.npy"
    oof = np.load(path)
    oof[0, 0] = np.nan
    np.save(path, oof)
    with pytest.raises(SystemExit, match="no finitas"):
        ensemble.run(["tfidf_lr_word", "tfidf_nb_char"], name="ens_mal")


# --- Riesgo 6: comprobaciones del envío --------------------------------------------------------------------------


def test_envio_valido_emparejado_por_id(trained):
    path = submission.make_submission("tfidf_lr_word")
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    test = pd.read_csv(trained.KAGGLE_DIR / "test.csv", dtype=str, keep_default_na=False)
    assert sub["id"].tolist() == test["id"].tolist()


def test_envio_rechaza_folds_antiguos(trained):
    _edit_meta(trained, "tfidf_lr_word", folds_hash="0" * 64)
    with pytest.raises(SubmissionError, match="folds"):
        submission.make_submission("tfidf_lr_word")


def test_envio_rechaza_nan(trained):
    path = trained.PREDS_DIR / "tfidf_lr_word" / "test.npy"
    proba = np.load(path)
    proba[3, :] = np.nan
    np.save(path, proba)
    with pytest.raises(SubmissionError, match="no finitas"):
        submission.make_submission("tfidf_lr_word")


def test_envio_rechaza_forma_incorrecta(trained):
    path = trained.PREDS_DIR / "tfidf_lr_word" / "test.npy"
    np.save(path, np.load(path)[:, :-1])
    with pytest.raises(SubmissionError, match="forma"):
        submission.make_submission("tfidf_lr_word")
