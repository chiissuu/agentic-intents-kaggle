import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from intents.data import labels
from intents.ensemble import hill_climb
from intents.models import CATALOG, align_proba, featurize, get_model


def test_align_proba_orden_alfabetico():
    proba = np.array([[0.7, 0.2, 0.1]])
    out = align_proba(proba, ["c", "a", "b"], ["a", "b", "c", "d"])
    np.testing.assert_allclose(out, [[0.2, 0.1, 0.7, 0.0]])


def test_align_proba_rechaza_clases_desconocidas():
    with pytest.raises(ValueError):
        align_proba(np.array([[1.0]]), ["x"], ["a"])


def test_catalogo_tfidf_siempre_en_pipeline():
    tfidf = [s for s in CATALOG.values() if s.features == "text"]
    assert len(tfidf) == 9
    for spec in tfidf:
        est = spec.make()
        assert isinstance(est, Pipeline) and est.steps[0][0] == "tfidf", spec.name
    assert spec.make() is not spec.make()  # cada llamada da un estimador nuevo


@pytest.mark.parametrize("name", ["tfidf_lr_word", "tfidf_svm_char", "tfidf_nb_wc"])
def test_tfidf_entrena_y_predice(train_df, name):
    spec = get_model(name)
    x, _ = featurize(spec, train_df["text"], train_df["text"][:3])
    est = spec.make().fit(x, train_df["intent"])
    proba = align_proba(est.predict_proba(x[:5]), est.classes_, labels(train_df))
    assert proba.shape == (5, train_df["intent"].nunique())
    np.testing.assert_allclose(proba.sum(1), 1.0, atol=1e-6)


def test_hill_climb_usa_solo_las_filas_indicadas():
    y = np.array([0, 0, 1, 1])
    good_first = np.array([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=float)  # acierta las 2 primeras
    good_last = np.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=float)  # acierta las 2 últimas
    first = np.array([True, True, False, False])
    np.testing.assert_allclose(hill_climb([good_first, good_last], y, first), [1.0, 0.0])
    np.testing.assert_allclose(hill_climb([good_first, good_last], y, ~first), [0.0, 1.0])
