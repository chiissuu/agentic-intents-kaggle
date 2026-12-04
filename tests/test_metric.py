import pytest

from intents.metric import accuracy, accuracy_per_fold, summarize


def test_accuracy_a_mano():
    assert accuracy(["a", "b", "c", "d"], ["a", "b", "x", "d"]) == 0.75
    assert accuracy(["a"], ["a"]) == 1.0
    assert accuracy(["a", "b"], ["b", "a"]) == 0.0


def test_accuracy_por_fold_a_mano():
    y_true = ["a", "a", "b", "b", "c", "c"]
    y_pred = ["a", "x", "b", "b", "x", "x"]
    folds = [0, 0, 1, 1, 2, 2]
    assert accuracy_per_fold(y_true, y_pred, folds) == [0.5, 1.0, 0.0]


def test_summarize_a_mano():
    s = summarize(["a", "a", "b", "b"], ["a", "x", "b", "b"], [0, 0, 1, 1])
    assert s["cv"] == 0.75
    assert s["folds"] == [0.5, 1.0]
    assert s["mean"] == 0.75
    assert s["std"] == pytest.approx(0.25)


def test_accuracy_tamanos_distintos():
    with pytest.raises(ValueError):
        accuracy(["a", "b"], ["a"])
    with pytest.raises(ValueError):
        accuracy([], [])
