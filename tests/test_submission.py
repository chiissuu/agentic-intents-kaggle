import pandas as pd
import pytest

from intents.submission import SubmissionError, validate_submission

LABELS = ["alarm_set", "play_music", "weather_query"]


@pytest.fixture
def test_df():
    return pd.DataFrame({"id": ["1", "2", "3"], "text": ["pon una alarma", "pon música", "¿lloverá?"]})


def sub(ids, intents):
    return pd.DataFrame({"id": ids, "intent": intents})


def test_envio_valido(test_df):
    validate_submission(sub(["1", "2", "3"], ["alarm_set", "play_music", "weather_query"]), test_df, LABELS)


def test_envio_valido_en_otro_orden(test_df):
    validate_submission(sub(["3", "1", "2"], ["weather_query", "alarm_set", "play_music"]), test_df, LABELS)


def test_columnas_incorrectas(test_df):
    with pytest.raises(SubmissionError, match="columnas"):
        validate_submission(pd.DataFrame({"id": ["1", "2", "3"], "label": LABELS}), test_df, LABELS)
    with pytest.raises(SubmissionError, match="columnas"):
        validate_submission(pd.DataFrame({"intent": LABELS, "id": ["1", "2", "3"]}), test_df, LABELS)


def test_falta_un_id(test_df):
    with pytest.raises(SubmissionError, match="faltan 1 ids"):
        validate_submission(sub(["1", "2"], ["alarm_set", "play_music"]), test_df, LABELS)


def test_sobra_un_id(test_df):
    with pytest.raises(SubmissionError, match="sobran 1 ids"):
        validate_submission(sub(["1", "2", "3", "4"], LABELS + ["alarm_set"]), test_df, LABELS)


def test_ids_duplicados(test_df):
    with pytest.raises(SubmissionError, match="duplicados"):
        validate_submission(sub(["1", "2", "2"], LABELS), test_df, LABELS)


def test_intent_nulo_o_vacio(test_df):
    with pytest.raises(SubmissionError, match="nulos o vacíos"):
        validate_submission(sub(["1", "2", "3"], ["alarm_set", None, "weather_query"]), test_df, LABELS)
    with pytest.raises(SubmissionError, match="nulos o vacíos"):
        validate_submission(sub(["1", "2", "3"], ["alarm_set", "", "weather_query"]), test_df, LABELS)


def test_intent_que_no_esta_en_train(test_df):
    with pytest.raises(SubmissionError, match="no están en train"):
        validate_submission(sub(["1", "2", "3"], ["alarm_set", "inventado", "weather_query"]), test_df, LABELS)
