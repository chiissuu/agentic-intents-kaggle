import pandas as pd
import pytest

N_INTENTS = 6
PER_INTENT = 40

# Variantes de la misma frase (mayúsculas, tildes, puntuación, espacios): deben caer en el mismo fold.
DUPLICATES = [
    ("dup_a", "Pon una ALARMA, ya", "intent_00"),
    ("dup_b", "pon una alarma ya", "intent_00"),
    ("dup_c", "pon  una alarmá ya!", "intent_01"),
]


@pytest.fixture
def train_df() -> pd.DataFrame:
    rows = [
        {"id": f"{i}_{j}", "text": f"frase {j} del intent {i}", "intent": f"intent_{i:02d}"}
        for i in range(N_INTENTS)
        for j in range(PER_INTENT)
    ]
    rows += [{"id": i, "text": t, "intent": c} for i, t, c in DUPLICATES]
    return pd.DataFrame(rows)


@pytest.fixture
def project(tmp_path, monkeypatch, train_df):
    """Proyecto temporal: rutas de config redirigidas a tmp_path, con train.csv y test.csv sintéticos."""
    from intents import config

    for name, rel in [
        ("ROOT", "."),
        ("DATA_DIR", "data"),
        ("KAGGLE_DIR", "data/kaggle"),
        ("FOLDS_DIR", "data/folds"),
        ("PREDS_DIR", "data/preds"),
        ("EMB_DIR", "data/emb"),
        ("SUBMISSIONS_DIR", "submissions"),
    ]:
        monkeypatch.setattr(config, name, (tmp_path / rel).resolve())
    config.KAGGLE_DIR.mkdir(parents=True)
    train_df.to_csv(config.KAGGLE_DIR / "train.csv", index=False)
    test_df = pd.DataFrame({"id": [f"t{i}" for i in range(12)], "text": [f"frase {i} del intent 1" for i in range(12)]})
    test_df.to_csv(config.KAGGLE_DIR / "test.csv", index=False)
    return config
