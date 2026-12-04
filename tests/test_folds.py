import numpy as np
import pytest
from conftest import DUPLICATES

from intents.folds import FoldsError, load_folds, make_folds, read_manifest, save_folds


def test_cada_fila_en_un_solo_fold(train_df):
    fold = make_folds(train_df)
    assert fold.shape == (len(train_df),)
    assert set(np.unique(fold)) == {0, 1, 2, 3, 4}


def test_repetidas_en_el_mismo_fold(train_df):
    fold = make_folds(train_df)
    by_id = dict(zip(train_df["id"], fold, strict=True))
    assert len({by_id[i] for i, _, _ in DUPLICATES}) == 1


def test_estratificado_por_intent(train_df):
    fold = make_folds(train_df)
    for intent in train_df["intent"].unique():
        counts = np.bincount(fold[(train_df["intent"] == intent).to_numpy()], minlength=5)
        assert counts.min() > 0, f"{intent} falta en algún fold"
        assert counts.max() - counts.min() <= 2, f"{intent} mal repartido: {counts}"


def test_hash_estable(train_df, tmp_path):
    m1 = save_folds(train_df, tmp_path / "a")
    m2 = save_folds(train_df, tmp_path / "b")
    assert m1["hash"] == m2["hash"]
    assert (tmp_path / "a" / "folds.csv").read_bytes() == (tmp_path / "b" / "folds.csv").read_bytes()
    assert read_manifest(tmp_path / "a")["hash"] == m1["hash"]


def test_no_se_regeneran(train_df, tmp_path):
    save_folds(train_df, tmp_path)
    with pytest.raises(FoldsError):
        save_folds(train_df, tmp_path)


def test_load_detecta_folds_alterados(train_df, tmp_path):
    save_folds(train_df, tmp_path)
    path = tmp_path / "folds.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    i, f = lines[1].split(",")
    lines[1] = f"{i},{(int(f) + 1) % 5}"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(FoldsError, match="hash"):
        load_folds(train_df, tmp_path)


def test_load_empareja_por_id(train_df, tmp_path):
    save_folds(train_df, tmp_path)
    expected = dict(zip(train_df["id"], load_folds(train_df, tmp_path), strict=True))
    shuffled = train_df.sample(frac=1, random_state=0)
    got = dict(zip(shuffled["id"], load_folds(shuffled, tmp_path), strict=True))
    assert got == expected


def test_falta_solo_el_manifest_no_regenera(project):
    from intents import folds

    folds.main([])
    csv = project.FOLDS_DIR / "folds.csv"
    before = csv.read_bytes()
    (project.FOLDS_DIR / "manifest.json").unlink()
    with pytest.raises(FoldsError, match="falta manifest.json"):
        folds.main([])
    assert csv.read_bytes() == before
    assert not (project.FOLDS_DIR / "manifest.json").exists()


def test_falta_solo_folds_csv_no_regenera(train_df, tmp_path):
    save_folds(train_df, tmp_path)
    (tmp_path / "folds.csv").unlink()
    with pytest.raises(FoldsError):
        save_folds(train_df, tmp_path)
    with pytest.raises(FoldsError, match="falta folds.csv"):
        load_folds(train_df, tmp_path)


def test_manifest_que_no_cuadra(train_df, tmp_path):
    import json

    save_folds(train_df, tmp_path)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["n_rows"] += 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(FoldsError, match="no cuadra"):
        load_folds(train_df, tmp_path)


def test_load_rechaza_otro_train(train_df, tmp_path):
    save_folds(train_df, tmp_path)
    with pytest.raises(FoldsError, match="ids"):
        load_folds(train_df.iloc[:-1], tmp_path)
