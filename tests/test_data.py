from intents.data import labels, load_test, load_train, normalize


def test_textos_como_none_o_na_no_son_nulos(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text("id,text,intent\n007,None,b_intent\n2,NA,a_intent\n3,null,a_intent\n", encoding="utf-8")
    df = load_train(path)
    assert df["text"].tolist() == ["None", "NA", "null"]
    assert not df.isna().any().any()
    assert df["id"].tolist() == ["007", "2", "3"]


def test_columna_texto_de_kaggle_con_escenario(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text("id,texto,escenario,intent\n1,pon una alarma,alarm,alarm_set\n", encoding="utf-8")
    df = load_train(path)
    assert df["text"].tolist() == ["pon una alarma"]
    assert df["intent"].tolist() == ["alarm_set"]


def test_columna_de_texto_con_otro_nombre(tmp_path):
    path = tmp_path / "test.csv"
    path.write_text("id,utt\n1,pon una alarma\n", encoding="utf-8")
    assert load_test(path)["text"].tolist() == ["pon una alarma"]


def test_labels_en_orden_alfabetico(train_df):
    labs = labels(train_df.sample(frac=1, random_state=1))
    assert labs == sorted(labs)
    assert len(labs) == train_df["intent"].nunique()


def test_normalize():
    assert normalize("¿Qué  tiempo hará MAÑANA?") == normalize("que tiempo hara manana")
    assert normalize("Pon una ALARMA, ya") == "pon una alarma ya"
