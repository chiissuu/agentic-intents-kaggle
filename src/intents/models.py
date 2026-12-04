"""Catálogo de modelos.

Cada entrada crea un estimador **nuevo y sin ajustar**, para entrenarlo dentro de un fold:
- TF-IDF (palabras 1-2, caracteres char_wb 2-5, o ambos) + LogisticRegression, LinearSVC calibrado o ComplementNB,
  siempre dentro de un Pipeline (el vocabulario y el IDF se ajustan sólo con las filas de entrenamiento del fold).
- Embeddings de frase congelados (sin ajuste, con caché en data/emb/) + LogisticRegression.
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from . import config

# Encoders de frase: clave corta -> (nombre exacto en Hugging Face, prefijo que espera el modelo).
ENCODERS: dict[str, tuple[str, str]] = {
    "e5s": ("intfloat/multilingual-e5-small", "query: "),
    "e5b": ("intfloat/multilingual-e5-base", "query: "),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    "mpnet": ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", ""),
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    make: Callable[[], object]
    features: str = "text"  # "text" (textos crudos) o una clave de ENCODERS
    description: str = ""


# --- TF-IDF -----------------------------------------------------------------------------------------------------


def _word() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
    )


def _char() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True, min_df=2)


_VECTORIZERS: dict[str, Callable[[], object]] = {
    "word": _word,
    "char": _char,
    "wc": lambda: FeatureUnion([("word", _word()), ("char", _char())]),
}

_CLASSIFIERS: dict[str, Callable[[], object]] = {
    "lr": lambda: LogisticRegression(C=10.0, max_iter=3000),
    "svm": lambda: CalibratedClassifierCV(LinearSVC(C=0.5), method="sigmoid", cv=3),
    "nb": lambda: ComplementNB(alpha=0.3),
}


def _tfidf_factory(vec: str, clf: str) -> Callable[[], Pipeline]:
    return lambda: Pipeline([("tfidf", _VECTORIZERS[vec]()), ("clf", _CLASSIFIERS[clf]())])


def _emb_factory() -> Pipeline:
    return Pipeline([("clf", LogisticRegression(C=10.0, max_iter=3000))])


CATALOG: dict[str, ModelSpec] = {}
for _clf in _CLASSIFIERS:
    for _vec in _VECTORIZERS:
        _name = f"tfidf_{_clf}_{_vec}"
        CATALOG[_name] = ModelSpec(_name, _tfidf_factory(_vec, _clf), "text", f"TF-IDF {_vec} + {_clf}")
for _key, (_hf, _) in ENCODERS.items():
    _name = f"emb_{_key}_lr"
    CATALOG[_name] = ModelSpec(_name, _emb_factory, _key, f"{_hf} (congelado) + LR")


def get_model(name: str) -> ModelSpec:
    if name not in CATALOG:
        raise KeyError(f"modelo desconocido: {name!r}. Disponibles: {', '.join(sorted(CATALOG))}")
    return CATALOG[name]


def describe(spec: ModelSpec) -> str:
    """Hiperparámetros legibles: la representación del estimador sin ajustar."""
    return " ".join(repr(spec.make()).split())


# --- Probabilidades en el orden de labels() ---------------------------------------------------------------------


def align_proba(proba: np.ndarray, classes, labels: list[str]) -> np.ndarray:
    """Reordena las columnas de predict_proba al orden alfabético de labels(); las clases ausentes quedan a 0."""
    index = {c: i for i, c in enumerate(labels)}
    unknown = [c for c in classes if c not in index]
    if unknown:
        raise ValueError(f"clases que no están en labels(): {unknown}")
    out = np.zeros((proba.shape[0], len(labels)), dtype=np.float64)
    out[:, [index[c] for c in classes]] = proba
    return out


# --- Embeddings congelados con caché ----------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _encoder(hf_name: str):
    from sentence_transformers import SentenceTransformer  # import pesado: sólo si hace falta

    return SentenceTransformer(hf_name, device="cpu")


def encode(texts, key: str, cache_dir: Path | None = None, batch_size: int = 64) -> np.ndarray:
    """Embeddings normalizados de `texts` con el encoder `key`. Se guardan en data/emb/ por modelo y textos."""
    hf_name, prefix = ENCODERS[key]
    texts = [str(t) for t in texts]
    digest = hashlib.sha256("\x1f".join([hf_name, prefix, *texts]).encode("utf-8")).hexdigest()[:16]
    path = Path(cache_dir or config.EMB_DIR) / f"{key}_{digest}.npy"
    if path.exists():
        return np.load(path)
    emb = _encoder(hf_name).encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb.astype(np.float32))
    return emb.astype(np.float32)


def featurize(spec: ModelSpec, train_texts, test_texts) -> tuple[np.ndarray, np.ndarray]:
    """Entradas del estimador: textos crudos (TF-IDF, se ajusta dentro del fold) o embeddings congelados."""
    if spec.features == "text":
        return np.asarray(list(train_texts), dtype=object), np.asarray(list(test_texts), dtype=object)
    return encode(train_texts, spec.features), encode(test_texts, spec.features)
