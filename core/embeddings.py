"""Turn text into unit-length vectors.

``TfidfEmbedder`` is the default: it works offline, needs no model download and is deterministic, but it
matches words, not meaning. ``SentenceTransformerEmbedder`` gives dense semantic vectors; it is optional
(``pip install sentence-transformers``) and was NOT run in the build environment (model downloads were
blocked), only its wrapper logic is tested with a stand-in model.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder(Protocol):
    def fit(self, texts: Sequence[str]) -> None: ...
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Word and word-pair TF-IDF vectors, L2-normalised, learned from the document's own chunks."""

    def __init__(self) -> None:
        self._vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                    norm="l2", token_pattern=r"(?u)\b[\w][\w\-\.]*\w\b|\b\w\b")
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> None:
        if not texts:
            raise ValueError("Cannot fit an embedder on zero texts.")
        try:
            self._vec.fit(list(texts))
        except ValueError as exc:  # e.g. only stop words
            raise ValueError("The document has no usable words to index.") from exc
        self._fitted = True

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit() must be called before embed().")
        return np.asarray(self._vec.transform(list(texts)).todense(), dtype=np.float64)


class SentenceTransformerEmbedder:
    """Dense semantic embeddings (optional). ``model`` can be injected; otherwise it is loaded by name."""

    def __init__(self, model: Any | None = None, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install sentence-transformers to use dense embeddings: "
                                   "pip install sentence-transformers") from exc
            model = SentenceTransformer(model_name)
        self._model = model

    def fit(self, texts: Sequence[str]) -> None:  # a pretrained model needs no fitting
        if not texts:
            raise ValueError("Cannot fit an embedder on zero texts.")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(self._model.encode(list(texts)), dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError(f"Embedding model returned shape {vectors.shape} for {len(texts)} texts.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
