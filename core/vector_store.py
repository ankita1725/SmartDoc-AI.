"""A small in-memory vector store: cosine similarity search over a document's chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

import config
from core.chunking import Chunk
from core.embeddings import Embedder, TfidfEmbedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class VectorStore:
    """Embeds the chunks once; :meth:`search` ranks them against a query by cosine similarity."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder | None = None) -> None:
        if not chunks:
            raise ValueError("A vector store needs at least one chunk.")
        self.chunks: tuple[Chunk, ...] = tuple(chunks)
        self.embedder: Embedder = embedder or TfidfEmbedder()
        texts = [c.text for c in self.chunks]
        self.embedder.fit(texts)
        self._matrix = self.embedder.embed(texts)

    def search(self, query: str, k: int = config.TOP_K, min_score: float = config.MIN_RELEVANCE) -> list[Hit]:
        """Best ``k`` chunks scoring at least ``min_score``, best first; ties go to the earlier chunk."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}.")
        if not query or not query.strip():
            raise ValueError("The query is empty.")
        q = self.embedder.embed([query])[0]
        if not np.any(q):
            return []  # no word of the query is known to the document
        scores = self._matrix @ q
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [Hit(self.chunks[i], float(scores[i])) for i in order[:k] if scores[i] >= min_score]
