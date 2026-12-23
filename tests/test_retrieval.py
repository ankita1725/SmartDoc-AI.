import numpy as np
import pytest

import config
from core.chunking import Chunk, chunk_pages
from core.embeddings import SentenceTransformerEmbedder, TfidfEmbedder
from core.pdf_loader import Page
from core.vector_store import VectorStore
from tests.conftest import PAGE_TEXTS

PAGES = [Page(i + 1, t) for i, t in enumerate(PAGE_TEXTS)]


@pytest.fixture()
def store() -> VectorStore:
    return VectorStore(chunk_pages(PAGES))


def test_tfidf_rows_are_unit_length_and_unknown_words_give_zero() -> None:
    e = TfidfEmbedder()
    e.fit(PAGE_TEXTS)
    m = e.embed(PAGE_TEXTS + ["zzzz qqqq"])
    assert np.allclose(np.linalg.norm(m[:3], axis=1), 1.0) and not m[3].any()


def test_tfidf_needs_fit_and_text() -> None:
    with pytest.raises(RuntimeError):
        TfidfEmbedder().embed(["x"])
    with pytest.raises(ValueError):
        TfidfEmbedder().fit([])
    with pytest.raises(ValueError, match="usable words"):
        TfidfEmbedder().fit(["the and of"])


@pytest.mark.parametrize("question,page", [
    ("What was the revenue in fiscal 2024?", 2),
    ("Who founded Acme Robotics?", 1),
    ("When does the board of directors meet?", 3),
    ("Which city is the new office in?", 3),
    ("What is the Shelfmate?", 1),
])
def test_the_right_page_ranks_first(store, question, page) -> None:
    hits = store.search(question)
    assert hits and hits[0].chunk.page == page, [(h.chunk.page, round(h.score, 3)) for h in hits]


@pytest.mark.parametrize("question", ["What is the airspeed velocity of an unladen swallow?",
                                      "Explain quantum chromodynamics", "zzzz qqqq"])
def test_unrelated_questions_return_nothing(store, question) -> None:
    assert store.search(question) == []


def test_results_are_sorted_filtered_and_limited(store) -> None:
    hits = store.search("Acme revenue profit robots", k=2, min_score=0.0)
    assert len(hits) == 2 and hits[0].score >= hits[1].score
    assert all(h.score >= config.MIN_RELEVANCE for h in store.search("Acme revenue profit robots"))
    assert store.search("revenue", k=5, min_score=0.99) == []


def test_ties_go_to_the_earlier_chunk() -> None:
    s = VectorStore([Chunk(0, 1, "apple banana cherry"), Chunk(1, 2, "apple banana cherry")])
    assert [h.chunk.id for h in s.search("apple banana cherry")] == [0, 1]


@pytest.mark.parametrize("k", [0, -1, True, 2.5])
def test_bad_k_is_rejected(store, k) -> None:
    with pytest.raises(ValueError):
        store.search("revenue", k=k)


@pytest.mark.parametrize("q", ["", "   "])
def test_empty_query_is_rejected(store, q) -> None:
    with pytest.raises(ValueError):
        store.search(q)


def test_empty_store_is_rejected() -> None:
    with pytest.raises(ValueError):
        VectorStore([])


class _FakeModel:
    """Stands in for a sentence-transformers model; maps words to fixed 3-d vectors."""

    VEC = {"cat": [1.0, 0.0, 0.0], "dog": [0.9, 0.1, 0.0], "car": [0.0, 0.0, 1.0]}

    def encode(self, texts):
        return np.array([self.VEC[t] for t in texts]) * 3.0  # deliberately not unit length


def test_dense_embedder_wrapper_normalises_and_plugs_into_the_store() -> None:
    emb = SentenceTransformerEmbedder(model=_FakeModel())
    store = VectorStore([Chunk(0, 1, "cat"), Chunk(1, 1, "dog"), Chunk(2, 1, "car")], emb)
    hits = store.search("dog", k=3, min_score=0.0)
    assert [h.chunk.text for h in hits] == ["dog", "cat", "car"]
    assert hits[0].score == pytest.approx(1.0)


def test_dense_embedder_rejects_a_model_with_the_wrong_output_shape() -> None:
    class Bad:
        def encode(self, texts):
            return np.zeros((1, 3))

    with pytest.raises(ValueError, match="shape"):
        SentenceTransformerEmbedder(model=Bad()).embed(["a", "b"])
