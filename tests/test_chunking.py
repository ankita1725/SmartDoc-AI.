import pytest

from core.chunking import chunk_pages
from core.pdf_loader import Page

LONG = " ".join(f"word{i}" for i in range(400))  # ~2.7k characters


def test_chunks_stay_on_their_page_and_ids_are_sequential() -> None:
    chunks = chunk_pages([Page(1, LONG), Page(4, LONG)], 500, 80)
    assert [c.id for c in chunks] == list(range(len(chunks)))
    assert {c.page for c in chunks} == {1, 4}
    assert all(c.page == 1 for c in chunks[: len(chunks) // 2]) and chunks[-1].page == 4


def test_chunk_size_overlap_and_coverage() -> None:
    chunks = chunk_pages([Page(1, LONG)], 500, 80)
    assert all(0 < len(c.text) <= 500 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.text.split()[-3:]) & set(b.text.split()), "neighbouring chunks should overlap"
    assert {w for c in chunks for w in c.text.split()} == set(LONG.split())  # nothing lost


def test_no_overlap_means_a_clean_partition() -> None:
    chunks = chunk_pages([Page(1, LONG)], 500, 0)
    assert " ".join(c.text for c in chunks).split() == LONG.split()


def test_short_page_is_one_chunk_even_below_the_minimum() -> None:
    chunks = chunk_pages([Page(2, "Tiny page.")], 500, 50, min_chars=40)
    assert len(chunks) == 1 and chunks[0].text == "Tiny page."


def test_a_word_longer_than_the_window_still_terminates() -> None:
    chunks = chunk_pages([Page(1, "x" * 2000)], 500, 100)
    assert len(chunks) >= 4 and all(len(c.text) <= 500 for c in chunks)


@pytest.mark.parametrize("size,overlap", [(10, 0), (500, 500), (500, -1), (500, 900)])
def test_invalid_parameters_are_rejected(size, overlap) -> None:
    with pytest.raises(ValueError):
        chunk_pages([Page(1, LONG)], size, overlap)


def test_no_pages_gives_no_chunks() -> None:
    assert chunk_pages([]) == []
