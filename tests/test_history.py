import sqlite3

import pytest

from core.history import History, resolve_db_path
from core.pdf_loader import PDFError, Page
from core.service import ingest_pdf, open_document
from tests.conftest import PAGE_TEXTS, make_pdf

PAGES = [Page(1, "alpha text"), Page(2, "beta text")]


@pytest.fixture()
def h() -> History:
    return History(":memory:")


def test_add_list_get_and_dedupe(h) -> None:
    a, created = h.add_document("a.pdf", "h1", 2, PAGES)
    assert created and a == 1
    again, created2 = h.add_document("renamed.pdf", "h1", 2, PAGES)
    assert again == a and not created2
    b, _ = h.add_document("b.pdf", "h2", 1, PAGES[:1])
    docs = h.list_documents()
    assert [d["id"] for d in docs] == [b, a] and docs[1]["name"] == "a.pdf" and docs[1]["n_questions"] == 0
    assert h.get_pages(a) == PAGES and h.get_document(999) is None


def test_questions_round_trip_and_cascade_on_delete(h) -> None:
    doc, _ = h.add_document("a.pdf", "h1", 2, PAGES)
    h.add_question(doc, "Q1?", "A1", True, [2, 1])
    h.add_question(doc, "Q2?", "not found", False, [])
    qs = h.list_questions(doc)
    assert [(q["question"], q["found"], q["pages"]) for q in qs] == [("Q1?", True, [2, 1]), ("Q2?", False, [])]
    assert h.list_documents()[0]["n_questions"] == 2
    assert h.delete_document(doc) and not h.delete_document(doc)
    assert h.list_questions(doc) == [] and h.get_pages(doc) == []


def test_clear_questions(h) -> None:
    doc, _ = h.add_document("a.pdf", "h1", 2, PAGES)
    h.add_question(doc, "Q?", "A", True, [1])
    assert h.clear_questions(doc) == 1 and h.list_questions(doc) == []


def test_saved_text_fields(h) -> None:
    doc, _ = h.add_document("a.pdf", "h1", 2, PAGES)
    h.save_text(doc, "summary_brief", "short")
    h.save_text(doc, "notes", "- n")
    row = h.get_document(doc)
    assert row["summary_brief"] == "short" and row["notes"] == "- n" and row["summary_detailed"] is None
    with pytest.raises(ValueError):
        h.save_text(doc, "name; DROP TABLE documents", "x")
    with pytest.raises(KeyError):
        h.save_text(999, "notes", "x")


def test_data_survives_reopening_the_file(tmp_path) -> None:
    path = tmp_path / "sub" / "s.db"
    with History(path) as h1:
        doc, _ = h1.add_document("a.pdf", "h1", 2, PAGES)
        h1.add_question(doc, "Q?", "A", True, [1])
    with History(path) as h2:
        assert h2.list_documents()[0]["name"] == "a.pdf" and h2.list_questions(1)[0]["answer"] == "A"


def test_unknown_schema_version_is_refused(tmp_path) -> None:
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA user_version = 99")
    con.commit()
    con.close()
    with pytest.raises(RuntimeError, match="not supported"):
        History(path)


def test_db_path_resolution(monkeypatch, tmp_path) -> None:
    assert resolve_db_path(":memory:") == ":memory:"
    monkeypatch.setenv("SMARTDOC_DB_PATH", str(tmp_path / "env.db"))
    assert resolve_db_path() == str(tmp_path / "env.db")


def test_ingest_then_open_gives_a_working_store(h, sample_pdf) -> None:
    doc_id, created = ingest_pdf(h, sample_pdf, "report.pdf")
    assert created and ingest_pdf(h, sample_pdf, "again.pdf") == (doc_id, False)
    opened = open_document(h, doc_id)
    assert opened.name == "report.pdf" and opened.n_pages == 3 and len(opened.pages) == 3
    assert opened.store.search("Who founded Acme Robotics?")[0].chunk.page == 1


def test_bad_uploads_store_nothing(h) -> None:
    with pytest.raises(PDFError):
        ingest_pdf(h, b"junk", "x.pdf")
    assert h.list_documents() == []
    with pytest.raises(KeyError):
        open_document(h, 5)
