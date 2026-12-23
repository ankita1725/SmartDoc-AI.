"""Glue between the pieces: ingest an uploaded PDF and rebuild a searchable store for a saved document."""

from __future__ import annotations

from dataclasses import dataclass

from core.chunking import chunk_pages
from core.history import History
from core.pdf_loader import Page, load_pdf
from core.vector_store import VectorStore


@dataclass(frozen=True)
class OpenDocument:
    id: int
    name: str
    n_pages: int
    pages: tuple[Page, ...]
    store: VectorStore


def ingest_pdf(history: History, data: bytes, name: str) -> tuple[int, bool]:
    """Validate and store an uploaded PDF. Returns ``(document id, newly_added)``; raises ``PDFError``."""
    doc = load_pdf(data, name)
    return history.add_document(doc.name, doc.sha256, doc.n_pages_total, doc.pages)


def open_document(history: History, doc_id: int) -> OpenDocument:
    """Load a stored document and build its search index."""
    row = history.get_document(doc_id)
    if row is None:
        raise KeyError(f"No document with id {doc_id}.")
    pages = history.get_pages(doc_id)
    return OpenDocument(doc_id, row["name"], int(row["n_pages"]), tuple(pages), VectorStore(chunk_pages(pages)))
