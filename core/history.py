"""SQLite storage for document history: documents, their page text, questions asked and saved outputs."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Sequence

import config
from core.pdf_loader import Page

SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE documents (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    n_pages INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    summary_brief TEXT,
    summary_detailed TEXT,
    notes TEXT
);
CREATE TABLE pages (
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    number INTEGER NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (doc_id, number)
);
CREATE TABLE questions (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    found INTEGER NOT NULL,
    pages TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""
_TEXT_FIELDS = {"summary_brief", "summary_detailed", "notes"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_db_path(path: str | os.PathLike[str] | None = None) -> str:
    raw: Any = path if path is not None else os.environ.get(config.DB_ENV) or config.DEFAULT_DB_PATH
    if str(raw) == ":memory:":
        return ":memory:"
    p = Path(raw)
    return str(p if p.is_absolute() else config.BASE_DIR / p)


class History:
    """Thread-safe wrapper around one SQLite connection."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = resolve_db_path(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._init_schema()
        except Exception:
            self._conn.close()
            raise

    def _init_schema(self) -> None:
        with self._lock:
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                self._conn.executescript(_SCHEMA)
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._conn.commit()
            elif version != SCHEMA_VERSION:
                raise RuntimeError(f"Database schema version {version} is not supported (expected {SCHEMA_VERSION}).")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __del__(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def __enter__(self) -> "History":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- documents ----------------------------------------------------------------------------
    def add_document(self, name: str, sha256: str, n_pages: int, pages: Sequence[Page]) -> tuple[int, bool]:
        """Store a document. Returns ``(id, created)``; the same file (by hash) is stored only once."""
        with self._lock:
            row = self._conn.execute("SELECT id FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
            if row is not None:
                return int(row["id"]), False
            with self._conn:
                cur = self._conn.execute("INSERT INTO documents (name, sha256, n_pages, created_at) VALUES (?,?,?,?)",
                                         (name, sha256, n_pages, _now()))
                doc_id = int(cur.lastrowid)
                self._conn.executemany("INSERT INTO pages (doc_id, number, text) VALUES (?,?,?)",
                                       [(doc_id, p.number, p.text) for p in pages])
            return doc_id, True

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT d.id, d.name, d.n_pages, d.created_at, "
                "(SELECT COUNT(*) FROM questions q WHERE q.doc_id = d.id) AS n_questions "
                "FROM documents d ORDER BY d.id DESC").fetchall()
        return [dict(r) for r in rows]

    def get_document(self, doc_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def get_pages(self, doc_id: int) -> list[Page]:
        with self._lock:
            rows = self._conn.execute("SELECT number, text FROM pages WHERE doc_id = ? ORDER BY number",
                                      (doc_id,)).fetchall()
        return [Page(int(r["number"]), r["text"]) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount > 0

    def save_text(self, doc_id: int, field: str, value: str) -> None:
        """Store a generated summary or notes. ``field`` is one of summary_brief, summary_detailed, notes."""
        if field not in _TEXT_FIELDS:
            raise ValueError(f"field must be one of {sorted(_TEXT_FIELDS)}, got {field!r}.")
        with self._lock, self._conn:
            n = self._conn.execute(f"UPDATE documents SET {field} = ? WHERE id = ?", (value, doc_id)).rowcount
        if n == 0:
            raise KeyError(f"No document with id {doc_id}.")

    # -- questions ----------------------------------------------------------------------------
    def add_question(self, doc_id: int, question: str, answer: str, found: bool, pages: Sequence[int]) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO questions (doc_id, question, answer, found, pages, created_at) VALUES (?,?,?,?,?,?)",
                (doc_id, question, answer, int(found), ",".join(str(p) for p in pages), _now()))
            return int(cur.lastrowid)

    def list_questions(self, doc_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM questions WHERE doc_id = ? ORDER BY id", (doc_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["found"] = bool(d["found"])
            d["pages"] = [int(p) for p in d["pages"].split(",") if p]
            out.append(d)
        return out

    def clear_questions(self, doc_id: int) -> int:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM questions WHERE doc_id = ?", (doc_id,)).rowcount
