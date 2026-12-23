"""Read a PDF into clean per-page text, with clear errors for files we cannot use."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import re

from pypdf import PdfReader
from pypdf.errors import PyPdfError

import config


class PDFError(ValueError):
    """The file cannot be used. The message is written for the person who uploaded it."""


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    name: str
    sha256: str
    pages: tuple[Page, ...]
    n_pages_total: int
    empty_pages: tuple[int, ...]  # pages with no extractable text (images, scans)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def n_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t\u00a0]+")
_SINGLE_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    """Join hyphenated line breaks, turn single newlines into spaces, keep paragraph breaks."""
    t = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    t = _HYPHEN_BREAK.sub(r"\1\2", t)
    t = _SPACES.sub(" ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    t = _SINGLE_NEWLINE.sub(" ", t)
    t = _MANY_NEWLINES.sub("\n\n", t)
    return t.strip()


def load_pdf(data: bytes, name: str = "document.pdf") -> LoadedDocument:
    """Extract text per page. Raises :class:`PDFError` with a plain-language reason on failure."""
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise PDFError("The file is empty.")
    if len(data) > config.MAX_PDF_MB * 1024 * 1024:
        raise PDFError(f"The file is larger than the {config.MAX_PDF_MB:g} MB limit.")
    try:
        reader = PdfReader(io.BytesIO(bytes(data)))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PDFError("The PDF is password protected. Remove the password and upload it again.")
        n_total = len(reader.pages)
        if n_total == 0:
            raise PDFError("The PDF has no pages.")
        if n_total > config.MAX_PDF_PAGES:
            raise PDFError(f"The PDF has {n_total} pages; the limit is {config.MAX_PDF_PAGES}.")
        pages, empty = [], []
        for i, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append(Page(i, text))
            else:
                empty.append(i)
    except PDFError:
        raise
    except (PyPdfError, ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise PDFError("This does not look like a readable PDF file.") from exc
    if sum(len(p.text) for p in pages) < config.MIN_TEXT_CHARS:
        raise PDFError("No text could be read from this PDF. It is probably a scan or made of images; "
                       "scanned PDFs need OCR, which this app does not do.")
    return LoadedDocument(name=name, sha256=hashlib.sha256(bytes(data)).hexdigest(), pages=tuple(pages),
                          n_pages_total=n_total, empty_pages=tuple(empty))
