"""Split page text into overlapping chunks that never cross a page boundary (so citations stay exact)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import config
from core.pdf_loader import Page


@dataclass(frozen=True)
class Chunk:
    id: int  # position in the document, 0-based
    page: int  # 1-based page number
    text: str


def _split_page(text: str, size: int, overlap: int) -> list[str]:
    out: list[str] = []
    n, start = len(text), 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            # Prefer to cut at whitespace in the last 40% of the window.
            cut = text.rfind(" ", start + int(size * 0.6), end)
            if cut == -1:
                cut = text.rfind("\n", start + int(size * 0.6), end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)  # always move forward
        space = text.find(" ", nxt, end)  # start the next chunk on a word boundary
        start = space + 1 if space != -1 else nxt
    return out


def chunk_pages(pages: Sequence[Page], chunk_chars: int = config.CHUNK_CHARS,
                overlap: int = config.CHUNK_OVERLAP, min_chars: int = config.MIN_CHUNK_CHARS) -> list[Chunk]:
    """Chunk every page. A page's short trailing piece is dropped only if the page has other chunks."""
    if chunk_chars < 50:
        raise ValueError(f"chunk_chars must be at least 50, got {chunk_chars}.")
    if not 0 <= overlap < chunk_chars:
        raise ValueError(f"overlap must be between 0 and chunk_chars - 1, got {overlap}.")
    chunks: list[Chunk] = []
    for page in pages:
        pieces = _split_page(page.text, chunk_chars, overlap)
        kept = [p for p in pieces if len(p) >= min_chars] or pieces[:1]
        for piece in kept:
            chunks.append(Chunk(id=len(chunks), page=page.number, text=piece))
    return chunks
