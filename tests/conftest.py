"""Shared fixtures: real PDFs built with reportlab and a fake language model."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PAGE_TEXTS = [
    ("Acme Robotics Annual Report 2024. Acme Robotics was founded on 12 March 2015 in Pune by Dr. Meera Iyer. "
     "The company designs warehouse robots that move shelves and sort parcels for online retailers. "
     "Its flagship product is the Shelfmate, a low profile robot that lifts racks of goods."),
    ("Financial results. Revenue for fiscal 2024 was $48.2 million, up 18% from the previous year. "
     "Net profit was $5.1 million after a one time charge. Investors can write to investors@acmerobotics.example. "
     "Operating costs rose because of higher component prices."),
    ("Outlook and risks. The board of directors meets on March 4, 2025 to approve the next budget. "
     "The main risks are supply chain delays and currency swings. Acme employs 240 people and opened a "
     "new office in Tokyo, Japan, led by Kenji Sato of Mirai Logistics."),
]


def make_pdf(pages: list[str], encrypt: str | None = None) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4, encrypt=encrypt) if encrypt else canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        words, line = text.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > 85:
                c.drawString(40, y, line)
                y -= 16
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            c.drawString(40, y, line)
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture(scope="session")
def sample_pdf() -> bytes:
    return make_pdf(PAGE_TEXTS)


class FakeLLM:
    """Records every call; replies come from a function or a fixed string."""

    def __init__(self, reply="OK [1]") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        return self.reply(system, user) if callable(self.reply) else self.reply


@pytest.fixture()
def fake_llm() -> FakeLLM:
    return FakeLLM()
