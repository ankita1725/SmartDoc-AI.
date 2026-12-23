import io

import pytest
from pypdf import PdfWriter

import config
from core import pdf_loader
from core.pdf_loader import PDFError, clean_text, load_pdf
from tests.conftest import PAGE_TEXTS, make_pdf


def test_loads_every_page_with_numbers(sample_pdf) -> None:
    doc = load_pdf(sample_pdf, "report.pdf")
    assert doc.n_pages_total == 3 and [p.number for p in doc.pages] == [1, 2, 3]
    assert "Dr. Meera Iyer" in doc.pages[0].text and "$48.2 million" in doc.pages[1].text
    assert doc.empty_pages == () and doc.name == "report.pdf"
    assert len(doc.sha256) == 64 and doc.n_chars == sum(len(p.text) for p in doc.pages)


def test_same_bytes_same_hash_different_bytes_different_hash(sample_pdf) -> None:
    other = make_pdf(PAGE_TEXTS[:2])
    assert load_pdf(sample_pdf).sha256 == load_pdf(sample_pdf).sha256 != load_pdf(other).sha256


@pytest.mark.parametrize("bad", [b"", None, "text", b"not a pdf at all", b"%PDF-1.4\ngarbage"])
def test_unreadable_input_gives_a_pdf_error(bad) -> None:
    with pytest.raises(PDFError):
        load_pdf(bad)


def test_password_protected_pdf_is_refused() -> None:
    with pytest.raises(PDFError, match="password"):
        load_pdf(make_pdf(PAGE_TEXTS, encrypt="secret"))


def test_pdf_without_text_is_refused_with_ocr_hint() -> None:
    w = PdfWriter()
    w.add_blank_page(200, 200)
    buf = io.BytesIO()
    w.write(buf)
    with pytest.raises(PDFError, match="OCR"):
        load_pdf(buf.getvalue())


def test_blank_pages_are_reported_but_the_file_still_loads() -> None:
    w = PdfWriter()
    w.add_blank_page(200, 200)
    buf = io.BytesIO()
    w.write(buf)
    mixed = make_pdf(PAGE_TEXTS[:1])
    from pypdf import PdfReader
    w2 = PdfWriter()
    w2.add_page(PdfReader(io.BytesIO(mixed)).pages[0])
    w2.add_page(PdfReader(io.BytesIO(buf.getvalue())).pages[0])
    out = io.BytesIO()
    w2.write(out)
    doc = load_pdf(out.getvalue())
    assert doc.n_pages_total == 2 and doc.empty_pages == (2,) and [p.number for p in doc.pages] == [1]


def test_size_and_page_limits(sample_pdf, monkeypatch) -> None:
    monkeypatch.setattr(config, "MAX_PDF_MB", 0.0001)
    with pytest.raises(PDFError, match="MB"):
        load_pdf(sample_pdf)
    monkeypatch.setattr(config, "MAX_PDF_MB", 20.0)
    monkeypatch.setattr(config, "MAX_PDF_PAGES", 2)
    with pytest.raises(PDFError, match="3 pages"):
        load_pdf(sample_pdf)


def test_clean_text_rules() -> None:
    assert clean_text("inter-\nnational  trade\nis   big\n\n\n\nNew para") == "international trade is big\n\nNew para"
    assert clean_text("a\x00b\r\nc") == "ab c"
    assert clean_text("   ") == ""
