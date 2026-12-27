import io
from unittest.mock import patch

import pymupdf
from PIL import Image, ImageDraw

from app.services.extractor import InputExtractor
from app.services.pipeline import TokenFlowPipeline


def _make_multipage_pdf_with_running_headers():
    doc = pymupdf.open()
    for p in range(4):
        page = doc.new_page()
        page.insert_text((72, 40), "TOKENFLOW TECHNICAL REPORT HEADER")
        page.insert_text((72, 100), f"Section {p + 1}. Unique body content for page {p + 1} discussing optimization pipelines cleanly.")
        page.insert_text((72, 780), "Confidential Footer Notice")
    data = doc.tobytes()
    doc.close()
    return data


def _make_two_column_pdf():
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 50), "Two-Column Paper Title Across Width")
    for i in range(8):
        page.insert_text((50, 100 + i * 24), f"LEFT_LINE_{i} left column body text.")
    for i in range(8):
        page.insert_text((330, 100 + i * 24), f"RIGHT_LINE_{i} right column body text.")
    data = doc.tobytes()
    doc.close()
    return data


def _make_mixed_pdf_with_blank_lowvol_and_scanned():
    doc = pymupdf.open()
    # Page 1: normal typed
    p1 = doc.new_page()
    p1.insert_text((72, 80), "Typed page one explains TokenFlow extraction, preprocessing, and semantic optimization.")
    # Page 2: low-volume typed (>=20 chars, <60 chars)
    p2 = doc.new_page()
    p2.insert_text((72, 80), "Short appendix note only.")
    # Page 3: completely blank
    doc.new_page()
    # Page 4: scanned image page
    p4 = doc.new_page()
    img = Image.new("RGB", (300, 120), "white")
    ImageDraw.Draw(img).rectangle([10, 10, 290, 110], outline="black", width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    p4.insert_image(pymupdf.Rect(50, 50, 350, 170), stream=buf.getvalue())
    data = doc.tobytes()
    doc.close()
    return data


def test_running_headers_and_footers_stripped():
    ext = InputExtractor()
    text, meta = ext.extract("report.pdf", _make_multipage_pdf_with_running_headers())
    assert meta["source_type"] == "pdf"
    assert "TOKENFLOW TECHNICAL REPORT HEADER" not in text
    assert "Confidential Footer Notice" not in text
    assert meta["diagnostics"]["repeated_headers_footers_stripped"] >= 8
    for p in range(1, 5):
        assert f"Unique body content for page {p}" in text


def test_two_column_pdf_reading_order():
    ext = InputExtractor()
    text, meta = ext.extract("twocol.pdf", _make_two_column_pdf())
    assert 1 in meta["diagnostics"]["multi_column_pages"]
    assert text.index("LEFT_LINE_7") < text.index("RIGHT_LINE_0")


def test_mixed_pdf_diagnostics_and_ocr_fallback():
    ext = InputExtractor()
    with patch.object(ext._printed_ocr, "recognize", return_value="Scanned OCR text discussing latency profiling and compression."):
        text, meta = ext.extract("mixed.pdf", _make_mixed_pdf_with_blank_lowvol_and_scanned())
    diag = meta["diagnostics"]
    assert 3 in diag["empty_pages"]
    assert 2 in diag["low_volume_pages"]
    assert 4 in diag["ocr_fallback_pages"]
    assert "[Page 4 - scanned, OCR]" in text


def test_algorithms_diagrams_tables_and_equations_preserved_end_to_end():
    doc = (
        "1. OVERVIEW\n"
        "TokenFlow preserves structured technical blocks without corruption.\n\n"
        "Equation: \\sum_{i=1}^{n} \\alpha_i x_i \\leq \\theta \\quad (1)\n\n"
        "Algorithm 1 CountTokens\n"
        "Require: Input text S\n"
        "Ensure: Token count T\n"
        "1: T <- len(enc.encode(S))\n"
        "2: return T\n\n"
        "[Table]\n"
        "| Metric | Value | Unit |\n"
        "| --- | --- | --- |\n"
        "| Latency | 24.5 | ms |\n\n"
        "[DIAGRAM_START]\n"
        "flowchart LR\n"
        "  Input --> Optimizer --> Output\n"
        "[DIAGRAM_END]\n\n"
        "Extra narrative explains unrelated campus scheduling details."
    )
    res = TokenFlowPipeline()._optimize_extracted(
        filename="mixed.txt",
        raw_text=doc,
        source_meta={"source_type": "text", "math_extraction_used": True, "diagram_extraction_used": True, "tables_found": 1},
        target_reduction=0.60,
    )
    opt = res["optimized_text"]
    assert r"$$\sum_{i=1}^{n} \alpha_i x_i \leq \theta \quad (1)$$" in opt
    assert "Algorithm 1 CountTokens" in opt
    assert "| Latency | 24.5 | ms |" in opt
    assert "```mermaid" in opt
    assert "Input --> Optimizer --> Output" in opt
    assert res["metrics"]["equations_preserved"] == 1
    assert res["metrics"]["diagrams_preserved"] == 1
