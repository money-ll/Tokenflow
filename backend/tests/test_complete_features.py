import io
import os
import tempfile
import zipfile
import pymupdf
from PIL import Image, ImageDraw

from app.models.schemas import OptimizationResult, SensitivityAnalysisResult
from app.services.evaluator import evaluator
from app.services.extractor import InputExtractor
from app.services.history import HistoryStore
from app.services.llm_client import LLMClient
from app.services.pipeline import TokenFlowPipeline


def _make_sample_docx() -> bytes:
    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:r><w:t>1. INTRODUCTION</w:t></w:r></w:p>
        <w:p><w:r><w:t>TokenFlow compresses Word documents while preserving critical negations. It must not drop constraints.</w:t></w:r></w:p>
        <w:tbl>
          <w:tr>
            <w:tc><w:p><w:r><w:t>Metric</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc>
          </w:tr>
          <w:tr>
            <w:tc><w:p><w:r><w:t>TRR</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>58.2%</w:t></w:r></w:p></w:tc>
          </w:tr>
        </w:tbl>
      </w:body>
    </w:document>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def _make_pdf_with_table() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "TokenFlow PDF Table Test Report")
    page.insert_text((72, 80), "This document verifies native text and table extraction.")
    # Draw a simple 2x2 bordered table
    x0, y0, col_w, row_h = 72, 120, 150, 30
    for r in range(3):
        page.draw_line((x0, y0 + r * row_h), (x0 + 2 * col_w, y0 + r * row_h))
    for c in range(3):
        page.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + 2 * row_h))
    page.insert_text((x0 + 10, y0 + 20), "Model")
    page.insert_text((x0 + col_w + 10, y0 + 20), "Score")
    page.insert_text((x0 + 10, y0 + row_h + 20), "TokenFlow")
    page.insert_text((x0 + col_w + 10, y0 + row_h + 20), "0.91")
    out = doc.tobytes()
    doc.close()
    return out


def test_docx_extraction_and_table():
    extractor = InputExtractor()
    text, meta = extractor.extract("report.docx", _make_sample_docx())
    assert meta["source_type"] == "docx"
    assert meta["tables_found"] == 1
    assert "must not drop constraints" in text
    assert "| Metric | Value |" in text
    assert "| TRR | 58.2% |" in text


def test_pdf_table_extraction():
    extractor = InputExtractor()
    text, meta = extractor.extract("table.pdf", _make_pdf_with_table())
    assert meta["source_type"] == "pdf"
    assert meta["tables_found"] >= 1
    assert "[Table]" in text
    assert "TokenFlow" in text
    assert "0.91" in text
    # Table content should not be duplicated outside the [Table] block
    before_table = text.split("[Table]")[0]
    assert "0.91" not in before_table


def test_dehyphenation_roman_footers_and_toc_leaders():
    raw = (
        "Large Lan-\nguage Models are de-\nsigned to be-\ning to-\nken efficient.\n"
        "1.1 Background . . . . . . 1\n"
        "ii\n"
    )
    cleaned = InputExtractor._remove_repeated_page_noise(raw)
    assert "Language" in cleaned
    assert "designed" in cleaned
    assert "being" in cleaned
    assert "token" in cleaned
    assert ". . . ." not in cleaned
    assert "\nii" not in cleaned
    assert not cleaned.endswith("ii")


def test_merge_math_rects_combines_adjacent_lines():
    items = [
        ((100.0, 200.0, 220.0, 215.0), "P(Y|X) ="),
        ((100.0, 222.0, 260.0, 240.0), "sum_i p(y_i | z)"),
        ((100.0, 420.0, 180.0, 435.0), "E = mc^2"),
    ]
    merged = InputExtractor._merge_math_rects(items, gap_y=24.0)
    assert len(merged) == 2
    assert merged[0][1] == "P(Y|X) = sum_i p(y_i | z)"


def test_tiff_extension_supported():
    img = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 380, 380], fill="white")
    buf = io.BytesIO()
    img.save(buf, format="TIFF")
    assert ".tiff" in InputExtractor.SUPPORTED
    assert ".tif" in InputExtractor.SUPPORTED


def test_rouge_metrics():
    orig = "The quick brown fox jumps over the lazy dog in the park."
    same = evaluator.compute_rouge(orig, orig)
    assert same["rouge1_f1"] == 1.0
    assert same["rouge2_f1"] == 1.0
    assert same["rougeL_f1"] == 1.0

    comp = evaluator.compute_rouge(orig, "quick brown fox jumps lazy dog.")
    assert 0.5 < comp["rouge1_f1"] < 1.0
    assert 0.2 < comp["rouge2_f1"] < 1.0
    assert 0.5 < comp["rougeL_f1"] < 1.0

    empty = evaluator.compute_rouge(orig, "")
    assert empty["rouge1_f1"] == 0.0


def test_eval_ignores_equations_with_pure_math_fallback():
    prose_orig = "TokenFlow optimizes prompts for large language models efficiently."
    prose_opt = "TokenFlow optimizes prompts large language models."
    base = evaluator.compute_rouge(prose_orig, prose_opt)

    with_eq_orig = (
        f"{prose_orig}\n"
        r"Equation: \mathrm{BERTScore}_{F1} = \frac{2 \cdot P_{BERT} \cdot R_{BERT}}{P_{BERT} + R_{BERT}}"
    )
    with_eq_opt = (
        f"{prose_opt}\n\n"
        r"$$\mathrm{BERTScore}_{F1} = \frac{2 \cdot P_{BERT} \cdot R_{BERT}}{P_{BERT} + R_{BERT}}$$"
    )
    assert evaluator.compute_rouge(with_eq_orig, with_eq_opt) == base

    # Equation-only input falls back to unwrapped equation text instead of 0.0.
    eq_only = evaluator.compute_rouge("Equation: E = mc^2", "$$E = mc^2$$")
    assert eq_only["rouge1_f1"] == 1.0
    assert eq_only["rouge2_f1"] == 1.0
    assert eq_only["rougeL_f1"] == 1.0


def test_sensitivity_analysis():
    sample = (
        "1. INTRODUCTION\n"
        "TokenFlow reduces LLM input tokens effectively while keeping negations intact. "
        "It must not remove critical requirements or numeric constraints such as 95%. "
        "The system processes plain text, Word documents, PDFs, and images seamlessly.\n\n"
        "2. EVALUATION\n"
        "ROUGE and BERTScore measure lexical and semantic fidelity across multiple ratios. "
        "Repeated boilerplate sentences should be removed automatically by TF-IDF similarity. "
        "Latency profiling breaks down extraction, compression, and prompt assembly time.\n"
    ) * 3
    pipe = TokenFlowPipeline()
    res = pipe.sensitivity_analysis("doc.txt", sample.encode("utf-8"), include_bertscore=False)
    validated = SensitivityAnalysisResult.model_validate(res)
    assert validated.original_tokens > 0
    assert len(validated.points) == 5
    # Higher targets should not have lower TRR than much lower targets
    assert validated.points[-1].token_reduction_rate >= validated.points[0].token_reduction_rate


def test_sqlite_history_store_persistence_and_analytics():
    with tempfile.TemporaryDirectory() as tmp:
        db_file = os.path.join(tmp, "test_tokenflow.db")
        store = HistoryStore(db_path=db_file)
        res = TokenFlowPipeline().process(
            "notes.txt",
            b"Important test sentence. Must not lose meaning. TokenFlow works smoothly.",
            target_reduction=0.4,
            evaluate=False,
        )
        OptimizationResult.model_validate(res)
        store.add(res, query="summary")

        # Re-open from disk to prove SQLite persistence
        reopened = HistoryStore(db_path=db_file)
        items = reopened.items()
        assert len(items) == 1
        assert items[0]["id"] == res["id"]

        loaded = reopened.get(res["id"])
        assert loaded is not None
        assert loaded["filename"] == "notes.txt"

        stats = reopened.analytics()
        assert stats["total_runs"] == 1
        assert stats["by_source_type"]["text"] == 1

        reopened.clear()
        assert reopened.items() == []
        assert reopened.analytics()["total_runs"] == 0


def test_llm_client_providers_and_missing_key():
    client = LLMClient()
    providers = client.list_providers()
    ids = {p["id"] for p in providers}
    assert ids == {"gemini", "openai", "anthropic"}

    # Missing key returns structured error without raising
    resp = client.query("Hello", provider="openai", api_key="")
    if not os.environ.get("OPENAI_API_KEY"):
        assert resp["error"] is not None
        assert "Missing API key" in resp["error"]

    bad = client.query("Hello", provider="unknown")
    assert bad["error"] is not None
    assert "Unsupported provider" in bad["error"]


def test_multimodal_fusion_process_multi_deduplicates_across_files():
    pipe = TokenFlowPipeline()
    shared = (
        "TokenFlow reduces input tokens while preserving negations and equations. "
        "It must never remove critical constraints from documents."
    )
    file1 = ("intro.txt", f"{shared} Alpha section describes text extraction.".encode("utf-8"))
    file2 = ("notes.docx", _make_sample_docx())
    file3 = ("dup.txt", f"{shared} Beta section covers PDF tables.".encode("utf-8"))

    res = pipe.process_multi([file1, file2, file3], query="constraints and tables", target_reduction=0.35)
    validated = OptimizationResult.model_validate(res)
    assert validated.source["source_type"] == "multimodal"
    assert validated.source["file_count"] == 3
    assert validated.source["tables_found"] == 1
    assert validated.original_text is not None
    assert "[Source: intro.txt]" in validated.original_text
    assert "[Source: notes.docx]" in validated.original_text
    assert validated.strategy["query_aware_ranking"] is True


def test_markdown_table_dehyphenates_wrapped_cells():
    rows = [
        ["Component", "Description"],
        ["Programming Lan-\nguage", "Handwritten text recogni-\ntion"],
    ]
    md = InputExtractor._format_markdown_table(rows)
    assert "Programming Language" in md
    assert "recognition" in md
    assert "Lan-" not in md


def test_llm_compare_computes_answer_metrics_and_savings():
    from app.models.schemas import LLMCompareResult

    client = LLMClient()
    orig_query = client.query

    def fake_query(prompt, provider, model=None, api_key=None, timeout=60):
        if "redundant filler" in prompt:
            return {
                "provider": provider,
                "model": "mock-model",
                "content": "TokenFlow compresses prompts while preserving negations and equations.",
                "latency_ms": 1200.0,
                "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
                "error": None,
            }
        return {
            "provider": provider,
            "model": "mock-model",
            "content": "TokenFlow compresses prompts while preserving negations and equations.",
            "latency_ms": 700.0,
            "usage": {"input_tokens": 45, "output_tokens": 10, "total_tokens": 55},
            "error": None,
        }

    client.query = fake_query
    try:
        res = client.compare(
            original_text="TokenFlow compresses prompts with lots of redundant filler text.",
            optimized_text="TokenFlow compresses prompts.",
            query="What does TokenFlow do?",
            provider="gemini",
            include_bertscore=False,
        )
    finally:
        client.query = orig_query

    validated = LLMCompareResult.model_validate(res)
    assert validated.summary.raw_input_tokens == 100
    assert validated.summary.optimized_input_tokens == 45
    assert validated.summary.tokens_saved == 55
    assert validated.summary.token_reduction_rate == 55.0
    assert validated.summary.latency_saved_ms == 500.0
    assert validated.summary.answer_rouge1_f1 == 1.0
    assert validated.summary.answer_rougeL_f1 == 1.0
    assert validated.summary.estimated_cost_saved_per_1k_usd > 0


def test_pipeline_protects_algorithms_and_tables_without_inflating_eq_count():
    raw = (
        "Introduction explains the pipeline.\n\n"
        "Algorithm 6 Text Compression\n"
        "Require: Text string T, threshold θ\n"
        "Ensure: Compressed text string\n"
        "1: if sim(si, sj) ≥ θ then\n"
        "2: return Tcompressed\n\n"
        "[Table]\n"
        "| Tool | Purpose |\n"
        "| --- | --- |\n"
        "| PyMuPDF | PDF extraction |\n\n"
        "Equation: E = mc^2\n\n"
        "Conclusion wraps up the document with filler details about office cafeterias and parking spaces."
    )
    pipe = TokenFlowPipeline()
    res = pipe._optimize_extracted(
        filename="algo.txt",
        raw_text=raw,
        source_meta={"source_type": "text", "math_extraction_used": True, "tables_found": 1},
        target_reduction=0.65,
    )
    opt = res["optimized_text"]
    assert res["metrics"]["equations_preserved"] == 1
    assert "if sim(si, sj) ≥ θ then" in opt
    assert "| PyMuPDF | PDF extraction |" in opt
    assert "$$E = mc^2$$" in opt


def test_section_selector_skips_toc_entry():
    from app.services.section_selector import SectionSelector

    doc = (
        "[Page 5]\nTable Of Content\n"
        "1 INTRODUCTION 1\n"
        "2 LITERATURE REVIEW 4\n\n"
        "[Page 9]\n1. INTRODUCTION\n"
        "TokenFlow is a multimodal token optimization middleware designed to reduce LLM token usage "
        "and operational costs while preserving semantic integrity across text, PDFs, and images.\n\n"
        "[Page 12]\n2. LITERATURE REVIEW\n"
        "Previous approaches include Tesseract OCR, LayoutLM, BART, and LLMLingua."
    )
    sel = SectionSelector()
    assert sel.detect_requested_section("only introduction") == "introduction"
    extracted = sel.extract_section(doc, "introduction")
    assert extracted is not None
    assert "multimodal token optimization middleware" in extracted
    assert "Table Of Content" not in extracted


def test_abstractive_summarizer_preserves_placeholders():
    from app.services.abstractive import AbstractiveSummarizer

    summ = AbstractiveSummarizer()
    orig_sub = summ._summarize_prose
    summ._summarize_prose = lambda txt, tr=0.45: ("Short prose summary.", True, None)
    try:
        long_prose = " ".join(["word"] * 50)
        text = f"{long_prose}\nTFPROTECTEDSTART0TFPROTECTEDEND.\n{long_prose}"
        out, applied, err = summ.summarize(text, target_reduction=0.5)
    finally:
        summ._summarize_prose = orig_sub

    assert applied is True
    assert err is None
    assert "TFPROTECTEDSTART0TFPROTECTEDEND." in out
    assert out.count("Short prose summary.") == 2
