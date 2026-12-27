import pymupdf

from app.models.schemas import OptimizationResult
from app.services.optimizer import SemanticOptimizer
from app.services.pipeline import TokenFlowPipeline


def test_negations_are_preserved():
    result = SemanticOptimizer().optimize(
        "The system must not remove important information. It should never delete negations."
    )
    text = result["text"].lower()
    assert "not" in text or "must not" in text
    assert "never" in text


def test_phrase_compaction():
    result = SemanticOptimizer().optimize(
        "In order to reduce tokens, the system should remove redundancy."
    )
    assert "in order to" not in result["text"].lower()


def test_quote_and_bracket_spacing():
    result = SemanticOptimizer().optimize(
        'The model (version 2) outputs "hello world" cleanly.'
    )
    text = result["text"]
    assert "(version 2)" in text
    assert '"hello world"' in text
    assert '"cleanly' not in text


def test_pipeline_txt_and_section_selector():
    sample = (
        "1. INTRODUCTION\n"
        "TokenFlow reduces LLM input tokens without removing negations. "
        "It must not drop critical requirements.\n\n"
        "2. RESULTS\n"
        "Experiments showed 52.3% token reduction on technical PDFs."
    )
    pipe = TokenFlowPipeline()
    res = pipe.process(
        "sample.txt",
        sample.encode("utf-8"),
        query="only introduction",
        target_reduction=0.45,
        evaluate=False,
    )
    validated = OptimizationResult.model_validate(res)
    assert validated.section == {"requested": "introduction", "found": True}
    assert validated.metrics.latency_ms is not None
    assert validated.metrics.latency_ms.total >= 0
    assert "results" not in validated.optimized_text.lower()


def test_pipeline_typed_pdf():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "1. INTRODUCTION\nTokenFlow reduces tokens for LLMs without losing meaning. It must not drop negations.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    res = TokenFlowPipeline().process("sample.pdf", pdf_bytes, target_reduction=0.45)
    validated = OptimizationResult.model_validate(res)
    assert validated.source["source_type"] == "pdf"
    assert validated.source["typed_pages"] == 1
    assert validated.metrics.latency_ms is not None


def test_alphanumeric_codes_quotes_and_markdown_separators():
    sample = (
        "BACHELOR\u2019S DEGREE: HCE079BCT016 uses YOLOv8, pix2tex, 128K tokens, "
        "and cl100k encoding. | Metric | Value | | --- | --- | | TRR | 59% |"
    )
    text = SemanticOptimizer().optimize(sample, target_reduction=0.1)["text"]
    assert "BACHELOR'S" in text
    assert "HCE079BCT016" in text
    assert "YOLOv8" in text
    assert "pix2tex" in text
    assert "128K" in text
    assert "cl100k" in text
    assert "---" in text


def test_query_aware_ranking_prioritizes_matching_sentences():
    text = (
        "The office cafeteria serves sandwiches and coffee every morning. "
        "The library opens at nine o'clock on weekdays for students. "
        "Latency profiling revealed OCR takes 250ms while compression takes 5ms. "
        "The parking lot has forty spaces near the main building entrance."
    )
    opt = SemanticOptimizer()
    res = opt.optimize(text, target_reduction=0.65, query="Explain latency profiling and OCR")
    assert res["query_aware"] is True
    assert "latency" in res["text"].lower()
    assert "ocr" in res["text"].lower()


def test_light_mode_preserves_grammar_stopwords():
    text = (
        "The system is designed for the analysis of documents and images in the cloud. "
        "It preserves the meaning of the original text."
    )
    opt = SemanticOptimizer()
    res = opt.optimize(text, target_reduction=0.20)
    assert res["light_mode"] is True
    assert " the " in f" {res['text'].lower()} "


def test_unicode_greek_and_logic_words_preserved():
    text = (
        "If sim(s_i, s_j) ≥ θ, where θ = 0.85, then drop it before summarization or "
        "after deduplication because T_total ≪ W must hold for fθ(I)."
    )
    out = SemanticOptimizer().optimize(text, target_reduction=0.45)["text"]
    for token in ("θ", "≥", "≪", "fθ(I)", "If", "then", "or", "before", "after", "because"):
        assert token in out, f"Expected {token!r} in {out!r}"


def test_abbreviation_and_extension_safe_sentence_splitting():
    text = (
        "Users upload text (.txt, .docx), PDF, and image files. "
        "Er. Sharma noted e.g. faster OCR in Fig. 4.1.\n"
        "[1] A. Vaswani et al., \"Attention is all you need,\" NeurIPS, 2017."
    )
    sents = SemanticOptimizer().split_sentences(text)
    assert len(sents) == 3
    assert "(.txt, .docx)" in sents[0]
    assert "Er. Sharma" in sents[1] and "Fig. 4.1." in sents[1]
    assert sents[2].startswith("[1] A. Vaswani et al.")


def test_section_stratified_selection_suppresses_toc_and_keeps_chapters():
    text = (
        "[Page 5]\nTable Of Content\n"
        "1 INTRODUCTION 1\n1.1 Background Information 1\n2 LITERATURE REVIEW 4\n"
        "3 REQUIREMENT ANALYSIS 7\n4 SYSTEM DESIGN 10\n7 EXPECTED OUTCOMES 31\n\n"
        "[Page 9]\n1.1 Background Information\n"
        "Large language models face context-window limits and token-based pricing costs.\n\n"
        "[Page 15]\n3.1 Requirement Analysis\n"
        "Functional requirements include file validation, scanned PDF OCR, and table extraction.\n\n"
        "[Page 25]\n5.1 System Architecture\n"
        "The middleware uses a model-agnostic design supporting GPT-4o, Gemini, and Claude interchangeably.\n\n"
        "[Page 39]\nChapter 7. EXPECTED OUTCOMES\n"
        "Significant reduction in token consumption lowers LLM usage costs across research domains."
    )
    out = SemanticOptimizer().optimize(text, target_reduction=0.45)["text"]
    assert "context-window" in out.lower()
    assert "table extraction" in out.lower()
    assert "model-agnostic" in out.lower()
    assert "expected outcomes" in out.lower() or "lower" in out.lower() or "reduction" in out.lower()
