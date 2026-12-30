import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image, ImageDraw

from app.services.extractor import InputExtractor
from app.services.optimizer import SemanticOptimizer
from app.services.pipeline import TokenFlowPipeline


def _make_img(color="navy"):
    img = Image.new("RGB", (200, 60), "white")
    ImageDraw.Draw(img).rectangle([12, 12, 188, 48], outline=color, width=2)
    return img


def test_persistent_sqlite_equation_and_ocr_cache_survives_restart():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "extraction_cache.db"
        eq_img = _make_img("black")
        ocr_img = _make_img("green")

        # Instance 1 populates the persistent SQLite cache.
        ext1 = InputExtractor(cache_db_path=db_path)
        with patch.object(
            ext1._math_extractor,
            "extract_full_image",
            return_value=SimpleNamespace(latex=r"a^{2} + b^{2} = c^{2}", bbox=(0, 0, 200, 60)),
        ):
            out_eq1 = ext1._detect_single_equation(eq_img)
        with patch.object(
            ext1._printed_ocr,
            "recognize",
            return_value="Persistent OCR result line.",
        ):
            out_ocr1 = ext1._recognize_page_ocr_cached(ocr_img)

        assert out_eq1 == r"a^{2} + b^{2} = c^{2}"
        assert out_ocr1 == "Persistent OCR result line."

        # Instance 2 simulates a fresh server restart with empty RAM caches.
        ext2 = InputExtractor(cache_db_path=db_path)
        with patch.object(
            ext2._math_extractor,
            "extract_full_image",
            side_effect=AssertionError("Should hit persistent SQLite equation cache"),
        ):
            out_eq2 = ext2._detect_single_equation(eq_img)
        with patch.object(
            ext2._printed_ocr,
            "recognize",
            side_effect=AssertionError("Should hit persistent SQLite OCR cache"),
        ):
            out_ocr2 = ext2._recognize_page_ocr_cached(ocr_img)

        assert out_eq2 == out_eq1
        assert out_ocr2 == out_ocr1
        assert ext2.eq_cache_stats()["hits"] == 1


def test_clean_pix2tex_latex_fixes_5_3_5_8_and_5_16():
    c_5_3 = InputExtractor._clean_pix2tex_latex(
        r"T_{ocr}=\bigoplus_{j=1}^{M}\mathrm{te}x\mathrm{t}_{j}",
        "Tocr = sum textj",
    )
    assert r"\mathrm{text}_{j}" in c_5_3

    c_5_8 = InputExtractor._clean_pix2tex_latex(
        r"{\dot{c}}=\arg\operatorname*{max}_{c\in C}{\hat{p}}_{c}",
        "ˆc = arg max ˆpc c∈C",
    )
    assert r"\hat{c}" in c_5_8
    assert r"\dot" not in c_5_8

    c_5_16 = InputExtractor._clean_pix2tex_latex(
        r"\mathrm{ROUGE}.n=\frac{\sum_{s\in y}\sum_{\mathrm{s\in\mathrm{y}~ \ g r a m}_{n}\in s}\mathrm{Count}_{m a t t e h}(\mathrm{gram}_{n})}{\sum_{s\in y}\sum_{\mathrm{gram}_{n}\in s}\mathrm{Count}(\mathrm{gram}_{n})}",
        "ROUGE-n = sum Countmatch(gramn) / sum Count(gramn)",
    )
    assert r"\mathrm{ROUGE}\text{-}n" in c_5_16
    assert r"\mathrm{Count}_{match}" in c_5_16
    assert r"\mathrm{gram}" in c_5_16

    c_5_16_dot = InputExtractor._clean_pix2tex_latex(
        r"\mathrm{ROUGE.}n=\frac{\sum_{s\in y}\sum_{\mathrm{gram}_{n}\in s}\mathrm{Count}_{m a t t h}(\mathrm{gram}_{n})}{\sum_{s\in y}\sum_{\mathrm{gram}_{n}\in s}\mathrm{Count}(\mathrm{gram}_{n})}",
        "ROUGE-n = sum Countmatch(gramn) / sum Count(gramn)",
    )
    assert r"\mathrm{ROUGE}\text{-}n" in c_5_16_dot
    assert r"\mathrm{Count}_{match}" in c_5_16_dot


def test_empty_equation_failure_not_persisted_to_sqlite():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eq_cache.db"
        img = _make_img("purple")
        ext = InputExtractor(cache_db_path=db_path)
        with patch.object(ext._math_extractor, "extract_full_image", return_value=None):
            assert ext._detect_single_equation(img) == ""
        dig = ext._image_digest(img)
        assert ext._disk_cache_get("equation_cache", "latex", dig) is None


def test_sentence_start_capitalized_after_article_removal():
    opt = SemanticOptimizer()
    out = opt.safe_stopword_reduction(
        "The system processes documents. A pipeline reduces tokens. The pix2tex parser runs."
    )
    assert out == "System processes documents. Pipeline reduces tokens. pix2tex parser runs."


def test_always_on_fast_rouge_without_bertscore():
    pipe = TokenFlowPipeline()
    doc = (
        "TokenFlow reduces LLM input tokens efficiently while preserving key constraints. "
        "It processes digital PDFs, Word documents, and scanned images cleanly. "
        "Evaluation metrics measure Token Reduction Rate alongside ROUGE lexical overlap."
    )
    res = pipe.process(
        "rouge.txt",
        doc.encode("utf-8"),
        target_reduction=0.45,
        evaluate=False,
    )
    ev = res["evaluation"]
    assert ev is not None
    assert ev["bertscore_f1"] is None
    assert ev["rouge1_f1"] is not None and ev["rouge1_f1"] > 0.0
    assert ev["rouge2_f1"] is not None
    assert ev["rougeL_f1"] is not None and ev["rougeL_f1"] > 0.0
    assert res["metrics"]["latency_ms"]["evaluation"] is not None


def test_optimize_response_includes_factual_consistency_metrics():
    from app.models.schemas import OptimizationResult

    pipe = TokenFlowPipeline()
    doc = (
        "TokenFlow achieved 52.3% token reduction on technical PDF reports. "
        "The system does not support handwritten Nepali text but supports handwritten English text."
    )
    res = pipe.process("fc.txt", doc.encode("utf-8"), target_reduction=0.45, evaluate=False)
    validated = OptimizationResult.model_validate(res)
    fc = validated.evaluation.factual_consistency
    assert fc is not None
    assert fc.numbers_in_source == 1
    assert fc.numbers_preserved == 1
    assert fc.numbers_preserved_ratio == 1.0
    assert fc.hallucinated_numbers == []
    assert fc.negation_count_source == 1
    assert fc.negation_count_optimized == 1
    assert fc.protected_blocks_intact is True
    assert fc.warnings == []


def test_trim_to_fit_preserves_all_sections_before_dropping_any_chapter():
    doc = (
        "1. PROJECT BACKGROUND\n"
        "Large language models enforce strict context limits and charge per token. "
        "Unprocessed documents contain duplicate boilerplate across lengthy chapters. "
        "Redundant phrasing wastes API budget without improving answer quality.\n\n"
        "2. TECHNICAL REQUIREMENTS\n"
        "The system must extract PDF, DOCX, and image inputs with equation preservation.\n\n"
        "3. SYSTEM LIMITATIONS\n"
        "Current limitations include English-only handwriting recognition and CPU latency.\n\n"
        "4. IMPLEMENTATION DETAILS\n"
        "FastAPI coordinates PyMuPDF, EasyOCR, TrOCR, Pix2Tex, and TF-IDF compression. "
        "SQLite stores historical run analytics and persistent OCR crop caches. "
        "Vectorized NumPy MMR ranks sentences efficiently across multi-section reports.\n\n"
        "5. EVALUATION RESULTS\n"
        "Experiments achieved 45% token reduction with 0.71 ROUGE-1 score."
    )
    pipe = TokenFlowPipeline()
    # Tight budget forces trimming secondary sentences in Background/Implementation
    # while keeping at least one anchor sentence per chapter (including Limitations & Evaluation).
    res = pipe.process("sections.txt", doc.encode("utf-8"), target_reduction=0.20, max_tokens=85)
    b = res["metrics"]["budget"]
    assert b["budget_achieved"] is True
    assert b["trimmed_to_fit"] is True
    assert b["final_prompt_tokens"] <= 85
    low = res["optimized_text"].lower()
    assert "context" in low or "boilerplate" in low or "budget" in low
    assert "requirements" in low or "extract" in low
    assert "limitations" in low
    assert "fastapi" in low or "sqlite" in low or "numpy" in low
    assert "45%" in low or "rouge-1" in low

