from app.services.optimizer import (
    PROTECTED,
    SAFE_STOPWORDS,
    SemanticOptimizer,
    _is_heading_sentence,
)
from app.services.pipeline import TokenFlowPipeline


def test_user_meaning_preservation_sentences():
    opt = SemanticOptimizer()

    s1 = opt.optimize("The medicine should not be taken before meals.", target_reduction=0.45)["text"]
    for word in ("medicine", "should", "not", "be", "taken", "before", "meals"):
        assert word in s1.lower(), f"Missing {word!r} in {s1!r}"

    s2 = opt.optimize(
        "The model that processes the image is evaluated using accuracy.",
        target_reduction=0.45,
    )["text"]
    for word in ("model", "that", "processes", "image", "is", "evaluated", "using", "accuracy"):
        assert word in s2.lower(), f"Missing {word!r} in {s2!r}"

    s3 = opt.optimize(
        "The proposed system is designed to reduce token consumption.",
        target_reduction=0.45,
    )["text"]
    assert "system aims to reduce token consumption" in s3.lower()

    s4 = opt.optimize(
        "The algorithm handles processing multiple documents.",
        target_reduction=0.45,
    )["text"]
    assert "algorithm handles processing multiple documents" in s4.lower()

    s5 = opt.optimize("The system was evaluated by users.", target_reduction=0.45)["text"]
    assert "system was evaluated by users" in s5.lower()

    s6 = opt.optimize("2024 Google released a new model.", target_reduction=0.45)["text"]
    assert "2024 google released new model" in s6.lower()


def test_stopword_and_protected_list_safety():
    must_keep = {
        "is", "are", "was", "were", "be", "been", "being",
        "it", "its", "this", "that", "these", "those",
        "which", "who", "whom",
        "not", "no", "nor", "never",
        "before", "after", "during", "unless", "until", "without",
    }
    assert SAFE_STOPWORDS.isdisjoint(must_keep)
    assert SAFE_STOPWORDS.isdisjoint(PROTECTED)
    # Mundane copulas/pronouns must not bloat PROTECTED (which drives ranking bonus).
    assert PROTECTED.isdisjoint({"is", "are", "was", "were", "it", "this", "that", "which"})

    # Safe articles and filler adverbs are still reduced outside light mode.
    opt = SemanticOptimizer()
    out = opt.optimize("The very simple system also actually uses a really basic cache.", target_reduction=0.45)["text"]
    assert "very" not in out.lower()
    assert "actually" not in out.lower()
    assert "really" not in out.lower()

    # Light mode still keeps articles/fillers intact.
    light = opt.optimize("The very simple system uses a cache.", target_reduction=0.20)["text"]
    assert " the " in f" {light.lower()} "
    assert "very" in light.lower()


def test_unsafe_phrase_replacements_removed_and_capitalization_preserved():
    opt = SemanticOptimizer()

    p1 = opt.compact_phrases("The system is capable of processing large PDFs.")
    assert "can processing" not in p1.lower()
    assert "is capable of processing" in p1.lower()

    p2 = opt.compact_phrases("The tokenizer is responsible for measuring token counts.")
    assert "handles measuring" not in p2.lower()
    assert "is responsible for measuring" in p2.lower()

    p3 = opt.compact_phrases("YOLOv8 plays a crucial role in reducing hallucinations.")
    assert "supports reducing" not in p3.lower()
    assert "plays a crucial role in reducing" in p3.lower()

    p4 = opt.compact_phrases("As a result of noise, accuracy dropped.")
    assert p4 == "Because of noise, accuracy dropped."

    p5 = opt.compact_phrases("It should be noted that the model converged.")
    assert p5 == "The model converged."

    p6 = opt.compact_phrases("The proposed system is designed to reduce cost.")
    assert p6 == "The system aims to reduce cost."


def test_nfkc_ligatures_preserve_math_code_and_urls():
    opt = SemanticOptimizer()
    raw = (
        "Efﬁcient ﬂow for ﬀ, ﬃ, ﬄ with E = mc², O(n²), 10⁻³, x₁ + x₂, "
        "≤ ≥ ≪ ∑ θ, `ﬁ_raw`, https://example.com/ﬁle and $$\\frac{a}{b}$$."
    )
    norm = opt.normalize(raw)
    assert "Efficient flow for ff, ffi, ffl" in norm
    assert "E = mc²" in norm
    assert "O(n²)" in norm
    assert "10⁻³" in norm
    assert "x₁ + x₂" in norm
    for sym in ("≤", "≥", "≪", "∑", "θ"):
        assert sym in norm
    assert "`ﬁ_raw`" in norm
    assert "https://example.com/ﬁle" in norm
    assert r"$$\frac{a}{b}$$" in norm


def test_space_before_period_fix_keeps_file_extensions():
    opt = SemanticOptimizer()
    cleaned = opt.restore_readability("End of sentence . Next word. Upload .txt files and text (.txt, .docx).")
    assert "End of sentence. Next word." in cleaned
    assert "Upload .txt files" in cleaned
    assert "(.txt, .docx)" in cleaned


def test_heading_regex_ignores_years_and_keeps_real_headings():
    assert not _is_heading_sentence("2024 Google released a new model.")
    assert not _is_heading_sentence("1999 Researchers introduced a baseline approach.")
    assert not _is_heading_sentence("3 Models were evaluated across multiple datasets.")
    assert _is_heading_sentence("1. INTRODUCTION")
    assert _is_heading_sentence("5.8.1 Token Reduction Rate")
    assert _is_heading_sentence("Chapter 3. REQUIREMENT ANALYSIS")
    assert _is_heading_sentence("[Page 36] 5.8 Evaluation Metrics")
    assert _is_heading_sentence("REFERENCES")

    sents = SemanticOptimizer().split_sentences(
        "Intro sentence.\n2024 Google released a new model."
    )
    assert len(sents) == 2
    assert sents[1] == "2024 Google released a new model."


def test_protected_equations_and_tables_survive_preprocessing_safety():
    doc = (
        "The model that processes ﬁles was evaluated before deployment.\n\n"
        "[Table]\n"
        "| Metric | Value |\n"
        "| --- | --- |\n"
        "| TRR | 52.3% |\n\n"
        r"Equation: \hat{p} = \mathrm{softmax}(f_{\theta}(I)) \in R^{C}"
        "\n\n"
        "This result is important because the threshold must not be lowered."
    )
    pipe = TokenFlowPipeline()
    res = pipe._optimize_extracted(
        filename="safety.txt",
        raw_text=doc,
        source_meta={"source_type": "text", "math_extraction_used": True, "tables_found": 1},
        target_reduction=0.45,
    )
    out = res["optimized_text"]
    assert "files" in out
    assert "was evaluated before deployment" in out
    assert "threshold must not be lowered" in out
    assert "| TRR | 52.3% |" in out
    assert r"$$\hat{p} = \mathrm{softmax}(f_{\theta}(I)) \in R^{C}$$" in out
