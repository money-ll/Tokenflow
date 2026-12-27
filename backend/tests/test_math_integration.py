from app.services.extractor import InputExtractor
from app.services.pipeline import TokenFlowPipeline


def test_math_candidate_ignores_ordinary_prose():
    assert not InputExtractor._is_math_candidate_text(
        "This is ordinary prose with no equation."
    )


def test_math_signal_detects_common_equation():
    assert InputExtractor._contains_math_signal("E = mc^2")
    assert InputExtractor._contains_math_signal("E = mc^2 + x/2")


def test_math_candidate_avoids_simple_arithmetic_in_prose():
    assert not InputExtractor._is_math_candidate_text(
        "The system has 2 + 2 items."
    )


def test_looks_like_math_validates_latex():
    assert InputExtractor._looks_like_math(
        r"\frac{x^2}{y} = 1", (0, 0, 200, 60), (400, 200)
    )
    assert not InputExtractor._looks_like_math(
        "12345", (0, 0, 200, 60), (400, 200)
    )


def test_garbage_filter_keeps_equation_lines():
    extractor = InputExtractor()
    assert not extractor._is_garbage_ocr_line("E = mc^2 + x/2")


def test_equations_are_removed_from_optimizer_input():
    text, equations = TokenFlowPipeline._extract_equations(
        "Important context.\n\nEquation: x^2 + y^2 = z^2"
    )

    assert "Equation:" not in text
    assert equations == ["Equation: x^2 + y^2 = z^2"]


def test_equation_line_is_preserved_exactly():
    text, equations = TokenFlowPipeline._extract_equations(
        "A sentence.\nEquation: \\frac{x^2}{y}"
    )

    assert text == "A sentence."
    assert equations == ["Equation: \\frac{x^2}{y}"]


def test_protected_blocks_round_trip():
    raw = "Intro sentence.\nEquation: E = mc^2\nEnding sentence."
    inlined, blocks = TokenFlowPipeline._inline_protected_blocks(raw)
    assert blocks == ["$$E = mc^2$$"]
    assert "Equation:" not in inlined
    # Simulate optimizer inserting spaces around digits
    spaced = inlined.replace("0", " 0 ")
    restored, missing = TokenFlowPipeline._restore_protected_blocks(spaced, blocks)
    assert missing == []
    assert "$$E = mc^2$$" in restored


def test_prose_with_comparison_symbol_is_not_math_candidate():
    assert not InputExtractor._is_math_candidate_text(
        "Achieve ≥ 80% accuracy in retrieving relevant legal sections."
    )
    assert InputExtractor._is_math_candidate_text("x ≥ 0")
    assert InputExtractor._is_math_candidate_text("E = mc^2")


def test_looks_like_math_rejects_prose_hallucination():
    assert not InputExtractor._looks_like_math(
        r"{\mathrm{Achileve}}\geq80^{9}{\mathrm{~accuracy~in~retrieving~relevant~legal~sections.}}",
        (0, 0, 500, 60),
        (600, 200),
    )
    assert InputExtractor._looks_like_math(
        r"\sum_{i=1}^{n} i^2 = \frac{n(n+1)(2n+1)}{6}",
        (0, 0, 400, 80),
        (600, 200),
    )


def test_page_number_noise_strips_leading_and_trailing_lines():
    cleaned = InputExtractor._remove_repeated_page_noise(
        "4\n1. INTRODUCTION\nDirectly addresses issues.\n5"
    )
    assert cleaned == "1. INTRODUCTION\nDirectly addresses issues."


def test_algorithm_pseudocode_is_not_math_candidate():
    assert not InputExtractor._is_math_candidate_text("3: T ← len(enc.encode(S))")
    assert not InputExtractor._is_math_candidate_text("8: Thw ← TrOCR(I) ▷ Algorithm 4")
    assert not InputExtractor._is_math_candidate_text("12: x = y + 1")


def test_looks_like_math_rejects_pix2tex_noise_artifacts():
    assert not InputExtractor._looks_like_math(
        r"P_{BERT}\Longrightarrow\frac{1}{|\hat{y}|}\underline{{{x_{1}}}}",
        (0, 0, 300, 60),
        (600, 200),
    )
    assert not InputExtractor._looks_like_math(
        r"R_{BERT}=\ \frac{1}{\left|y\right|}_{\mathrm{\scriptsize~y,}}",
        (0, 0, 300, 60),
        (600, 200),
    )


def test_protected_equation_stays_in_place_under_aggressive_compression():
    raw = (
        "Alpha section introduces the core system architecture and design goals. "
        "It describes plain text preprocessing, normalization, and whitespace cleanup in detail.\n"
        "Equation: E = mc^2\n"
        "Omega section concludes the report with final observations and future work. "
        "Additional filler sentences discuss cafeteria menus, library hours, and parking lots. "
        "More unrelated details describe weather patterns and campus bus schedules."
    )
    pipe = TokenFlowPipeline()
    res = pipe._optimize_extracted(
        filename="sample.txt",
        raw_text=raw,
        source_meta={"source_type": "txt", "math_extraction_used": True, "equations_found": 1},
        target_reduction=0.75,
    )
    opt = res["optimized_text"]
    assert "$$E = mc^2$$" in opt
    # Equation must NOT be dumped after Omega/concluding text if Omega is retained,
    # and must appear after Alpha intro text.
    eq_pos = opt.index("$$E = mc^2$$")
    alpha_pos = opt.lower().index("alpha")
    assert eq_pos > alpha_pos
    assert "TFPROTECTED" not in opt
    if "omega" in opt.lower():
        assert eq_pos < opt.lower().index("omega")


def test_vertical_band_detection_separates_stacked_equations_and_strips_tags():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Below are two stacked display equations from Section 5:")
    # Eq (5.1) at y=140 with right-aligned tag at x=480
    page.insert_text((240, 140), "a = b + c")
    page.insert_text((480, 140), "(5.1)")
    # Eq (5.2) at y=175 (gap > 16pt) with right-aligned tag at x=480
    page.insert_text((240, 175), "x = y + z")
    page.insert_text((480, 175), "(5.2)")
    page.insert_text((72, 220), "These equations complete the demonstration paragraph.")

    extractor = InputExtractor()
    bands = extractor._find_pdf_equation_bands(page)
    doc.close()

    assert len(bands) == 2
    assert bands[0]["tag"] == "(5.1)"
    assert bands[1]["tag"] == "(5.2)"
    # Crop boxes must exclude right-aligned tags (x=480)
    assert bands[0]["crop_rect"].x1 < 450
    assert bands[1]["crop_rect"].x1 < 450
    # Full band rects must include tags so tags are stripped from prose
    assert bands[0]["full_band_rect"].x1 >= 480
    assert bands[1]["full_band_rect"].x1 >= 480


def test_looks_like_math_allows_variable_reuse_and_rejects_consecutive_loops():
    assert InputExtractor._looks_like_math(
        r"\mathrm{BERTScore}_{F1} = \frac{2 \cdot P_{BERT} \cdot R_{BERT}}{P_{BERT} + R_{BERT}}",
        (0, 0, 380, 90),
        (400, 120),
    )
    assert not InputExtractor._looks_like_math(
        r"x_{1}+x_{1}+x_{1}+x_{1}+x_{1}+x_{1}+x_{1}",
        (0, 0, 380, 60),
        (400, 120),
    )
    assert not InputExtractor._looks_like_math(
        r"a = b + c\quad b + c\quad b + c\quad b + c",
        (0, 0, 380, 60),
        (400, 120),
    )


def test_clean_pix2tex_latex_repairs_native_verified_typos():
    cleaned_trr = InputExtractor._clean_pix2tex_latex(
        r"\mathrm{TRR}=\frac{T_{r a w}-T_{m i d d t e w a r e}}{T_{r a w}}\times100\forall c",
        "TRR = Traw - Tmiddleware / Traw × 100%",
    )
    assert r"T_{raw}" in cleaned_trr
    assert r"T_{middleware}" in cleaned_trr
    assert r"100\%" in cleaned_trr

    cleaned_soft = InputExtractor._clean_pix2tex_latex(
        r"\hat{p}=\operatorname{sofmax}(f_{\theta}(I))\in R^{C}",
        "p = softmax(fθ(I)) ∈ R^C",
    )
    assert "softmax" in cleaned_soft

    cleaned_sim = InputExtractor._clean_pix2tex_latex(
        r"\mathrm{Sin}(s_{i},s_{j})=\frac{\vec{s_{i}}\cdot\vec{s_{j}}}{\|\vec{s_{i}}\|_{2}}",
        "sim(si, sj) = si · sj",
    )
    assert r"\mathrm{sim}(" in cleaned_sim

    cleaned_rouge = InputExtractor._clean_pix2tex_latex(
        r"\mathrm{ROUGE}.m=\frac{\mathrm{Count}_{matteh}(\mathrm{gram}_{n})}{\mathrm{Count}(\mathrm{gram}_{n})}",
        "ROUGE-n = Countmatch(gramn) / Count(gramn)",
    )
    assert r"\mathrm{ROUGE}\text{-}n" in cleaned_rouge
    assert "match" in cleaned_rouge
