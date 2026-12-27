from app.services.optimizer import SemanticOptimizer, _stem_token
from app.services.pipeline import TokenFlowPipeline


MULTI_SECTION_DOC = (
    "1. INTRODUCTION\n"
    "The campus library opens at eight in the morning for undergraduate students. "
    "Students borrow printed books, journals, and study rooms using their identity cards. "
    "The reading hall provides wooden desks, reading lamps, and quiet seating across two floors.\n\n"
    "2. SYSTEM ARCHITECTURE\n"
    "The proposed architecture uses nine modular layers spanning ingestion, extraction, fusion, "
    "optimization, and response assembly. "
    "A FastAPI backend coordinates document processing and exposes interchangeable model-agnostic "
    "endpoints so upstream modules remain unchanged.\n\n"
    "3. TOKEN COMPRESSION PIPELINE\n"
    "Token compression runs four sequential stages: whitespace normalization, safe stopword removal, "
    "TF-IDF cosine deduplication with threshold 0.85, and abstractive BART summarization. "
    "Removing redundant phrasing lowers prompt cost while keeping technical constraints intact.\n\n"
    "4. EVALUATION METRICS\n"
    "System performance is measured with Token Reduction Rate (TRR), BERTScore F1, ROUGE-1, "
    "ROUGE-2, ROUGE-L, and end-to-end latency profiling. "
    "Sensitivity analysis compares compression ratio against semantic preservation across targets.\n\n"
    "5. LIMITATIONS\n"
    "Current system limitations include English-only handwriting recognition, sensitivity to "
    "low-resolution scanned PDFs, and higher CPU latency during OCR fallback. "
    "Complex multi-column mathematical layouts may still require manual verification."
)


def test_query_evaluation_metrics():
    opt = SemanticOptimizer()
    parsed = opt.parse_query("What are the evaluation metrics used in this research?")
    assert parsed["intent"] == "factual"
    assert parsed["is_specific"] is True
    assert set(parsed["terms"]) == {"evaluation", "metrics", "research"}

    res = opt.optimize(
        MULTI_SECTION_DOC,
        target_reduction=0.65,
        query="What are the evaluation metrics?",
    )
    out = res["text"].lower()
    assert res["query_aware"] is True
    assert res["query_intent"] == "factual"
    assert "token reduction rate" in out or "bertscore" in out or "rouge" in out
    assert "wooden desks" not in out


def test_query_proposed_architecture():
    opt = SemanticOptimizer()
    res = opt.optimize(
        MULTI_SECTION_DOC,
        target_reduction=0.65,
        query="Explain the proposed architecture.",
    )
    out = res["text"].lower()
    assert res["query_aware"] is True
    assert "nine modular layers" in out or "model-agnostic" in out
    assert "architecture" in out
    assert "wooden desks" not in out


def test_query_token_compression():
    opt = SemanticOptimizer()
    res = opt.optimize(
        MULTI_SECTION_DOC,
        target_reduction=0.65,
        query="How does token compression work?",
    )
    out = res["text"].lower()
    assert res["query_aware"] is True
    assert "tf-idf" in out or "bart" in out or "whitespace" in out
    assert "library" not in out


def test_query_system_limitations():
    opt = SemanticOptimizer()
    res = opt.optimize(
        MULTI_SECTION_DOC,
        target_reduction=0.65,
        query="What are the limitations of the system?",
    )
    out = res["text"].lower()
    assert res["query_aware"] is True
    assert "english-only" in out or "low-resolution" in out or "cpu latency" in out
    assert "wooden desks" not in out


def test_morphological_variations():
    assert len({_stem_token(w) for w in ("optimize", "optimization", "optimizing", "optimized", "optimizer")}) == 1
    assert len({_stem_token(w) for w in ("evaluate", "evaluation", "evaluated", "evaluating")}) == 1
    assert len({_stem_token(w) for w in ("compress", "compression", "compressed", "compressing")}) == 1
    assert len({_stem_token(w) for w in ("limit", "limits", "limited", "limitation", "limitations")}) == 1
    assert len({_stem_token(w) for w in ("architecture", "architectural", "architectures")}) == 1
    assert _stem_token("metric") == _stem_token("metrics")
    assert _stem_token("reduce") == _stem_token("reduction")

    doc = (
        "The cafeteria serves warm soup and bread during lunchtime every weekday. "
        "Automated evaluating procedures verify optimizing pipelines after compressing long PDFs. "
        "The shuttle bus departs from the north gate every twenty minutes."
    )
    opt = SemanticOptimizer()
    res = opt.optimize(doc, target_reduction=0.60, query="optimization and evaluation metrics")
    out = res["text"].lower()
    assert "optimizing" in out
    assert "evaluating" in out


def test_relevant_vs_irrelevant_sections():
    irrelevant_filler = (
        "The regional bus schedule operates frequent morning routes across campus neighborhoods. "
        "Drivers inspect route maps and passenger tickets before leaving the central terminal. "
        "Evening campus shuttle routes stop at the student dormitory and sports arena."
    )
    doc = (
        f"1. TRANSIT LOGISTICS\n{irrelevant_filler}\n\n"
        f"2. PARKING RULES\n{irrelevant_filler}\n\n"
        f"3. DINING SERVICES\n{irrelevant_filler}\n\n"
        "4. LATENCY PROFILING\n"
        "End-to-end latency profiling measures extraction, compression, and assembly durations. "
        "OCR fallback adds 240 ms per scanned page because image recognition runs on CPU."
    )
    opt = SemanticOptimizer()
    res = opt.optimize(doc, target_reduction=0.68, query="What does latency profiling measure?")
    out = res["text"].lower()
    assert "latency profiling" in out
    assert "extraction" in out
    # Supporting context (reason/number in same section) should stay preferred over filler.
    assert "240 ms" in out or "cpu" in out
    assert "dormitory" not in out


def test_query_aware_deduplication_keeps_more_relevant_representative():
    opt = SemanticOptimizer(similarity_threshold=0.72)
    # Near-duplicate sentences where the SECOND mentions the query term "latency".
    s1 = "The document processing pipeline executes OCR extraction and compression stages quickly."
    s2 = "The document processing pipeline executes OCR extraction and compression stages with low latency."
    deduped, removed = opt.deduplicate([s1, s2], query="What is the latency of the pipeline?")
    assert removed == 1
    assert len(deduped) == 1
    assert "latency" in deduped[0].lower()

    # Equal relevance tie-break prefers the clearer / more informative sentence.
    t1 = "The model processes scanned document files quickly and extracts printed English text cleanly."
    t2 = "The model processes scanned document files quickly and extracts printed English text using PyMuPDF."
    deduped_tie, removed_tie = opt.deduplicate([t1, t2], query="")
    assert removed_tie == 1
    assert len(deduped_tie) == 1
    assert "PyMuPDF" in deduped_tie[0]


def test_deduplication_preserves_different_numbers_and_dates():
    opt = SemanticOptimizer(similarity_threshold=0.75)
    num_pair = [
        "TokenFlow achieved 52.3% token reduction on technical PDF reports.",
        "TokenFlow achieved 68.7% token reduction on technical PDF reports.",
    ]
    deduped_num, removed_num = opt.deduplicate(num_pair, query="token reduction")
    assert removed_num == 0
    assert len(deduped_num) == 2

    date_pair = [
        "The benchmark evaluation was completed in June 2024 on campus servers.",
        "The benchmark evaluation was completed in June 2025 on campus servers.",
    ]
    deduped_date, removed_date = opt.deduplicate(date_pair)
    assert removed_date == 0
    assert len(deduped_date) == 2


def test_deduplication_preserves_different_negations_and_conditions():
    opt = SemanticOptimizer(similarity_threshold=0.75)
    neg_pair = [
        "The middleware supports handwritten English text recognition accurately.",
        "The middleware does not support handwritten English text recognition accurately.",
    ]
    deduped_neg, removed_neg = opt.deduplicate(neg_pair)
    assert removed_neg == 0
    assert len(deduped_neg) == 2

    cond_pair = [
        "The medication must be taken before meals with water.",
        "The medication must be taken after meals with water.",
    ]
    deduped_cond, removed_cond = opt.deduplicate(cond_pair)
    assert removed_cond == 0
    assert len(deduped_cond) == 2


def test_general_summarization_vs_specific_query():
    opt = SemanticOptimizer()
    gen_empty = opt.optimize(MULTI_SECTION_DOC, target_reduction=0.45, query="")
    gen_prompt = opt.optimize(MULTI_SECTION_DOC, target_reduction=0.45, query="Summarize this document.")
    assert gen_empty["query_aware"] is False
    assert gen_empty["query_intent"] == "general"
    assert gen_prompt["query_aware"] is False
    assert gen_prompt["query_intent"] == "general"
    # General summary keeps broad multi-chapter coverage.
    assert gen_prompt["text"] == gen_empty["text"]
    gen_low = gen_prompt["text"].lower()
    covered = sum(
        1
        for group in (
            ("library", "journals", "desks"),
            ("architecture", "fastapi", "model-agnostic"),
            ("compression", "tf-idf", "bart"),
            ("rouge", "bertscore", "trr"),
            ("limitations", "english-only", "cpu latency"),
        )
        if any(marker in gen_low for marker in group)
    )
    assert covered >= 4

    # Specific query focuses on the requested topic instead of equal chapter slots.
    spec = opt.optimize(MULTI_SECTION_DOC, target_reduction=0.65, query="What are the evaluation metrics?")
    assert spec["query_aware"] is True
    assert spec["query_intent"] == "factual"
    spec_low = spec["text"].lower()
    assert "rouge" in spec_low or "bertscore" in spec_low or "token reduction rate" in spec_low
    assert "library" not in spec_low


def test_trim_to_fit_preserves_query_relevant_sentences():
    doc = (
        "The campus cafeteria offers fresh pasta, salad bowls, and hot tea every afternoon. "
        "The outdoor basketball court opens after five o'clock for intramural matches. "
        "BERTScore F1 reached 0.89 and ROUGE-L reached 0.76 during evaluation trials. "
        "The bicycle rack next to the eastern gate holds thirty commuter bicycles."
    )
    pipe = TokenFlowPipeline()
    for target_red in (0.15, 0.45):
        res = pipe.process(
            "notes.txt",
            doc.encode("utf-8"),
            query="What were the BERTScore and ROUGE evaluation scores?",
            target_reduction=target_red,
            max_tokens=70,
            evaluate=False,
        )
        assert res["metrics"]["budget"]["budget_achieved"] is True
        assert res["metrics"]["optimized_tokens"] <= 70
        low = res["optimized_text"].lower()
        assert "bertscore" in low or "rouge" in low
        assert "pasta" not in low
