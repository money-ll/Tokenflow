from concurrent.futures import ThreadPoolExecutor

from app.services.optimizer import SemanticOptimizer
from app.services.pipeline import TokenFlowPipeline


DOC_A = (
    "1. INTRODUCTION\n"
    "The campus library opens at eight in the morning for undergraduate students. "
    "Students borrow printed books, journals, and study rooms using their identity cards. "
    "The reading hall provides wooden desks, reading lamps, and quiet seating across two floors.\n\n"
    "2. SYSTEM ARCHITECTURE\n"
    "The proposed architecture uses nine modular layers spanning ingestion, extraction, fusion, "
    "optimization, and response assembly. "
    "A FastAPI backend coordinates document processing and exposes interchangeable model-agnostic "
    "endpoints so upstream modules remain unchanged.\n\n"
    "3. EVALUATION METRICS\n"
    "System performance is measured with Token Reduction Rate (TRR), BERTScore F1, ROUGE-1, "
    "ROUGE-2, ROUGE-L, and end-to-end latency profiling. "
    "Sensitivity analysis compares compression ratio against semantic preservation across targets.\n\n"
    "4. LIMITATIONS\n"
    "Current system limitations include English-only handwriting recognition, sensitivity to "
    "low-resolution scanned PDFs, and higher CPU latency during OCR fallback. "
    "Complex multi-column mathematical layouts may still require manual verification."
)

DOC_B = (
    "1. OVERVIEW\n"
    "Solar microgrids store daytime photovoltaic energy in lithium iron phosphate batteries. "
    "Inverters synchronize AC frequency across rural distribution feeders during peak demand.\n\n"
    "2. MAINTENANCE\n"
    "Technicians inspect inverter cooling fans every six months to prevent thermal shutdowns. "
    "Battery telemetry logs voltage drift, charge cycles, and ambient enclosure temperature.\n\n"
    "3. SAFETY\n"
    "Disconnect switches must not be opened under load without arc-flash protective gear. "
    "Automatic breakers isolate ground faults within 25 milliseconds."
)


def test_cached_and_uncached_output_equivalence():
    cached = SemanticOptimizer(enable_cache=True)
    uncached = SemanticOptimizer(enable_cache=False)

    for query in ("", "Summarize this document.", "What are the evaluation metrics?", "Explain the proposed architecture."):
        ref = uncached.optimize(DOC_A, target_reduction=0.50, query=query)
        cold = cached.optimize(DOC_A, target_reduction=0.50, query=query)
        warm = cached.optimize(DOC_A, target_reduction=0.50, query=query)

        assert cold["text"] == ref["text"]
        assert warm["text"] == ref["text"]
        assert cold["duplicate_sentences_removed"] == ref["duplicate_sentences_removed"]
        assert warm["duplicate_sentences_removed"] == ref["duplicate_sentences_removed"]
        assert cold["ranked_optional"] == ref["ranked_optional"]
        assert warm["ranked_optional"] == ref["ranked_optional"]
        assert cold["budget_meta"] == ref["budget_meta"]
        assert warm["budget_meta"] == ref["budget_meta"]


def test_query_changes_do_not_reuse_stale_relevance_scores():
    shared = SemanticOptimizer(enable_cache=True)
    fresh = SemanticOptimizer(enable_cache=False)

    queries = [
        ("What are the evaluation metrics?", ("bertscore", "rouge", "trr")),
        ("Explain the proposed architecture.", ("nine modular layers", "model-agnostic")),
        ("What are the limitations of the system?", ("english-only", "cpu latency")),
        ("", ("library", "fastapi", "bertscore")),
    ]
    for query, expected_markers in queries:
        res_cached = shared.optimize(DOC_A, target_reduction=0.55, query=query)
        res_fresh = fresh.optimize(DOC_A, target_reduction=0.55, query=query)
        assert res_cached["text"] == res_fresh["text"]
        assert res_cached["query_intent"] == res_fresh["query_intent"]
        low = res_cached["text"].lower()
        assert any(marker in low for marker in expected_markers)


def test_different_documents_do_not_share_stale_vectors_and_lru_bounds_memory():
    opt = SemanticOptimizer(enable_cache=True, max_cache_entries=3)
    uncached = SemanticOptimizer(enable_cache=False)

    docs = [
        f"1. TOPIC {i}\nDocument {i} evaluates subsystem Alpha{i} with {10 + i}% savings. "
        f"Subsystem Beta{i} monitors latency threshold {50 + i} ms without losing negations.\n\n"
        f"2. NOTES {i}\nConfiguration {i} requires parameter gamma_{i} before deployment."
        for i in range(6)
    ]
    for i, doc in enumerate(docs):
        q = f"What is Alpha{i} savings?"
        got = opt.optimize(doc, target_reduction=0.45, query=q)
        ref = uncached.optimize(doc, target_reduction=0.45, query=q)
        assert got["text"] == ref["text"]
        assert f"alpha{i}" in got["text"].lower()
        for j in range(len(docs)):
            if j != i:
                assert f"alpha{j}" not in got["text"].lower()

    stats = opt.cache_stats()
    assert stats["sim_entries"] <= 3
    assert stats["query_entries"] <= 3
    opt.clear_cache()
    cleared = opt.cache_stats()
    assert cleared["sim_entries"] == 0
    assert cleared["query_entries"] == 0


def test_mmr_selection_preserves_query_section_and_general_behavior():
    opt = SemanticOptimizer(enable_cache=True)

    # General summary covers most chapters.
    gen = opt.optimize(DOC_A, target_reduction=0.45, query="")["text"].lower()
    covered = sum(
        1
        for group in (
            ("library", "journals", "desks"),
            ("architecture", "fastapi", "model-agnostic"),
            ("bertscore", "rouge", "trr"),
            ("limitations", "english-only", "cpu latency"),
        )
        if any(m in gen for m in group)
    )
    assert covered >= 3

    # Specific query focuses tightly on relevant section and drops unrelated chapters.
    spec = opt.optimize(DOC_A, target_reduction=0.60, query="What are the evaluation metrics?")["text"].lower()
    assert "rouge" in spec or "bertscore" in spec
    assert "wooden desks" not in spec

    # Factual numeric differences remain preserved.
    num_doc = (
        "The model reached 52.3% token reduction on technical PDF reports. "
        "The model reached 68.7% token reduction on technical PDF reports."
    )
    deduped, removed = opt.deduplicate(opt.split_sentences(num_doc), query="token reduction")
    assert removed == 0
    assert len(deduped) == 2


def test_token_budgets_and_protected_blocks_remain_accurate():
    doc = (
        "Introduction summarizes TokenFlow middleware compression and reliability goals.\n\n"
        "[Table]\n"
        "| Module | Library | Role |\n"
        "| --- | --- | --- |\n"
        "| PDF | PyMuPDF | Extract page text |\n"
        "| Math | Pix2Tex | Convert math to LaTeX |\n\n"
        r"Equation: \mathrm{TRR} = \frac{T_{raw} - T_{middleware}}{T_{raw}} \times 100\%"
        "\n\n"
        "Unrelated filler discusses cafeteria sandwiches, parking permits, and library hours."
    )
    pipe = TokenFlowPipeline()
    res = pipe._optimize_extracted(
        filename="p1_budget.txt",
        raw_text=doc,
        source_meta={"source_type": "text", "math_extraction_used": True, "tables_found": 1},
        query="What is the TRR equation?",
        target_reduction=0.50,
        max_tokens=120,
    )
    budget = res["metrics"]["budget"]
    assert budget["budget_achieved"] is True
    assert budget["final_prompt_tokens"] <= 120
    assert "| Math | Pix2Tex | Convert math to LaTeX |" in res["optimized_text"]
    assert r"\mathrm{TRR}" in res["optimized_text"]


def test_concurrent_requests_do_not_interfere():
    shared = SemanticOptimizer(enable_cache=True, max_cache_entries=4)
    uncached = SemanticOptimizer(enable_cache=False)

    tasks = [
        (DOC_A, "What are the evaluation metrics?", 0.55),
        (DOC_A, "Explain the proposed architecture.", 0.55),
        (DOC_A, "", 0.45),
        (DOC_B, "How do disconnect switches handle safety?", 0.50),
        (DOC_B, "When are inverter cooling fans inspected?", 0.50),
        (DOC_B, "", 0.40),
    ] * 4

    expected = [
        uncached.optimize(doc, target_reduction=ratio, query=q)
        for doc, q, ratio in tasks
    ]

    def run_task(item):
        doc, q, ratio = item
        return shared.optimize(doc, target_reduction=ratio, query=q)

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(run_task, tasks))

    for got, exp in zip(results, expected):
        assert got["text"] == exp["text"]
        assert got["duplicate_sentences_removed"] == exp["duplicate_sentences_removed"]
        assert got["query_intent"] == exp["query_intent"]
        assert got["budget_meta"] == exp["budget_meta"]

    stats = shared.cache_stats()
    assert stats["sim_entries"] <= 4
    assert stats["query_entries"] <= 4
    assert stats["hits"] > 0
