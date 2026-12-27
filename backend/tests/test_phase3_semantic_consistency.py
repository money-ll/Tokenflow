from app.services.abstractive import AbstractiveSummarizer
from app.services.optimizer import SemanticOptimizer, _has_conflicting_facts


def test_antonym_contradiction_pairs_never_merge():
    pairs = [
        (
            "Caching increases request throughput on large PDF documents cleanly.",
            "Caching decreases request throughput on large PDF documents cleanly.",
        ),
        (
            "Quantization improves model inference speed on CPU hardware cleanly.",
            "Quantization degrades model inference speed on CPU hardware cleanly.",
        ),
        (
            "The middleware supports handwritten English text recognition accurately.",
            "The middleware disables handwritten English text recognition accurately.",
        ),
        (
            "Higher threshold values preserve more technical sentences during compression.",
            "Lower threshold values preserve more technical sentences during compression.",
        ),
        (
            "Validation is required before submitting optimized prompts to LLMs.",
            "Validation is optional before submitting optimized prompts to LLMs.",
        ),
        (
            "Normalization runs before deduplication inside the compression pipeline.",
            "Normalization runs after deduplication inside the compression pipeline.",
        ),
        (
            "The encoder processes input tokens inside the transformer layer cleanly.",
            "The encoder processes output tokens inside the transformer layer cleanly.",
        ),
    ]
    opt = SemanticOptimizer(similarity_threshold=0.70)
    for s1, s2 in pairs:
        assert _has_conflicting_facts(s1, s2) is True, f"Missed contradiction: {s1} | {s2}"
        deduped, removed = opt.deduplicate([s1, s2])
        assert removed == 0 and len(deduped) == 2


def test_different_numbers_and_units_never_merge():
    assert _has_conflicting_facts(
        "OCR fallback takes 50 ms per page during processing.",
        "OCR fallback takes 50 s per page during processing.",
    )
    assert _has_conflicting_facts(
        "Upload limit allows 10 MB per document file.",
        "Upload limit allows 10 GB per document file.",
    )
    assert _has_conflicting_facts(
        "Compression achieved 52.3% token reduction on reports.",
        "Compression achieved 68.7% token reduction on reports.",
    )


def test_negation_and_condition_differences_preserved():
    opt = SemanticOptimizer(similarity_threshold=0.72)
    neg = [
        "The system must preserve mathematical expressions during compression.",
        "The system must not preserve mathematical expressions during compression.",
    ]
    assert opt.deduplicate(neg)[1] == 0

    cond = [
        "Compression runs unless the user disables optimization manually.",
        "Compression runs if the user disables optimization manually.",
    ]
    assert opt.deduplicate(cond)[1] == 0


def test_cause_effect_swap_and_distinct_entities_preserved():
    assert _has_conflicting_facts(
        "High latency causes timeout errors.",
        "Timeout errors causes high latency.",
    )
    assert _has_conflicting_facts(
        "GPT-4o processes technical reports with strong semantic fidelity.",
        "Claude processes technical reports with strong semantic fidelity.",
    )
    # Adding a technical detail to a vague sentence should NOT falsely block dedup.
    assert not _has_conflicting_facts(
        "The model processes scanned document files quickly.",
        "The model processes scanned document files quickly using PyMuPDF.",
    )


def test_synonym_related_query_relevance():
    opt = SemanticOptimizer(enable_cache=False)
    doc = [
        "The cafeteria serves sandwiches and coffee every morning.",
        "Token optimization reduces operational pricing for commercial API usage.",
        "OCR fallback introduces noticeable latency on CPU-only servers.",
        "BERTScore verifies semantic fidelity after document compression.",
        "The modular framework separates ingestion from prompt assembly.",
    ]
    rel_cost = opt.compute_query_relevance(doc, "cost")
    assert rel_cost[1] > rel_cost[0]

    rel_speed = opt.compute_query_relevance(doc, "speed")
    assert rel_speed[2] > rel_speed[0]

    rel_acc = opt.compute_query_relevance(doc, "accuracy")
    assert rel_acc[3] > rel_acc[0]

    rel_red = opt.compute_query_relevance(doc, "reduction")
    assert rel_red[3] > rel_red[0]

    rel_arch = opt.compute_query_relevance(doc, "architecture")
    assert rel_arch[4] > rel_arch[0]


def test_definitions_and_dependent_explanations_survive_compression():
    doc = (
        "TokenFlow computes Token Reduction Rate (TRR) for every processed document. "
        "It measures the percentage reduction between raw input tokens and final assembled prompt tokens. "
        "The campus parking lot holds forty spaces near the main entrance gate."
    )
    res = SemanticOptimizer().optimize(
        doc,
        target_reduction=0.40,
        query="What is TRR?",
    )
    out = res["text"].lower()
    assert "token reduction rate" in out
    assert "percentage reduction" in out


def test_factual_consistency_validator_reports_drift_and_preservation():
    src = "TokenFlow achieved 58% reduction and must not drop equations. $$E = mc^2$$"
    good_opt = "TokenFlow achieved 58% reduction and must not drop equations. $$E = mc^2$$"
    report_good = SemanticOptimizer.validate_factual_consistency(src, good_opt)
    assert report_good["numbers_preserved_ratio"] == 1.0
    assert report_good["hallucinated_numbers"] == []
    assert report_good["protected_blocks_intact"] is True
    assert report_good["warnings"] == []

    bad_opt = "TokenFlow achieved 99% reduction and drops equations."
    report_bad = SemanticOptimizer.validate_factual_consistency(src, bad_opt)
    assert "99%" in report_bad["hallucinated_numbers"]
    assert report_bad["protected_blocks_intact"] is False
    assert len(report_bad["warnings"]) >= 2


def test_bart_summary_validator_rejects_factual_alteration():
    summ = AbstractiveSummarizer()
    ok, reasons = summ.validate_summary_facts(
        "The algorithm is required before inference and runs in 20 ms.",
        "The algorithm is optional after inference and runs in 20 ms.",
    )
    assert ok is False
    assert any("polarity_flip" in r for r in reasons)
