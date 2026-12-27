import json
import tempfile
from pathlib import Path

from evaluation.framework import (
    EvalSample,
    compute_metrics,
    compute_query_relevance_retention,
    render_markdown_report,
    run_benchmark,
)
from app.services.tokenizer import TokenCounter


def test_metrics_handle_empty_zero_tokens_and_missing_ground_truth():
    counter = TokenCounter()
    empty = EvalSample("empty", "general", "", query="", ground_truth=None)
    m = compute_metrics(empty, "", counter, latency_ms=0.5, peak_memory_kb=10.0)
    assert m["original_tokens"] == 0
    assert m["optimized_tokens"] == 0
    assert m["token_reduction_rate"] == 0.0
    assert m["compression_ratio"] == 1.0
    assert m["extraction_quality"]["has_ground_truth"] is False
    assert m["protected_content_integrity"] == 1.0
    assert m["budget_compliance"] is True


def test_query_relevance_retention_and_baseline_consistency():
    src = (
        "The library opens at eight in the morning for visitors. "
        "Evaluation metrics include BERTScore F1 and ROUGE-L."
    )
    assert compute_query_relevance_retention(src, src, "What are the evaluation metrics?") == 1.0
    assert compute_query_relevance_retention(src, "The library opens at eight.", "What are the evaluation metrics?") == 0.0
    assert compute_query_relevance_retention(src, src, "Summarize this document.") is None

    samples = [
        EvalSample(
            "s1",
            "technical",
            "1. ARCHITECTURE\nThe pipeline uses FastAPI and SQLite for history.\n\n"
            "2. EVALUATION\nMetrics include TRR, BERTScore F1, and ROUGE-L scores.",
            query="What are the evaluation metrics?",
            target_reduction=0.45,
            max_tokens=80,
        ),
    ]
    results = run_benchmark(samples=samples, include_abstractive=False, include_bertscore=False)
    assert results["dataset_size"] == 1
    assert set(results["summary"].keys()) == {
        "original", "truncation", "extractive_basic", "tokenflow_extractive"
    }
    # All baselines measured against identical original token count.
    orig_counts = {
        b["original_tokens"] for b in results["samples"][0]["baselines"].values()
    }
    assert len(orig_counts) == 1

    md = render_markdown_report(results)
    assert "# TokenFlow Evaluation Report" in md
    assert "tokenflow_extractive" in md

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "results.json"
        p.write_text(json.dumps(results), encoding="utf-8")
        assert json.loads(p.read_text(encoding="utf-8"))["dataset_size"] == 1
