"""Reproducible evaluation and benchmarking framework for TokenFlow (Phase 6).

Decoupled from production request paths. Generates:
  - backend/evaluation/results.json  (machine-readable metrics)
  - backend/evaluation/report.md     (concise human-readable report)

Run from backend/:
    .venv\\Scripts\\python.exe evaluation\\framework.py
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.evaluator import evaluator
from app.services.optimizer import SemanticOptimizer, _PROTECTED_BLOCK_RE
from app.services.pipeline import TokenFlowPipeline
from app.services.tokenizer import TokenCounter


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    category: str
    text: str
    query: str = ""
    target_reduction: float = 0.45
    max_tokens: int | None = None
    has_math: bool = False
    tables_found: int = 0
    ground_truth: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def build_default_dataset() -> list[EvalSample]:
    """Reproducible multi-domain suite without fabricated ground-truth answers."""
    general_doc = (
        "1. INTRODUCTION\n"
        "Large language models operate within fixed context windows and charge per input token. "
        "Unprocessed documents often contain boilerplate headers, duplicate statements, and filler prose.\n\n"
        "2. OVERVIEW\n"
        "TokenFlow provides a multimodal preprocessing middleware that extracts, deduplicates, "
        "and compresses inputs before sending them to GPT, Claude, or Gemini.\n\n"
        "3. BENEFITS\n"
        "Lower token counts reduce operational API pricing and help long reports fit inside context limits. "
        "Essential negations, numeric constraints, and equations must not be silently discarded."
    )
    technical_doc = (
        "1. SYSTEM ARCHITECTURE\n"
        "The proposed architecture contains nine modular layers spanning ingestion, extraction, "
        "knowledge fusion, prompt optimization, LLM interaction, storage, and evaluation. "
        "A FastAPI backend exposes REST endpoints and allows interchangeable model-agnostic providers.\n\n"
        "2. TOKEN COMPRESSION\n"
        "Compression combines whitespace normalization, safe stopword removal, TF-IDF cosine "
        "deduplication with threshold 0.85, and optional BART abstractive refinement. "
        "Near-duplicate sentences with conflicting numbers or negations are never merged.\n\n"
        "3. STORAGE\n"
        "SQLite stores run metadata, token metrics, and evaluation scores for historical analytics."
    )
    research_doc = (
        "1. ABSTRACT\n"
        "This paper evaluates multimodal token optimization middleware across digital PDFs, "
        "scanned images, handwritten English notes, and mathematical reports.\n\n"
        "2. METHODOLOGY\n"
        "Printed OCR uses EasyOCR while handwriting uses TrOCR. "
        "Mathematical regions are parsed into LaTeX using Pix2Tex and protected during compression. "
        "YOLOv8 provides object grounding hints to reduce Qwen2-VL visual hallucinations.\n\n"
        "3. EVALUATION METRICS\n"
        "Evaluation relies on Token Reduction Rate (TRR), BERTScore F1, ROUGE-1, ROUGE-2, "
        "ROUGE-L, and end-to-end latency profiling across extraction, compression, and assembly.\n\n"
        "4. LIMITATIONS\n"
        "Current limitations include English-only handwriting recognition, sensitivity to low-resolution "
        "scans, and higher CPU latency during OCR fallback."
    )
    long_parts = []
    for sec in range(6):
        long_parts.append(f"{sec + 1}. CHAPTER {sec + 1} ANALYSIS")
        sents = [
            f"Paragraph {sec + 1}.{i + 1} reports component efficiency at {45 + (sec * 7 + i * 3) % 45}% "
            f"with {15 + (sec * 11 + i * 5) % 120} ms latency and strict validation constraints."
            for i in range(18)
        ]
        # Inject repeated boilerplate sentences to test deduplication honestly.
        sents.append("Repeated header notice describes standard formatting guidelines for archived reports.")
        sents.append("Repeated header notice describes standard formatting guidelines for archived reports.")
        long_parts.append(" ".join(sents))
    long_doc = "\n\n".join(long_parts)

    math_doc = (
        "1. FORMULAS\n"
        "Token Reduction Rate measures percentage savings between raw and middleware prompts.\n"
        r"Equation: \mathrm{TRR} = \frac{T_{raw} - T_{middleware}}{T_{raw}} \times 100\%"
        "\n\n"
        "BERTScore F1 balances precision and recall over contextual embeddings.\n"
        r"Equation: \mathrm{BERTScore}_{F1} = \frac{2 \cdot P \cdot R}{P + R}"
        "\n\n"
        "2. CONSTRAINTS\n"
        "The assembled prompt must satisfy T_total <= W where W is the model context window."
    )
    table_doc = (
        "1. MODEL COMPARISON\n"
        "The table summarizes extraction engines and their primary roles in TokenFlow.\n\n"
        "[Table]\n"
        "| Modality | Engine | Role |\n"
        "| --- | --- | --- |\n"
        "| Digital PDF | PyMuPDF | Native text and table extraction |\n"
        "| Printed OCR | EasyOCR | Scanned text recognition |\n"
        "| Handwriting | TrOCR | English handwritten notes |\n"
        "| Math | Pix2Tex | LaTeX equation conversion |\n\n"
        "2. NOTES\n"
        "All tables are preserved intact as protected Markdown blocks."
    )
    ocr_like_doc = (
        "[Page 1 - scanned, OCR]\n"
        "Scanned inspection report recorded temperature 72 C and pressure 101 kPa on June 2025.\n"
        "Valve safety check must not be skipped before restart.\n\n"
        "[Page 2 - scanned, OCR]\n"
        "Technician notes confirm cooling fan latency remained below 40 ms during testing."
    )
    return [
        EvalSample("general_overview", "general", general_doc, query="", target_reduction=0.45),
        EvalSample("technical_arch", "technical", technical_doc, query="Explain the proposed architecture.", target_reduction=0.50),
        EvalSample("research_metrics", "research", research_doc, query="What are the evaluation metrics?", target_reduction=0.55),
        EvalSample("research_limits", "research", research_doc, query="What are the limitations of the system?", target_reduction=0.55),
        EvalSample("long_report", "long_doc", long_doc, query="What latency and efficiency constraints are reported?", target_reduction=0.60, max_tokens=260),
        EvalSample("math_equations", "math", math_doc, query="How is TRR calculated?", target_reduction=0.50, has_math=True),
        EvalSample("table_doc", "table", table_doc, query="Which engine handles handwriting?", target_reduction=0.50, tables_found=1),
        EvalSample("ocr_scanned", "ocr_like", ocr_like_doc, query="What safety check is required before restart?", target_reduction=0.45),
        EvalSample("topic_compression", "topic_query", technical_doc, query="TF-IDF deduplication and compression", target_reduction=0.50),
    ]


def compute_tfidf_cosine(source: str, candidate: str) -> float:
    src = (source or "").strip()
    cand = (candidate or "").strip()
    if not src and not cand:
        return 1.0
    if not src or not cand:
        return 0.0
    try:
        mat = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform([src, cand])
        return round(float(cosine_similarity(mat[0:1], mat[1:2])[0, 0]), 4)
    except Exception:
        return 0.0


def compute_query_relevance_retention(
    source_text: str,
    candidate_text: str,
    query: str,
    optimizer: SemanticOptimizer | None = None,
) -> float | None:
    opt = optimizer or SemanticOptimizer(enable_cache=False)
    q_info = opt.parse_query(query)
    if not q_info["is_specific"]:
        return None
    src_sents = opt.split_sentences(source_text or "")
    cand_sents = opt.split_sentences(candidate_text or "")
    if not src_sents:
        return 1.0
    src_max = max(opt.compute_query_relevance(src_sents, q_info), default=0.0)
    if src_max <= 0.0:
        return None
    if not cand_sents:
        return 0.0
    cand_max = max(opt.compute_query_relevance(cand_sents, q_info), default=0.0)
    return round(min(1.0, cand_max / src_max), 4)


def compute_protected_integrity(source_text: str, candidate_text: str) -> float:
    """Fraction of protected blocks (math/diagrams/placeholders/tables) intact in output."""
    src = source_text or ""
    cand = candidate_text or ""
    blocks = list(_PROTECTED_BLOCK_RE.findall(src))
    for eq in _extract_equation_lines(src):
        blocks.append(eq)
    if "[Table]" in src:
        blocks.append("[Table]")
    if not blocks:
        return 1.0
    preserved = sum(1 for b in blocks if b in cand or b.replace("Equation: ", "$$").strip() in cand)
    return round(preserved / len(blocks), 4)


def _extract_equation_lines(text: str) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("Equation: "):
            out.append(s[len("Equation: "):].strip())
    return out


def compute_metrics(
    sample: EvalSample,
    candidate_context: str,
    counter: TokenCounter,
    latency_ms: float,
    peak_memory_kb: float,
    source_meta: dict[str, Any] | None = None,
    budget_info: dict[str, Any] | None = None,
    include_bertscore: bool = False,
) -> dict[str, Any]:
    """Calculate all 10 evaluation metrics safely for empty/zero/missing inputs."""
    raw_assembled = TokenFlowPipeline._assemble_prompt(sample.text, sample.query)
    cand_assembled = TokenFlowPipeline._assemble_prompt(candidate_context, sample.query)

    raw_tokens = counter.count(raw_assembled)
    cand_tokens = counter.count(cand_assembled)
    trr = counter.reduction_rate(raw_tokens, cand_tokens) if raw_tokens > 0 else 0.0
    comp_ratio = round(cand_tokens / raw_tokens, 4) if raw_tokens > 0 else 1.0

    rouge_ref = sample.ground_truth if sample.ground_truth else sample.text
    ev = evaluator.evaluate_optimization(
        rouge_ref,
        candidate_context,
        trr,
        include_bertscore=include_bertscore,
    )
    tfidf_cos = compute_tfidf_cosine(sample.text, candidate_context)
    q_ret = compute_query_relevance_retention(sample.text, candidate_context, sample.query)
    facts = SemanticOptimizer.validate_factual_consistency(sample.text, candidate_context)
    prot_int = compute_protected_integrity(sample.text, candidate_context)

    if sample.max_tokens is not None:
        budget_ok = cand_tokens <= sample.max_tokens
    elif budget_info is not None:
        budget_ok = bool(budget_info.get("budget_achieved", True))
    else:
        budget_ok = True

    diag = (source_meta or {}).get("diagnostics") or {}
    extraction_quality = {
        "has_ground_truth": sample.ground_truth is not None,
        "empty_pages": len(diag.get("empty_pages", [])),
        "ocr_fallback_pages": len(diag.get("ocr_fallback_pages", [])),
        "failed_pages": len(diag.get("failed_pages", [])),
    }

    return {
        "original_tokens": raw_tokens,
        "optimized_tokens": cand_tokens,
        "token_reduction_rate": trr,
        "compression_ratio": comp_ratio,
        "semantic_similarity": {
            "tfidf_cosine": tfidf_cos,
            "rouge1_f1": ev.get("rouge1_f1"),
            "rouge2_f1": ev.get("rouge2_f1"),
            "rougeL_f1": ev.get("rougeL_f1"),
            "bertscore_f1": ev.get("bertscore_f1"),
        },
        "query_relevance_retention": q_ret,
        "factual_consistency": {
            "numbers_preserved_ratio": facts["numbers_preserved_ratio"],
            "hallucinated_numbers_count": len(facts["hallucinated_numbers"]),
            "negation_count_source": facts["negation_count_source"],
            "negation_count_optimized": facts["negation_count_optimized"],
            "protected_blocks_intact": facts["protected_blocks_intact"],
        },
        "protected_content_integrity": prot_int,
        "processing_time_ms": round(latency_ms, 2),
        "peak_memory_kb": round(peak_memory_kb, 1),
        "budget_compliance": budget_ok,
        "extraction_quality": extraction_quality,
    }


def _baseline_original(sample: EvalSample, counter: TokenCounter) -> tuple[str, dict | None, dict | None, str | None]:
    return sample.text, None, None, None


def _baseline_truncation(sample: EvalSample, counter: TokenCounter) -> tuple[str, dict | None, dict | None, str | None]:
    raw_content_tok = counter.count(sample.text)
    ratio = max(0.05, min(1.0, 1.0 - sample.target_reduction))
    target_tok = max(1, int(round(raw_content_tok * ratio)))
    if sample.max_tokens is not None:
        overhead = counter.count(TokenFlowPipeline._assemble_prompt("", sample.query))
        target_tok = min(target_tok, max(0, sample.max_tokens - overhead))
    words = sample.text.split()
    lo, hi = 0, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = " ".join(words[:mid])
        if counter.count(cand) <= target_tok:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best, None, None, None


def _baseline_extractive_basic(sample: EvalSample, counter: TokenCounter) -> tuple[str, dict | None, dict | None, str | None]:
    opt = SemanticOptimizer(enable_cache=False, counter=counter)
    sents = opt.split_sentences(sample.text)
    if not sents:
        return "", None, None, None
    ratio = max(0.05, min(1.0, 1.0 - sample.target_reduction))
    budget = max(1, int(round(counter.count(sample.text) * ratio)))
    # Lead-sentences extractive baseline.
    kept: list[str] = []
    used = 0
    for s in sents:
        t = counter.count(s)
        if not kept or used + t <= budget:
            kept.append(s)
            used += t
    return " ".join(kept), None, None, None


def _make_tokenflow_runner(use_abstractive: bool) -> Callable:
    def _run(sample: EvalSample, counter: TokenCounter):
        pipe = TokenFlowPipeline()
        meta = {
            "source_type": "text",
            "math_extraction_used": sample.has_math,
            "tables_found": sample.tables_found,
        }
        res = pipe._optimize_extracted(
            filename=f"{sample.sample_id}.txt",
            raw_text=sample.text,
            source_meta=meta,
            query=sample.query,
            target_reduction=sample.target_reduction,
            evaluate=False,
            use_abstractive=use_abstractive,
            max_tokens=sample.max_tokens,
        )
        skipped = None
        if use_abstractive and not res["strategy"].get("abstractive_model"):
            skipped = res["strategy"].get("abstractive_error") or "BART model not applied or input below minimum tokens"
        return res["optimized_text"], res["source"], res["metrics"]["budget"], skipped

    return _run


def run_benchmark(
    samples: list[EvalSample] | None = None,
    include_abstractive: bool = True,
    include_bertscore: bool = False,
) -> dict[str, Any]:
    """Run all baselines consistently on the same dataset and return structured JSON results."""
    dataset = samples if samples is not None else build_default_dataset()
    counter = TokenCounter()

    runners: list[tuple[str, Callable]] = [
        ("original", _baseline_original),
        ("truncation", _baseline_truncation),
        ("extractive_basic", _baseline_extractive_basic),
        ("tokenflow_extractive", _make_tokenflow_runner(False)),
    ]
    if include_abstractive:
        runners.append(("tokenflow_abstractive", _make_tokenflow_runner(True)))

    per_sample: list[dict[str, Any]] = []
    agg: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in runners}

    for sample in dataset:
        sample_entry: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "category": sample.category,
            "query": sample.query,
            "target_reduction": sample.target_reduction,
            "max_tokens": sample.max_tokens,
            "baselines": {},
        }
        for name, runner in runners:
            tracemalloc.start()
            t0 = time.perf_counter()
            context, meta, budget_info, skipped_reason = runner(sample, counter)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            metrics = compute_metrics(
                sample=sample,
                candidate_context=context,
                counter=counter,
                latency_ms=elapsed_ms,
                peak_memory_kb=peak_bytes / 1024.0,
                source_meta=meta,
                budget_info=budget_info,
                include_bertscore=include_bertscore,
            )
            if skipped_reason:
                metrics["skipped_reason"] = skipped_reason
            sample_entry["baselines"][name] = metrics
            agg[name].append(metrics)
        per_sample.append(sample_entry)

    def _mean(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else None

    summary: dict[str, dict[str, Any]] = {}
    for name, rows in agg.items():
        summary[name] = {
            "samples": len(rows),
            "avg_token_reduction_rate": _mean([r["token_reduction_rate"] for r in rows]),
            "avg_compression_ratio": _mean([r["compression_ratio"] for r in rows]),
            "avg_tfidf_cosine": _mean([r["semantic_similarity"]["tfidf_cosine"] for r in rows]),
            "avg_rouge1_f1": _mean([r["semantic_similarity"]["rouge1_f1"] for r in rows]),
            "avg_rougeL_f1": _mean([r["semantic_similarity"]["rougeL_f1"] for r in rows]),
            "avg_query_relevance_retention": _mean([r["query_relevance_retention"] for r in rows]),
            "avg_numbers_preserved_ratio": _mean([r["factual_consistency"]["numbers_preserved_ratio"] for r in rows]),
            "avg_protected_integrity": _mean([r["protected_content_integrity"] for r in rows]),
            "avg_processing_time_ms": _mean([r["processing_time_ms"] for r in rows]),
            "avg_peak_memory_kb": _mean([r["peak_memory_kb"] for r in rows]),
            "budget_compliance_rate": _mean([1.0 if r["budget_compliance"] else 0.0 for r in rows]),
            "skipped_count": sum(1 for r in rows if r.get("skipped_reason")),
        }

    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "tokenizer": counter.encoding_name,
        },
        "dataset_size": len(dataset),
        "summary": summary,
        "samples": per_sample,
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    env = results["environment"]
    lines = [
        "# TokenFlow Evaluation Report (Phase 6)",
        "",
        f"- **Python**: `{env['python']}`",
        f"- **Platform**: `{env['platform']}`",
        f"- **Tokenizer**: `{env['tokenizer']}`",
        f"- **Samples**: `{results['dataset_size']}` (synthetic reproducible suite; no fabricated ground-truth answers)",
        "",
        "## Baseline Comparison Summary",
        "",
        "| Method | Avg TRR (%) | Avg TF-IDF Cos | Avg ROUGE-1 | Avg ROUGE-L | Query Rel. Ret. | Numbers Preserved | Protected Int. | Avg ms | Budget OK | Skipped |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, stats in results["summary"].items():
        def _fmt(v):
            return "–" if v is None else f"{v}"
        lines.append(
            f"| `{method}` | {_fmt(stats['avg_token_reduction_rate'])} | "
            f"{_fmt(stats['avg_tfidf_cosine'])} | {_fmt(stats['avg_rouge1_f1'])} | "
            f"{_fmt(stats['avg_rougeL_f1'])} | {_fmt(stats['avg_query_relevance_retention'])} | "
            f"{_fmt(stats['avg_numbers_preserved_ratio'])} | {_fmt(stats['avg_protected_integrity'])} | "
            f"{_fmt(stats['avg_processing_time_ms'])} | {_fmt(stats['budget_compliance_rate'])} | "
            f"{stats['skipped_count']} |"
        )
    lines.extend([
        "",
        "## Notes",
        "- `tokenflow_abstractive` only invokes BART when requested; if local weights or network access are unavailable, it falls back safely and records `skipped_reason`.",
        "- ROUGE values compare candidate outputs against the original source text when no external ground-truth reference is supplied.",
        "- All metrics are safe on empty/zero-token inputs and decoupled from production API handlers.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    # Allow offline evaluation without hanging on HuggingFace download attempts.
    offline_skip_bart = os.environ.get("EVAL_INCLUDE_BART", "false").lower() == "true"
    results = run_benchmark(include_abstractive=offline_skip_bart, include_bertscore=False)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    report = render_markdown_report(results)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
