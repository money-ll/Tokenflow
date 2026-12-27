"""Reproducible Phase 1 benchmark for TF-IDF reuse and sparse vectorized MMR.

Run from backend/:
    .venv\\Scripts\\python.exe benchmarks\\benchmark_phase1.py
"""

import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.services.optimizer as opt_mod
from app.services.optimizer import SemanticOptimizer


def build_datasets() -> dict[str, tuple[str, str]]:
    short_doc = (
        "1. INTRODUCTION\n"
        "TokenFlow reduces LLM input tokens while preserving semantic fidelity and technical precision. "
        "Modern language models impose strict context windows and charge per input token. "
        "Multimodal documents often contain PDF text, scanned pages, mathematical equations, and tables.\n\n"
        "2. METHODOLOGY\n"
        "The preprocessing stage normalizes Unicode ligatures and collapses redundant whitespace cleanly. "
        "TF-IDF cosine deduplication removes repeated sentences while preserving conflicting numbers and negations. "
        "Query-aware sentence ranking boosts passages aligned with the user's question.\n\n"
        "3. EVALUATION\n"
        "Evaluation metrics include Token Reduction Rate (TRR), BERTScore F1, ROUGE-1, ROUGE-2, and ROUGE-L. "
        "Latency profiling breaks down extraction, compression, and prompt assembly durations. "
        "Experiments achieved 52.3% token reduction with 0.86 BERTScore F1 on technical reports.\n\n"
        "4. LIMITATIONS\n"
        "Current limitations include English-only handwriting recognition and slower CPU OCR fallback. "
        "Complex multi-column layouts may still require verification for dense mathematical formulas."
    )

    topics = [
        ("architecture", ["FastAPI", "middleware", "modular", "layer", "endpoint", "pipeline", "model-agnostic", "interchangeable", "routing", "schema"]),
        ("compression", ["compression", "deduplication", "TF-IDF", "cosine", "threshold", "BART", "stopword", "normalization", "token", "budget"]),
        ("evaluation", ["evaluation", "metric", "BERTScore", "ROUGE", "TRR", "latency", "profiling", "sensitivity", "fidelity", "recall"]),
        ("ocr", ["EasyOCR", "PyTesseract", "TrOCR", "handwriting", "scanned", "CRAFT", "CRNN", "CTC", "recognition", "bounding"]),
        ("vision", ["YOLOv8", "Qwen2-VL", "scene", "object", "grounding", "hallucination", "diagram", "visual", "detection", "caption"]),
        ("math", ["Pix2Tex", "LaTeX", "equation", "formula", "matrix", "superscript", "fraction", "notation", "parser", "rendering"]),
        ("storage", ["SQLite", "history", "analytics", "persistence", "logging", "repository", "metadata", "audit", "record", "index"]),
        ("requirements", ["functional", "non-functional", "feasibility", "validation", "scalability", "usability", "security", "constraint", "compliance", "latency"]),
    ]

    def make_sentence(t_idx: int, s_idx: int) -> str:
        name, vocab = topics[t_idx % len(topics)]
        w1 = vocab[(s_idx * 3) % len(vocab)]
        w2 = vocab[(s_idx * 5 + 1) % len(vocab)]
        w3 = vocab[(s_idx * 7 + 2) % len(vocab)]
        w4 = vocab[(s_idx * 11 + 3) % len(vocab)]
        val = 10 + ((t_idx * 17 + s_idx * 13) % 85)
        ms = 5 + ((t_idx * 23 + s_idx * 7) % 240)
        return (
            f"Module {t_idx + 1}.{s_idx + 1} applies {w1} and {w2} during {name} processing "
            f"to coordinate {w3} with {w4} at {val}% efficiency and {ms} ms latency."
        )

    med_parts = []
    for sec in range(5):
        med_parts.append(f"{sec + 1}. CHAPTER {sec + 1} {topics[sec][0].upper()}")
        med_parts.append(" ".join(make_sentence(sec, i) for i in range(20)))
    medium_doc = "\n\n".join(med_parts)

    large_parts = []
    for sec in range(8):
        large_parts.append(f"{sec + 1}. SECTION {sec + 1} {topics[sec][0].upper()}")
        large_parts.append(" ".join(make_sentence(sec, i) for i in range(80)))
    large_doc = "\n\n".join(large_parts)

    many_sec_parts = []
    for sec in range(24):
        many_sec_parts.append(f"{sec + 1}. SECTION {sec + 1} {topics[sec % len(topics)][0].upper()}")
        many_sec_parts.append(" ".join(make_sentence(sec, i) for i in range(10)))
    many_sec_doc = "\n\n".join(many_sec_parts)

    rep_parts = []
    for sec in range(6):
        rep_parts.append(f"{sec + 1}. CHAPTER {sec + 1} {topics[sec][0].upper()}")
        sents = []
        for i in range(25):
            s = make_sentence(sec, i)
            sents.append(s)
            sents.append(s.replace("applies", "uses") if i % 2 == 0 else s)
        rep_parts.append(" ".join(sents))
    repeated_doc = "\n\n".join(rep_parts)

    return {
        "short": (short_doc, "What are the evaluation metrics?"),
        "medium": (medium_doc, "What are the evaluation metrics and latency profiling?"),
        "large": (large_doc, "How does TF-IDF compression and BART optimization work?"),
        "many_sections": (many_sec_doc, "Explain the evaluation metrics and BERTScore fidelity."),
        "repeated": (repeated_doc, "How does compression deduplication reduce latency?"),
    }


def main() -> None:
    orig_fit_transform = opt_mod.TfidfVectorizer.fit_transform
    stats_bucket: dict[str, float] = {}

    def patched_fit_transform(self, raw_documents, y=None):
        t0 = time.perf_counter()
        res = orig_fit_transform(self, raw_documents, y)
        stats_bucket["tfidf_ms"] += (time.perf_counter() - t0) * 1000
        stats_bucket["tfidf_fits"] += 1
        return res

    opt_mod.TfidfVectorizer.fit_transform = patched_fit_transform

    class InstrumentedOptimizer(SemanticOptimizer):
        def deduplicate(self, sentences, query="", **kwargs):
            t0 = time.perf_counter()
            res = super().deduplicate(sentences, query=query, **kwargs)
            stats_bucket["dedup_ms"] += (time.perf_counter() - t0) * 1000
            return res

        def rank_sentences(self, sentences, query="", **kwargs):
            t0 = time.perf_counter()
            res = super().rank_sentences(sentences, query=query, **kwargs)
            stats_bucket["rank_ms"] += (time.perf_counter() - t0) * 1000
            return res

        def select_redundancy_aware(self, *args, **kwargs):
            t0 = time.perf_counter()
            res = super().select_redundancy_aware(*args, **kwargs)
            stats_bucket["mmr_ms"] += (time.perf_counter() - t0) * 1000
            return res

    datasets = build_datasets()
    SemanticOptimizer().optimize("Warmup sentence.", target_reduction=0.45)

    def reset_bucket():
        stats_bucket.clear()
        stats_bucket.update({"tfidf_ms": 0.0, "tfidf_fits": 0, "dedup_ms": 0.0, "rank_ms": 0.0, "mmr_ms": 0.0})

    print("AFTER PHASE 1 (COLD, UN-CACHED PER REQUEST) — median of 3 runs")
    print(f"{'Dataset':<15} {'Mode':<8} {'Sents':>5} {'Fits':>4} {'TFIDF_ms':>9} {'Dedup_ms':>9} {'Rank_ms':>8} {'MMR_ms':>8} {'Total_ms':>9} {'PeakKB':>8}")
    for name, (doc, query) in datasets.items():
        for mode, q in (("general", ""), ("query", query)):
            runs = []
            for _ in range(3):
                reset_bucket()
                opt = InstrumentedOptimizer(enable_cache=False)
                t0 = time.perf_counter()
                res = opt.optimize(doc, target_reduction=0.50, query=q)
                total_ms = (time.perf_counter() - t0) * 1000
                runs.append({
                    "sents": res["original_sentence_count"],
                    "fits": stats_bucket["tfidf_fits"],
                    "tfidf_ms": stats_bucket["tfidf_ms"],
                    "dedup_ms": stats_bucket["dedup_ms"],
                    "rank_ms": stats_bucket["rank_ms"],
                    "mmr_ms": stats_bucket["mmr_ms"],
                    "total_ms": total_ms,
                })
            tracemalloc.start()
            SemanticOptimizer(enable_cache=False).optimize(doc, target_reduction=0.50, query=q)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            med = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
            print(
                f"{name:<15} {mode:<8} {int(med['sents']):>5} {int(med['fits']):>4} "
                f"{med['tfidf_ms']:>9.2f} {med['dedup_ms']:>9.2f} "
                f"{med['rank_ms']:>8.2f} {med['mmr_ms']:>8.2f} {med['total_ms']:>9.2f} {peak_bytes/1024.0:>8.1f}"
            )

    reset_bucket()
    opt = InstrumentedOptimizer(enable_cache=True)
    doc, query = datasets["large"]
    t0 = time.perf_counter()
    for r in (0.20, 0.35, 0.50, 0.65, 0.80):
        opt.optimize(doc, target_reduction=r, query=query)
    sweep_ms = (time.perf_counter() - t0) * 1000
    print(
        f"\n5-RATIO SWEEP (large, query, cached): fits={int(stats_bucket['tfidf_fits'])}, "
        f"tfidf_ms={stats_bucket['tfidf_ms']:.2f}, mmr_ms={stats_bucket['mmr_ms']:.2f}, "
        f"total_ms={sweep_ms:.2f}, cache={opt.cache_stats()}"
    )


if __name__ == "__main__":
    main()
