# TokenFlow Evaluation Report (Phase 6)

- **Python**: `3.12.9`
- **Platform**: `Windows-11-10.0.26300-SP0`
- **Tokenizer**: `cl100k_base`
- **Samples**: `9` (synthetic reproducible suite; no fabricated ground-truth answers)

## Baseline Comparison Summary

| Method | Avg TRR (%) | Avg TF-IDF Cos | Avg ROUGE-1 | Avg ROUGE-L | Query Rel. Ret. | Numbers Preserved | Protected Int. | Avg ms | Budget OK | Skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original` | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0311 | 0.8889 | 0 |
| `truncation` | 50.9489 | 0.6789 | 0.6062 | 0.603 | 0.5908 | 0.5148 | 0.9444 | 3.7322 | 1.0 | 0 |
| `extractive_basic` | 49.5044 | 0.6513 | 0.6354 | 0.632 | 0.7427 | 0.7956 | 0.8333 | 4.2044 | 0.8889 | 0 |
| `tokenflow_extractive` | 47.5878 | 0.6588 | 0.6034 | 0.6034 | 0.9716 | 0.4491 | 1.0 | 116.7322 | 0.6667 | 0 |

## Notes
- `tokenflow_abstractive` only invokes BART when requested; if local weights or network access are unavailable, it falls back safely and records `skipped_reason`.
- ROUGE values compare candidate outputs against the original source text when no external ground-truth reference is supplied.
- All metrics are safe on empty/zero-token inputs and decoupled from production API handlers.
