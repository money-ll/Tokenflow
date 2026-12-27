# TokenFlow Architecture

## Overview

TokenFlow separates **input extraction**, **multimodal recognition**, **token optimization**, **evaluation/analytics**, and **LLM forwarding** into modular, independently testable services.

Key architectural principles:

1. **Non-blocking startup:** FastAPI `lifespan()` launches OCR warm-up (`EasyOCR` then `TrOCR`) on a background daemon thread so `/api/v1/health` and text/PDF endpoints respond immediately (<1s).
2. **Lazy heavy-model loading:** `Florence-2-base`, `Pix2Tex`, `BERTScorer`, and `BART` (`distilbart-cnn-12-6`) load only when requested, guarded by `threading.Lock()` for safe concurrent access.
3. **Common text contract:** Every modality (`.txt`, `.docx`, digital/scanned `.pdf`, printed/handwritten/math/photo images) produces clean text + structured metadata before entering the shared optimizer.

---

## 1. End-to-End Pipeline

```text
Upload (.txt / .docx / .pdf / .png / .jpg / .jpeg / .tif / .tiff)
  ↓
InputExtractor
  ├── TXT   → UTF-8 decode (errors="replace")
  ├── DOCX  → stdlib ZIP + word/document.xml parser (paragraphs + Markdown tables)
  ├── PDF   → PyMuPDF page-by-page
  │             ├── Native text (>=20 chars) + page.find_tables() + math-candidate Pix2Tex
  │             └── Scanned page + embedded image → zero-copy _pixmap_to_pil → EasyOCR
  └── Image → ImageProcessor
                ├── Blank       → rejected early
                ├── Handwritten → TrOCR (safetensors) → EasyOCR → Florence-2 fallback
                ├── Printed     → EasyOCR (skips Florence-2 on plain docs)
                ├── Mixed/Ctx   → EasyOCR → TrOCR → Florence-2
                ├── Photo       → single EasyOCR attempt → Florence-2-base
                └── Math signal → Pix2Tex LaTeX (priority over OCR/caption)
  ↓
SectionSelector (optional section-scoped slicing)
  ↓
Protected Block Inlining ($$LaTeX$$, ```mermaid```)
  ↓
SemanticOptimizer
  ├── Normalize (Unicode / whitespace)
  ├── Phrase Compaction
  ├── Negation-Safe Stopword Removal (preserves compounds, quotes, brackets)
  ├── TF-IDF Cosine Similarity Deduplication (threshold = 0.86)
  ├── Importance Ranking (frequency, numbers, entities, protected words, length)
  └── Redundancy-Aware Word-Budget Selection
  ↓
Optional AbstractiveSummarizer (BART, lazy-loaded when use_abstractive=true)
  ↓
Protected Block Restore + Prompt Assembly (TASK + CONTEXT) + tiktoken counting
  ↓
Optional Evaluation (ROUGE-1/2/L + cached BERTScore F1)
  ↓
Optional LLMClient (Gemini / OpenAI / Anthropic Claude)
  ↓
SQLite HistoryStore & Analytics (backend/data/tokenflow.db)
```

---

## 2. Core Services (`backend/app/services/`)

| Module | Responsibility |
| :--- | :--- |
| `extractor.py` | File routing (`.txt`, `.docx`, `.pdf`, `.png`/`.jpg`/`.jpeg`/`.tif`/`.tiff`), PDF tables (`page.find_tables()`), zero-copy `_pixmap_to_pil()`, OCR noise filtering (preserving math signals), Pix2Tex integration |
| `imageprocessing.py` | Lightweight heuristic image classifier (ink ratio, local variance, edge density, RGB chroma, light-background ratio), lazy Pass 2 preprocessing, plain-doc Florence-2 bypass, garbage OCR rejection |
| `printed_ocr.py` | Thread-safe GPU/CPU EasyOCR wrapper with batched recognition (`OCR_RECOGNITION_BATCH_SIZE=16`) |
| `handwriting.py` | Thread-safe batched TrOCR wrapper using `safetensors`-first loading (including local HF cache snapshot scanning and `trocr-base-handwritten` fallback) |
| `image_captioner.py` | Thread-safe lazy `microsoft/Florence-2-base` captioner (`<MORE_DETAILED_CAPTION>`, `<=768px` pre-resize, `num_beams=1`, `max_new_tokens=200`, `timm.layers` shim for `pix2tex` compatibility, `flash_attn` import patch) |
| `math_extractor.py` | Thread-safe lazy `pix2tex` (`LatexOCR`) wrapper — full-image first, OpenCV region-detection fallback |
| `section_selector.py` | Heading-detection heuristic for section-scoped queries (`"only introduction"`, `"summarize results"`, etc.) |
| `optimizer.py` | Precompiled regex extractive compression pipeline with protected-vocabulary negation safety and TF-IDF deduplication |
| `abstractive.py` | Optional lazy-loaded BART refiner (`sshleifer/distilbart-cnn-12-6`) with chunking for long docs |
| `tokenizer.py` | Token counting & TRR calculation via `tiktoken` (`cl100k_base`) |
| `evaluator.py` | Cached thread-safe `BERTScorer` (`facebook/bart-large-mnli`) + pure-Python ROUGE-1 / ROUGE-2 / ROUGE-L |
| `pipeline.py` | Orchestrates extraction, section slicing, protected blocks, optimization, optional BART, evaluation, latency profiling, and sensitivity sweeps |
| `history.py` | Thread-safe SQLite store (`runs` table) with full result retrieval and aggregate analytics |
| `llm_client.py` | Model-agnostic REST forwarding to Gemini, OpenAI, and Anthropic Claude without exposing/persisting keys |

---

## 3. API Layer & Frontend

- **API (`backend/app/api/routes.py`, `backend/app/models/schemas.py`):** Strict Pydantic response validation (`OptimizationResult`, `SensitivityAnalysisResult`, `LLMResponse`), non-blocking `run_in_threadpool` execution for heavy inference, and upload validation (`MAX_UPLOAD_MB=10`).
- **Frontend (`frontend/src/App.jsx`, `frontend/src/services/api.js`, `frontend/src/styles/index.css`):** React 18 + Vite 6 interface supporting drag-and-drop multimodal uploads, task/query scoping, compression slider, BERTScore + ROUGE toggle, optional BART toggle, sensitivity analysis table with TRR bars, SQLite History & Analytics drawer (click any run to reload, clear history), and direct LLM forwarding panel.
