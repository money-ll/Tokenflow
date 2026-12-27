# TokenFlow

A multimodal token optimization middleware for reducing LLM input tokens while preserving semantic meaning, negations, equations, and structured tables.

TokenFlow accepts `.txt`, `.docx`, `.pdf` (digital and scanned), and image files (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`), extracts their content through modality-appropriate recognition pipelines, applies information-aware token optimization, measures quality with **BERTScore F1** and **ROUGE-1/2/L**, persists runs and analytics in **SQLite**, and optionally forwards the optimized prompt directly to **Google Gemini**, **OpenAI**, or **Anthropic Claude**.

---

## Key Features

### Multimodal Input Processing
- **TXT** extraction with UTF-8 replacement handling
- **DOCX** extraction (stdlib ZIP + XML parser) preserving document order and Markdown-formatted tables
- **PDF** page-by-page extraction with PyMuPDF:
  - Native text extraction when usable text exists
  - Automatic table extraction (`page.find_tables()`) formatted as Markdown tables
  - Scanned-page fallback to GPU **EasyOCR** using zero-copy pixmap conversion
  - Targeted **Pix2Tex** LaTeX equation extraction on math-candidate lines
- **Image** processing (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`):
  - Lightweight heuristic classification (`blank`, `handwritten`, `photo`, `printed`, `mixed`, `contextual`) with RGB chroma and background-ratio detection
  - Printed text recognition with **EasyOCR** (lazy Pass 2 preprocessing)
  - Handwritten English recognition with **TrOCR** (`safetensors`-first loading, avoiding `torch<2.6` CVE-2025-32434 restriction)
  - Mathematical expression recognition with lazy-loaded **Pix2Tex** (`$$...$$` protected through compression)
  - Scene/photo visual description with lazy-loaded **Florence-2-base** (`microsoft/Florence-2-base`, greedy decoding, pre-resized to `<=768px`)

### Token Optimization
- Unicode and whitespace normalization
- Conservative phrase compaction
- Negation-safe stopword reduction (preserves negations, requirements, technical compounds, and quote/bracket spacing)
- TF-IDF cosine-similarity near-duplicate sentence removal (`0.86` threshold)
- Importance-weighted sentence ranking (term frequency, numbers, entities, protected words, length penalty)
- Redundancy-aware token-budget selection (`tiktoken` `cl100k_base`)
- Section-scoped compression (`"only introduction"`, `"summarize results"`, etc.)
- Optional lazy-loaded **BART** abstractive refinement (`use_abstractive=true`, `sshleifer/distilbart-cnn-12-6`)

### Evaluation, Analytics & LLM Forwarding
- **Token Reduction Rate (TRR)** and per-stage token breakdown
- **Stage-by-stage latency profiling** (`extraction`, `compression`, `assembly`, `evaluation`, `llm_inference`, `total`)
- **BERTScore F1** (cached thread-safe `BERTScorer` with `facebook/bart-large-mnli`)
- **ROUGE-1, ROUGE-2, and ROUGE-L F1** (pure-Python implementation)
- **Compression ratio sensitivity analysis** (`POST /api/v1/sensitivity`) across `20%–80%` targets
- **Persistent SQLite History & Analytics** (`backend/data/tokenflow.db`)
- **Model-agnostic LLM Interface** supporting **Gemini**, **OpenAI**, and **Anthropic Claude** (API keys read from `.env` or per-request, never logged or stored)

---

## Architecture

```text
                             UPLOAD
          (.txt / .docx / .pdf / .png / .jpg / .tiff)
                               │
                               ▼
                       INPUT EXTRACTION
      ┌────────────┬───────────┴──────────┬──────────────┐
      │            │                      │              │
     TXT         DOCX                    PDF           IMAGE
      │       (ZIP+XML,              (PyMuPDF,     (ImageProcessor)
      │        tables)            tables + EasyOCR     ┌─┴─┬────┬───────┐
      │                           + Pix2Tex math)      │   │    │       │
      │                                             Printed│  Math    Photo
      │                                             EasyOCR│ Pix2Tex Florence-2
      │                                                 Handwritten
      │                                                   TrOCR
      └────────────┴──────────────────────┴──────────────┘
                               │
                               ▼
                  SECTION SELECTOR (optional)
                               │
                               ▼
              PROTECTED BLOCKS ($$LaTeX$$, Mermaid)
                               │
                               ▼
                 SEMANTIC OPTIMIZATION PIPELINE
   Normalize → Phrase Compaction → Negation-Safe Stopword Removal
     → TF-IDF Deduplication → Importance Ranking → Budget Selection
     → Optional BART Abstractive Refinement
                               │
                               ▼
                    PROMPT ASSEMBLY + TIKTOKEN
                               │
          ┌────────────────────┼────────────────────┐
          ▼                    ▼                    ▼
  EVALUATION SUITE      SQLITE HISTORY      LLM INTERFACE
(BERTScore + ROUGE-   & ANALYTICS STORE   (Gemini / OpenAI /
 1/2/L + Latency +    (tokenflow.db)       Anthropic Claude)
 Sensitivity Sweep)
```

---

## API Endpoints (`/api/v1`)

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service health check |
| `POST` | `/api/v1/optimize` | Upload & optimize file (`query`, `target_reduction`, `evaluate`, `use_abstractive`, optional `llm_provider`/`llm_model`/`llm_api_key`) |
| `POST` | `/api/v1/sensitivity` | Sweep compression targets (`20%–80%`) returning TRR vs. ROUGE-1/2/L tradeoff |
| `GET` | `/api/v1/history` | List recent runs from SQLite |
| `GET` | `/api/v1/history/{run_id}` | Retrieve full stored result JSON for a run |
| `DELETE` | `/api/v1/history` | Clear stored history |
| `GET` | `/api/v1/analytics` | Aggregate runs, tokens saved, average TRR, average BERTScore/ROUGE-L, counts by modality |
| `GET` | `/api/v1/llm/providers` | List supported LLM providers and whether their `.env` API key is configured |
| `POST` | `/api/v1/llm/query` | Send an optimized prompt to Gemini, OpenAI, or Claude |

---

## Running Locally

### Backend (FastAPI)
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Background warm-up loads EasyOCR then TrOCR without blocking server startup (set `WARM_UP_MODELS=false` in `.env` to disable).
- Optional `.env` variables:
  - `HANDWRITING_MODEL` (default `microsoft/trocr-large-handwritten`; falls back to `microsoft/trocr-base-handwritten` via safetensors)
  - `BART_MODEL` (default `sshleifer/distilbart-cnn-12-6`)
  - `CAPTION_NUM_BEAMS` (default `1`), `CAPTION_MAX_NEW_TOKENS` (default `200`)
  - `OCR_RECOGNITION_BATCH_SIZE` (default `16`), `HANDWRITING_GPU_BATCH_SIZE` (default `8`)
  - `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`
  - `MAX_UPLOAD_MB` (default `10`), `TOKENFLOW_DB_PATH` (default `backend/data/tokenflow.db`)

### Frontend (React + Vite)
```powershell
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

- Web UI: `http://127.0.0.1:5173/`
- API Docs: `http://127.0.0.1:8000/docs`

---

## Current Notes & Design Trade-offs

- **Florence-2-base vs. YOLOv8 + Qwen2-VL:** TokenFlow uses `microsoft/Florence-2-base` for visual scene captioning because it runs reliably and quickly (`~1.5s` warm) on consumer 6 GB GPUs (RTX 3060 Laptop) without requiring 4-bit BitsAndBytes quantization overhead.
- **Heuristic image classifier:** Avoids shipping/maintaining a separate CNN classifier while accurately separating blank pages, plain documents, colorful photos, and handwriting candidates.
- **Pix2Tex accuracy:** Best on LaTeX/textbook-typeset equations; plain sans-serif or noisy handwriting may require post-editing.
- **Safetensors loading:** TrOCR explicitly loads `.safetensors` weights (including local HF cache snapshot scanning) to remain secure and compatible with `torch 2.5.1` (`CVE-2025-32434`).
