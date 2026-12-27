import io
import os
import logging
import threading
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

# Load repository-root .env before importing routes/services because
# HandwritingRecognizer.MODEL_NAME reads os.environ at import time.
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
if _ENV_PATH.is_file():
    _raw_env = _ENV_PATH.read_bytes()
    if _raw_env.startswith((b"\xff\xfe", b"\xfe\xff")):
        _env_text = _raw_env.decode("utf-16")
    else:
        _env_text = _raw_env.decode("utf-8-sig")
    load_dotenv(stream=io.StringIO(_env_text), override=False)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router, pipeline

logger = logging.getLogger("uvicorn")

# Harmless: EasyOCR always requests pin_memory=True on its internal
# DataLoader regardless of whether a GPU is present. On CPU-only machines
# it's a no-op, so silence just this specific noisy warning.
warnings.filterwarnings(
    "ignore",
    message=".*pin_memory.*no accelerator is found.*",
    category=UserWarning,
)


def _run_warmup():
    extractor = pipeline.extractor
    logger.info("Warming up printed-text OCR model in background...")
    try:
        extractor._printed_ocr._ensure_loaded()
        logger.info("Printed-text OCR model ready.")
    except Exception as exc:
        logger.warning(f"Printed-text OCR warm-up skipped: {exc}")

    logger.info("Warming up handwriting model in background...")
    try:
        extractor._handwriting.warmup()
        logger.info("Handwriting model ready.")
    except Exception as exc:
        logger.warning(f"Handwriting model warm-up skipped: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Start warming up the heavy OCR/handwriting models on a background thread
    so the API accepts requests immediately (<1s) for TXT/typed-PDF traffic.
    Existing thread-safety locks prevent double-loading if a request arrives
    mid-warmup. Set WARM_UP_MODELS=false to skip warm-up entirely.
    """
    if os.environ.get("WARM_UP_MODELS", "true").lower() == "false":
        logger.info("Skipping model warm-up (WARM_UP_MODELS=false)")
    else:
        threading.Thread(
            target=_run_warmup,
            name="tokenflow-warmup",
            daemon=True,
        ).start()

    yield


app = FastAPI(
    title="TokenFlow API",
    version="1.0.0",
    description="Semantic-aware multimodal token optimization middleware.",
    lifespan=lifespan,
)

_DEFAULT_CORS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"
_cors_raw = os.environ.get("CORS_ALLOW_ORIGINS", _DEFAULT_CORS).strip()
_cors_origins = ["*"] if _cors_raw == "*" else [o.strip() for o in _cors_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")

@app.get("/")
def root():
    return {"name": "TokenFlow", "status": "running", "docs": "/docs"}
