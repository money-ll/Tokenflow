"""
Optional lazy-loaded BART abstractive summarization service for TokenFlow.

Runs only when a caller explicitly requests `use_abstractive=True`. Never
loaded during FastAPI startup so baseline latency and VRAM remain minimal.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class AbstractiveSummarizer:
    DEFAULT_MODEL = "sshleifer/distilbart-cnn-12-6"
    CHUNK_WORD_LIMIT = 750

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.environ.get("BART_MODEL", self.DEFAULT_MODEL)
        self._tokenizer = None
        self._model = None
        self._device: Optional[str] = None
        self._dtype = None
        self._loaded = False
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return

            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._dtype = torch.float16 if self._device == "cuda" else torch.float32

            logger.info("Loading abstractive summarizer (%s) on %s...", self.model_name, self._device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            try:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    torch_dtype=self._dtype,
                    low_cpu_mem_usage=True,
                    use_safetensors=True,
                )
            except (OSError, ValueError):
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    torch_dtype=self._dtype,
                    low_cpu_mem_usage=True,
                )

            self._model.to(self._device)
            self._model.eval()
            self._loaded = True
            logger.info("Abstractive summarizer ready on %s.", self._device)

    @classmethod
    def _chunk_text(cls, text: str) -> list[str]:
        words = text.split()
        if len(words) <= cls.CHUNK_WORD_LIMIT:
            return [text.strip()]
        chunks: list[str] = []
        for i in range(0, len(words), cls.CHUNK_WORD_LIMIT):
            chunk = " ".join(words[i : i + cls.CHUNK_WORD_LIMIT]).strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    def summarize(self, text: str, target_reduction: float = 0.45) -> Tuple[str, bool, Optional[str]]:
        """
        Refine extractive text into smoother prose using BART.

        Returns (output_text, applied_bool, error_or_none). Never raises so the
        main optimization pipeline always returns a valid result.
        """
        cleaned = (text or "").strip()
        word_count = len(cleaned.split())
        if word_count < 40:
            return cleaned, False, None

        try:
            self._ensure_loaded()
            import torch

            chunks = self._chunk_text(cleaned)
            summaries: list[str] = []

            for chunk in chunks:
                inputs = self._tokenizer(
                    chunk,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1024,
                )
                input_len = int(inputs["input_ids"].shape[1])
                if input_len < 30:
                    summaries.append(chunk)
                    continue

                ratio = max(0.25, min(0.75, 1.0 - float(target_reduction) * 0.5))
                max_len = max(32, min(256, int(input_len * ratio)))
                min_len = max(12, min(max_len - 8, int(max_len * 0.4)))

                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                with torch.inference_mode():
                    output_ids = self._model.generate(
                        **inputs,
                        max_new_tokens=max_len,
                        min_new_tokens=min_len,
                        num_beams=2,
                        do_sample=False,
                        length_penalty=1.0,
                    )
                decoded = self._tokenizer.decode(
                    output_ids[0],
                    skip_special_tokens=True,
                ).strip()
                summaries.append(decoded or chunk)

            return " ".join(summaries).strip(), True, None
        except Exception as exc:
            logger.warning("Abstractive summarization skipped: %s", exc)
            return cleaned, False, str(exc)


abstractive_summarizer = AbstractiveSummarizer()
