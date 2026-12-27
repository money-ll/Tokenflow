"""
Optional lazy-loaded BART abstractive summarization service for TokenFlow.

Runs only when a caller explicitly requests `use_abstractive=True`. Never
loaded during FastAPI startup so baseline latency and VRAM remain minimal.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Optional, Tuple

from app.services.optimizer import (
    SemanticOptimizer,
    _FACT_ALPHA_WORD_RE,
    _FACT_NEGATION_WORDS,
    _extract_num_unit_pairs,
    _extract_polarities,
)
from app.services.tokenizer import TokenCounter

logger = logging.getLogger(__name__)
_PLACEHOLDER_SPLIT_RE = re.compile(r"(TFPROTECTEDSTART\s*\d+\s*TFPROTECTEDEND\.?)")
_PROTECTED_SPAN_RE = re.compile(
    r"(\$\$.*?\$\$|\$[^$\n]+\$|`[^`\n]+`|https?://\S+|TFPROTECTEDSTART\s*\d+\s*TFPROTECTEDEND\.?)",
    re.DOTALL,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"`$])")


class AbstractiveSummarizer:
    DEFAULT_MODEL = "sshleifer/distilbart-cnn-12-6"
    MAX_INPUT_TOKENS = 900  # Safe margin below BART's 1024-token positional limit.
    MIN_INPUT_TOKENS = 36
    CHUNK_WORD_LIMIT = 750  # Legacy alias retained for backward compatibility.

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.environ.get("BART_MODEL", self.DEFAULT_MODEL)
        self._tokenizer = None
        self._model = None
        self._device: Optional[str] = None
        self._dtype = None
        self._loaded = False
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._fallback_counter = TokenCounter()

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

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            try:
                ids = self._tokenizer.encode(text, add_special_tokens=False)
                return len(ids)
            except Exception:
                pass
        return self._fallback_counter.count(text)

    @staticmethod
    def _split_sentences_preserve_spans(paragraph: str) -> list[str]:
        """Split a paragraph into sentences without breaking math, URLs, code, or placeholders."""
        if not paragraph.strip():
            return []
        # Mask protected spans during sentence splitting so periods inside URLs,
        # math, or code never trigger bogus splits.
        spans: list[str] = []

        def _mask(match):
            idx = len(spans)
            spans.append(match.group(0))
            return f"__TFSPAN{idx}__"

        masked = _PROTECTED_SPAN_RE.sub(_mask, paragraph.strip())
        parts = [p.strip() for p in _SENT_SPLIT_RE.split(masked) if p.strip()]
        restored: list[str] = []
        for part in parts:
            for idx, orig in enumerate(spans):
                part = part.replace(f"__TFSPAN{idx}__", orig)
            restored.append(part)
        return restored

    def _split_oversized_sentence(self, sentence: str, max_tokens: int) -> list[str]:
        """Split a single sentence exceeding `max_tokens` while keeping protected spans intact."""
        tokens = _PROTECTED_SPAN_RE.split(sentence)
        atoms: list[str] = []
        for idx, tok in enumerate(tokens):
            if not tok:
                continue
            if idx % 2 == 1:
                # Protected span: keep intact as one atomic piece.
                atoms.append(tok)
            else:
                atoms.extend(w for w in tok.split() if w)

        pieces: list[str] = []
        cur: list[str] = []
        for atom in atoms:
            candidate = (" ".join(cur) + " " + atom).strip() if cur else atom
            if cur and self._count_tokens(candidate) > max_tokens:
                pieces.append(" ".join(cur).strip())
                cur = [atom]
            else:
                cur.append(atom)
        if cur:
            pieces.append(" ".join(cur).strip())
        return pieces

    def chunk_text(self, text: str, max_tokens: Optional[int] = None) -> list[str]:
        """
        Sentence- and paragraph-aware chunker bounded by tokenizer count.

        Keeps paragraphs intact when possible, never splits inside math/URLs/
        inline code/protected placeholders, and safely splits single sentences
        that exceed `max_tokens`.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        limit = max(32, min(1000, int(max_tokens or self.MAX_INPUT_TOKENS)))
        if self._count_tokens(cleaned) <= limit:
            return [cleaned]

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
        chunks: list[str] = []
        cur_units: list[str] = []

        def _flush():
            if cur_units:
                chunks.append("\n\n".join(cur_units).strip())
                cur_units.clear()

        for para in paragraphs:
            if self._count_tokens(para) <= limit:
                cand = ("\n\n".join(cur_units + [para])).strip() if cur_units else para
                if cur_units and self._count_tokens(cand) > limit:
                    _flush()
                cur_units.append(para)
                continue

            _flush()
            sentences = self._split_sentences_preserve_spans(para)
            sent_buf: list[str] = []
            for sent in sentences:
                sent_tok = self._count_tokens(sent)
                if sent_tok > limit:
                    if sent_buf:
                        chunks.append(" ".join(sent_buf).strip())
                        sent_buf.clear()
                    chunks.extend(self._split_oversized_sentence(sent, limit))
                    continue
                cand = " ".join(sent_buf + [sent]).strip() if sent_buf else sent
                if sent_buf and self._count_tokens(cand) > limit:
                    chunks.append(" ".join(sent_buf).strip())
                    sent_buf = [sent]
                else:
                    sent_buf.append(sent)
            if sent_buf:
                chunks.append(" ".join(sent_buf).strip())

        _flush()
        return [c for c in chunks if c]

    @classmethod
    def _chunk_text(cls, text: str) -> list[str]:
        """Backward-compatible wrapper around sentence/paragraph chunking."""
        return cls().chunk_text(text)

    @staticmethod
    def _prioritize_chunk_for_query(chunk: str, query: str) -> str:
        """
        Move query-relevant sentences (plus adjacent supporting explanation)
        ahead in a chunk so BART's lead bias favors query-relevant facts
        without fabricating unsupported content.
        """
        if not query or not query.strip():
            return chunk
        helper = SemanticOptimizer(enable_cache=False)
        q_info = helper.parse_query(query)
        if not q_info["is_specific"]:
            return chunk

        sentences = AbstractiveSummarizer._split_sentences_preserve_spans(chunk)
        if len(sentences) <= 2:
            return chunk

        rels = helper.compute_query_relevance(sentences, q_info)
        if max(rels, default=0.0) <= 0.0:
            return chunk

        relevant_idxs = {i for i, r in enumerate(rels) if r >= 0.25}
        if not relevant_idxs:
            top_i = max(range(len(sentences)), key=lambda i: rels[i])
            relevant_idxs = {top_i}

        # Keep immediately following supporting explanation sentence attached.
        priority_set = set(relevant_idxs)
        for idx in list(relevant_idxs):
            if idx + 1 < len(sentences):
                priority_set.add(idx + 1)

        head = [sentences[i] for i in sorted(priority_set)]
        tail = [sentences[i] for i in range(len(sentences)) if i not in priority_set]
        return " ".join(head + tail).strip()

    @staticmethod
    def validate_summary_facts(source_chunk: str, summary_chunk: str) -> tuple[bool, list[str]]:
        """
        Validate that an abstractive summary did not corrupt protected content,
        hallucinate numbers, flip negation polarity, or introduce contradictory
        directional/restriction terms.
        """
        reasons: list[str] = []
        src = source_chunk or ""
        summ = summary_chunk or ""

        # 1. Protected placeholders and display math must survive verbatim.
        src_ph = _PLACEHOLDER_SPLIT_RE.findall(src)
        for ph in src_ph:
            if ph.rstrip(".") not in summ:
                reasons.append("missing_protected_placeholder")
                break

        src_math = re.findall(r"\$\$.*?\$\$", src, re.DOTALL)
        for eq in src_math:
            if eq not in summ:
                reasons.append("missing_math_block")
                break

        # 2. No hallucinated numbers/percentages/units absent from source.
        src_nums = set(_extract_num_unit_pairs(src).keys())
        summ_nums = set(_extract_num_unit_pairs(summ).keys())
        src_bare = {n for n, _ in src_nums}
        hallucinated = [
            f"{n}{u}"
            for n, u in summ_nums
            if (n, u) not in src_nums and not (u == "" and n in src_bare)
        ]
        if hallucinated:
            reasons.append(f"hallucinated_numbers:{','.join(sorted(hallucinated)[:5])}")

        # 3. Negation polarity must not flip completely.
        src_alpha = _FACT_ALPHA_WORD_RE.findall(src.lower())
        summ_alpha = _FACT_ALPHA_WORD_RE.findall(summ.lower())
        src_neg = sum(1 for w in src_alpha if w in _FACT_NEGATION_WORDS)
        summ_neg = sum(1 for w in summ_alpha if w in _FACT_NEGATION_WORDS)
        if src_neg > 0 and summ_neg == 0:
            reasons.append("dropped_negation")
        elif src_neg == 0 and summ_neg > 0:
            reasons.append("introduced_negation")

        # 4. Opposing directional/restriction terms must not flip sides.
        src_pol = _extract_polarities(src_alpha)
        summ_pol = _extract_polarities(summ_alpha)
        for label in ("trend", "quality", "requirement", "order"):
            if label in src_pol and label in summ_pol and len(src_pol[label]) == 1 and len(summ_pol[label]) == 1:
                if src_pol[label] != summ_pol[label]:
                    reasons.append(f"polarity_flip:{label}")

        return (len(reasons) == 0), reasons

    def summarize(
        self,
        text: str,
        target_reduction: float = 0.45,
        query: str = "",
    ) -> Tuple[str, bool, Optional[str]]:
        """
        Refine extractive text into smoother prose using BART.

        Returns (output_text, applied_bool, error_or_none). Never raises so the
        main optimization pipeline always returns a valid result.
        """
        cleaned = (text or "").strip()
        if self._count_tokens(cleaned) < self.MIN_INPUT_TOKENS:
            return cleaned, False, None

        # Keep protected placeholders (equations, diagrams, tables, algorithms)
        # completely untouched by splitting around them and summarizing only prose.
        if _PLACEHOLDER_SPLIT_RE.search(cleaned):
            parts = _PLACEHOLDER_SPLIT_RE.split(cleaned)
            out_parts: list[str] = []
            any_applied = False
            last_error: Optional[str] = None
            for part in parts:
                if not part or not part.strip():
                    continue
                if _PLACEHOLDER_SPLIT_RE.fullmatch(part.strip()):
                    out_parts.append(part.strip())
                    continue
                seg = part.strip()
                if self._count_tokens(seg) < self.MIN_INPUT_TOKENS:
                    out_parts.append(seg)
                    continue
                sub_out, applied, err = (
                    self._summarize_prose(seg, target_reduction, query=query)
                    if query
                    else self._summarize_prose(seg, target_reduction)
                )
                out_parts.append(sub_out)
                if applied:
                    any_applied = True
                if err:
                    last_error = err
            joined = "\n\n".join(p for p in out_parts if p).strip()
            return joined, any_applied, last_error

        return self._summarize_prose(cleaned, target_reduction=target_reduction, query=query)

    def _summarize_prose(
        self,
        cleaned: str,
        target_reduction: float = 0.45,
        query: str = "",
    ) -> Tuple[str, bool, Optional[str]]:
        try:
            self._ensure_loaded()
            import torch

            chunks = self.chunk_text(cleaned, max_tokens=self.MAX_INPUT_TOKENS)
            summaries: list[str] = []
            any_generated = False

            for chunk in chunks:
                prioritized = self._prioritize_chunk_for_query(chunk, query)
                inputs = self._tokenizer(
                    prioritized,
                    return_tensors="pt",
                    truncation=True,
                    max_length=1024,
                )
                input_ids = inputs["input_ids"]
                input_len = int(input_ids.shape[1]) if hasattr(input_ids, "shape") else len(input_ids[0])
                if input_len < self.MIN_INPUT_TOKENS:
                    summaries.append(chunk)
                    continue

                ratio = max(0.30, min(0.75, 1.0 - float(target_reduction) * 0.45))
                max_new = max(36, min(256, int(round(input_len * ratio))))
                max_new = min(max_new, max(16, input_len - 4))
                min_new = max(12, min(max_new - 8, int(round(max_new * 0.40))))

                model_inputs = {
                    k: v.to(self._device) if hasattr(v, "to") and self._device else v
                    for k, v in inputs.items()
                }
                with self._infer_lock:
                    with torch.inference_mode():
                        output_ids = self._model.generate(
                            **model_inputs,
                            max_new_tokens=max_new,
                            min_new_tokens=min_new,
                            num_beams=2,
                            do_sample=False,
                            length_penalty=1.0,
                            no_repeat_ngram_size=3,
                            early_stopping=True,
                        )
                decoded = self._tokenizer.decode(
                    output_ids[0],
                    skip_special_tokens=True,
                ).strip()
                if not decoded:
                    summaries.append(chunk)
                    continue

                is_valid, reasons = self.validate_summary_facts(chunk, decoded)
                if not is_valid:
                    logger.warning(
                        "BART chunk rejected for factual safety (%s); keeping source chunk.",
                        "; ".join(reasons),
                    )
                    summaries.append(chunk)
                else:
                    summaries.append(decoded)
                    any_generated = True

            return "\n\n".join(summaries).strip(), any_generated, None
        except Exception as exc:
            logger.warning("Abstractive summarization skipped: %s", exc)
            return cleaned, False, str(exc)


abstractive_summarizer = AbstractiveSummarizer()
