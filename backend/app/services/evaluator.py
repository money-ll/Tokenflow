"""
Evaluation service for computing quality metrics on optimized text.
Uses cached BERTScore scoring with NLI model backbones plus pure-Python
ROUGE-1, ROUGE-2, and ROUGE-L F1 to measure semantic and lexical fidelity.
"""

from collections import Counter
import os
import re
import threading
from typing import Any, Dict, Optional

_ROUGE_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DISPLAY_EQ_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_EQUATION_LINE_RE = re.compile(r"(?m)^\s*Equation:\s*.+$")
_EQ_WRAPPER_RE = re.compile(r"(?m)^\s*Equation:\s*|\$\$")
_WHITESPACE_RE = re.compile(r"\s+")
_LCS_MAX_TOKENS = 2000


def _strip_equations(text: str) -> str:
    if not text:
        return ""
    cleaned = _DISPLAY_EQ_RE.sub(" ", text)
    cleaned = _EQUATION_LINE_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _prepare_eval_pair(original_text: str, optimized_text: str) -> tuple[str, str]:
    """
    Strip verbatim preserved equations before scoring prose quality so
    BERTScore and ROUGE reflect compression fidelity rather than copied LaTeX.
    Falls back to unwrapped equation text when the input contains only equations.
    """
    orig_prose = _strip_equations(original_text)
    opt_prose = _strip_equations(optimized_text)
    if orig_prose and opt_prose:
        return orig_prose, opt_prose
    orig_unwrapped = _WHITESPACE_RE.sub(" ", _EQ_WRAPPER_RE.sub(" ", original_text or "")).strip()
    opt_unwrapped = _WHITESPACE_RE.sub(" ", _EQ_WRAPPER_RE.sub(" ", optimized_text or "")).strip()
    return orig_unwrapped, opt_unwrapped


def _ngrams(tokens: list[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _counter_f1(ref_counts: Counter, cand_counts: Counter) -> float:
    if not ref_counts or not cand_counts:
        return 0.0
    overlap = sum((ref_counts & cand_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(cand_counts.values())
    recall = overlap / sum(ref_counts.values())
    return (2.0 * precision * recall) / (precision + recall)


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    if len(a) > _LCS_MAX_TOKENS:
        a = a[:_LCS_MAX_TOKENS]
    if len(b) > _LCS_MAX_TOKENS:
        b = b[:_LCS_MAX_TOKENS]
    # Use the shorter sequence as the rolling row to minimize memory.
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


class TextEvaluator:
    """
    Evaluates the semantic and lexical similarity of optimized text against the
    original text using cached BERTScorer and ROUGE-1/2/L.
    """

    def __init__(self):
        # BART-Large MNLI handles compressed/edited text evaluation better than standard DistilBERT
        self.default_model = "facebook/bart-large-mnli"
        self._device: Optional[str] = None
        self._scorers: Dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    def _has_baseline(self, bert_score_module, model_type: str, lang: str = "en") -> bool:
        baseline_path = os.path.join(
            os.path.dirname(bert_score_module.__file__),
            "rescale_baseline",
            lang,
            f"{model_type}.tsv",
        )
        return os.path.isfile(baseline_path)

    def _ensure_scorer(self, model_type: str):
        cached = self._scorers.get(model_type)
        if cached is not None:
            return cached

        with self._lock:
            cached = self._scorers.get(model_type)
            if cached is not None:
                return cached

            import bert_score

            # Only request baseline rescaling when the TSV actually ships with
            # bert_score; otherwise bert_score emits a missing-baseline warning
            # on every call and falls back to raw scores anyway.
            use_baseline = self._has_baseline(bert_score, model_type, lang="en")
            scorer = bert_score.BERTScorer(
                model_type=model_type,
                device=self.device,
                lang="en",
                rescale_with_baseline=use_baseline,
            )
            self._scorers[model_type] = scorer
            return scorer

    def compute_rouge(
        self,
        original_text: str,
        optimized_text: str,
    ) -> dict:
        """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores in pure Python."""
        if not original_text or not optimized_text:
            return {"rouge1_f1": 0.0, "rouge2_f1": 0.0, "rougeL_f1": 0.0}

        orig_eval, opt_eval = _prepare_eval_pair(original_text, optimized_text)
        ref_tokens = _ROUGE_TOKEN_RE.findall(orig_eval.lower())
        cand_tokens = _ROUGE_TOKEN_RE.findall(opt_eval.lower())
        if not ref_tokens or not cand_tokens:
            return {"rouge1_f1": 0.0, "rouge2_f1": 0.0, "rougeL_f1": 0.0}

        r1 = _counter_f1(Counter(ref_tokens), Counter(cand_tokens))
        r2 = _counter_f1(_ngrams(ref_tokens, 2), _ngrams(cand_tokens, 2))

        ref_lcs = ref_tokens[:_LCS_MAX_TOKENS]
        cand_lcs = cand_tokens[:_LCS_MAX_TOKENS]
        lcs = _lcs_length(ref_lcs, cand_lcs)
        if lcs == 0:
            rl = 0.0
        else:
            p = lcs / len(cand_lcs)
            r = lcs / len(ref_lcs)
            rl = (2.0 * p * r) / (p + r)

        return {
            "rouge1_f1": round(r1, 4),
            "rouge2_f1": round(r2, 4),
            "rougeL_f1": round(rl, 4),
        }

    def compute_bertscore_f1(
        self,
        original_text: str,
        optimized_text: str,
        model_type: Optional[str] = None,
    ) -> dict:
        """
        Compute BERTScore F1 between original and optimized text.
        """
        if not original_text or not optimized_text:
            return {
                "error": "Both original and optimized text are required",
                "f1": 0.0,
            }

        orig_eval, opt_eval = _prepare_eval_pair(original_text, optimized_text)
        if not orig_eval or not opt_eval:
            return {
                "error": "Both original and optimized text are required",
                "f1": 0.0,
            }

        model = model_type or self.default_model

        try:
            scorer = self._ensure_scorer(model)
            _, _, f1 = scorer.score(
                [opt_eval],   # candidate (what we generated)
                [orig_eval],  # reference (ground truth)
                verbose=False,
            )

            rescaled_f1 = max(0.0, min(1.0, f1.item()))

            return {
                "f1": round(rescaled_f1, 4),
                "model_used": model,
                "device": self.device,
            }

        except Exception as e:
            return {
                "error": f"BERTScore computation failed: {str(e)}",
                "f1": 0.0,
            }

    def evaluate_optimization(
        self,
        original_text: str,
        optimized_text: str,
        token_reduction_rate: float,
        include_bertscore: bool = True,
    ) -> dict:
        """
        Evaluate optimization quality via ROUGE-1/2/L and optionally BERTScore F1.
        """
        rouge = self.compute_rouge(original_text, optimized_text)

        result = {
            "bertscore_f1": None,
            "rouge1_f1": rouge["rouge1_f1"],
            "rouge2_f1": rouge["rouge2_f1"],
            "rougeL_f1": rouge["rougeL_f1"],
            "error": None,
            "token_reduction_rate": token_reduction_rate,
        }

        if include_bertscore:
            bertscore = self.compute_bertscore_f1(original_text, optimized_text)
            result["bertscore_f1"] = bertscore["f1"]
            result["error"] = bertscore.get("error")

        return result


# Global evaluator instance
evaluator = TextEvaluator()