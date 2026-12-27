"""
Model-agnostic LLM Interface Module for TokenFlow (Chapter 5.7).

Supports Gemini, OpenAI, and Anthropic Claude via standard REST APIs using
`requests` (no provider SDK lock-in). API keys are read from environment
variables or passed per-request and are never logged or persisted.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Any, Dict, List, Optional

import requests

from app.services.evaluator import evaluator
from app.services.tokenizer import TokenCounter


_PROVIDERS: Dict[str, Dict[str, str]] = {
    "gemini": {
        "name": "Google Gemini",
        "env_var": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-3.5-flash-lite",
    },
    "openai": {
        "name": "OpenAI",
        "env_var": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "default_model": "gpt-4o-mini",
    },
    "anthropic": {
        "name": "Anthropic Claude",
        "env_var": "ANTHROPIC_API_KEY",
        "model_env": "ANTHROPIC_MODEL",
        "default_model": "claude-3-5-sonnet-latest",
    },
}


def _resolve_default_model(meta: Dict[str, str]) -> str:
    return os.environ.get(meta["model_env"], "").strip() or meta["default_model"]


def _price_per_1m_input(provider_id: str, model: str) -> float:
    pid = (provider_id or "").strip().lower()
    if pid == "gemini":
        return 0.15
    if pid == "openai":
        return 0.15 if "mini" in (model or "").lower() else 2.50
    if pid == "anthropic":
        return 3.00
    return 1.00


class LLMClient:
    def list_providers(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": provider_id,
                "name": meta["name"],
                "default_model": _resolve_default_model(meta),
                "configured": bool(os.environ.get(meta["env_var"], "").strip()),
            }
            for provider_id, meta in _PROVIDERS.items()
        ]

    def query(
        self,
        prompt: str,
        provider: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
    ) -> Dict[str, Any]:
        provider_id = (provider or "").strip().lower()
        if provider_id not in _PROVIDERS:
            return {
                "provider": provider_id,
                "model": model or "",
                "content": "",
                "latency_ms": 0.0,
                "usage": None,
                "error": f"Unsupported provider '{provider}'. Choose gemini, openai, or anthropic.",
            }

        meta = _PROVIDERS[provider_id]
        chosen_model = (model or "").strip() or _resolve_default_model(meta)
        resolved_key = (api_key or "").strip() or os.environ.get(meta["env_var"], "").strip()

        if not resolved_key:
            return {
                "provider": provider_id,
                "model": chosen_model,
                "content": "",
                "latency_ms": 0.0,
                "usage": None,
                "error": f"Missing API key for {meta['name']}. Set {meta['env_var']} in .env or enter a key.",
            }

        if not (prompt or "").strip():
            return {
                "provider": provider_id,
                "model": chosen_model,
                "content": "",
                "latency_ms": 0.0,
                "usage": None,
                "error": "Prompt is empty.",
            }

        t0 = time.perf_counter()
        try:
            if provider_id == "gemini":
                content, usage = self._call_gemini(prompt, chosen_model, resolved_key, timeout)
            elif provider_id == "openai":
                content, usage = self._call_openai(prompt, chosen_model, resolved_key, timeout)
            else:
                content, usage = self._call_anthropic(prompt, chosen_model, resolved_key, timeout)

            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "provider": provider_id,
                "model": chosen_model,
                "content": content,
                "latency_ms": elapsed_ms,
                "usage": usage,
                "error": None,
            }
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            return {
                "provider": provider_id,
                "model": chosen_model,
                "content": "",
                "latency_ms": elapsed_ms,
                "usage": None,
                "error": f"{meta['name']} request failed: {exc}",
            }

    @staticmethod
    def _call_gemini(prompt: str, model: str, api_key: str, timeout: int):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        resp = requests.post(
            url,
            params={"key": api_key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=timeout,
        )
        data = resp.json()
        if not resp.ok:
            msg = (data.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
            raise RuntimeError(msg)

        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "".join(p.get("text", "") for p in parts).strip()
        usage_raw = data.get("usageMetadata") or {}
        usage = {
            "input_tokens": usage_raw.get("promptTokenCount"),
            "output_tokens": usage_raw.get("candidatesTokenCount"),
            "total_tokens": usage_raw.get("totalTokenCount"),
        }
        return text, usage

    @staticmethod
    def _call_openai(prompt: str, model: str, api_key: str, timeout: int):
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout,
        )
        data = resp.json()
        if not resp.ok:
            msg = (data.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
            raise RuntimeError(msg)

        choices = data.get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        usage_raw = data.get("usage") or {}
        usage = {
            "input_tokens": usage_raw.get("prompt_tokens"),
            "output_tokens": usage_raw.get("completion_tokens"),
            "total_tokens": usage_raw.get("total_tokens"),
        }
        return text, usage

    @staticmethod
    def _call_anthropic(prompt: str, model: str, api_key: str, timeout: int):
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout,
        )
        data = resp.json()
        if not resp.ok:
            msg = (data.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
            raise RuntimeError(msg)

        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        usage_raw = data.get("usage") or {}
        in_tok = usage_raw.get("input_tokens")
        out_tok = usage_raw.get("output_tokens")
        usage = {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": (in_tok + out_tok) if in_tok is not None and out_tok is not None else None,
        }
        return text, usage

    def compare(
        self,
        original_text: str,
        optimized_text: str,
        query: str = "",
        provider: str = "gemini",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        include_bertscore: bool = True,
    ) -> Dict[str, Any]:
        orig = (original_text or "").strip()
        opt = (optimized_text or "").strip()
        if not orig or not opt:
            raise ValueError("Both original_text and optimized_text are required.")

        provider_id = (provider or "").strip().lower()
        meta = _PROVIDERS.get(provider_id)
        chosen_model = (
            (model or "").strip()
            or (_resolve_default_model(meta) if meta else "")
        )

        effective_query = (
            (query or "").strip()
            or "Summarize the key points, findings, and important technical details clearly and concisely."
        )
        raw_prompt = f"TASK: {effective_query}\nCONTEXT: {orig}"
        opt_prompt = f"TASK: {effective_query}\nCONTEXT: {opt}"

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_raw = pool.submit(self.query, raw_prompt, provider_id, model, api_key)
            f_opt = pool.submit(self.query, opt_prompt, provider_id, model, api_key)
            raw_resp = f_raw.result()
            opt_resp = f_opt.result()

        counter = TokenCounter()
        raw_usage_in = (raw_resp.get("usage") or {}).get("input_tokens")
        opt_usage_in = (opt_resp.get("usage") or {}).get("input_tokens")
        raw_in = int(raw_usage_in) if isinstance(raw_usage_in, int) and raw_usage_in > 0 else counter.count(raw_prompt)
        opt_in = int(opt_usage_in) if isinstance(opt_usage_in, int) and opt_usage_in > 0 else counter.count(opt_prompt)

        tokens_saved = max(0, raw_in - opt_in)
        trr = round(((raw_in - opt_in) / raw_in) * 100.0, 2) if raw_in > 0 else 0.0

        raw_lat = float(raw_resp.get("latency_ms") or 0.0)
        opt_lat = float(opt_resp.get("latency_ms") or 0.0)
        latency_saved_ms = round(raw_lat - opt_lat, 1)

        cost_saved = round(
            (tokens_saved * 1000.0 / 1_000_000.0)
            * _price_per_1m_input(provider_id, chosen_model),
            4,
        )

        raw_content = (raw_resp.get("content") or "").strip()
        opt_content = (opt_resp.get("content") or "").strip()
        if raw_content and opt_content:
            ev = evaluator.evaluate_optimization(
                raw_content,
                opt_content,
                trr,
                include_bertscore=include_bertscore,
            )
            ans_bert = ev.get("bertscore_f1")
            ans_r1 = float(ev.get("rouge1_f1") or 0.0)
            ans_r2 = float(ev.get("rouge2_f1") or 0.0)
            ans_rl = float(ev.get("rougeL_f1") or 0.0)
            eval_err = ev.get("error")
        else:
            ans_bert = None
            ans_r1 = 0.0
            ans_r2 = 0.0
            ans_rl = 0.0
            eval_err = (
                raw_resp.get("error")
                or opt_resp.get("error")
                or "Both LLM responses must succeed to compute answer quality metrics."
            )

        return {
            "provider": provider_id,
            "model": opt_resp.get("model") or raw_resp.get("model") or chosen_model,
            "query_used": effective_query,
            "raw_response": raw_resp,
            "optimized_response": opt_resp,
            "summary": {
                "raw_input_tokens": raw_in,
                "optimized_input_tokens": opt_in,
                "tokens_saved": tokens_saved,
                "token_reduction_rate": trr,
                "raw_latency_ms": round(raw_lat, 1),
                "optimized_latency_ms": round(opt_lat, 1),
                "latency_saved_ms": latency_saved_ms,
                "answer_bertscore_f1": ans_bert,
                "answer_rouge1_f1": ans_r1,
                "answer_rouge2_f1": ans_r2,
                "answer_rougeL_f1": ans_rl,
                "evaluation_error": eval_err,
                "estimated_cost_saved_per_1k_usd": cost_saved,
            },
        }


llm_client = LLMClient()
