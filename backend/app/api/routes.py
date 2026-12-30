import logging
import os
import re
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from app.models.schemas import (
    LLMCompareRequest,
    LLMCompareResult,
    LLMQueryRequest,
    LLMResponse,
    OptimizationResult,
    SensitivityAnalysisResult,
)
from app.services.pipeline import TokenFlowPipeline
from app.services.history import history_store
from app.services.llm_client import llm_client

logger = logging.getLogger(__name__)
router = APIRouter()
pipeline = TokenFlowPipeline()

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_QUERY_CHARS = int(os.environ.get("MAX_QUERY_CHARS", "10000"))
MAX_SYSTEM_PROMPT_CHARS = int(os.environ.get("MAX_SYSTEM_PROMPT_CHARS", "20000"))


def _sanitize_filename(filename: Optional[str]) -> str:
    if not filename:
        return ""
    cleaned = filename.replace("\x00", "").replace("\\", "/")
    base = Path(cleaned).name.strip()
    # Strip any residual path-traversal markers or control characters.
    base = re.sub(r"[\x00-\x1f\x7f]+", "", base)
    if base in ("", ".", ".."):
        return "upload"
    return base[:180]


def _validate_upload(filename: Optional[str], content: bytes) -> str:
    if not filename or not filename.strip():
        raise HTTPException(400, "A file is required.")
    safe_name = _sanitize_filename(filename)
    if len(content) == 0:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413,
            f"File exceeds the maximum allowed size of {MAX_UPLOAD_MB} MB.",
        )
    return safe_name


def _validate_budget_inputs(
    target_reduction: float,
    max_tokens: Optional[int],
    reserved_tokens: int,
    query: str,
    system_prompt: str,
) -> None:
    if target_reduction < 0 or target_reduction > 0.9:
        raise HTTPException(400, "target_reduction must be between 0 and 0.9.")
    if max_tokens is not None and max_tokens < 1:
        raise HTTPException(400, "max_tokens must be a positive integer.")
    if reserved_tokens < 0:
        raise HTTPException(400, "reserved_tokens must be a non-negative integer.")
    if len(query or "") > MAX_QUERY_CHARS:
        raise HTTPException(400, f"query exceeds maximum length of {MAX_QUERY_CHARS} characters.")
    if len(system_prompt or "") > MAX_SYSTEM_PROMPT_CHARS:
        raise HTTPException(
            400,
            f"system_prompt exceeds maximum length of {MAX_SYSTEM_PROMPT_CHARS} characters.",
        )


def _log_optimization_summary(result: dict, safe_name: str) -> None:
    metrics = result.get("metrics") or {}
    source = result.get("source") or {}
    budget = metrics.get("budget") or {}
    latency = metrics.get("latency_ms") or {}
    logger.info(
        "optimize_done file=%s type=%s orig_tok=%s opt_tok=%s trr=%s budget_ok=%s trimmed=%s tok=%s total_ms=%s",
        safe_name,
        source.get("source_type", "unknown"),
        metrics.get("original_tokens"),
        metrics.get("optimized_tokens"),
        metrics.get("token_reduction_rate"),
        budget.get("budget_achieved"),
        budget.get("trimmed_to_fit"),
        budget.get("tokenizer"),
        latency.get("total"),
    )


@router.get("/health")
def health():
    return {"status": "healthy", "service": "tokenflow"}


@router.post("/optimize", response_model=OptimizationResult)
async def optimize(
    file: UploadFile = File(...),
    query: str = Form(""),
    target_reduction: float = Form(0.45),
    evaluate: bool = Form(False),
    use_abstractive: bool = Form(False),
    max_tokens: Optional[int] = Form(None),
    reserved_tokens: int = Form(0),
    system_prompt: str = Form(""),
    tokenizer_name: Optional[str] = Form(None),
    skip_math_ocr: bool = Form(False),
    llm_provider: Optional[str] = Form(None),
    llm_model: Optional[str] = Form(None),
    llm_api_key: Optional[str] = Form(None),
):
    _validate_budget_inputs(target_reduction, max_tokens, reserved_tokens, query, system_prompt)

    content = await file.read()
    safe_name = _validate_upload(file.filename, content)

    try:
        result = await run_in_threadpool(
            pipeline.process,
            filename=safe_name,
            content=content,
            query=query,
            target_reduction=target_reduction,
            evaluate=evaluate,
            use_abstractive=use_abstractive,
            max_tokens=max_tokens,
            reserved_tokens=reserved_tokens,
            system_prompt=system_prompt,
            tokenizer_name=tokenizer_name,
            skip_math_ocr=skip_math_ocr,
        )

        if llm_provider and llm_provider.strip():
            llm_resp = await run_in_threadpool(
                llm_client.query,
                prompt=result["assembled_prompt"],
                provider=llm_provider,
                model=llm_model,
                api_key=llm_api_key,
            )
            result["llm_response"] = llm_resp
            latency = result["metrics"].get("latency_ms")
            if latency is not None:
                latency["llm_inference"] = llm_resp.get("latency_ms")
                latency["total"] = round(
                    float(latency.get("total", 0.0))
                    + float(llm_resp.get("latency_ms") or 0.0),
                    1,
                )

        # Note: API keys and document contents are never logged or stored in history_store.
        _log_optimization_summary(result, safe_name)
        history_store.add(result, query=query)
        return result
    except ValueError as exc:
        logger.warning("optimize_bad_request file=%s error=%s", safe_name, type(exc).__name__)
        raise HTTPException(400, str(exc))
    except Exception as exc:
        logger.exception("optimize_failed file=%s error_type=%s", safe_name, type(exc).__name__)
        raise HTTPException(500, f"Optimization failed: {exc}")


MAX_MULTI_FILES = 10
MAX_MULTI_TOTAL_BYTES = 25 * 1024 * 1024


@router.post("/optimize/multi", response_model=OptimizationResult)
async def optimize_multi(
    files: List[UploadFile] = File(...),
    query: str = Form(""),
    target_reduction: float = Form(0.45),
    evaluate: bool = Form(False),
    use_abstractive: bool = Form(False),
    max_tokens: Optional[int] = Form(None),
    reserved_tokens: int = Form(0),
    system_prompt: str = Form(""),
    tokenizer_name: Optional[str] = Form(None),
    skip_math_ocr: bool = Form(False),
    llm_provider: Optional[str] = Form(None),
    llm_model: Optional[str] = Form(None),
    llm_api_key: Optional[str] = Form(None),
):
    if not files:
        raise HTTPException(400, "At least one file is required.")
    if len(files) > MAX_MULTI_FILES:
        raise HTTPException(400, f"Maximum {MAX_MULTI_FILES} files per batch.")
    _validate_budget_inputs(target_reduction, max_tokens, reserved_tokens, query, system_prompt)

    payload = []
    total_bytes = 0
    for f in files:
        content = await f.read()
        safe_name = _validate_upload(f.filename, content)
        total_bytes += len(content)
        if total_bytes > MAX_MULTI_TOTAL_BYTES:
            raise HTTPException(413, "Combined upload size exceeds 25 MB.")
        payload.append((safe_name, content))

    try:
        result = await run_in_threadpool(
            pipeline.process_multi,
            files=payload,
            query=query,
            target_reduction=target_reduction,
            evaluate=evaluate,
            use_abstractive=use_abstractive,
            max_tokens=max_tokens,
            reserved_tokens=reserved_tokens,
            system_prompt=system_prompt,
            tokenizer_name=tokenizer_name,
            skip_math_ocr=skip_math_ocr,
        )

        if llm_provider and llm_provider.strip():
            llm_resp = await run_in_threadpool(
                llm_client.query,
                prompt=result["assembled_prompt"],
                provider=llm_provider,
                model=llm_model,
                api_key=llm_api_key,
            )
            result["llm_response"] = llm_resp
            latency = result["metrics"].get("latency_ms")
            if latency is not None:
                latency["llm_inference"] = llm_resp.get("latency_ms")
                latency["total"] = round(
                    float(latency.get("total", 0.0))
                    + float(llm_resp.get("latency_ms") or 0.0),
                    1,
                )

        _log_optimization_summary(result, result.get("filename", "multi"))
        history_store.add(result, query=query)
        return result
    except ValueError as exc:
        logger.warning("optimize_multi_bad_request error=%s", type(exc).__name__)
        raise HTTPException(400, str(exc))
    except Exception as exc:
        logger.exception("optimize_multi_failed error_type=%s", type(exc).__name__)
        raise HTTPException(500, f"Optimization failed: {exc}")


@router.post("/sensitivity", response_model=SensitivityAnalysisResult)
async def sensitivity(
    file: UploadFile = File(...),
    query: str = Form(""),
    include_bertscore: bool = Form(False),
    skip_math_ocr: bool = Form(False),
):
    content = await file.read()
    safe_name = _validate_upload(file.filename, content)

    try:
        return await run_in_threadpool(
            pipeline.sensitivity_analysis,
            filename=safe_name,
            content=content,
            query=query,
            include_bertscore=include_bertscore,
            skip_math_ocr=skip_math_ocr,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        logger.exception("sensitivity_failed file=%s error_type=%s", safe_name, type(exc).__name__)
        raise HTTPException(500, f"Sensitivity analysis failed: {exc}")


@router.get("/history")
def history(limit: int = 50):
    return {"items": history_store.items(limit=max(1, min(limit, 200)))}


@router.get("/history/{run_id}", response_model=OptimizationResult)
def history_item(run_id: str):
    item = history_store.get(run_id)
    if item is None:
        raise HTTPException(404, "History item not found.")
    return item


@router.delete("/history")
def delete_history():
    history_store.clear()
    return {"status": "cleared"}


@router.get("/analytics")
def analytics():
    return history_store.analytics()


@router.get("/llm/providers")
def llm_providers():
    return {"providers": llm_client.list_providers()}


@router.post("/llm/query", response_model=LLMResponse)
async def llm_query(request: LLMQueryRequest):
    return await run_in_threadpool(
        llm_client.query,
        prompt=request.prompt,
        provider=request.provider,
        model=request.model,
        api_key=request.api_key,
    )


@router.post("/llm/compare", response_model=LLMCompareResult)
async def llm_compare(request: LLMCompareRequest):
    try:
        return await run_in_threadpool(
            llm_client.compare,
            original_text=request.original_text,
            optimized_text=request.optimized_text,
            query=request.query,
            provider=request.provider,
            model=request.model,
            api_key=request.api_key,
            include_bertscore=request.include_bertscore,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
