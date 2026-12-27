import asyncio
import io
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi import HTTPException
from starlette.datastructures import UploadFile

from app.api.routes import _sanitize_filename, optimize
from app.models.schemas import OptimizationResult
from app.services.pipeline import TokenFlowPipeline


DOC_1 = (
    "1. ARCHITECTURE\n"
    "The proposed system uses nine modular layers with FastAPI REST endpoints.\n\n"
    "2. EVALUATION\n"
    "Evaluation uses Token Reduction Rate (TRR), BERTScore F1, and ROUGE-L.\n\n"
    "3. SAFETY\n"
    "Equations and negations must not be silently removed during compression."
)

DOC_2 = (
    "1. ENERGY\n"
    "Solar microgrids store daytime photovoltaic energy in lithium batteries.\n\n"
    "2. MAINTENANCE\n"
    "Cooling fans are inspected every six months to prevent thermal shutdowns."
)


def test_filename_sanitization_prevents_path_traversal():
    assert _sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert _sanitize_filename(r"..\..\secret\report.pdf") == "report.pdf"
    assert _sanitize_filename("dir/sub/notes\x00.txt") == "notes.txt"
    assert _sanitize_filename("..") == "upload"
    assert _sanitize_filename("clean_report.pdf") == "clean_report.pdf"


def test_invalid_uploads_and_limits_rejected():
    async def _run_case(filename, content, **kwargs):
        uf = UploadFile(file=io.BytesIO(content), filename=filename)
        defaults = dict(
            query="",
            target_reduction=0.45,
            evaluate=False,
            use_abstractive=False,
            max_tokens=None,
            reserved_tokens=0,
            system_prompt="",
            tokenizer_name=None,
            llm_provider=None,
            llm_model=None,
            llm_api_key=None,
        )
        defaults.update(kwargs)
        return await optimize(file=uf, **defaults)

    # Empty file -> 400
    try:
        asyncio.run(_run_case("empty.txt", b""))
        assert False
    except HTTPException as exc:
        assert exc.status_code == 400

    # Unsupported extension -> 400
    try:
        asyncio.run(_run_case("malware.exe", b"MZ1234"))
        assert False
    except HTTPException as exc:
        assert exc.status_code == 400

    # Malformed PDF -> 400
    try:
        asyncio.run(_run_case("broken.pdf", b"%PDF-not-a-valid-pdf"))
        assert False
    except HTTPException as exc:
        assert exc.status_code == 400

    # Overly long query -> 400
    try:
        asyncio.run(_run_case("ok.txt", b"Valid text.", query="a" * 10005))
        assert False
    except HTTPException as exc:
        assert exc.status_code == 400

    # Path traversal filename sanitized in response
    res = asyncio.run(_run_case("../evil/path/notes.txt", DOC_1.encode("utf-8")))
    assert res["filename"] == "notes.txt"
    OptimizationResult.model_validate(res)


def test_concurrent_pipeline_requests_with_different_tokenizers_isolated():
    pipe = TokenFlowPipeline()
    tasks = [
        ("d1.txt", DOC_1.encode("utf-8"), "What are the evaluation metrics?", "cl100k_base", 90),
        ("d1.txt", DOC_1.encode("utf-8"), "What are the evaluation metrics?", "o200k_base", 90),
        ("d2.txt", DOC_2.encode("utf-8"), "When are cooling fans inspected?", "cl100k_base", 80),
        ("d2.txt", DOC_2.encode("utf-8"), "When are cooling fans inspected?", "o200k_base", 80),
    ] * 4

    def _run(item):
        fname, content, q, tok, budget = item
        return pipe.process(
            fname,
            content,
            query=q,
            target_reduction=0.45,
            max_tokens=budget,
            tokenizer_name=tok,
        )

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_run, tasks))

    for (_, _, _, expected_tok, expected_budget), res in zip(tasks, results):
        b = res["metrics"]["budget"]
        assert b["tokenizer"] == expected_tok
        assert b["final_prompt_tokens"] <= expected_budget
        assert b["budget_achieved"] is True
        if expected_tok == "cl100k_base" and res["filename"] == "d1.txt":
            assert "rouge" in res["optimized_text"].lower() or "bertscore" in res["optimized_text"].lower()
        if res["filename"] == "d2.txt":
            assert "cooling fans" in res["optimized_text"].lower() or "six months" in res["optimized_text"].lower()


def test_end_to_end_pipeline_with_mocked_bart_and_model_failure():
    pipe = TokenFlowPipeline()

    # Model failure gracefully falls back without breaking API response.
    with patch(
        "app.services.pipeline.abstractive_summarizer.summarize",
        return_value=(DOC_1, False, "Simulated model outage"),
    ):
        res_fail = pipe.process(
            "e2e.txt",
            DOC_1.encode("utf-8"),
            query="What are the evaluation metrics?",
            use_abstractive=True,
            max_tokens=100,
        )
    OptimizationResult.model_validate(res_fail)
    assert res_fail["strategy"]["abstractive_model"] is False
    assert res_fail["strategy"]["abstractive_error"] == "Simulated model outage"
    assert res_fail["metrics"]["budget"]["budget_achieved"] is True
