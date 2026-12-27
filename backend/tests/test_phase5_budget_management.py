import asyncio
import io

from fastapi import HTTPException
from starlette.datastructures import UploadFile

from app.api.routes import optimize, optimize_multi
from app.models.schemas import OptimizationResult
from app.services.pipeline import TokenFlowPipeline
from app.services.tokenizer import TokenCounter


SAMPLE_DOC = (
    "TokenFlow optimizes multimodal inputs for large language models efficiently. "
    "The pipeline preserves negations, technical constraints, and numerical metrics such as 52.3%. "
    "Evaluation relies on Token Reduction Rate alongside BERTScore F1 and ROUGE lexical overlap. "
    "Unrelated filler describes campus cafeteria menus, bicycle racks, and parking permits."
)


def test_tokenizer_configurations_and_invalid_encoding_error():
    c_default = TokenCounter()
    assert c_default.encoding_name == "cl100k_base"
    c_4o = TokenCounter(encoding_name="o200k_base")
    assert c_4o.encoding_name == "o200k_base"
    c_alias = TokenCounter(model="gpt-4o")
    assert c_alias.encoding_name == "o200k_base"
    assert c_default.count(SAMPLE_DOC) > 0
    assert c_4o.count(SAMPLE_DOC) > 0
    assert "cl100k_base" in TokenCounter.supported_encodings()
    assert "o200k_base" in TokenCounter.supported_encodings()

    try:
        TokenCounter(encoding_name="nonexistent_tokenizer_xyz")
        assert False, "Expected ValueError for unsupported tokenizer"
    except ValueError as exc:
        assert "Unsupported tokenizer" in str(exc)


def test_system_prompt_and_reserved_tokens_enforced():
    pipe = TokenFlowPipeline()
    sys_prompt = "You are a concise technical assistant. Cite exact metrics and never fabricate values."
    counter = TokenCounter()
    sys_tok = counter.count(sys_prompt)

    res = pipe.process(
        "doc.txt",
        SAMPLE_DOC.encode("utf-8"),
        query="What are the evaluation metrics?",
        target_reduction=0.20,
        max_tokens=80,
        reserved_tokens=10,
        system_prompt=sys_prompt,
    )
    validated = OptimizationResult.model_validate(res)
    b = validated.metrics.budget
    assert b is not None
    assert b.reserved_prompt_tokens == 10 + sys_tok
    assert b.effective_total_tokens == b.final_prompt_tokens + b.reserved_prompt_tokens
    assert b.effective_total_tokens <= 80
    assert b.budget_achieved is True


def test_negative_reservation_and_route_validation():
    pipe = TokenFlowPipeline()
    try:
        pipe.process("a.txt", SAMPLE_DOC.encode("utf-8"), reserved_tokens=-5)
        assert False, "Expected ValueError for negative reserved_tokens"
    except ValueError:
        pass

    async def _call_bad_reserve():
        uf = UploadFile(file=io.BytesIO(SAMPLE_DOC.encode("utf-8")), filename="a.txt")
        await optimize(
            file=uf,
            query="",
            target_reduction=0.45,
            evaluate=False,
            use_abstractive=False,
            max_tokens=None,
            reserved_tokens=-1,
            system_prompt="",
            tokenizer_name=None,
            llm_provider=None,
            llm_model=None,
            llm_api_key=None,
        )

    try:
        asyncio.run(_call_bad_reserve())
        assert False, "Expected HTTPException 400"
    except HTTPException as exc:
        assert exc.status_code == 400


def test_model_tokenizer_pipeline_and_route_integration():
    pipe = TokenFlowPipeline()
    res_o200k = pipe.process(
        "doc.txt",
        SAMPLE_DOC.encode("utf-8"),
        query="evaluation metrics",
        target_reduction=0.35,
        max_tokens=60,
        tokenizer_name="o200k_base",
    )
    b = res_o200k["metrics"]["budget"]
    assert b["tokenizer"] == "o200k_base"
    assert b["final_prompt_tokens"] <= 60
    assert b["budget_achieved"] is True
    # Shared default counter must remain untouched.
    assert pipe.counter.encoding_name == "cl100k_base"

    async def _call_routes():
        uf1 = UploadFile(file=io.BytesIO(SAMPLE_DOC.encode("utf-8")), filename="single.txt")
        r1 = await optimize(
            file=uf1,
            query="What are the evaluation metrics?",
            target_reduction=0.40,
            evaluate=False,
            use_abstractive=False,
            max_tokens=90,
            reserved_tokens=15,
            system_prompt="",
            tokenizer_name="o200k_base",
            llm_provider=None,
            llm_model=None,
            llm_api_key=None,
        )
        uf2 = UploadFile(file=io.BytesIO(SAMPLE_DOC.encode("utf-8")), filename="m1.txt")
        uf3 = UploadFile(file=io.BytesIO(b"Extra note about latency threshold 25 ms."), filename="m2.txt")
        r2 = await optimize_multi(
            files=[uf2, uf3],
            query="metrics and latency",
            target_reduction=0.40,
            evaluate=False,
            use_abstractive=False,
            max_tokens=110,
            reserved_tokens=10,
            system_prompt="",
            tokenizer_name=None,
            llm_provider=None,
            llm_model=None,
            llm_api_key=None,
        )
        return r1, r2

    r1, r2 = asyncio.run(_call_routes())
    assert r1["metrics"]["budget"]["reserved_prompt_tokens"] == 15
    assert r1["metrics"]["budget"]["tokenizer"] == "o200k_base"
    assert r1["metrics"]["budget"]["effective_total_tokens"] <= 90
    assert r2["metrics"]["budget"]["reserved_prompt_tokens"] == 10
    assert r2["metrics"]["budget"]["effective_total_tokens"] <= 110


def test_long_query_short_doc_and_protected_overflow_with_reservation():
    pipe = TokenFlowPipeline()
    doc = (
        "Brief intro.\n\n"
        "[Table]\n"
        "| Module | Tool | Purpose |\n"
        "| --- | --- | --- |\n"
        "| PDF | PyMuPDF | Extract native text and tables |\n"
        "| Math | Pix2Tex | Convert math equations to LaTeX |\n"
    )
    res = pipe._optimize_extracted(
        filename="prot.txt",
        raw_text=doc,
        source_meta={"source_type": "text", "tables_found": 1},
        query="Please extract and explain all modules, tools, and exact purposes carefully",
        target_reduction=0.45,
        max_tokens=40,
        reserved_tokens=20,
    )
    b = res["metrics"]["budget"]
    assert b["protected_exceeds_budget"] is True
    assert b["budget_achieved"] is False
    assert b["warning"] is not None
    assert "| Math | Pix2Tex |" in res["optimized_text"]
