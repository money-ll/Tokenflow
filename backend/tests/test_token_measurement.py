from app.models.schemas import OptimizationResult, SensitivityAnalysisResult
from app.services.pipeline import TokenFlowPipeline
from app.services.tokenizer import TokenCounter


def test_token_counter_empty_and_normal_text():
    counter = TokenCounter()
    assert counter.count("") == 0
    normal = counter.count("TokenFlow reduces LLM token consumption accurately.")
    assert normal > 0
    assert counter.reduction_rate(0, 0) == 0.0
    assert counter.reduction_rate(100, 45) == 55.0


def test_token_counter_handles_literal_special_tokens():
    counter = TokenCounter()
    samples = [
        "<|endoftext|>",
        "Prefix <|fim_prefix|> middle <|fim_middle|> suffix <|fim_suffix|> end.",
        "Instruction <|endofprompt|> response.",
    ]
    for sample in samples:
        assert counter.count(sample) > 0

    pipe = TokenFlowPipeline()
    res = pipe.process(
        "special.txt",
        "The model emits <|endoftext|> when generation completes cleanly.".encode("utf-8"),
        query="What about <|endoftext|>?",
        target_reduction=0.45,
    )
    validated = OptimizationResult.model_validate(res)
    assert "<|endoftext|>" in validated.assembled_prompt
    assert validated.metrics.original_tokens > 0
    assert validated.metrics.optimized_tokens > 0


def test_trr_consistent_with_and_without_query_and_short_input():
    counter = TokenCounter()
    pipe = TokenFlowPipeline()

    short_text = "The system processes text files quickly and cleanly."
    long_query = "Explain in detail how this system processes files and optimizes tokens for LLMs"

    with_query = pipe.process(
        "short.txt",
        short_text.encode("utf-8"),
        query=long_query,
        target_reduction=0.45,
    )
    expected_raw_with_q = counter.count(f"TASK: {long_query}\nCONTEXT: {short_text}")
    assert with_query["metrics"]["original_tokens"] == expected_raw_with_q
    assert with_query["metrics"]["optimized_tokens"] == counter.count(
        with_query["assembled_prompt"]
    )
    assert with_query["metrics"]["token_reduction_rate"] >= 0.0

    without_query = pipe.process(
        "short.txt",
        short_text.encode("utf-8"),
        query="",
        target_reduction=0.45,
    )
    assert without_query["metrics"]["original_tokens"] == counter.count(short_text)
    assert without_query["metrics"]["optimized_tokens"] == counter.count(
        without_query["assembled_prompt"]
    )
    assert "TASK:" not in without_query["assembled_prompt"]


def test_stage_tokens_order_and_protected_blocks_consistency():
    doc = (
        "Introduction explains the TokenFlow middleware pipeline in order to reduce token costs.\n\n"
        "Algorithm 1 Token Count Measurement\n"
        "Require: Text file input X\n"
        "Ensure: Token count T\n"
        "1: Convert X to raw string representation S\n"
        "2: Load cl100k_base encoding enc via tiktoken\n"
        "3: T <- len(enc.encode(S))\n"
        "4: return T\n\n"
        "[Table]\n"
        "| Component | Tool | Purpose |\n"
        "| --- | --- | --- |\n"
        "| PDF Extraction | PyMuPDF | Extract page text |\n"
        "| Token Counting | tiktoken | Count LLM tokens |\n\n"
        r"Equation: \mathrm{TRR} = \frac{T_{raw} - T_{middleware}}{T_{raw}} \times 100\%"
        "\n\n"
        "Conclusion summarizes the benefits of structured compression for large language models."
    )
    pipe = TokenFlowPipeline()
    expected_order = [
        "raw",
        "normalized",
        "phrase_compaction",
        "deduplicated",
        "semantic_selection",
        "safe_word_reduction",
        "final",
    ]

    for target in (0.45, 0.20):
        res = pipe._optimize_extracted(
            filename="protected.txt",
            raw_text=doc,
            source_meta={"source_type": "text", "math_extraction_used": True, "tables_found": 1},
            query="Summarize the algorithm and table",
            target_reduction=target,
        )
        stages = res["metrics"]["stage_tokens"]
        assert list(stages.keys()) == expected_order
        assert stages["raw"] == res["metrics"]["original_tokens"]
        assert stages["final"] == res["metrics"]["optimized_tokens"]
        # Protected blocks must be restored in every stage (no placeholder drop/spike).
        assert abs(stages["raw"] - stages["normalized"]) <= 10
        assert stages["final"] <= stages["safe_word_reduction"] + 2
        if target <= 0.25:
            assert stages["safe_word_reduction"] == stages["semantic_selection"]


def test_optimize_and_sensitivity_measurement_consistency():
    sample = (
        "1. INTRODUCTION\n"
        "TokenFlow reduces LLM input tokens effectively while keeping negations intact. "
        "It must not remove critical requirements or numeric constraints such as 95%. "
        "The system processes plain text, Word documents, PDFs, and images seamlessly.\n\n"
        "2. EVALUATION\n"
        "ROUGE and BERTScore measure lexical and semantic fidelity across multiple ratios. "
        "Repeated boilerplate sentences should be removed automatically by TF-IDF similarity. "
        "Latency profiling breaks down extraction, compression, and prompt assembly time.\n"
    )
    query = "Summarize token reduction and evaluation metrics"
    pipe = TokenFlowPipeline()
    opt_res = pipe.process(
        "doc.txt",
        sample.encode("utf-8"),
        query=query,
        target_reduction=0.5,
    )
    sens_res = pipe.sensitivity_analysis(
        "doc.txt",
        sample.encode("utf-8"),
        query=query,
        targets=[0.5],
        include_bertscore=False,
    )
    OptimizationResult.model_validate(opt_res)
    SensitivityAnalysisResult.model_validate(sens_res)

    pt = sens_res["points"][0]
    assert opt_res["metrics"]["original_tokens"] == sens_res["original_tokens"]
    assert opt_res["metrics"]["optimized_tokens"] == pt["optimized_tokens"]
    assert opt_res["metrics"]["token_reduction_rate"] == pt["token_reduction_rate"]
