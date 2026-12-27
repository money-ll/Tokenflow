from app.models.schemas import OptimizationResult, SensitivityAnalysisResult
from app.services.optimizer import SemanticOptimizer
from app.services.pipeline import TokenFlowPipeline
from app.services.tokenizer import TokenCounter


def test_token_budget_accounts_for_different_token_to_word_ratios():
    counter = TokenCounter()
    opt = SemanticOptimizer(counter=counter)

    # Same word count (4 words each), wildly different token counts.
    plain_sent = "The system works well."
    dense_sent = (
        "UUID-a8f4c2e9-91b0-4d3e-88f1-1234567890ab "
        "https://api.example.com/v2/models/token-optimizer?mode=fast&tier=pro "
        "HCE079BCT016_XYZ998123 "
        "alpha_beta_gamma_delta_epsilon_zeta."
    )
    assert len(plain_sent.split()) == len(dense_sent.split()) == 4
    assert counter.count(dense_sent) > counter.count(plain_sent) * 5

    text = f"{plain_sent} {dense_sent}"
    res = opt.optimize(text, target_reduction=0.60, max_context_tokens=12)
    assert res["budget_meta"]["requested_content_tokens"] <= 12
    assert counter.count(res["text"]) <= 12


def test_long_technical_words_and_math_expressions_budgeted_accurately():
    counter = TokenCounter()
    pipe = TokenFlowPipeline()
    text = (
        "TokenFlow evaluates electromagnetic-interferometric-spectrophotometry calibration pipelines.\n\n"
        "Formula notes: sum_{i=1}^{N} exp(alpha_i * beta_i + gamma_i) / sqrt(sigma_i^2 + eps).\n\n"
        "Simple summary line describing efficient document compression for language models."
    )
    res = pipe.process("tech.txt", text.encode("utf-8"), target_reduction=0.50, max_tokens=25)
    validated = OptimizationResult.model_validate(res)
    assert validated.metrics.budget is not None
    assert validated.metrics.budget.final_prompt_tokens <= 25
    assert validated.metrics.budget.budget_achieved is True


def test_protected_equations_tables_algorithms_counted_and_never_dropped():
    counter = TokenCounter()
    doc = (
        "Introduction explains TokenFlow middleware compression and reliability goals.\n\n"
        "Algorithm 1 Token Count Measurement\n"
        "Require: Text file input X\n"
        "Ensure: Token count T\n"
        "1: Load cl100k_base encoding enc via tiktoken\n"
        "2: return len(enc.encode(X))\n\n"
        "[Table]\n"
        "| Component | Tool | Purpose |\n"
        "| --- | --- | --- |\n"
        "| PDF Extraction | PyMuPDF | Extract page text |\n"
        "| Token Counting | tiktoken | Count LLM tokens |\n\n"
        r"Equation: \mathrm{TRR} = \frac{T_{raw} - T_{middleware}}{T_{raw}} \times 100\%"
        "\n\n"
        "Conclusion discusses extra filler topics such as cafeteria schedules and parking spaces."
    )
    pipe = TokenFlowPipeline()
    res = pipe._optimize_extracted(
        filename="prot.txt",
        raw_text=doc,
        source_meta={"source_type": "text", "math_extraction_used": True, "tables_found": 1},
        target_reduction=0.80,
    )
    opt = res["optimized_text"]
    budget = res["metrics"]["budget"]
    assert "Algorithm 1 Token Count Measurement" in opt
    assert "| PDF Extraction | PyMuPDF | Extract page text |" in opt
    assert r"$$\mathrm{TRR} = \frac{T_{raw} - T_{middleware}}{T_{raw}} \times 100\%$$" in opt
    assert budget["protected_tokens"] > 60
    assert budget["actual_content_tokens"] == counter.count(opt)


def test_protected_content_exceeding_budget_reports_warning_accurately():
    doc = (
        "Brief intro sentence.\n\n"
        "[Table]\n"
        "| Module | Library | Role |\n"
        "| --- | --- | --- |\n"
        "| PDF | PyMuPDF | Native extraction and table parsing |\n"
        "| OCR | EasyOCR | Printed text recognition on scans |\n"
        "| Math | Pix2Tex | Convert math expressions to LaTeX |\n"
        "| Eval | BERTScore | Semantic similarity measurement |\n\n"
        r"Equation: \mathrm{BERTScore}_{F1} = \frac{2 \cdot P_{BERT} \cdot R_{BERT}}{P_{BERT} + R_{BERT}}"
    )
    pipe = TokenFlowPipeline()
    res = pipe._optimize_extracted(
        filename="big_prot.txt",
        raw_text=doc,
        source_meta={"source_type": "text", "math_extraction_used": True, "tables_found": 1},
        target_reduction=0.45,
        max_tokens=20,
    )
    validated = OptimizationResult.model_validate(res)
    budget = validated.metrics.budget
    assert budget is not None
    assert budget.protected_exceeds_budget is True
    assert budget.budget_achieved is False
    assert budget.warning is not None
    assert "preserved intact" in budget.warning.lower()
    assert "| Math | Pix2Tex |" in validated.optimized_text
    assert r"\mathrm{BERTScore}_{F1}" in validated.optimized_text


def test_max_tokens_enforced_with_long_query_and_wrappers():
    counter = TokenCounter()
    text = (
        "First paragraph explains how TokenFlow parses PDFs, Word documents, and images efficiently. "
        "Second paragraph covers Unicode normalization, ligature cleanup, and phrase compaction. "
        "Third paragraph describes TF-IDF deduplication and balanced chapter selection across reports. "
        "Fourth paragraph explains latency profiling across extraction, compression, and assembly stages."
    )
    long_query = "Explain in detail how TokenFlow processes documents and reduces token consumption"
    max_tok = 40
    pipe = TokenFlowPipeline()
    res = pipe.process(
        "doc.txt",
        text.encode("utf-8"),
        query=long_query,
        target_reduction=0.20,
        max_tokens=max_tok,
    )
    validated = OptimizationResult.model_validate(res)
    budget = validated.metrics.budget
    expected_overhead = counter.count(f"TASK: {long_query}\nCONTEXT: ")
    assert budget is not None
    assert budget.overhead_tokens == expected_overhead
    assert budget.available_context_tokens == max_tok - expected_overhead
    assert budget.final_prompt_tokens == counter.count(validated.assembled_prompt)
    assert budget.final_prompt_tokens <= max_tok
    assert budget.budget_achieved is True


def test_context_exceeding_max_tokens_triggers_trim_to_fit():
    counter = TokenCounter()
    pipe = TokenFlowPipeline()
    text = (
        "TokenFlow reduces input tokens while preserving critical negations and constraints. "
        "The system processes digital and scanned PDFs with table and equation extraction. "
        "Evaluation measures Token Reduction Rate alongside BERTScore and ROUGE F1. "
        "Additional background explains unrelated cafeteria menus and campus parking lots."
    )
    res = pipe.process(
        "trim.txt",
        text.encode("utf-8"),
        query="Summarize TokenFlow",
        target_reduction=0.10,
        max_tokens=22,
    )
    validated = OptimizationResult.model_validate(res)
    budget = validated.metrics.budget
    assert budget is not None
    assert budget.final_prompt_tokens == counter.count(validated.assembled_prompt)
    assert budget.final_prompt_tokens <= 22
    assert budget.budget_achieved is True


def test_empty_and_very_short_inputs_with_and_without_max_tokens():
    pipe = TokenFlowPipeline()
    empty_res = pipe._optimize_extracted(
        filename="empty.txt",
        raw_text="",
        source_meta={"source_type": "text"},
        target_reduction=0.45,
    )
    OptimizationResult.model_validate(empty_res)
    assert empty_res["metrics"]["original_tokens"] == 0
    assert empty_res["metrics"]["optimized_tokens"] == 0
    assert empty_res["metrics"]["budget"]["budget_achieved"] is True

    short = "Hello world."
    short_tight = pipe.process(
        "short.txt",
        short.encode("utf-8"),
        query="Summarize this very long query with many words in detail",
        target_reduction=0.45,
        max_tokens=5,
    )
    b = short_tight["metrics"]["budget"]
    assert b["budget_achieved"] is False
    assert b["warning"] is not None


def test_backward_compatibility_without_max_tokens_and_sensitivity_match():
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
    query = "Summarize evaluation metrics"
    pipe = TokenFlowPipeline()
    opt_res = pipe.process("doc.txt", sample.encode("utf-8"), query=query, target_reduction=0.5)
    sens_res = pipe.sensitivity_analysis(
        "doc.txt", sample.encode("utf-8"), query=query, targets=[0.5], include_bertscore=False
    )
    validated_opt = OptimizationResult.model_validate(opt_res)
    SensitivityAnalysisResult.model_validate(sens_res)
    assert validated_opt.metrics.budget is not None
    assert validated_opt.metrics.budget.requested_max_tokens is None
    assert validated_opt.metrics.original_tokens == sens_res["original_tokens"]
    assert validated_opt.metrics.optimized_tokens == sens_res["points"][0]["optimized_tokens"]
    assert validated_opt.metrics.token_reduction_rate == sens_res["points"][0]["token_reduction_rate"]


def test_protected_content_exceeding_ratio_budget_on_normal_doc_without_max_tokens():
    doc = (
        "TokenFlow provides unified multimodal document processing for large language models. "
        "It processes plain text files, Word documents, digital PDFs, scanned PDFs, and images cleanly. "
        "Normalization handles Unicode ligatures while preserving mathematical symbols and formulas. "
        "Phrase compaction removes verbose filler without breaking grammar or passive voice. "
        "Sentence deduplication identifies near-duplicate boilerplate across lengthy technical reports. "
        "Evaluation measures Token Reduction Rate alongside BERTScore F1 and ROUGE lexical overlap.\n\n"
        "[Table]\n"
        "| Component | Technology | Purpose |\n"
        "| --- | --- | --- |\n"
        "| PDF Extraction | PyMuPDF | Extract page text and structured tables |\n"
        "| Printed OCR | EasyOCR | Recognize printed text from scanned documents |\n"
        "| Handwriting | TrOCR | Recognize handwritten English notes accurately |\n"
        "| Math OCR | Pix2Tex | Convert mathematical expressions into LaTeX |\n"
        "| Summarization | BART | Optional abstractive prose refinement |\n\n"
        r"Equation: \mathrm{BERTScore}_{F1} = \frac{2 \cdot P_{BERT} \cdot R_{BERT}}{P_{BERT} + R_{BERT}}"
        "\n\n"
        r"Equation: \mathrm{TRR} = \frac{T_{raw} - T_{middleware}}{T_{raw}} \times 100\%"
    )
    pipe = TokenFlowPipeline()
    res = pipe._optimize_extracted(
        filename="normal_prot.txt",
        raw_text=doc,
        source_meta={"source_type": "text", "math_extraction_used": True, "tables_found": 1},
        target_reduction=0.75,
    )
    validated = OptimizationResult.model_validate(res)
    budget = validated.metrics.budget
    assert budget is not None
    assert budget.requested_max_tokens is None
    assert budget.protected_exceeds_budget is True
    assert budget.budget_achieved is False
    assert budget.warning is not None
    assert "| Math OCR | Pix2Tex |" in validated.optimized_text
    assert r"\mathrm{BERTScore}_{F1}" in validated.optimized_text
    assert r"\mathrm{TRR}" in validated.optimized_text
