from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional


class LatencyMetrics(BaseModel):
    extraction: float
    compression: float
    assembly: float
    evaluation: Optional[float] = None
    llm_inference: Optional[float] = None
    total: float


class BudgetInfo(BaseModel):
    requested_max_tokens: Optional[int] = None
    requested_content_tokens: int
    available_context_tokens: Optional[int] = None
    protected_tokens: int = 0
    overhead_tokens: int = 0
    reserved_prompt_tokens: int = 0
    actual_content_tokens: int
    final_prompt_tokens: int
    effective_total_tokens: Optional[int] = None
    tokenizer: str = "cl100k_base"
    budget_achieved: bool
    protected_exceeds_budget: bool = False
    trimmed_to_fit: bool = False
    warning: Optional[str] = None


class OptimizationMetrics(BaseModel):
    original_tokens: int
    optimized_tokens: int
    token_reduction_rate: float
    original_sentence_count: int
    optimized_sentence_count: int
    duplicate_sentences_removed: int
    equations_preserved: int = 0
    diagrams_preserved: int = 0
    stage_tokens: Dict[str, int]
    latency_ms: Optional[LatencyMetrics] = None
    budget: Optional[BudgetInfo] = None


class FactualConsistencyMetrics(BaseModel):
    numbers_in_source: int = 0
    numbers_preserved: int = 0
    numbers_preserved_ratio: float = 1.0
    hallucinated_numbers: List[str] = Field(default_factory=list)
    negation_count_source: int = 0
    negation_count_optimized: int = 0
    protected_blocks_intact: bool = True
    warnings: List[str] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    bertscore_f1: Optional[float] = None
    rouge1_f1: Optional[float] = None
    rouge2_f1: Optional[float] = None
    rougeL_f1: Optional[float] = None
    error: Optional[str] = None
    token_reduction_rate: float
    factual_consistency: Optional[FactualConsistencyMetrics] = None


class LLMResponse(BaseModel):
    provider: str
    model: str
    content: str
    latency_ms: float
    usage: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class LLMQueryRequest(BaseModel):
    prompt: str
    provider: str
    model: Optional[str] = None
    api_key: Optional[str] = None


class LLMCompareRequest(BaseModel):
    original_text: str
    optimized_text: str
    query: str = ""
    provider: str = "gemini"
    model: Optional[str] = None
    api_key: Optional[str] = None
    include_bertscore: bool = True


class LLMComparisonSummary(BaseModel):
    raw_input_tokens: int
    optimized_input_tokens: int
    tokens_saved: int
    token_reduction_rate: float
    raw_latency_ms: float
    optimized_latency_ms: float
    latency_saved_ms: float
    answer_bertscore_f1: Optional[float] = None
    answer_rouge1_f1: float
    answer_rouge2_f1: float
    answer_rougeL_f1: float
    evaluation_error: Optional[str] = None
    estimated_cost_saved_per_1k_usd: float


class LLMCompareResult(BaseModel):
    provider: str
    model: str
    query_used: str
    raw_response: LLMResponse
    optimized_response: LLMResponse
    summary: LLMComparisonSummary


class OptimizationResult(BaseModel):
    id: str
    filename: str
    source: Dict[str, Any] = Field(default_factory=dict)
    section: Optional[Dict[str, Any]] = None
    original_text: Optional[str] = None
    optimized_text: str
    assembled_prompt: str
    evaluation: Optional[EvaluationResult] = None
    llm_response: Optional[LLMResponse] = None
    metrics: OptimizationMetrics
    strategy: Dict[str, Any]


class SensitivityPoint(BaseModel):
    target_reduction: float
    optimized_tokens: int
    token_reduction_rate: float
    rouge1_f1: float
    rouge2_f1: float
    rougeL_f1: float
    bertscore_f1: Optional[float] = None
    compression_ms: float


class SensitivityAnalysisResult(BaseModel):
    filename: str
    source: Dict[str, Any] = Field(default_factory=dict)
    section: Optional[Dict[str, Any]] = None
    original_tokens: int
    points: List[SensitivityPoint]
