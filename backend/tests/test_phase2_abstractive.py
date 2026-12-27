import sys
import types
from unittest.mock import patch

from app.services.abstractive import AbstractiveSummarizer
from app.services.pipeline import TokenFlowPipeline


class _FakeTensor:
    def __init__(self, data):
        self.data = data
        self.shape = (1, len(data[0]))

    def to(self, _device):
        return self

    def __getitem__(self, idx):
        return self.data[idx]


class _FakeTokenizer:
    def __init__(self):
        self.seen_inputs = []

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=1024):
        self.seen_inputs.append(text)
        toks = text.split()[:max_length]
        return {"input_ids": _FakeTensor([toks])}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(x) for x in ids)


class _FakeModel:
    def __init__(self, fixed_output=None):
        self.fixed_output = fixed_output
        self.last_kwargs = None

    def generate(self, input_ids, **kwargs):
        self.last_kwargs = kwargs
        if self.fixed_output is not None:
            return [self.fixed_output.split()]
        words = input_ids.data[0]
        return [words[: max(12, len(words) // 2)]]


def _make_loaded_summarizer(fixed_output=None):
    summ = AbstractiveSummarizer()
    summ._loaded = True
    summ._tokenizer = _FakeTokenizer()
    summ._model = _FakeModel(fixed_output=fixed_output)
    summ._device = "cpu"
    return summ


def test_sentence_and_paragraph_chunking_respects_token_limits():
    summ = _make_loaded_summarizer()
    para1 = " ".join(f"Sentence one item {i} explains parsing cleanly." for i in range(12))
    para2 = " ".join(f"Sentence two item {i} explains compression cleanly." for i in range(12))
    doc = f"{para1}\n\n{para2}"

    chunks = summ.chunk_text(doc, max_tokens=60)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert summ._count_tokens(chunk) <= 60


def test_chunking_preserves_math_urls_code_and_oversized_sentence():
    summ = _make_loaded_summarizer()
    eq = r"$$\mathrm{TRR} = \frac{T_{raw} - T_{middleware}}{T_{raw}} \times 100\%$$"
    url = "https://example.com/docs/v1.0/architecture.html?mode=full"
    code = "`def compute_score(x, y): return x + y`"
    doc = (
        f"Intro line with math {eq} and reference {url} and snippet {code}. "
        + " ".join(f"token{i}" for i in range(90))
    )
    chunks = summ.chunk_text(doc, max_tokens=45)
    joined = " ".join(chunks)
    assert eq in joined
    assert url in joined
    assert code in joined
    assert len(chunks) >= 2


def test_very_short_input_skips_generation():
    summ = _make_loaded_summarizer()
    out, applied, err = summ.summarize("Short document summary.", target_reduction=0.45)
    assert out == "Short document summary."
    assert applied is False
    assert err is None
    assert summ._tokenizer.seen_inputs == []


def test_validate_summary_facts_and_fallbacks():
    summ = _make_loaded_summarizer()
    src = (
        "TokenFlow achieved 52.3% token reduction and must not drop critical negations "
        "TFPROTECTEDSTART0TFPROTECTEDEND. " + " ".join(f"word{i}" for i in range(40))
    )

    ok, reasons = summ.validate_summary_facts(
        src, "TokenFlow achieved 52.3% token reduction and must not drop negations TFPROTECTEDSTART0TFPROTECTEDEND."
    )
    assert ok is True and reasons == []

    bad_num, r_num = summ.validate_summary_facts(src, "TokenFlow achieved 99.9% reduction and must not drop negations TFPROTECTEDSTART0TFPROTECTEDEND.")
    assert bad_num is False and any("hallucinated_numbers" in r for r in r_num)

    bad_neg, r_neg = summ.validate_summary_facts(src, "TokenFlow achieved 52.3% reduction and drops negations TFPROTECTEDSTART0TFPROTECTEDEND.")
    assert bad_neg is False and "dropped_negation" in r_neg

    bad_ph, r_ph = summ.validate_summary_facts(src, "TokenFlow achieved 52.3% reduction and must not drop negations.")
    assert bad_ph is False and "missing_protected_placeholder" in r_ph

    bad_pol, r_pol = summ.validate_summary_facts(
        "The compression stage increases latency slightly before inference.",
        "The compression stage decreases latency slightly before inference.",
    )
    assert bad_pol is False and any("polarity_flip" in r for r in r_pol)


def test_hallucinated_summary_falls_back_to_source_chunk():
    summ = _make_loaded_summarizer(
        fixed_output="TokenFlow achieved 91.4% savings on all benchmark documents."
    )
    src = (
        "TokenFlow achieved 52.3% token reduction on technical PDF documents while preserving "
        "equations, tables, negations, and numerical constraints reliably across multiple test "
        "suites and evaluation metrics including BERTScore and ROUGE scores for accuracy verification."
    )
    fake_torch = types.SimpleNamespace(inference_mode=lambda: _NullCtx())
    with patch.dict(sys.modules, {"torch": fake_torch}):
        out, applied, err = summ.summarize(src, target_reduction=0.45)
    assert err is None
    assert applied is False
    assert out == src


def test_query_prioritization_and_general_summary_order():
    summ = _make_loaded_summarizer()
    doc = (
        "The campus library opens early every morning for students and visitors. "
        "Wooden reading desks line both floors next to quiet study rooms and lamps. "
        "Evaluation metrics include Token Reduction Rate, BERTScore F1, and ROUGE-L scores. "
        "These metrics verify that semantic fidelity remains strong after compression. "
        "Parking permits are issued near the western security gate during orientation week."
    )
    prioritized = summ._prioritize_chunk_for_query(doc, "What are the evaluation metrics?")
    assert prioritized.lower().startswith("evaluation metrics")
    general = summ._prioritize_chunk_for_query(doc, "Summarize this document.")
    assert general == doc


def test_protected_placeholders_and_paragraphs_preserved_in_summarize():
    summ = _make_loaded_summarizer()
    part1 = " ".join(f"alpha{i}" for i in range(42)) + "."
    part2 = " ".join(f"beta{i}" for i in range(42)) + "."
    text = f"{part1}\n\nTFPROTECTEDSTART0TFPROTECTEDEND.\n\n{part2}"
    fake_torch = types.SimpleNamespace(inference_mode=lambda: _NullCtx())
    with patch.dict(sys.modules, {"torch": fake_torch}):
        out, applied, err = summ.summarize(text, target_reduction=0.40)
    assert err is None
    assert applied is True
    assert "TFPROTECTEDSTART0TFPROTECTEDEND." in out
    assert "\n\n" in out


def test_bart_failure_falls_back_gracefully():
    summ = AbstractiveSummarizer()
    text = " ".join(f"token{i}" for i in range(55))
    with patch.object(summ, "_ensure_loaded", side_effect=RuntimeError("Model offline")):
        out, applied, err = summ.summarize(text, target_reduction=0.45)
    assert out == text
    assert applied is False
    assert "Model offline" in (err or "")


def test_pipeline_passes_grammatical_text_to_bart_and_enforces_max_tokens():
    doc = (
        "The proposed system reduces LLM input tokens effectively while preserving critical meaning. "
        "It processes digital PDFs, scanned images, mathematical equations, and structured tables cleanly. "
        "The evaluation metrics measure the Token Reduction Rate alongside the BERTScore F1 and ROUGE lexical overlap. "
        "Additional background notes describe cafeteria schedules and campus parking facilities."
    )
    captured = {}

    def fake_summarize(text, target_reduction=0.45, query=""):
        captured["text"] = text
        captured["query"] = query
        return text, True, None

    pipe = TokenFlowPipeline()
    with patch("app.services.pipeline.abstractive_summarizer.summarize", side_effect=fake_summarize):
        res = pipe.process(
            "bart.txt",
            doc.encode("utf-8"),
            query="What are the evaluation metrics?",
            target_reduction=0.45,
            use_abstractive=True,
            max_tokens=45,
        )
    # BART received grammatical prose BEFORE aggressive article stripping ("the").
    assert " the " in f" {captured['text'].lower()} "
    assert captured["query"] == "What are the evaluation metrics?"
    assert res["strategy"]["abstractive_model"] is True
    assert res["metrics"]["budget"]["budget_achieved"] is True
    assert res["metrics"]["budget"]["final_prompt_tokens"] <= 45


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
