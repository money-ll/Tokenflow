import hashlib
import math
import re
import threading
import unicodedata
from collections import Counter, OrderedDict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.tokenizer import TokenCounter

# Narrow stopword set: only remove low-information articles and filler adverbs.
# Copulas/auxiliaries (is/are/was/were/be/been/being), referential pronouns and
# demonstratives (it/its/this/that/these/those/which/who/whom), qualifiers
# (often/usually/generally/just/specifically), and logical/temporal/negation
# words are NEVER removed so voice, tense, references, and meaning stay intact.
SAFE_STOPWORDS = {
    "a", "an", "the",
    "also", "very", "really", "actually", "basically", "simply",
    "quite", "rather", "furthermore", "moreover", "additionally",
}

PROTECTED = {
    # Negations & restrictions
    "not", "no", "never", "neither", "nor", "without", "hardly",
    "barely", "cannot", "can't", "won't", "isn't", "aren't",
    "wasn't", "weren't", "don't", "doesn't", "didn't",
    "except", "only", "unless", "despite",
    # Modals & obligations
    "should", "must", "required", "require", "need", "needs",
    "may", "might",
    # Logic, conditions, causality, contrast, and temporal ordering
    "if", "then", "else", "or", "but", "when", "while", "where",
    "whether", "until", "before", "after", "between", "within",
    "during", "than", "because", "therefore", "thus", "hence",
    "however", "although", "whereas", "so",
}

# Only include grammatically safe, meaning-preserving phrase compactions.
# Gerund-breaking patterns ("is capable of", "is responsible for",
# "plays a crucial role in") and uncountable-breaking ("a wide range of")
# are intentionally excluded.
_PHRASE_PATTERNS = [
    (re.compile(r"\bin order to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bdue to the fact that\b", re.IGNORECASE), "because"),
    (re.compile(r"\bat this point in time\b", re.IGNORECASE), "now"),
    (re.compile(r"\bin the event that\b", re.IGNORECASE), "if"),
    (re.compile(r"\bhas the ability to\b", re.IGNORECASE), "can"),
    (re.compile(r"\bis able to\b", re.IGNORECASE), "can"),
    (re.compile(r"\bare able to\b", re.IGNORECASE), "can"),
    (re.compile(r"\ba number of\b", re.IGNORECASE), "several"),
    (re.compile(r"\ba variety of\b", re.IGNORECASE), "various"),
    (re.compile(r"\bin close proximity to\b", re.IGNORECASE), "near"),
    (re.compile(r"\bfor the purpose of\b", re.IGNORECASE), "for"),
    (re.compile(r"\bwith regard to\b", re.IGNORECASE), "about"),
    (re.compile(r"\bwith respect to\b", re.IGNORECASE), "regarding"),
    (re.compile(r"\bin spite of the fact that\b", re.IGNORECASE), "although"),
    (re.compile(r"\bas a result of\b", re.IGNORECASE), "because of"),
    (re.compile(r"\bin addition to\b", re.IGNORECASE), "besides"),
    (re.compile(r"\bon the other hand\b", re.IGNORECASE), "however"),
    (re.compile(r"\bit should be noted that\s*", re.IGNORECASE), ""),
    (re.compile(r"\bit is important to note that\s*", re.IGNORECASE), ""),
    (re.compile(r"\bit is worth noting that\s*", re.IGNORECASE), ""),
    (re.compile(r"\bthe proposed system is designed to\b", re.IGNORECASE), "the system aims to"),
    (re.compile(r"\bis designed to\b", re.IGNORECASE), "aims to"),
    (re.compile(r"\bmake use of\b", re.IGNORECASE), "use"),
    (re.compile(r"\butilize\b", re.IGNORECASE), "use"),
]

# Spans skipped during NFKC normalization so LaTeX, inline code, URLs, and
# Unicode superscripts/subscripts/vulgar fractions keep their exact notation.
_NFKC_SKIP_RE = re.compile(
    r"(\$\$.*?\$\$|"
    r"`[^`]+`|"
    r"https?://\S+|"
    r"[\u00b2\u00b3\u00b9\u00bc-\u00be\u2070-\u209f\u2150-\u215e]+)",
    re.DOTALL,
)

# Unicode-safe tokenizer: preserves Greek/math letters (θ, α, β, σ, λ, π),
# file extensions (.txt, .docx, .pdf), URLs, compounds (HCE079BCT016, YOLOv8,
# 128K, cl100k), markdown dividers (---), and math operators (≥, ≤, ≪, ∈, ∑).
_TOKEN_RE = re.compile(
    r"https?://\S+|"
    r"-{3,}|"
    r"\.[A-Za-z]{2,5}\b|"
    r"[^\W_]+(?:[._/-][^\W_]+)+%?|"
    r"\d+(?:\.\d+)?%|"
    r"\d+\.\d+|"
    r"[^\W_]+(?:'[^\W_]+)?|"
    r"[^\w\s]|_"
)

_WORD_RE = re.compile(r"[^\W\d_][^\W_'-]+", re.UNICODE)
_NUMERIC_RE = re.compile(r"\d|%|\$|€|£")
_ENTITY_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_TECH_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[0-9]*|[A-Z][a-z]{2,})\b")
_PROTECTED_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(word) for word in sorted(PROTECTED, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
_TECHNICAL_CONSTRAINT_RE = re.compile(
    r"[≪≫≤≥≠∈∑∏∫√θλσ]|"
    r"\b(?:context[- ]window|token[- ]based|pricing|operational\s+costs?|costs?|"
    r"threshold|hallucinat\w*|model[- ]agnostic|interchangeable|overhead|"
    r"constraints?|overflow|non-functional|feasibility|expected\s+outcomes?)\b",
    re.IGNORECASE,
)
_HORIZ_WS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,!;:])")
_SPACE_BEFORE_PERIOD_RE = re.compile(r"(?<!\()\s+\.(?![A-Za-z]{2,5}\b)")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[])\s+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([)\]])")
_FUNC_CALL_SPACE_RE = re.compile(
    r"(\b(?:sim|len|log|exp|max|min|sum|sin|cos|tan|softmax|CRAFT|CRNN|"
    r"CTCDecode|TrOCR|BART|tokens|Count|MathToLatex|DeDuplicate|TrimToFit|"
    r"SentenceTokenize|NormalizeWhitespace|RemoveStopwords|ContentClassifier)|"
    r"[A-Za-z]+[θλσπμ])\s+\("
)
_DOUBLE_QUOTE_RE = re.compile(r'"\s*([^"]*?)\s*"')
_PROTECTED_MARKER_RE = re.compile(r"TFPROTECTEDSTART\s*\d+\s*TFPROTECTEDEND")

_BLOCK_BOUNDARY_RE = re.compile(
    r"\n\n+|"
    r"\n(?=[•\-*]\s+)|"
    r"\n(?=\[\d+\]\s+)|"
    r"\n(?=\[Page\s+\d+|Chapter\s+\d{1,2}\b|"
    r"\d{1,2}(?:\.\d{1,2})+\.?\s+[A-Z]|\d{1,2}\.\s+[A-Z]|\d{1,2}\s+[A-Z]{2,}\b)|"
    r"\n(?=(?i:REFERENCES\b|EXPECTED\s+OUTCOMES\b|Abstract\b|Acknowledgments\b|"
    r"Table\s+Of\s+Content|List\s+of\s+))"
)

_ABBREV_END_RE = re.compile(
    r"(?:^|\s)(?:"
    r"e\.g\.|i\.e\.|et\s+al\.|Fig\.|Figs\.|Dr\.|Er\.|Mr\.|Ms\.|Prof\.|"
    r"No\.|vs\.|pp\.|Vol\.|Ch\.|Sec\.|Eq\.|B\.C\.|St\.|Jr\.|Sr\.|"
    r"[A-Z]\.|[A-Z]\.-[A-Z]\.|\d+(?:\.\d+)*\."
    r")$",
    re.IGNORECASE,
)

_CANDIDATE_SENT_END_RE = re.compile(r"([.!?])\s+")

_YEAR_START_RE = re.compile(r"^(?:\[Page\s+\d+[^\]]*\]\s*)?(?:19|20)\d{2}\b")

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\[Page\s+\d+[^\]]*\]\s*)?(?:"
    r"Chapter\s+\d{1,2}\b|"
    r"\d{1,2}(?:\.\d{1,2})+\.?\s+[A-Z]|"
    r"\d{1,2}\.\s+[A-Z]|"
    r"\d{1,2}\s+[A-Z]{2,}\b"
    r")"
)

_NAMED_HEADING_RE = re.compile(
    r"^(?:\[Page\s+\d+[^\]]*\]\s*)?(?:"
    r"Abstract|Acknowledgments|Table\s+Of\s+Content\w*|List\s+of\s+Figures|"
    r"List\s+of\s+Tables|List\s+of\s+Abbreviations|LITERATURE\s+REVIEW|"
    r"REQUIREMENT\s+ANALYSIS|SYSTEM\s+DESIGN|PROPOSED\s+METHODOLOGY|"
    r"PROJECT\s+SCHEDULING|EXPECTED\s+OUTCOMES|REFERENCES"
    r")\b",
    re.IGNORECASE,
)

_FRONT_MATTER_HEADING_RE = re.compile(
    r"^(?:\[Page\s+\d+[^\]]*\]\s*)?(?:"
    r"Table\s+Of\s+Content\w*|"
    r"List\s+of\s+Figures|"
    r"List\s+of\s+Tables|"
    r"List\s+of\s+Abbreviations|"
    r"Acknowledgments"
    r")\b",
    re.IGNORECASE,
)

_COVER_PAGE_RE = re.compile(
    r"(?:SUBMITTED\s+BY:|PARTIAL\s+FULFILLMENT|\[CODE:\s*[A-Z]{2,4}\s*\d+\]|"
    r"BACHELOR'?S\s+DEGREE)",
    re.IGNORECASE,
)

_PAGE_MARKER_RE = re.compile(r"^\[Page\s+\d+[^\]]*\]\s*")

# Generic instruction, question, auxiliary, and function words excluded from
# query-keyword extraction so queries focus on core concepts instead of
# rewarding boilerplate verbs like "summarize" or "explain".
_QUERY_INSTRUCTION_STOPWORDS = {
    "summarize", "summarise", "summary", "summaries", "summarizing", "summarized",
    "explain", "explaining", "explanation", "describe", "describing", "description",
    "list", "listing", "give", "giving", "show", "showing", "tell", "telling",
    "provide", "providing", "find", "finding", "identify", "identifying",
    "outline", "outlining", "extract", "extracting", "highlight", "highlighting",
    "overview", "brief", "briefly", "detail", "details", "detailed",
    "discuss", "discussing", "state", "mention", "compare", "analyze", "analyse",
    "review", "write", "generate", "make", "get", "need", "want", "please",
    "help", "know", "understand",
    "what", "how", "why", "which", "where", "when", "who", "whom", "whose",
    "does", "do", "did", "done",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "can", "could", "would", "should", "will", "shall",
    "may", "might", "must",
    "the", "a", "an", "this", "that", "these", "those", "it", "its",
    "they", "them", "their", "we", "our", "you", "your", "me", "my",
    "in", "on", "at", "to", "of", "for", "from", "by", "with", "about",
    "into", "onto", "over", "under", "through", "between", "among",
    "and", "or", "but", "as", "if", "so", "than", "then", "there", "here",
    "all", "any", "some", "each", "every", "many", "much", "more", "most",
    "used", "using", "use", "uses", "work", "works", "working", "based",
    "related", "main", "key", "major", "important", "overall", "general",
    "entire", "whole", "full", "following", "above", "below",
}

_QUERY_DOC_WORDS = {
    "document", "documents", "doc", "docs", "report", "reports",
    "paper", "papers", "file", "files", "text", "texts", "article", "articles",
    "content", "contents", "passage", "page", "pages", "section", "sections",
    "chapter", "chapters", "pdf",
}

_QUERY_INTERROGATIVE_RE = re.compile(
    r"(?:\?|^(?:what|how|why|which|where|when|who)\b)",
    re.IGNORECASE,
)
_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")

# Fact-safety patterns for semantic deduplication: never merge near-duplicate
# sentences that differ in numbers/units, dates, negations, conditions, or
# mathematical comparison operators.
_FACT_NUMBER_RE = re.compile(
    r"\b\d+(?:[.,:/-]\d+)*(?:\s*(?:%|ms|s|kb|mb|gb|tb|hz|khz|mhz|ghz|k|m|b|bit))?\b",
    re.IGNORECASE,
)
_FACT_NUM_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d+(?:[.,:/-]\d+)*)\s*(%|ms|s|sec|secs|seconds?|min|mins|hr|hrs|kb|mb|gb|tb|hz|khz|mhz|ghz|k|m|b|bits?|bytes?|pt|dpi)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_UNIT_NORM = {
    "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "bits": "bit", "bytes": "byte", "mins": "min", "hrs": "hr",
}
_ANTONYM_PAIRS: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (
    (
        "trend",
        frozenset({"increase", "increases", "increased", "increasing"}),
        frozenset({"decrease", "decreases", "decreased", "decreasing"}),
    ),
    (
        "quality",
        frozenset({"improve", "improves", "improved", "improving"}),
        frozenset({"degrade", "degrades", "degraded", "degrading", "worsen", "worsens", "worsened"}),
    ),
    (
        "capability",
        frozenset({"support", "supports", "supported", "allow", "allows", "enable", "enables", "enabled", "active"}),
        frozenset({"forbid", "forbids", "disable", "disables", "disabled", "inactive", "prevent", "prevents"}),
    ),
    (
        "magnitude",
        frozenset({"higher", "greater", "more", "above", "exceed", "exceeds", "maximum", "most"}),
        frozenset({"lower", "smaller", "less", "below", "under", "minimum", "least"}),
    ),
    (
        "requirement",
        frozenset({"required", "mandatory", "must"}),
        frozenset({"optional", "unnecessary"}),
    ),
    (
        "order",
        frozenset({"before", "prior"}),
        frozenset({"after", "following"}),
    ),
    (
        "direction",
        frozenset({"input", "inputs"}),
        frozenset({"output", "outputs"}),
    ),
)
_CAUSAL_VERB_RE = re.compile(
    r"\b(causes?|leads?\s+to|results?\s+in|produces?|triggers?|converts?|transforms?)\b",
    re.IGNORECASE,
)
_NON_ENTITY_WORDS = {
    "The", "This", "These", "That", "Those", "It", "Its", "In", "On", "At",
    "For", "With", "From", "When", "While", "Where", "If", "Although",
    "However", "Therefore", "Thus", "Hence", "Moreover", "Furthermore",
    "Module", "Chapter", "Section", "Table", "Figure", "Algorithm",
    "Equation", "Page", "System", "Model", "Proposed", "Current", "Modern",
    "Functional", "Sensitivity", "Experiments", "Users", "Students",
    "Complex", "Simple", "Automated", "Additional", "First", "Second",
    "Third", "Fourth", "All", "Some", "Many", "Each", "Every", "Because",
}
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("cost", "pricing", "expense", "billing"),
    ("speed", "latency", "runtime", "duration", "delay"),
    ("accuracy", "correctness", "precision", "fidelity"),
    ("reduction", "compression", "compaction", "shrink"),
    ("architecture", "design", "structure", "framework", "pipeline", "middleware"),
    ("limitation", "drawback", "weakness", "constraint", "bottleneck"),
    ("evaluation", "metric", "benchmark", "measurement"),
)
_DEPENDENT_EXPLANATION_RE = re.compile(
    r"(?:^(?:this|it|these|those|where|here|for\s+example|specifically|"
    r"therefore|however|in\s+particular|that\s+is)\b|"
    r"\b(?:is\s+defined\s+as|refers?\s+to)\b)",
    re.IGNORECASE,
)
_PROTECTED_BLOCK_RE = re.compile(
    r"(\$\$.*?\$\$|```mermaid.*?```|TFPROTECTEDSTART\s*\d+\s*TFPROTECTEDEND)",
    re.DOTALL,
)
_FACT_DATE_MONTH_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)
_FACT_ALPHA_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_FACT_NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "without", "cannot", "can't",
    "won't", "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't",
    "didn't", "hardly", "barely", "none", "unable", "fail", "fails", "failed",
}
_FACT_CONDITION_WORDS = {
    "if", "unless", "only", "except", "before", "after", "until", "during",
    "while", "when", "within", "above", "below", "exceed", "exceeds", "exceeded",
    "more", "less", "greater", "smaller", "higher", "lower",
    "increase", "increases", "increased", "decrease", "decreases", "decreased",
    "must", "optional", "mandatory", "always", "sometimes",
    "minimum", "maximum", "least", "most",
}
_FACT_OPERATOR_RE = re.compile(r"(?:<=|>=|!=|==|[<>≤≥≠≪≫=])")
_SUPPORTING_CONTEXT_RE = re.compile(
    r"(?:\b(?:defined\s+as|refers?\s+to|means?|consists?\s+of|where|"
    r"such\s+as|for\s+example|e\.g\.|because|therefore|however|"
    r"threshold|formula|equation|ratio|percent|%)\b|\d)",
    re.IGNORECASE,
)

_DEDUP_DOUBLE_CONSONANTS = {"t", "p", "m", "n", "r", "g", "d", "b"}
_VOWELS = {"a", "e", "i", "o", "u"}


def _stem_token(word: str) -> str:
    """Lightweight zero-dependency English suffix stemmer for query matching."""
    w = word.lower().strip("'-_.")
    if len(w) <= 3 or any(ch.isdigit() for ch in w):
        return w

    # Step 1: plurals / 3rd-person singular.
    if w.endswith("ies") and len(w) >= 5:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "shes", "ches", "xes", "zes")) and len(w) >= 5:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) >= 4:
        w = w[:-1]

    # Step 2: longest-first derivational/inflectional suffix rules.
    rules: list[tuple[tuple[str, ...], str, int]] = [
        (
            ("ization", "izing", "ized", "izer", "ize", "isation", "ising", "ised", "iser", "ise"),
            "",
            4,
        ),
        (("ification", "ifying", "ified", "ify"), "if", 4),
        (("ational", "ation", "ating", "ated", "ator", "ate"), "", 4),
        (("uction",), "uc", 3),
        (("ssion",), "ss", 4),
        (("ition", "tion", "sion"), "", 4),
        (("tural", "ture"), "t", 4),
        (("ency", "ence", "ent"), "en", 4),
        (("ment", "ity", "ness", "acy", "ance", "ancy"), "", 4),
        (("ingly", "edly", "ally", "ly", "able", "ible", "ical", "al"), "", 4),
    ]
    matched_rule = False
    for suffixes, repl, min_stem in rules:
        for suf in suffixes:
            if w.endswith(suf) and len(w) - len(suf) >= min_stem:
                w = w[: -len(suf)] + repl
                matched_rule = True
                break
        if matched_rule:
            break

    if not matched_rule:
        if w.endswith("ing") and len(w) - 3 >= 4:
            stem = w[:-3]
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] in _DEDUP_DOUBLE_CONSONANTS:
                stem = stem[:-1]
            w = stem
        elif w.endswith("ied") and len(w) - 3 >= 4:
            w = w[:-3] + "y"
        elif w.endswith("ed") and len(w) - 2 >= 4:
            stem = w[:-2]
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] in _DEDUP_DOUBLE_CONSONANTS:
                stem = stem[:-1]
            w = stem
        elif w.endswith(("er", "or")) and len(w) - 2 >= 5:
            stem = w[:-2]
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] in _DEDUP_DOUBLE_CONSONANTS:
                stem = stem[:-1]
            w = stem

    if w.endswith("y") and len(w) - 1 >= 5:
        w = w[:-1]
    elif w.endswith("e") and len(w) - 1 >= 4 and w[-2] not in _VOWELS:
        w = w[:-1]
    return w


def _tokenize_for_matching(text: str) -> list[str]:
    """Tokenize and stem text while preserving compound technical terms."""
    out: list[str] = []
    for raw in _QUERY_TOKEN_RE.findall((text or "").lower()):
        if "-" in raw or "_" in raw:
            out.append(raw)
            for part in re.split(r"[-_]+", raw):
                if len(part) >= 2:
                    out.append(_stem_token(part))
        else:
            out.append(_stem_token(raw))
    return out


def _extract_num_unit_pairs(text: str) -> Counter:
    pairs = Counter()
    for num, unit in _FACT_NUM_UNIT_RE.findall(text or ""):
        u = (unit or "").lower()
        u = _UNIT_NORM.get(u, u)
        pairs[(num.replace(",", ""), u)] += 1
    return pairs


def _extract_polarities(alpha_words: list[str]) -> dict[str, set[int]]:
    word_set = set(alpha_words)
    polarities: dict[str, set[int]] = {}
    for label, pos_words, neg_words in _ANTONYM_PAIRS:
        sides: set[int] = set()
        if word_set & pos_words:
            sides.add(1)
        if word_set & neg_words:
            sides.add(-1)
        if sides:
            polarities[label] = sides
    return polarities


def _extract_causal_relation(sentence: str) -> tuple[str, frozenset[str], frozenset[str]] | None:
    m = _CAUSAL_VERB_RE.search(sentence or "")
    if not m:
        return None
    left_raw = sentence[: m.start()].strip()
    right_raw = sentence[m.end() :].strip()
    left = frozenset(
        _stem_token(w)
        for w in _QUERY_TOKEN_RE.findall(left_raw.lower())
        if w not in _QUERY_INSTRUCTION_STOPWORDS and w not in SAFE_STOPWORDS and len(w) >= 2
    )
    right = frozenset(
        _stem_token(w)
        for w in _QUERY_TOKEN_RE.findall(right_raw.lower())
        if w not in _QUERY_INSTRUCTION_STOPWORDS and w not in SAFE_STOPWORDS and len(w) >= 2
    )
    if not left or not right or left == right:
        return None
    verb = re.sub(r"\s+", " ", m.group(1).lower())
    return (verb, left, right)


def _extract_fact_entities(sentence: str) -> frozenset[str]:
    entities = set()
    for ent in _TECH_ENTITY_RE.findall(sentence or ""):
        if ent in _NON_ENTITY_WORDS or len(ent) < 2:
            continue
        entities.add(ent.lower())
    return frozenset(entities)


def _extract_fact_signature(sentence: str) -> dict:
    """Extract factual markers that must match before two sentences may merge."""
    low = sentence.lower()
    numbers = _extract_num_unit_pairs(sentence)
    months = {m[:3] for m in _FACT_DATE_MONTH_RE.findall(low)}
    alpha_words = _FACT_ALPHA_WORD_RE.findall(low)
    negations = Counter(w for w in alpha_words if w in _FACT_NEGATION_WORDS)
    conditions = {w for w in alpha_words if w in _FACT_CONDITION_WORDS}
    operators = Counter(_FACT_OPERATOR_RE.findall(sentence))
    polarities = _extract_polarities(alpha_words)
    entities = _extract_fact_entities(sentence)
    causal = _extract_causal_relation(sentence)
    return {
        "numbers": numbers,
        "months": months,
        "negations": negations,
        "conditions": conditions,
        "operators": operators,
        "polarities": polarities,
        "entities": entities,
        "causal": causal,
    }


def _has_conflicting_facts(s1: str | dict, s2: str | dict) -> bool:
    """Return True if two sentences differ in numbers, units, dates, negations, conditions, polarity, entities, or causal order."""
    sig1 = s1 if isinstance(s1, dict) else _extract_fact_signature(s1)
    sig2 = s2 if isinstance(s2, dict) else _extract_fact_signature(s2)

    if (
        sig1["numbers"] != sig2["numbers"]
        or sig1["months"] != sig2["months"]
        or sig1["negations"] != sig2["negations"]
        or sig1["conditions"] != sig2["conditions"]
        or sig1["operators"] != sig2["operators"]
    ):
        return True

    # Antonym polarity conflicts (only when the same dimension shifts sides).
    pol1 = sig1.get("polarities") or {}
    pol2 = sig2.get("polarities") or {}
    for label in set(pol1) & set(pol2):
        if pol1[label] != pol2[label]:
            return True

    # Distinct opposing technical entities/subjects (adding a new entity to a
    # vague sentence is allowed, swapping GPT-4o <-> Claude is blocked).
    e1 = sig1.get("entities") or frozenset()
    e2 = sig2.get("entities") or frozenset()
    if (e1 - e2) and (e2 - e1):
        return True

    # Cause-and-effect / input-output reversal around causal/transform verbs.
    c1 = sig1.get("causal")
    c2 = sig2.get("causal")
    if c1 is not None and c2 is not None:
        _, l1, r1 = c1
        _, l2, r2 = c2
        if l1 == r2 and r1 == l2:
            return True

    return False


def _build_synonym_stem_map() -> dict[str, frozenset[str]]:
    raw_map: dict[str, set[str]] = {}
    for group in _SYNONYM_GROUPS:
        stems = {_stem_token(w) for w in group}
        for s in stems:
            raw_map.setdefault(s, set()).update(stems - {s})
    return {k: frozenset(v) for k, v in raw_map.items()}


_SYNONYM_STEM_MAP = _build_synonym_stem_map()


def _is_heading_sentence(sentence: str) -> bool:
    s = sentence.strip()
    if not s or _YEAR_START_RE.match(s):
        return False
    stripped = _PAGE_MARKER_RE.sub("", s).strip()
    if len(stripped.split()) > 16:
        return False
    return bool(_NUMBERED_HEADING_RE.match(s) or _NAMED_HEADING_RE.match(s))


def _is_structural_start(sentence: str) -> bool:
    s = sentence.strip()
    return bool(
        s.startswith("[Page ")
        or s.startswith("•")
        or re.match(r"^\[\d+\]\s+", s)
        or _is_heading_sentence(s)
        or _PROTECTED_MARKER_RE.match(s)
    )


def _strip_page_prefix(sentence: str) -> str:
    return _PAGE_MARKER_RE.sub("", sentence).strip()


@dataclass(frozen=True)
class _SimilarityIndex:
    """Immutable L2-normalized sparse TF-IDF representation of a sentence list."""

    matrix: object
    use_english_stopwords: bool


@dataclass(frozen=True)
class _QueryIndex:
    """Immutable fitted stemmed TF-IDF representation for query relevance scoring."""

    vectorizer: TfidfVectorizer
    doc_matrix: object
    stemmed_tokens: tuple[tuple[str, ...], ...]
    vocab: dict
    idf: np.ndarray
    fallback_idf: float


class SemanticOptimizer:
    def __init__(
        self,
        similarity_threshold=0.86,
        counter: TokenCounter | None = None,
        enable_cache: bool = True,
        max_cache_entries: int = 8,
    ):
        self.similarity_threshold = similarity_threshold
        self.counter = counter or TokenCounter()
        self._enable_cache = bool(enable_cache)
        self._max_cache_entries = max(0, int(max_cache_entries))
        self._cache_lock = threading.Lock()
        self._sim_cache: OrderedDict[str, _SimilarityIndex] = OrderedDict()
        self._query_cache: OrderedDict[str, _QueryIndex] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    def clear_cache(self) -> None:
        """Clear instance-scoped TF-IDF caches."""
        with self._cache_lock:
            self._sim_cache.clear()
            self._query_cache.clear()

    def cache_stats(self) -> dict:
        """Return instance-scoped cache sizing and hit/miss counters."""
        with self._cache_lock:
            return {
                "enabled": self._enable_cache,
                "max_entries": self._max_cache_entries,
                "sim_entries": len(self._sim_cache),
                "query_entries": len(self._query_cache),
                "hits": self._cache_hits,
                "misses": self._cache_misses,
            }

    @staticmethod
    def _sentences_digest(sentences: list[str], namespace: str) -> str:
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(namespace.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(len(sentences)).encode("ascii"))
        hasher.update(b"\x00")
        for s in sentences:
            encoded = s.encode("utf-8", errors="surrogatepass")
            hasher.update(str(len(encoded)).encode("ascii"))
            hasher.update(b":")
            hasher.update(encoded)
            hasher.update(b"\x1f")
        return hasher.hexdigest()

    def _get_similarity_index(self, sentences: list[str]) -> _SimilarityIndex | None:
        if not sentences:
            return None

        use_cache = self._enable_cache and self._max_cache_entries > 0
        key = self._sentences_digest(sentences, "sim:ng1-2:en-sw") if use_cache else ""
        if use_cache:
            with self._cache_lock:
                cached = self._sim_cache.get(key)
                if cached is not None:
                    self._sim_cache.move_to_end(key)
                    self._cache_hits += 1
                    return cached
                self._cache_misses += 1

        index: _SimilarityIndex | None = None
        try:
            matrix = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                stop_words="english",
            ).fit_transform(sentences).tocsr()
            index = _SimilarityIndex(matrix=matrix, use_english_stopwords=True)
        except Exception:
            try:
                matrix = TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                ).fit_transform(sentences).tocsr()
                index = _SimilarityIndex(matrix=matrix, use_english_stopwords=False)
            except Exception:
                return None

        if use_cache and index is not None:
            with self._cache_lock:
                self._sim_cache[key] = index
                self._sim_cache.move_to_end(key)
                while len(self._sim_cache) > self._max_cache_entries:
                    self._sim_cache.popitem(last=False)
        return index

    def _get_query_index(self, sentences: list[str]) -> _QueryIndex | None:
        if not sentences:
            return None

        use_cache = self._enable_cache and self._max_cache_entries > 0
        key = self._sentences_digest(sentences, "qry:ng1-2:sublinear:stem") if use_cache else ""
        if use_cache:
            with self._cache_lock:
                cached = self._query_cache.get(key)
                if cached is not None:
                    self._query_cache.move_to_end(key)
                    self._cache_hits += 1
                    return cached
                self._cache_misses += 1

        stemmed_tokens = tuple(tuple(_tokenize_for_matching(s)) for s in sentences)
        stemmed_docs = [" ".join(toks) for toks in stemmed_tokens]
        try:
            vec = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-z0-9][a-z0-9_-]*\b",
            )
            doc_matrix = vec.fit_transform(stemmed_docs).tocsr()
            index = _QueryIndex(
                vectorizer=vec,
                doc_matrix=doc_matrix,
                stemmed_tokens=stemmed_tokens,
                vocab=dict(vec.vocabulary_),
                idf=np.asarray(vec.idf_, dtype=np.float64),
                fallback_idf=float(math.log((len(sentences) + 1.0) / 1.0) + 1.0),
            )
        except Exception:
            return None

        if use_cache:
            with self._cache_lock:
                self._query_cache[key] = index
                self._query_cache.move_to_end(key)
                while len(self._query_cache) > self._max_cache_entries:
                    self._query_cache.popitem(last=False)
        return index

    def optimize(
        self,
        text: str,
        target_reduction=0.45,
        query: str = "",
        protected_blocks: list[str] | None = None,
        max_context_tokens: int | None = None,
        raw_content_tokens: int | None = None,
    ):
        normalized = self.normalize(text)
        compact = self.compact_phrases(normalized)

        # Light grammar-preserving mode keeps articles/fillers intact when
        # the user only asks for mild compression (<= 25%).
        light_mode = target_reduction <= 0.25
        query_info = self.parse_query(query)
        sentences_raw = self.split_sentences(compact)
        original_sentence_count = (
            len(sentences_raw)
            if compact == normalized
            else len(self.split_sentences(normalized))
        )

        # Compute request-scoped TF-IDF indexes once and reuse across
        # deduplication, query relevance ranking, and MMR selection.
        sim_index = self._get_similarity_index(sentences_raw) if len(sentences_raw) > 1 else None
        raw_q_rel = (
            self.compute_query_relevance(sentences_raw, query_info)
            if query_info["is_specific"] and sentences_raw
            else [0.0] * len(sentences_raw)
        )
        deduped_raw, duplicate_count, kept_indices = self.deduplicate(
            sentences_raw,
            query=query,
            _return_indices=True,
            _q_rel=raw_q_rel,
            _sim_index=sim_index,
        )
        deduped_q_rel = [raw_q_rel[i] for i in kept_indices]

        # Identify section membership & front-matter boilerplate on the clean
        # sentences BEFORE stopword reduction so heading cues remain accurate.
        ranked = self.rank_sentences(
            deduped_raw,
            query=query,
            _q_rel=deduped_q_rel,
            _query_info=query_info,
        )
        max_q_rel = max(deduped_q_rel, default=0.0)
        query_rel_map = (
            {
                idx: min(1.0, r / max(max_q_rel, 0.25))
                for idx, r in enumerate(deduped_q_rel)
            }
            if query_info["is_specific"] and max_q_rel > 0.0
            else None
        )
        budget_ratio = max(0.05, min(1.0, 1.0 - float(target_reduction)))

        protected_tokens = sum(self.counter.count(b) for b in (protected_blocks or []))
        if raw_content_tokens is not None:
            base_content_tokens = max(0, int(raw_content_tokens))
        elif protected_blocks:
            prose_only = _PROTECTED_MARKER_RE.sub("", normalized)
            base_content_tokens = self.counter.count(prose_only) + protected_tokens
        else:
            base_content_tokens = self.counter.count(normalized)

        ratio_target_tokens = (
            max(1, int(round(base_content_tokens * budget_ratio)))
            if base_content_tokens > 0
            else 0
        )
        effective_content_budget = (
            min(ratio_target_tokens, max(0, int(max_context_tokens)))
            if max_context_tokens is not None
            else ratio_target_tokens
        )
        protected_exceeds_budget = (
            protected_tokens > 0 and protected_tokens > effective_content_budget
        )

        ranked_optional = [
            (score, idx, s)
            for score, idx, s in ranked
            if not _PROTECTED_MARKER_RE.search(s)
        ]
        sentence_tokens: dict[int, int] = {}
        for _, idx, s in ranked_optional:
            cost_text = s if light_mode else self.safe_stopword_reduction(s)
            sentence_tokens[idx] = self.counter.count(cost_text)

        raw_prose_tokens = sum(sentence_tokens.values())
        if max_context_tokens is None and raw_prose_tokens <= 55:
            available_prose_budget = max(
                raw_prose_tokens,
                effective_content_budget - protected_tokens,
            )
        elif max_context_tokens is None and not protected_exceeds_budget:
            net_budget = effective_content_budget - protected_tokens
            sep_reserve = (
                min(
                    len(protected_blocks or []) * 2 + max(0, len(ranked_optional) // 10),
                    max(0, net_budget // 10),
                )
                if net_budget > 80
                else 0
            )
            available_prose_budget = max(
                min(40, raw_prose_tokens),
                net_budget - sep_reserve,
            )
        else:
            available_prose_budget = max(0, effective_content_budget - protected_tokens)

        opt_sim_matrix = None
        if sim_index is not None and len(ranked_optional) > 1:
            opt_raw_indices = [
                kept_indices[idx]
                for _, idx, _ in sorted(ranked_optional, key=lambda item: item[1])
            ]
            opt_sim_matrix = sim_index.matrix[opt_raw_indices]

        selected = self.select_redundancy_aware(
            ranked,
            budget_ratio,
            token_budget=available_prose_budget,
            sentence_tokens=sentence_tokens,
            hard_budget=(max_context_tokens is not None),
            has_mandatory=(protected_tokens > 0),
            query_mode=query_info["intent"],
            query_relevance=query_rel_map,
            _sim_matrix=opt_sim_matrix,
        )
        compressed_stage = self._join_sentences(selected)

        if light_mode:
            reduced = compressed_stage
            final = self.restore_readability(compressed_stage)
        else:
            reduced = self.safe_stopword_reduction(compressed_stage)
            final = self.restore_readability(reduced)

        stages = {
            "raw": text,
            "normalized": normalized,
            "phrase_compaction": compact,
            "deduplicated": self._join_sentences(deduped_raw),
            "semantic_selection": compressed_stage,
            "safe_word_reduction": reduced,
            "final": final,
        }

        return {
            "text": final,
            "stages": stages,
            "duplicate_sentences_removed": duplicate_count,
            "original_sentence_count": original_sentence_count,
            "optimized_sentence_count": len(self.split_sentences(final)),
            "light_mode": light_mode,
            "query_aware": query_info["is_specific"],
            "query_intent": query_info["intent"],
            "ranked_optional": ranked_optional,
            "budget_meta": {
                "requested_content_tokens": effective_content_budget,
                "protected_tokens": protected_tokens,
                "protected_exceeds_budget": protected_exceeds_budget,
            },
        }

    @staticmethod
    def _nfkc_preserve_math(text: str) -> str:
        """Apply NFKC normalization while leaving LaTeX, code, URLs, and Unicode superscripts/subscripts intact."""
        parts = _NFKC_SKIP_RE.split(text)
        out = []
        for idx, part in enumerate(parts):
            if not part:
                continue
            if idx % 2 == 1:
                out.append(part)
            else:
                out.append(unicodedata.normalize("NFKC", part))
        return "".join(out)

    def normalize(self, text: str) -> str:
        """Normalize Unicode ligatures, quotes, and spaces while preserving math and paragraph structure."""
        text = (
            text.replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\u200b", "")
            .replace("\ufeff", "")
        )
        text = self._nfkc_preserve_math(text)
        text = (
            text.replace("\u00a0", " ")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
        )
        text = "".join(
            " " if ord(ch) < 32 and ch not in "\n\t" else ch
            for ch in text
        )
        lines = [_HORIZ_WS_RE.sub(" ", line).strip() for line in text.split("\n")]
        cleaned = "\n".join(lines)
        return _MULTI_NL_RE.sub("\n\n", cleaned).strip()

    def compact_phrases(self, text: str) -> str:
        for pattern, replacement in _PHRASE_PATTERNS:
            if replacement:
                def _sub(match, repl=replacement):
                    orig = match.group(0)
                    if orig and orig[0].isupper() and repl[0].islower():
                        return repl[0].upper() + repl[1:]
                    return repl
                text = pattern.sub(_sub, text)
            else:
                # Handle sentence-initial capitalization when dropping filler lead-ins
                new_parts = []
                last = 0
                for m in pattern.finditer(text):
                    new_parts.append(text[last:m.start()])
                    prefix = text[:m.start()].rstrip()
                    at_start = not prefix or prefix.endswith((".", "!", "?", "\n"))
                    after = text[m.end():]
                    if at_start and after and after[0].islower():
                        new_parts.append(after[0].upper())
                        last = m.end() + 1
                    else:
                        last = m.end()
                new_parts.append(text[last:])
                text = "".join(new_parts)
        # Clean double spaces left by empty-string phrase removals without eating newlines.
        return "\n".join(_HORIZ_WS_RE.sub(" ", line).strip() for line in text.split("\n"))

    def safe_stopword_reduction(self, text: str) -> str:
        out_lines = []
        for line in text.split("\n"):
            if not line.strip():
                out_lines.append("")
                continue
            if _PROTECTED_MARKER_RE.search(line):
                out_lines.append(line.strip())
                continue
            tokens = _TOKEN_RE.findall(line)
            kept = []
            at_sentence_start = True
            capitalize_next = False
            for token in tokens:
                low = token.lower()
                if low in PROTECTED or low not in SAFE_STOPWORDS:
                    if capitalize_next and token.isalpha() and token.islower():
                        token = token[0].upper() + token[1:]
                    kept.append(token)
                    capitalize_next = False
                    if token in (".", "!", "?"):
                        at_sentence_start = True
                    elif token == "]" and len(kept) >= 3 and kept[-3].lower() == "page":
                        at_sentence_start = True
                    else:
                        at_sentence_start = False
                elif at_sentence_start and token and token[0].isupper():
                    capitalize_next = True
            out_lines.append(self._tidy_line_spacing(" ".join(kept)))
        return _MULTI_NL_RE.sub("\n\n", "\n".join(out_lines)).strip()

    def _split_block_sentences(self, block: str) -> list[str]:
        """Split a paragraph block into sentences without breaking abbreviations or file extensions."""
        text = re.sub(r"[ \t]*\n[ \t]*", " ", block).strip()
        if not text:
            return []
        if _PROTECTED_MARKER_RE.search(text):
            # Split around protected placeholders so each marker stays standalone
            # while surrounding prose keeps sentence boundaries intact.
            parts = re.split(r"(TFPROTECTEDSTART\s*\d+\s*TFPROTECTEDEND\.?)", text)
            result = []
            for part in parts:
                p = part.strip()
                if not p:
                    continue
                if _PROTECTED_MARKER_RE.fullmatch(p.rstrip(".")):
                    result.append(p)
                else:
                    result.extend(self._split_block_sentences(p))
            return result

        # Keep reference entries ("[1] A. Vaswani et al., ...") intact as one unit.
        if re.match(r"^\[\d+\]\s+", text):
            return [text]

        sentences: list[str] = []
        start = 0
        for match in _CANDIDATE_SENT_END_RE.finditer(text):
            end_punct_pos = match.end(1)
            prefix = text[start:end_punct_pos]
            after = text[match.end():]
            # Never split inside "(.txt" or abbreviations / initials / section numbers.
            if prefix.rstrip().endswith("(") or after.startswith("."):
                continue
            if match.group(1) == "." and _ABBREV_END_RE.search(prefix):
                continue
            # Also avoid splitting right after a tiny 1-char lowercase token + dot if followed by lowercase
            if match.group(1) == "." and after and after[0].islower():
                continue
            chunk = text[start:end_punct_pos].strip()
            if chunk:
                sentences.append(chunk)
            start = match.end()

        tail = text[start:].strip()
        if tail:
            sentences.append(tail)
        return sentences

    @staticmethod
    def _is_standalone_body_heading(line: str) -> bool:
        stripped = _strip_page_prefix(line)
        return bool(
            _is_heading_sentence(line)
            and not _FRONT_MATTER_HEADING_RE.match(stripped)
            and not re.search(r"\s+\d{1,3}$", line)
            and not line.endswith((".", "!", "?"))
        )

    @classmethod
    def _split_heading_subblocks(cls, block: str) -> list[str]:
        if "\n" not in block:
            return [block]
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        subblocks: list[str] = []
        buf: list[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if (
                re.fullmatch(r"\[Page\s+\d+[^\]]*\]", line)
                and i + 1 < len(lines)
                and cls._is_standalone_body_heading(lines[i + 1])
            ):
                if buf:
                    subblocks.append("\n".join(buf))
                    buf = []
                subblocks.append(f"{line} {lines[i + 1]}")
                i += 2
                continue
            if cls._is_standalone_body_heading(line):
                if buf:
                    subblocks.append("\n".join(buf))
                    buf = []
                subblocks.append(line)
            else:
                buf.append(line)
            i += 1
        if buf:
            subblocks.append("\n".join(buf))
        return subblocks

    def split_sentences(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        blocks = [b.strip() for b in _BLOCK_BOUNDARY_RE.split(text.strip()) if b.strip()]
        out: list[str] = []
        for block in blocks:
            for sub in self._split_heading_subblocks(block):
                out.extend(self._split_block_sentences(sub))
        return out

    def parse_query(self, query: str) -> dict:
        """Extract substantive query terms/stems and classify intent."""
        raw = (query or "").strip()
        terms: list[str] = []
        seen_terms: set[str] = set()
        stems: list[str] = []

        for tok in _QUERY_TOKEN_RE.findall(raw.lower()):
            if tok in _QUERY_INSTRUCTION_STOPWORDS or tok in _QUERY_DOC_WORDS:
                continue
            if len(tok) < 2 and not tok.isdigit():
                continue
            if tok not in seen_terms:
                seen_terms.add(tok)
                terms.append(tok)
            if "-" in tok or "_" in tok:
                stems.append(tok)
                for part in re.split(r"[-_]+", tok):
                    if (
                        len(part) >= 2
                        and part not in _QUERY_INSTRUCTION_STOPWORDS
                        and part not in _QUERY_DOC_WORDS
                    ):
                        stems.append(_stem_token(part))
            else:
                stems.append(_stem_token(tok))

        # Deduplicate stems while preserving order.
        unique_stems = list(dict.fromkeys(stems))
        if not terms:
            intent = "general"
            is_specific = False
        elif _QUERY_INTERROGATIVE_RE.search(raw):
            intent = "factual"
            is_specific = True
        else:
            intent = "topic"
            is_specific = True

        return {
            "raw": raw,
            "intent": intent,
            "is_specific": is_specific,
            "terms": terms,
            "stems": unique_stems,
            "stem_set": set(unique_stems),
        }

    def compute_query_relevance(
        self,
        sentences: list[str],
        query: str | dict,
        _query_index: _QueryIndex | None = None,
    ) -> list[float]:
        """Compute [0, 1] query relevance per sentence using stemmed TF-IDF cosine + IDF concept coverage."""
        query_info = query if isinstance(query, dict) else self.parse_query(query)
        if not query_info["is_specific"] or not sentences:
            return [0.0] * len(sentences)

        stemmed_query = " ".join(query_info["stems"])
        if not stemmed_query.strip():
            return [0.0] * len(sentences)

        q_index = _query_index if _query_index is not None else self._get_query_index(sentences)
        if q_index is None:
            return [0.0] * len(sentences)

        # Exact stemmed query matches get weight 1.0; curated domain synonyms
        # expand recall at an attenuated weight (0.65) so exact terms always rank higher.
        query_stem_set = query_info["stem_set"]
        synonym_stems: set[str] = set()
        for q_stem in query_stem_set:
            synonym_stems.update(_SYNONYM_STEM_MAP.get(q_stem, ()))
        synonym_stems -= query_stem_set

        expanded_query = " ".join(query_info["stems"] + sorted(synonym_stems))
        try:
            q_vec_exact = q_index.vectorizer.transform([stemmed_query])
            cos_exact = q_index.doc_matrix.dot(q_vec_exact.T).toarray().ravel()
            if synonym_stems:
                q_vec_syn = q_index.vectorizer.transform([" ".join(sorted(synonym_stems))])
                cos_syn = q_index.doc_matrix.dot(q_vec_syn.T).toarray().ravel()
            else:
                cos_syn = None
        except Exception:
            return [0.0] * len(sentences)

        vocab = q_index.vocab
        idf = q_index.idf
        fallback_idf = q_index.fallback_idf
        term_weights = {
            q: float(idf[vocab[q]]) if q in vocab else fallback_idf
            for q in query_stem_set
        }
        total_weight = sum(term_weights.values()) or 1.0
        syn_weights = {
            s: (float(idf[vocab[s]]) if s in vocab else fallback_idf) * 0.65
            for s in synonym_stems
        }

        scores: list[float] = []
        for idx, sentence in enumerate(sentences):
            if _PROTECTED_MARKER_RE.search(sentence):
                scores.append(0.0)
                continue
            sent_stems = set(q_index.stemmed_tokens[idx])
            matched = query_stem_set & sent_stems
            exact_cov = sum(term_weights[q] for q in matched) / total_weight
            syn_cov = 0.0
            if synonym_stems and not matched:
                syn_matched = synonym_stems & sent_stems
                if syn_matched:
                    syn_cov = min(
                        0.70,
                        sum(syn_weights[s] for s in syn_matched) / total_weight,
                    )
            cos_score = float(cos_exact[idx])
            if cos_syn is not None:
                cos_score = max(cos_score, 0.65 * float(cos_syn[idx]))
            coverage = max(exact_cov, syn_cov)
            rel = 0.60 * cos_score + 0.40 * coverage
            scores.append(max(0.0, min(1.0, rel)))
        return scores

    @staticmethod
    def _sentence_informativeness(sentence: str) -> float:
        """Estimate clarity and information density for deduplication tie-breaking."""
        words = _WORD_RE.findall(sentence.lower())
        if not words:
            return 0.0
        content_words = {
            w for w in words
            if w not in SAFE_STOPWORDS and w not in _QUERY_INSTRUCTION_STOPWORDS
        }
        richness = min(2.0, len(content_words) * 0.15)
        numeric_bonus = 0.5 if _NUMERIC_RE.search(sentence) else 0.0
        entity_bonus = min(1.0, len(_TECH_ENTITY_RE.findall(sentence)) * 0.35)
        tech_bonus = 0.5 if (
            _TECHNICAL_CONSTRAINT_RE.search(sentence) or _PROTECTED_RE.search(sentence)
        ) else 0.0
        length_penalty = 0.02 * max(0, len(words) - 45)
        return richness + numeric_bonus + entity_bonus + tech_bonus - length_penalty

    def deduplicate(
        self,
        sentences: list[str],
        query: str = "",
        _return_indices: bool = False,
        _q_rel: list[float] | None = None,
        _sim_index: _SimilarityIndex | None = None,
    ):
        if len(sentences) <= 1:
            if _return_indices:
                return sentences, 0, list(range(len(sentences)))
            return sentences, 0

        if _q_rel is not None:
            q_rel = _q_rel
        else:
            query_info = self.parse_query(query)
            q_rel = self.compute_query_relevance(sentences, query_info)

        sim_index = _sim_index if _sim_index is not None else self._get_similarity_index(sentences)
        if sim_index is None:
            if _return_indices:
                return sentences, 0, list(range(len(sentences)))
            return sentences, 0

        # Precompute fixed flags once (O(N)) and compute sparse CSR similarities.
        is_fixed = [
            bool(_PROTECTED_MARKER_RE.search(s) or _is_heading_sentence(s))
            for s in sentences
        ]
        try:
            sims_csr = (sim_index.matrix @ sim_index.matrix.T).tocsr()
        except Exception:
            if _return_indices:
                return sentences, 0, list(range(len(sentences)))
            return sentences, 0

        indptr = sims_csr.indptr
        indices = sims_csr.indices
        data = sims_csr.data
        threshold = self.similarity_threshold

        # Lazily compute fact signatures and informativeness only for candidates
        # that actually pass the similarity threshold.
        fact_sigs: dict[int, dict] = {}
        info_scores: dict[int, float] = {}

        def _get_fact(idx: int) -> dict:
            sig = fact_sigs.get(idx)
            if sig is None:
                sig = _extract_fact_signature(sentences[idx])
                fact_sigs[idx] = sig
            return sig

        def _get_info(idx: int) -> float:
            val = info_scores.get(idx)
            if val is None:
                val = self._sentence_informativeness(sentences[idx])
                info_scores[idx] = val
            return val

        kept: list[int] = []
        kept_pos_by_idx: dict[int, int] = {}
        removed = 0
        for i in range(len(sentences)):
            if is_fixed[i]:
                kept_pos_by_idx[i] = len(kept)
                kept.append(i)
                continue

            row_start = int(indptr[i])
            row_end = int(indptr[i + 1])
            best_kept_pos: int | None = None
            best_sim = -1.0

            for k in range(row_start, row_end):
                col = int(indices[k])
                if col >= i or is_fixed[col]:
                    continue
                pos = kept_pos_by_idx.get(col)
                if pos is None:
                    continue
                sim = float(data[k])
                if sim < threshold:
                    continue
                if _has_conflicting_facts(_get_fact(i), _get_fact(col)):
                    continue
                if sim > best_sim or (sim == best_sim and best_kept_pos is not None and pos < best_kept_pos):
                    best_sim = sim
                    best_kept_pos = pos

            if best_kept_pos is None:
                kept_pos_by_idx[i] = len(kept)
                kept.append(i)
            else:
                removed += 1
                j = kept[best_kept_pos]
                if q_rel[i] > q_rel[j] + 0.03:
                    del kept_pos_by_idx[j]
                    kept[best_kept_pos] = i
                    kept_pos_by_idx[i] = best_kept_pos
                elif abs(q_rel[i] - q_rel[j]) <= 0.03 and _get_info(i) > _get_info(j) + 0.05:
                    del kept_pos_by_idx[j]
                    kept[best_kept_pos] = i
                    kept_pos_by_idx[i] = best_kept_pos

        kept_indices = sorted(kept)
        deduped = [sentences[k] for k in kept_indices]
        if _return_indices:
            return deduped, removed, kept_indices
        return deduped, removed

    @staticmethod
    def _assign_sections(sentences: list[str]) -> tuple[list[int], set[int]]:
        """Assign each sentence a section ID and identify front-matter boilerplate sections."""
        section_ids: list[int] = []
        section_is_front: dict[int, bool] = {}
        current_sec = 0
        seen_body_heading = False

        for sentence in sentences:
            stripped = _strip_page_prefix(sentence)
            if _FRONT_MATTER_HEADING_RE.match(stripped):
                current_sec += 1
                section_is_front[current_sec] = True
            elif section_is_front.get(current_sec) and re.search(r"\s+\d{1,3}$", stripped):
                # Keep Table-of-Contents entries ("1 INTRODUCTION 1") inside the
                # front-matter block instead of starting spurious body sections.
                pass
            elif _is_heading_sentence(sentence):
                current_sec += 1
                is_cover = (not seen_body_heading) and bool(_COVER_PAGE_RE.search(sentence))
                section_is_front[current_sec] = is_cover
                if not is_cover:
                    seen_body_heading = True
            else:
                if current_sec not in section_is_front:
                    is_cover = (not seen_body_heading) and bool(_COVER_PAGE_RE.search(sentence))
                    section_is_front[current_sec] = is_cover
                elif not seen_body_heading and _COVER_PAGE_RE.search(sentence):
                    section_is_front[current_sec] = True
            section_ids.append(current_sec)

        front_ids = {sid for sid, flag in section_is_front.items() if flag}
        return section_ids, front_ids

    def rank_sentences(
        self,
        sentences: list[str],
        query: str = "",
        _q_rel: list[float] | None = None,
        _query_info: dict | None = None,
    ):
        if not sentences:
            return []

        section_ids, front_ids = self._assign_sections(sentences)
        body_section_count = len(set(section_ids) - front_ids)
        suppress_front = body_section_count >= 3

        words = _WORD_RE.findall(" ".join(sentences).lower())
        word_freq = Counter(words)

        query_info = _query_info if _query_info is not None else self.parse_query(query)
        raw_q_rel = (
            _q_rel
            if _q_rel is not None
            else self.compute_query_relevance(sentences, query_info)
        )
        max_q_rel = max(raw_q_rel, default=0.0)
        use_query = query_info["is_specific"] and max_q_rel > 0.0

        base_items: list[tuple[float, int, str]] = []
        protected_items: list[tuple[float, int, str]] = []
        for idx, sentence in enumerate(sentences):
            if _PROTECTED_MARKER_RE.search(sentence):
                protected_items.append((1000.0, idx, sentence))
                continue

            sentence_words = _WORD_RE.findall(sentence.lower())
            if not sentence_words:
                continue

            freq_score = sum(
                math.log1p(word_freq[w])
                for w in sentence_words
            ) / math.sqrt(len(sentence_words))

            numeric_bonus = 0.7 if _NUMERIC_RE.search(sentence) else 0.0
            entity_bonus = min(1.2, len(_ENTITY_RE.findall(sentence)) * 0.12)

            matched_protected = {
                m.lower() for m in _PROTECTED_RE.findall(sentence)
            }
            protected_bonus = min(2.0, len(matched_protected) * 0.35)

            constraint_bonus = 1.5 if _TECHNICAL_CONSTRAINT_RE.search(sentence) else 0.0
            is_standalone_heading = _is_heading_sentence(sentence) and not (
                _strip_page_prefix(sentence).endswith((".", "!", "?"))
                and len(_strip_page_prefix(sentence).split()) > 6
            )
            heading_bonus = 1.2 if is_standalone_heading else 0.0
            length_penalty = 0.002 * max(0, len(sentence_words) - 40)

            base_score = (
                freq_score
                + numeric_bonus
                + entity_bonus
                + protected_bonus
                + constraint_bonus
                + heading_bonus
                - length_penalty
            )
            if suppress_front and section_ids[idx] in front_ids and not use_query:
                base_score *= 0.15

            base_items.append((base_score, idx, sentence))

        if not use_query:
            return sorted(protected_items + base_items, reverse=True)

        norm_rel = [min(1.0, r / max(max_q_rel, 0.25)) for r in raw_q_rel]
        if base_items:
            min_b = min(item[0] for item in base_items)
            max_b = max(item[0] for item in base_items)
            span_b = (max_b - min_b) or 1.0
        else:
            min_b, span_b = 0.0, 1.0

        # Aggregate section-level relevance from heading and body matches.
        sec_heading_rel: dict[int, float] = {}
        sec_body_rels: dict[int, list[float]] = {}
        for _, idx, sentence in base_items:
            sid = section_ids[idx]
            if _is_heading_sentence(sentence):
                sec_heading_rel[sid] = max(sec_heading_rel.get(sid, 0.0), norm_rel[idx])
            else:
                sec_body_rels.setdefault(sid, []).append(norm_rel[idx])

        sec_rel: dict[int, float] = {}
        for sid in set(section_ids):
            body_vals = sorted(sec_body_rels.get(sid, []), reverse=True)
            body_max = body_vals[0] if body_vals else 0.0
            top3 = body_vals[:3]
            top3_mean = (sum(top3) / len(top3)) if top3 else 0.0
            sec_rel[sid] = max(sec_heading_rel.get(sid, 0.0), 0.65 * body_max + 0.35 * top3_mean)

        direct_match_idxs = {idx for idx, r in enumerate(norm_rel) if r >= 0.35}

        scored: list[tuple[float, int, str]] = list(protected_items)
        for base_score, idx, sentence in base_items:
            norm_base = (base_score - min_b) / span_b
            sid = section_ids[idx]
            s_rel = sec_rel.get(sid, 0.0)
            sec_bonus = 0.18 * s_rel if s_rel >= 0.20 else 0.0

            neighbor_bonus = 0.0
            if idx not in direct_match_idxs and (
                (idx - 1 in direct_match_idxs and section_ids[idx - 1] == sid)
                or (idx + 1 in direct_match_idxs and section_ids[idx + 1] == sid)
            ):
                if (
                    _SUPPORTING_CONTEXT_RE.search(sentence)
                    or _PROTECTED_RE.search(sentence)
                    or _TECHNICAL_CONSTRAINT_RE.search(sentence)
                ):
                    neighbor_bonus = 0.22
                else:
                    neighbor_bonus = 0.14

            heading_rel_bonus = (
                0.12 * s_rel
                if _is_heading_sentence(sentence) and s_rel >= 0.20
                else 0.0
            )

            final_score = (
                0.25 * norm_base
                + 0.75 * norm_rel[idx]
                + sec_bonus
                + neighbor_bonus
                + heading_rel_bonus
            )
            if suppress_front and sid in front_ids and norm_rel[idx] < 0.35:
                final_score *= 0.15

            scored.append((final_score, idx, sentence))

        return sorted(scored, reverse=True)

    def select_redundancy_aware(
        self,
        ranked,
        budget_ratio,
        token_budget: int | None = None,
        sentence_tokens: dict[int, int] | None = None,
        hard_budget: bool = False,
        has_mandatory: bool = False,
        query_mode: str = "general",
        query_relevance: dict[int, float] | None = None,
        _sim_matrix=None,
    ):
        if not ranked:
            return []

        mandatory = [
            (idx, sentence)
            for _, idx, sentence in ranked
            if _PROTECTED_MARKER_RE.search(sentence)
        ]
        optional = [
            (score, idx, sentence)
            for score, idx, sentence in ranked
            if not _PROTECTED_MARKER_RE.search(sentence)
        ]

        selected = list(mandatory)
        if not optional:
            return [sentence for _, sentence in sorted(selected)]

        if token_budget is not None and token_budget <= 0:
            return [sentence for _, sentence in sorted(selected)]

        # Reconstruct ordered optional list to assign section IDs accurately.
        optional_by_idx = sorted(optional, key=lambda item: item[1])
        ordered_sentences = [item[2] for item in optional_by_idx]
        n_opt = len(ordered_sentences)
        idx_to_pos = {item[1]: pos for pos, item in enumerate(optional_by_idx)}
        pos_sec_ids, front_ids = self._assign_sections(ordered_sentences)
        body_secs = sorted(set(pos_sec_ids) - front_ids)

        is_query_focused = (
            query_mode in {"factual", "topic"}
            and bool(query_relevance)
            and max(query_relevance.values(), default=0.0) > 0.0
        )
        use_stratified = (not is_query_focused) and (len(body_secs) >= 3)

        sent_tokens = [
            sentence_tokens[item[1]]
            if sentence_tokens is not None and item[1] in sentence_tokens
            else self.counter.count(item[2])
            for item in optional_by_idx
        ]
        original_tokens = sum(sent_tokens)
        target_tokens = (
            token_budget
            if token_budget is not None
            else max(1, int(round(original_tokens * budget_ratio)))
        )

        # Reuse L2-normalized sparse TF-IDF matrix from optimize() when available
        # instead of refitting and allocating a dense M x M similarity matrix.
        sim_matrix = None
        if n_opt > 1:
            if _sim_matrix is not None:
                sim_matrix = _sim_matrix
            else:
                sim_index = self._get_similarity_index(ordered_sentences)
                sim_matrix = sim_index.matrix if sim_index is not None else None

        scores_arr = np.array([item[0] for item in optional_by_idx], dtype=np.float64)
        max_score = float(scores_arr.max()) or 1.0
        min_score = float(scores_arr.min())
        score_span = (max_score - min_score) or 1.0
        norm_scores = (scores_arr - min_score) / score_span

        sec_positions: dict[int, list[int]] = {}
        sec_total_tokens: dict[int, int] = Counter()
        for pos, sid in enumerate(pos_sec_ids):
            sec_positions.setdefault(sid, []).append(pos)
            if sid not in front_ids:
                sec_total_tokens[sid] += sent_tokens[pos]

        sec_share_budget: dict[int, float] = {
            sid: max(50.0, tok * budget_ratio * 1.35)
            for sid, tok in sec_total_tokens.items()
        }
        sec_saturated: set[int] = set()

        pos_q_rel = [
            query_relevance.get(item[1], 0.0) if query_relevance else 0.0
            for item in optional_by_idx
        ]
        relevant_secs: set[int] = set()
        score_by_pos = {idx_to_pos[idx]: score for score, idx, _ in optional}

        has_support_cue = (
            [
                bool(
                    _SUPPORTING_CONTEXT_RE.search(s)
                    or _PROTECTED_RE.search(s)
                    or _TECHNICAL_CONSTRAINT_RE.search(s)
                )
                for s in ordered_sentences
            ]
            if is_query_focused
            else []
        )
        is_dependent_expl = [
            bool(_DEPENDENT_EXPLANATION_RE.search(s))
            for s in ordered_sentences
        ]

        # Vectorized MMR state arrays (incremental sparse row updates).
        sent_tokens_arr = np.array(sent_tokens, dtype=np.int64)
        max_sim_by_pos = np.zeros(n_opt, dtype=np.float64)
        sat_penalties = np.zeros(n_opt, dtype=np.float64)
        continuity_bonuses = np.zeros(n_opt, dtype=np.float64)
        available = np.ones(n_opt, dtype=bool)

        picked_pos: list[int] = []
        picked_set: set[int] = set()
        sec_picked_tokens: dict[int, int] = Counter()
        selected_tokens = 0
        any_mandatory = has_mandatory or bool(mandatory)
        has_rel_picked = False

        def _mark_picked(pos: int):
            nonlocal selected_tokens, has_rel_picked
            picked_pos.append(pos)
            picked_set.add(pos)
            available[pos] = False
            sid = pos_sec_ids[pos]
            sec_picked_tokens[sid] += sent_tokens[pos]
            selected_tokens += sent_tokens[pos]
            if is_query_focused and pos_q_rel[pos] > 0.0:
                has_rel_picked = True
            if use_stratified and sid not in front_ids and sid not in sec_saturated:
                share = sec_share_budget.get(sid)
                if share is not None and sec_picked_tokens[sid] >= share:
                    sec_saturated.add(sid)
                    sat_penalties[sec_positions[sid]] = 0.25
            if is_query_focused and sid in relevant_secs and pos_q_rel[pos] >= 0.35:
                for nbr in (pos - 1, pos + 1):
                    if 0 <= nbr < n_opt and pos_sec_ids[nbr] == sid and has_support_cue[nbr]:
                        continuity_bonuses[nbr] = max(continuity_bonuses[nbr], 0.08)
            # Keep immediately following definitions / dependent explanations
            # attached to their anchor statement in both general and query modes.
            if pos + 1 < n_opt and pos_sec_ids[pos + 1] == sid and is_dependent_expl[pos + 1]:
                continuity_bonuses[pos + 1] = max(continuity_bonuses[pos + 1], 0.12)
            if sim_matrix is not None:
                row = sim_matrix.dot(sim_matrix[pos].T).toarray().ravel()
                np.maximum(max_sim_by_pos, row, out=max_sim_by_pos)

        if is_query_focused:
            # Query-focused Pass 1: prioritize relevant sections (heading + top
            # matching sentence) instead of forcing equal representation from
            # unrelated chapters.
            sec_rel: dict[int, float] = {
                sid: max(pos_q_rel[p] for p in positions)
                for sid, positions in sec_positions.items()
            }
            max_sec_rel = max(sec_rel.values(), default=0.0)
            rel_threshold = max(0.20, 0.35 * max_sec_rel)
            ordered_rel_secs = sorted(
                [sid for sid in body_secs if sec_rel.get(sid, 0.0) >= rel_threshold],
                key=lambda s: sec_rel[s],
                reverse=True,
            )
            relevant_secs = set(ordered_rel_secs)

            for sid in ordered_rel_secs:
                positions = sec_positions[sid]
                heading_positions = [p for p in positions if _is_heading_sentence(ordered_sentences[p])]
                body_positions = [p for p in positions if not _is_heading_sentence(ordered_sentences[p])]

                if heading_positions:
                    h_pos = heading_positions[0]
                    if h_pos not in picked_set and selected_tokens + sent_tokens[h_pos] <= target_tokens:
                        _mark_picked(h_pos)

                if body_positions:
                    b_pos = max(body_positions, key=lambda p: score_by_pos[p])
                    if b_pos not in picked_set:
                        fits = selected_tokens + sent_tokens[b_pos] <= target_tokens
                        allow_first = (not picked_pos) and (not any_mandatory) and (not hard_budget)
                        if fits or allow_first:
                            _mark_picked(b_pos)
        elif use_stratified:
            # General summarization Pass 1: reserve the highest-scoring body
            # sentence from each non-front-matter section (falling back to the
            # heading only if a section has no body prose) so no chapter loses
            # its actual content to a bare heading line.
            best_body_per_sec: dict[int, tuple[float, int]] = {}
            best_any_per_sec: dict[int, tuple[float, int]] = {}
            for score, idx, sentence in optional:
                pos = idx_to_pos[idx]
                sid = pos_sec_ids[pos]
                if sid in front_ids:
                    continue
                if re.fullmatch(r"\[Page\s+\d+[^\]]*\]", sentence.strip()):
                    continue
                if sid not in best_any_per_sec or score > best_any_per_sec[sid][0]:
                    best_any_per_sec[sid] = (score, pos)
                if not _is_heading_sentence(sentence):
                    if sid not in best_body_per_sec or score > best_body_per_sec[sid][0]:
                        best_body_per_sec[sid] = (score, pos)

            best_per_sec = {
                sid: best_body_per_sec[sid] if sid in best_body_per_sec else best_any_per_sec[sid]
                for sid in best_any_per_sec
            }

            for sid in body_secs:
                if sid not in best_per_sec:
                    continue
                _, pos = best_per_sec[sid]
                tok = sent_tokens[pos]
                fits = selected_tokens + tok <= target_tokens
                allow_first = (not picked_pos) and (not any_mandatory) and (not hard_budget)
                allow_soft = (
                    (not hard_budget)
                    and len(body_secs) <= 15
                    and target_tokens <= 150
                    and tok <= 45
                    and selected_tokens + tok <= target_tokens * 1.25
                )
                if fits or allow_first or allow_soft:
                    _mark_picked(pos)

        # Pass 2: Vectorized MMR selection using incrementally maintained
        # maximum similarity to already selected sentences.
        is_off_topic_mask = np.array(
            [
                is_query_focused and pos_sec_ids[p] not in relevant_secs and pos_q_rel[p] == 0.0
                for p in range(n_opt)
            ],
            dtype=bool,
        )
        off_topic_penalties = (
            np.where(is_off_topic_mask, 0.15, 0.0)
            if is_query_focused and query_mode == "factual"
            else np.zeros(n_opt, dtype=np.float64)
        )
        base_mmr = 0.78 * norm_scores - off_topic_penalties
        filter_off_topic = is_query_focused and len(body_secs) >= 2

        while selected_tokens < target_tokens:
            rem_budget = target_tokens - selected_tokens
            if picked_pos or any_mandatory or hard_budget:
                available &= sent_tokens_arr <= rem_budget
            cand_mask = (
                available & (~is_off_topic_mask)
                if filter_off_topic and has_rel_picked
                else available
            )
            if not np.any(cand_mask):
                break

            mmr_scores = base_mmr - 0.22 * max_sim_by_pos - sat_penalties + continuity_bonuses
            mmr_scores = np.where(cand_mask, mmr_scores, -np.inf)
            best_pos = int(np.argmax(mmr_scores))
            if not np.isfinite(mmr_scores[best_pos]):
                break

            available[best_pos] = False
            fits = sent_tokens[best_pos] <= rem_budget
            allow_first = (not picked_pos) and (not any_mandatory) and (not hard_budget)
            if fits or allow_first:
                _mark_picked(best_pos)

        selected.extend((optional_by_idx[pos][1], ordered_sentences[pos]) for pos in picked_pos)
        return [sentence for _, sentence in sorted(selected)]

    @staticmethod
    def _join_sentences(sentences: list[str]) -> str:
        if not sentences:
            return ""
        parts: list[str] = [sentences[0].strip()]
        for sentence in sentences[1:]:
            s = sentence.strip()
            if not s:
                continue
            if _is_structural_start(s) or _is_structural_start(parts[-1]):
                parts.append("\n\n" + s)
            else:
                parts.append(" " + s)
        return _MULTI_NL_RE.sub("\n\n", "".join(parts)).strip()

    @staticmethod
    def _tidy_line_spacing(line: str) -> str:
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
        line = _SPACE_BEFORE_PERIOD_RE.sub(".", line)
        line = _SPACE_AFTER_OPEN_RE.sub(r"\1", line)
        line = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", line)
        line = _FUNC_CALL_SPACE_RE.sub(r"\1(", line)
        line = _DOUBLE_QUOTE_RE.sub(lambda m: f'"{m.group(1)}"', line)
        return _HORIZ_WS_RE.sub(" ", line).strip()

    @classmethod
    def _tidy_spacing(cls, text: str) -> str:
        lines = [
            cls._tidy_line_spacing(line) if line.strip() else ""
            for line in text.split("\n")
        ]
        return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()

    def restore_readability(self, text: str) -> str:
        return self._tidy_spacing(text)

    @staticmethod
    def validate_factual_consistency(source_text: str, optimized_text: str) -> dict:
        """Compare key factual markers between source and optimized text."""
        src = source_text or ""
        opt = optimized_text or ""

        src_nums = _extract_num_unit_pairs(src)
        opt_nums = _extract_num_unit_pairs(opt)
        src_num_set = set(src_nums.keys())
        opt_num_set = set(opt_nums.keys())
        preserved_nums = src_num_set & opt_num_set
        hallucinated_nums = sorted(
            f"{n}{u}" for n, u in (opt_num_set - src_num_set)
        )

        src_alpha = _FACT_ALPHA_WORD_RE.findall(src.lower())
        opt_alpha = _FACT_ALPHA_WORD_RE.findall(opt.lower())
        src_neg_count = sum(1 for w in src_alpha if w in _FACT_NEGATION_WORDS)
        opt_neg_count = sum(1 for w in opt_alpha if w in _FACT_NEGATION_WORDS)

        src_blocks = _PROTECTED_BLOCK_RE.findall(src)
        protected_intact = all(b in opt for b in src_blocks)

        warnings: list[str] = []
        if hallucinated_nums:
            warnings.append(f"New numeric values not found in source: {', '.join(hallucinated_nums[:5])}")
        if src_neg_count > 0 and opt_neg_count == 0:
            warnings.append("Source contained negation terms that are absent from optimized output.")
        if not protected_intact:
            warnings.append("One or more protected blocks were missing or altered.")

        ratio = (len(preserved_nums) / len(src_num_set)) if src_num_set else 1.0
        return {
            "numbers_in_source": len(src_num_set),
            "numbers_preserved": len(preserved_nums),
            "numbers_preserved_ratio": round(ratio, 4),
            "hallucinated_numbers": hallucinated_nums,
            "negation_count_source": src_neg_count,
            "negation_count_optimized": opt_neg_count,
            "protected_blocks_intact": protected_intact,
            "warnings": warnings,
        }
