import re
import math
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SAFE_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than",
    "of", "to", "in", "on", "at", "by", "for", "from", "with",
    "as", "into", "about", "over", "after", "before", "during",
    "through", "between", "within", "among", "per", "via",
    "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its",
    "which", "who", "whom", "where", "when", "while",
    "also", "very", "just", "often", "usually", "generally",
    "can", "could", "would", "shall", "will",
}

PROTECTED = {
    "not", "no", "never", "neither", "nor", "without", "hardly",
    "barely", "cannot", "can't", "won't", "isn't", "aren't",
    "wasn't", "weren't", "don't", "doesn't", "didn't",
    "should", "must", "required", "require", "need", "needs",
    "may", "might", "except", "only", "unless", "despite",
}

_PHRASE_PATTERNS = [
    (re.compile(r"\bin order to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bdue to the fact that\b", re.IGNORECASE), "because"),
    (re.compile(r"\bat this point in time\b", re.IGNORECASE), "now"),
    (re.compile(r"\bin the event that\b", re.IGNORECASE), "if"),
    (re.compile(r"\bhas the ability to\b", re.IGNORECASE), "can"),
    (re.compile(r"\ba number of\b", re.IGNORECASE), "many"),
    (re.compile(r"\bin close proximity to\b", re.IGNORECASE), "near"),
    (re.compile(r"\bfor the purpose of\b", re.IGNORECASE), "for"),
    (re.compile(r"\bwith regard to\b", re.IGNORECASE), "about"),
    (re.compile(r"\bin spite of the fact that\b", re.IGNORECASE), "although"),
]

# Preserve technical/document compounds and alphanumeric identifiers as single tokens.
_TOKEN_RE = re.compile(
    r"https?://\S+|"
    r"-{3,}|"
    r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)+(?:%|)?|"
    r"\d+(?:\.\d+)?%|"
    r"\d+\.\d+|"
    r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|"
    r"[^\w\s]"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]+")
_NUMERIC_RE = re.compile(r"\d|%|\$|€|£")
_ENTITY_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_PROTECTED_RE = re.compile(
    r"\b(?:"
    + "|".join(re.escape(word) for word in sorted(PROTECTED, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
_MULTI_WS_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[])\s+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([)\]])")
_DOUBLE_QUOTE_RE = re.compile(r'"\s*([^"]*?)\s*"')
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_PROTECTED_MARKER_RE = re.compile(r"TFPROTECTEDSTART\s*\d+\s*TFPROTECTEDEND")

class SemanticOptimizer:
    def __init__(self, similarity_threshold=0.86):
        self.similarity_threshold = similarity_threshold

    def optimize(self, text: str, target_reduction=0.45, query: str = ""):
        normalized = self.normalize(text)
        compact = self.compact_phrases(normalized)

        # Light grammar-preserving mode keeps articles/prepositions intact when
        # the user only asks for mild compression (<= 25%).
        light_mode = target_reduction <= 0.25
        reduced = compact if light_mode else self.safe_stopword_reduction(compact)

        sentences = self.split_sentences(reduced)
        deduped, duplicate_count = self.deduplicate(sentences)
        ranked = self.rank_sentences(deduped, query=query)

        budget_ratio = max(0.15, min(0.95, 1.0 - target_reduction))
        compressed = self.select_redundancy_aware(ranked, budget_ratio)
        final = self.restore_readability(" ".join(compressed))

        stages = {
            "raw": text,
            "normalized": normalized,
            "phrase_compaction": compact,
            "safe_word_reduction": reduced,
            "deduplicated": " ".join(deduped),
            "semantic_selection": " ".join(compressed),
            "final": final,
        }

        return {
            "text": final,
            "stages": stages,
            "duplicate_sentences_removed": duplicate_count,
            "original_sentence_count": len(self.split_sentences(normalized)),
            "optimized_sentence_count": len(self.split_sentences(final)),
            "light_mode": light_mode,
            "query_aware": bool(query and query.strip()),
        }

    def normalize(self, text):
        # Avoid a fragile regex character range entirely.
        text = (
            text.replace("\u00a0", " ")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
        )
        text = "".join(
            " " if ord(ch) < 32 and ch not in "\n\t\r" else ch
            for ch in text
        )
        return _MULTI_WS_RE.sub(" ", text).strip()

    def compact_phrases(self, text):
        for pattern, replacement in _PHRASE_PATTERNS:
            text = pattern.sub(replacement, text)
        return text

    def safe_stopword_reduction(self, text):
        tokens = _TOKEN_RE.findall(text)
        out = []
        for token in tokens:
            low = token.lower()
            if low in PROTECTED or low not in SAFE_STOPWORDS:
                out.append(token)

        return self._tidy_spacing(" ".join(out))

    def split_sentences(self, text):
        return [
            p.strip()
            for p in _SENTENCE_SPLIT_RE.split(text.strip())
            if p.strip()
        ]

    def deduplicate(self, sentences):
        if len(sentences) <= 1:
            return sentences, 0

        try:
            matrix = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1
            ).fit_transform(sentences)
            sims = cosine_similarity(matrix)
        except Exception:
            return sentences, 0

        kept = []
        removed = 0
        for i in range(len(sentences)):
            if _PROTECTED_MARKER_RE.search(sentences[i]):
                kept.append(i)
                continue
            if any(
                not _PROTECTED_MARKER_RE.search(sentences[j])
                and sims[i, j] >= self.similarity_threshold
                for j in kept
            ):
                removed += 1
            else:
                kept.append(i)

        return [sentences[i] for i in kept], removed

    def rank_sentences(self, sentences, query: str = ""):
        if not sentences:
            return []

        words = _WORD_RE.findall(" ".join(sentences).lower())
        word_freq = Counter(words)

        query_terms = {
            w
            for w in _WORD_RE.findall((query or "").lower())
            if len(w) >= 3 and w not in SAFE_STOPWORDS
        }

        scored = []

        for idx, sentence in enumerate(sentences):
            if _PROTECTED_MARKER_RE.search(sentence):
                scored.append((1000.0, idx, sentence))
                continue
            sentence_words = _WORD_RE.findall(sentence.lower())
            if not sentence_words:
                continue

            freq_score = sum(
                math.log1p(word_freq[w])
                for w in sentence_words
            ) / math.sqrt(len(sentence_words))

            numeric_bonus = 1.0 if _NUMERIC_RE.search(sentence) else 0.0

            entity_bonus = len(_ENTITY_RE.findall(sentence)) * 0.18

            matched_protected = {
                m.lower() for m in _PROTECTED_RE.findall(sentence)
            }
            protected_bonus = len(matched_protected) * 0.45

            query_bonus = 0.0
            if query_terms:
                matched_q = len(query_terms & set(sentence_words))
                if matched_q:
                    query_bonus = (matched_q / len(query_terms)) * 2.0 + min(matched_q, 5) * 0.35

            length_penalty = 0.003 * max(
                0,
                len(sentence_words) - 35
            )

            scored.append((
                freq_score
                + numeric_bonus
                + entity_bonus
                + protected_bonus
                + query_bonus
                - length_penalty,
                idx,
                sentence,
            ))

        return sorted(scored, reverse=True)

    def select_redundancy_aware(self, ranked, budget_ratio):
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
        if optional:
            original_words = sum(
                len(item[2].split())
                for item in optional
            )
            target_words = max(
                30,
                int(original_words * budget_ratio)
            )

            selected_words = 0
            picked_optional = []
            for score, idx, sentence in optional:
                words = len(sentence.split())

                if selected_words + words <= target_words or not picked_optional:
                    picked_optional.append((idx, sentence))
                    selected_words += words

                if selected_words >= target_words:
                    break
            selected.extend(picked_optional)

        return [
            sentence
            for _, sentence in sorted(selected)
        ]

    @staticmethod
    def _tidy_spacing(text):
        text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)
        text = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", text)
        text = _DOUBLE_QUOTE_RE.sub(lambda m: f'"{m.group(1)}"', text)
        return _MULTI_SPACE_RE.sub(" ", text).strip()

    def restore_readability(self, text):
        return self._tidy_spacing(text)

