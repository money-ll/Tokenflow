try:
    import tiktoken
except Exception:
    tiktoken = None

SUPPORTED_ENCODINGS = ("cl100k_base", "o200k_base", "p50k_base", "r50k_base")
MODEL_ENCODING_ALIASES = {
    "gpt-4o": "o200k_base",
    "gpt-4o-mini": "o200k_base",
    "o1": "o200k_base",
    "o1-mini": "o200k_base",
    "o3": "o200k_base",
    "o3-mini": "o200k_base",
    "gpt-4": "cl100k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
}


class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base", model: str | None = None):
        requested = (model or encoding_name or "cl100k_base").strip()
        resolved = self._resolve_encoding_name(requested)
        self.encoding_name = resolved
        self.encoding = None

        if tiktoken is not None:
            try:
                self.encoding = tiktoken.get_encoding(resolved)
            except Exception as exc:
                if requested != "cl100k_base":
                    raise ValueError(
                        f"Could not initialize tokenizer encoding '{resolved}': {exc}"
                    ) from exc

    @classmethod
    def supported_encodings(cls) -> tuple[str, ...]:
        return SUPPORTED_ENCODINGS

    @classmethod
    def _resolve_encoding_name(cls, requested: str) -> str:
        low = (requested or "cl100k_base").strip().lower()
        if not low:
            return "cl100k_base"
        if low in SUPPORTED_ENCODINGS:
            return low
        if low in MODEL_ENCODING_ALIASES:
            return MODEL_ENCODING_ALIASES[low]
        if tiktoken is not None:
            try:
                enc = tiktoken.encoding_for_model(low)
                return enc.name
            except Exception:
                pass
        raise ValueError(
            f"Unsupported tokenizer or model '{requested}'. "
            f"Supported encodings: {', '.join(SUPPORTED_ENCODINGS)}."
        )

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.encoding:
            return len(self.encoding.encode(text, disallowed_special=()))
        # Stable approximation when tiktoken is unavailable.
        return max(0, int(len(text.split()) * 1.3))

    def reduction_rate(self, raw, optimized):
        if raw <= 0:
            return 0.0
        return round((raw - optimized) / raw * 100, 2)
