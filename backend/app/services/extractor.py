"""
TokenFlow Input Extraction Service

Supported:

    TXT
    PDF
    PNG
    JPG
    JPEG

Image processing:

    Printed image
        -> EasyOCR

    Handwritten image
        -> TrOCR
        -> EasyOCR fallback

    Photo
        -> EasyOCR attempt
        -> Florence image description fallback

Math handling:

    1. OCR is attempted first.

    2. If OCR indicates mathematical content:
        -> Pix2Tex is invoked.

    3. Pix2Tex tries the COMPLETE IMAGE first.

    4. If valid mathematical LaTeX is found:
        -> LaTeX takes priority over OCR.
        -> OCR garbage is discarded.
        -> Florence description is discarded.

    5. Region detection is used as a fallback.

This prevents output such as:

    2 33 n Li = l 2
    Image description: mathematical equation...

when the correct output should be:

    Equation:
    \\sum_{i=1}^{n} i^3 =
    \\left(\\frac{n(n+1)}{2}\\right)^2
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import sqlite3
import threading
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
from PIL import Image

from app.services.handwriting import (
    HandwritingRecognizer,
)

from app.services.printed_ocr import (
    PrintedTextRecognizer,
)

from app.services.imageprocessing import (
    ImageProcessor,
)

from app.services.math_extractor import (
    MathExtractor,
)


logger = logging.getLogger(
    __name__
)


class InputExtractor:

    # ======================================================
    # SUPPORTED FILE TYPES
    # ======================================================

    SUPPORTED_TEXT = {
        ".txt",
    }

    SUPPORTED_DOCX = {
        ".docx",
    }

    SUPPORTED_PDF = {
        ".pdf",
    }

    SUPPORTED_IMAGE = {
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
    }

    SUPPORTED = (
        SUPPORTED_TEXT
        | SUPPORTED_DOCX
        | SUPPORTED_PDF
        | SUPPORTED_IMAGE
    )

    # ======================================================
    # PDF / OCR SETTINGS
    # ======================================================

    MIN_TYPED_CHARS_PER_PAGE = 20

    DEFAULT_OCR_RENDER_DPI = 120

    VECTOR_RENDER_DPI = 140

    # ======================================================
    # MATH SETTINGS
    # ======================================================

    MIN_EQUATION_WIDTH = 30
    MIN_EQUATION_HEIGHT = 15
    MAX_PDF_EQUATION_CROPS = int(os.environ.get("MAX_PDF_EQUATION_CROPS", "25"))

    _MATH_FONT_RE = re.compile(
        r"(?:^|[-+])(?:CMMI|CMSY|CMEX|MSAM|MSBM|CambriaMath|STIX|Symbol|MTExtra|Euclid|Math|LMMath)",
        re.IGNORECASE,
    )
    _EQ_TAG_RE = re.compile(r"^\(\d+(?:\.\d+)*\)$")
    _ALGO_LINE_RE = re.compile(r"^(?:\d+:\s|Algorithm\s+\d+|Require:|Ensure:)")
    _DISPLAY_MATH_OP_RE = re.compile(
        r"[=≤≥≈≠∑∏∫√×÷∈]|\\frac|\barg\s*max\b|\bsoftmax\b"
    )

    STATUS_BAR_RE = re.compile(
        r"^\d{1,2}[.:*]\d{2}\b"
    )

    _MATH_TERMS = {
        "sin", "cos", "tan", "log", "exp", "lim", "sum", "max", "min",
        "sqrt", "frac", "left", "right", "mathrm", "text", "operatorname",
        "cosine", "similarity", "softmax", "logit", "logits", "probability",
        "formula", "equation", "average", "score",
    }

    @classmethod
    def _count_prose_words(cls, text: str) -> int:
        words = re.findall(r"[A-Za-z]{4,}", text)
        return sum(1 for w in words if w.lower() not in cls._MATH_TERMS)

    # ======================================================
    # INITIALIZATION
    # ======================================================

    _DEFAULT_CACHE_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "extraction_cache.db"
    _MAX_DISK_CACHE_ROWS = 2000

    def __init__(
        self,
        max_eq_cache_entries: int = 128,
        cache_db_path: Optional[str | Path] = None,
    ) -> None:

        self._handwriting = (
            HandwritingRecognizer()
        )

        self._printed_ocr = (
            PrintedTextRecognizer()
        )

        self._image_processor = (
            ImageProcessor(
                handwriting_recognizer=(
                    self._handwriting
                ),
                printed_recognizer=(
                    self._printed_ocr
                ),
            )
        )

        # Cheap constructor.
        # Pix2Tex remains lazy-loaded.
        self._math_extractor = (
            MathExtractor()
        )

        self._eq_cache_lock = threading.Lock()
        self._eq_cache: OrderedDict[str, str] = OrderedDict()
        self._max_eq_cache_entries = max(0, int(max_eq_cache_entries))
        self._eq_cache_hits = 0
        self._eq_cache_misses = 0

        self._ocr_cache_lock = threading.Lock()
        self._ocr_cache: OrderedDict[str, str] = OrderedDict()
        self._ocr_cache_hits = 0
        self._ocr_cache_misses = 0

        # Persistent local SQLite cache (separate from tokenflow.db run history)
        # so Pix2Tex and scanned-page OCR results survive server restarts.
        # Pass cache_db_path="" to disable disk caching (e.g. isolated unit tests).
        self._cache_db_lock = threading.Lock()
        if cache_db_path == "":
            self._cache_db_path: Optional[Path] = None
        else:
            raw_db = cache_db_path or os.environ.get("TOKENFLOW_CACHE_DB_PATH") or self._DEFAULT_CACHE_DB_PATH
            self._cache_db_path = Path(raw_db)
            self._init_cache_db()

    def _init_cache_db(self) -> None:
        if self._cache_db_path is None:
            return
        try:
            self._cache_db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._cache_db_lock:
                with closing(sqlite3.connect(str(self._cache_db_path), timeout=5.0)) as conn:
                    with conn:
                        conn.execute(
                            "CREATE TABLE IF NOT EXISTS equation_cache ("
                            "digest TEXT PRIMARY KEY, latex TEXT NOT NULL, updated_at TEXT NOT NULL)"
                        )
                        conn.execute(
                            "CREATE TABLE IF NOT EXISTS ocr_cache ("
                            "digest TEXT PRIMARY KEY, text TEXT NOT NULL, updated_at TEXT NOT NULL)"
                        )
        except Exception as exc:
            logger.warning("Extraction cache DB disabled: %s", exc)
            self._cache_db_path = None

    def _disk_cache_get(self, table: str, value_col: str, digest: str) -> Optional[str]:
        if self._cache_db_path is None:
            return None
        try:
            with self._cache_db_lock:
                with closing(sqlite3.connect(str(self._cache_db_path), timeout=5.0)) as conn:
                    row = conn.execute(
                        f"SELECT {value_col} FROM {table} WHERE digest = ?",
                        (digest,),
                    ).fetchone()
            return row[0] if row is not None else None
        except Exception:
            return None

    def _disk_cache_put(self, table: str, value_col: str, digest: str, value: str) -> None:
        if self._cache_db_path is None:
            return
        now = datetime.now(timezone.utc).isoformat()
        try:
            with self._cache_db_lock:
                with closing(sqlite3.connect(str(self._cache_db_path), timeout=5.0)) as conn:
                    with conn:
                        conn.execute(
                            f"INSERT OR REPLACE INTO {table} (digest, {value_col}, updated_at) VALUES (?, ?, ?)",
                            (digest, value, now),
                        )
                        cnt = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                        if cnt > self._MAX_DISK_CACHE_ROWS:
                            excess = cnt - self._MAX_DISK_CACHE_ROWS
                            conn.execute(
                                f"DELETE FROM {table} WHERE digest IN ("
                                f"SELECT digest FROM {table} ORDER BY updated_at ASC LIMIT ?)",
                                (excess,),
                            )
        except Exception:
            pass

    def clear_eq_cache(self) -> None:
        """Clear RAM and persistent SQLite Pix2Tex equation crop caches."""
        with self._eq_cache_lock:
            self._eq_cache.clear()
        if self._cache_db_path is not None:
            try:
                with self._cache_db_lock:
                    with closing(sqlite3.connect(str(self._cache_db_path), timeout=5.0)) as conn:
                        with conn:
                            conn.execute("DELETE FROM equation_cache")
            except Exception:
                pass

    def clear_ocr_cache(self) -> None:
        """Clear RAM and persistent SQLite scanned-page OCR caches."""
        with self._ocr_cache_lock:
            self._ocr_cache.clear()
        if self._cache_db_path is not None:
            try:
                with self._cache_db_lock:
                    with closing(sqlite3.connect(str(self._cache_db_path), timeout=5.0)) as conn:
                        with conn:
                            conn.execute("DELETE FROM ocr_cache")
            except Exception:
                pass

    def eq_cache_stats(self) -> dict:
        """Return instance-scoped Pix2Tex crop cache statistics."""
        with self._eq_cache_lock:
            return {
                "max_entries": self._max_eq_cache_entries,
                "entries": len(self._eq_cache),
                "hits": self._eq_cache_hits,
                "misses": self._eq_cache_misses,
                "persistent_db": str(self._cache_db_path) if self._cache_db_path else None,
            }

    @staticmethod
    def _image_digest(image: Image.Image) -> str:
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(f"{image.mode}:{image.size[0]}x{image.size[1]}:".encode("ascii"))
        hasher.update(image.tobytes())
        return hasher.hexdigest()

    # ======================================================
    # PUBLIC ENTRY POINT
    # ======================================================

    def extract(
        self,
        filename: str,
        content: bytes,
        skip_math_ocr: bool = False,
    ):

        ext = (
            Path(filename)
            .suffix
            .lower()
        )

        if ext not in self.SUPPORTED:

            raise ValueError(
                "Only .txt, .docx, .pdf, and "
                ".png/.jpg/.jpeg/.tif/.tiff files "
                "are currently supported."
            )

        # --------------------------------------------------
        # TXT
        # --------------------------------------------------

        if ext in self.SUPPORTED_TEXT:

            text = content.decode(
                "utf-8",
                errors="replace",
            )

            return (
                text,
                {
                    "source_type": "text",
                    "diagnostics": {
                        "empty_pages": [],
                        "low_volume_pages": [],
                        "ocr_fallback_pages": [],
                        "failed_pages": [],
                        "equation_extraction_failures": 0,
                        "table_extraction_failures": 0,
                        "multi_column_pages": [],
                        "repeated_headers_footers_stripped": 0,
                        "math_ocr_skipped": bool(skip_math_ocr),
                    },
                },
            )

        # --------------------------------------------------
        # DOCX
        # --------------------------------------------------

        if ext in self.SUPPORTED_DOCX:

            return self._extract_docx(
                content
            )

        # --------------------------------------------------
        # IMAGE
        # --------------------------------------------------

        if ext in self.SUPPORTED_IMAGE:

            return self._extract_image(
                content,
                skip_math_ocr=skip_math_ocr,
            )

        # --------------------------------------------------
        # PDF
        # --------------------------------------------------

        return self._extract_pdf(
            content,
            skip_math_ocr=skip_math_ocr,
        )

    # ======================================================
    # EQUATION EXTRACTION
    # ======================================================

    def _detect_equations(
        self,
        image: Image.Image,
    ) -> list[str]:
        """
        Extract validated mathematical equations.

        Full image is attempted first.

        If full-image output is invalid, region-based extraction
        is attempted.
        """

        try:

            results = (
                self._math_extractor.extract(
                    image
                )
            )

        except Exception as exc:

            logger.warning(
                "Math extraction failed: %s",
                exc,
            )

            return []

        equations: list[str] = []

        seen: set[str] = set()

        for result in results:

            latex = (
                result.latex
                .strip()
            )

            if not self._looks_like_math(
                latex,
                result.bbox,
                image.size,
            ):
                continue

            equation = (
                f"Equation: {latex}"
            )

            if equation not in seen:

                seen.add(
                    equation
                )

                equations.append(
                    equation
                )

        return equations

    # ======================================================
    # MATH VALIDATION
    # ======================================================

    @classmethod
    def _looks_like_math(
        cls,
        latex: str,
        bbox,
        image_size,
    ) -> bool:
        """
        Validate Pix2Tex output.

        Rejects:

            - empty output
            - tiny crops
            - pure numbers
            - normal text without mathematical structure
            - excessive repetition
            - implausibly long output
        """

        if not latex:
            return False

        latex = latex.strip()

        if len(latex) < 3:
            return False

        if len(latex) > 500:
            return False

        try:

            x0, y0, x1, y1 = bbox

        except Exception:

            return False

        width = x1 - x0
        height = y1 - y0

        if (
            width < cls.MIN_EQUATION_WIDTH
            or height < cls.MIN_EQUATION_HEIGHT
        ):
            return False

        # Remove LaTeX commands for basic validation.
        core = re.sub(
            r"\\[a-zA-Z]+",
            "",
            latex,
        )

        core = re.sub(
            r"[{}\[\]()~]",
            " ",
            core,
        )

        core = core.strip()

        # Reject only bare numbers.
        if re.fullmatch(
            r"\d+",
            core,
        ):
            return False

        # Reject Pix2Tex outputs that read like ordinary English sentences
        # (e.g. "{\mathrm{Achileve}}\geq80^{9}{\mathrm{~accuracy~in~...}}")
        # unless they contain strong structural math commands.
        has_structural_math = bool(
            re.search(
                r"\\(?:frac|sum|int|sqrt|prod|lim)\b",
                latex,
            )
        )
        if not has_structural_math and cls._count_prose_words(core) >= 4:
            return False

        # Reject corrupted Pix2Tex layout-noise outputs.
        if re.search(
            r"\\(?:phantom|enspace|coprod)\b|_\{?\\!|\\underline\{\{\{|\\scriptsize~",
            latex,
        ):
            return False

        math_patterns = (
            r"\\frac",
            r"\\sum",
            r"\\int",
            r"\\sqrt",
            r"\\prod",
            r"\\lim",
            r"\\left",
            r"\\right",
            r"\^",
            r"_",
            r"=",
            r"[+\-*/]",
            r"[∑∫√]",
            r"\\alpha",
            r"\\beta",
            r"\\gamma",
            r"\\theta",
            r"\\pi",
            r"\\sigma",
            r"\\mu",
        )

        if not any(
            re.search(
                pattern,
                latex,
            )
            for pattern in math_patterns
        ):
            return False

        if not cls._brackets_balanced(
            latex
        ):
            return False

        if cls._has_excessive_repetition(
            latex
        ):
            return False

        return True

    @staticmethod
    def _brackets_balanced(
        latex: str,
    ) -> bool:

        stack: list[str] = []

        pairs = {
            "}": "{",
            ")": "(",
            "]": "[",
        }

        openings = set(
            pairs.values()
        )

        for char in latex:

            if char in openings:

                stack.append(
                    char
                )

            elif char in pairs:

                if (
                    not stack
                    or stack[-1]
                    != pairs[char]
                ):
                    return False

                stack.pop()

        return not stack

    def _detect_single_equation(
        self,
        image: Image.Image,
    ) -> str:
        """
        Run Pix2Tex on a single tightly-cropped PDF equation band without
        falling back to OpenCV region detection. Results (including empty
        misses) are cached in RAM LRU and persistent SQLite so repeat runs
        and server restarts skip CPU Pix2Tex completely.
        """
        use_ram = self._max_eq_cache_entries > 0
        use_disk = self._cache_db_path is not None
        key = self._image_digest(image) if (use_ram or use_disk) else ""
        if use_ram:
            with self._eq_cache_lock:
                cached = self._eq_cache.get(key)
                if cached is not None:
                    self._eq_cache.move_to_end(key)
                    self._eq_cache_hits += 1
                    return cached

        if use_disk:
            disk_val = self._disk_cache_get("equation_cache", "latex", key)
            if disk_val:
                if use_ram:
                    with self._eq_cache_lock:
                        self._eq_cache[key] = disk_val
                        self._eq_cache.move_to_end(key)
                        while len(self._eq_cache) > self._max_eq_cache_entries:
                            self._eq_cache.popitem(last=False)
                        self._eq_cache_hits += 1
                return disk_val

        if use_ram:
            with self._eq_cache_lock:
                self._eq_cache_misses += 1

        latex = ""
        try:
            result = self._math_extractor.extract_full_image(image)
        except Exception as exc:
            logger.warning("Single-equation Pix2Tex failed: %s", exc)
            result = None
        if result is not None:
            cand = result.latex.strip()
            if self._looks_like_math(cand, result.bbox, image.size):
                latex = cand

        if use_ram:
            with self._eq_cache_lock:
                self._eq_cache[key] = latex
                self._eq_cache.move_to_end(key)
                while len(self._eq_cache) > self._max_eq_cache_entries:
                    self._eq_cache.popitem(last=False)
        if use_disk and latex:
            self._disk_cache_put("equation_cache", "latex", key, latex)
        return latex

    def _recognize_page_ocr_cached(self, page_image: Image.Image) -> str:
        """Run EasyOCR on a scanned PDF page with RAM LRU + persistent SQLite caching."""
        use_ram = self._max_eq_cache_entries > 0
        use_disk = self._cache_db_path is not None
        key = self._image_digest(page_image) if (use_ram or use_disk) else ""
        if use_ram:
            with self._ocr_cache_lock:
                cached = self._ocr_cache.get(key)
                if cached is not None:
                    self._ocr_cache.move_to_end(key)
                    self._ocr_cache_hits += 1
                    return cached

        if use_disk:
            disk_val = self._disk_cache_get("ocr_cache", "text", key)
            if disk_val is not None:
                if use_ram:
                    with self._ocr_cache_lock:
                        self._ocr_cache[key] = disk_val
                        self._ocr_cache.move_to_end(key)
                        while len(self._ocr_cache) > self._max_eq_cache_entries:
                            self._ocr_cache.popitem(last=False)
                        self._ocr_cache_hits += 1
                return disk_val

        if use_ram:
            with self._ocr_cache_lock:
                self._ocr_cache_misses += 1

        ocr_text = self._printed_ocr.recognize(page_image)
        if use_ram:
            with self._ocr_cache_lock:
                self._ocr_cache[key] = ocr_text
                self._ocr_cache.move_to_end(key)
                while len(self._ocr_cache) > self._max_eq_cache_entries:
                    self._ocr_cache.popitem(last=False)
        if use_disk:
            self._disk_cache_put("ocr_cache", "text", key, ocr_text)
        return ocr_text

    _SIMPLE_ACCENT_CMDS = {
        "ˆ": r"\hat",
        "˜": r"\tilde",
        "¯": r"\bar",
        "⃗": r"\vec",
    }
    _SIMPLE_SYMBOL_MAP = {
        "∈": r" \in ",
        "≤": r" \leq ",
        "≥": r" \geq ",
        "≠": r" \neq ",
        "≈": r" \approx ",
        "×": r" \times ",
        "·": r" \cdot ",
        "−": " - ",
        "θ": r"\theta",
        "α": r"\alpha",
        "β": r"\beta",
        "γ": r"\gamma",
        "λ": r"\lambda",
        "σ": r"\sigma",
        "μ": r"\mu",
        "π": r"\pi",
    }

    @classmethod
    def _translate_simple_math_symbols(cls, text: str) -> str:
        out: list[str] = []
        n = len(text)
        for i, ch in enumerate(text):
            repl = cls._SIMPLE_SYMBOL_MAP.get(ch)
            if repl is not None:
                out.append(repl)
                if repl.startswith("\\") and not repl.endswith(" ") and i + 1 < n and text[i + 1].isalpha():
                    out.append(" ")
            else:
                out.append(ch)
        return "".join(out)

    @classmethod
    def _spans_to_simple_latex(cls, spans: list[dict]) -> str:
        """
        Convert a single-line typed equation's PyMuPDF spans into clean
        LaTeX with accurate subscripts/superscripts, accents, Greek letters,
        and common inline math symbols (zero Pix2Tex latency/noise).
        """
        valid = [sp for sp in spans if sp.get("text", "")]
        if not valid:
            return ""
        base_size = max(float(sp.get("size", 10.0)) for sp in valid)
        # Estimate vertical midline using only full-size spans.
        base_spans = [
            sp for sp in valid if float(sp.get("size", 10.0)) > base_size * 0.80
        ] or valid
        mid_y = sum(
            (sp["bbox"][1] + sp["bbox"][3]) / 2.0 for sp in base_spans
        ) / len(base_spans)

        parts: list[tuple[str, str]] = []
        pending_accent: str | None = None
        for sp in valid:
            raw = sp.get("text", "")
            stripped = raw.strip()
            if stripped in cls._SIMPLE_ACCENT_CMDS and len(stripped) == 1:
                pending_accent = cls._SIMPLE_ACCENT_CMDS[stripped]
                continue

            size = float(sp.get("size", 10.0))
            bbox = sp.get("bbox", (0, 0, 0, 0))
            cy = (bbox[1] + bbox[3]) / 2.0
            if size <= base_size * 0.80 and stripped:
                kind = "sub" if cy > mid_y else "sup"
            else:
                kind = "base"

            if pending_accent is not None and stripped:
                lead_ws = raw[: len(raw) - len(raw.lstrip())]
                body = raw.lstrip()
                target_char = cls._translate_simple_math_symbols(body[0])
                wrapped = f"{lead_ws}{pending_accent}{{{target_char}}}{body[1:]}"
                pending_accent = None
                raw = wrapped

            if parts and parts[-1][0] == kind and kind != "base":
                parts[-1] = (kind, parts[-1][1] + raw)
            else:
                parts.append((kind, raw))

        if pending_accent is not None:
            parts.append(("base", pending_accent))

        out: list[str] = []
        for kind, text in parts:
            translated = cls._translate_simple_math_symbols(text)
            if kind == "base":
                out.append(translated)
            elif kind == "sub":
                out.append(f"_{{{translated.strip()}}}")
            else:
                out.append(f"^{{{translated.strip()}}}")
        return re.sub(r"[ \t]+", " ", "".join(out)).strip()

    @staticmethod
    def _has_excessive_repetition(
        text: str,
        min_chunk_length: int = 8,
        min_repeats: int = 3,
    ) -> bool:
        """
        Detect consecutive Pix2Tex degeneration loops (e.g. "x_1 x_1 x_1 ...")
        without rejecting legitimate repeated terms in fractions/summations.
        """
        if len(text) < min_chunk_length:
            return False

        if re.search(r"(.{6,40}?)(?:\s*\1){2,}", text):
            return True
        if re.search(r"(.{3,5}?)(?:\s*\1){3,}", text):
            return True
        return False

    # ======================================================
    # MATH SIGNAL DETECTION
    # ======================================================

    @staticmethod
    def _contains_math_signal(
        text: str,
    ) -> bool:
        """
        Cheap mathematical signal detection.

        This runs BEFORE Pix2Tex so the Pix2Tex model is not
        loaded for ordinary images.
        """

        if not text:
            return False

        return bool(
            re.search(
                r"(?:"
                r"="
                r"|\^"
                r"|_"
                r"|∑"
                r"|∫"
                r"|√"
                r"|≈"
                r"|≤"
                r"|≥"
                r"|≠"
                r"|±"
                r"|×"
                r"|÷"
                r"|∞"
                r"|\\frac"
                r"|\\sum"
                r"|\\int"
                r"|\\sqrt"
                r"|\b(?:"
                r"cosine|"
                r"similarity|"
                r"softmax|"
                r"logits?|"
                r"probabilit(?:y|ies)|"
                r"formula|"
                r"equation"
                r")\b"
                r")",
                text,
                re.IGNORECASE,
            )
        )

    # ======================================================
    # MATH CANDIDATE DETECTION FOR PDF
    # ======================================================

    @staticmethod
    def _is_math_candidate_text(
        text: str,
    ) -> bool:

        text = text.strip()

        if (
            len(text) < 3
            or len(text) > 350
        ):
            return False

        # Skip numbered algorithm pseudocode lines (e.g. "3: T <- len(...)").
        if re.match(r"^\d+:\s", text) or "←" in text or "▷" in text:
            return False

        # Skip ordinary English prose lines containing a comparison symbol
        # (e.g. "Achieve >= 80% accuracy in retrieving relevant legal sections.")
        # before spending Pix2Tex inference on them.
        prose_words = InputExtractor._count_prose_words(text)
        if ("=" not in text and prose_words >= 4) or prose_words >= 6:
            return False

        strong_symbols = sum(
            char
            in "=^_∑∫√≈≤≥≠±×÷∞⋅·|"
            for char in text
        )

        has_digit = bool(
            re.search(
                r"\d",
                text,
            )
        )

        has_math_word = bool(
            re.search(
                r"\b("
                r"cosine|"
                r"similarity|"
                r"softmax|"
                r"logit|"
                r"probability|"
                r"formula|"
                r"equation|"
                r"average|"
                r"sum|"
                r"score"
                r")\b",
                text,
                re.IGNORECASE,
            )
        )

        if (
            "=" in text
            and (
                has_digit
                or strong_symbols >= 2
            )
        ):
            return True

        if (
            strong_symbols >= 3
            and has_digit
        ):
            return True

        if (
            re.search(
                r"[≤≥≈≠±×÷∞→]",
                text,
            )
            and has_digit
        ):
            return True

        if (
            has_math_word
            and strong_symbols >= 1
        ):
            return True

        return False

    @classmethod
    def _remove_math_candidate_lines(
        cls,
        text: str,
    ) -> str:

        if not text:
            return text

        kept = [
            line
            for line in text.splitlines()
            if not cls._is_math_candidate_text(
                line
            )
        ]

        return (
            "\n"
            .join(kept)
            .strip()
        )

    # ======================================================
    # OCR NOISE FILTER
    # ======================================================

    def _is_garbage_ocr_line(
        self,
        line: str,
    ) -> bool:

        stripped = line.strip()

        if not stripped:
            return False

        tokens = stripped.split()

        if not tokens:
            return False

        total_chars = len(
            stripped
        )

        if total_chars == 0:
            return False

        alnum_ratio = (
            sum(
                1
                for char in stripped
                if char.isalnum()
            )
            / total_chars
        )

        real_word_tokens = sum(
            1
            for token in tokens
            if re.fullmatch(
                r"[A-Za-z]{3,}",
                token.strip(
                    ".,;:!?\'\""
                ),
            )
        )

        real_word_ratio = (
            real_word_tokens
            / len(tokens)
        )

        if self.STATUS_BAR_RE.match(
            stripped
        ):
            return True

        # Never discard lines carrying math signals (e.g. "E = mc^2 + x/2").
        if self._contains_math_signal(stripped):
            return False

        if (
            len(stripped) <= 40
            and real_word_ratio < 0.35
            and alnum_ratio < 0.60
        ):
            return True

        return False

    def _strip_ocr_noise(
        self,
        text: str,
    ) -> str:

        if not text:
            return text

        kept = [
            line
            for line in text.split("\n")
            if not self._is_garbage_ocr_line(
                line
            )
        ]

        return "\n".join(
            kept
        )

    # ======================================================
    # IMAGE EXTRACTION
    # ======================================================

    def _extract_image(
        self,
        content: bytes,
        skip_math_ocr: bool = False,
    ):
        """
        Extract useful information from an image.

        Priority:

            VALID MATH
                >
            OCR TEXT
                >
            IMAGE DESCRIPTION

        Therefore, when Pix2Tex successfully extracts an equation,
        garbage OCR and Florence descriptions are discarded.
        """

        try:

            result = (
                self._image_processor.process(
                    content
                )
            )

        except RuntimeError as exc:

            raise ValueError(
                str(exc)
            ) from exc

        except Exception as exc:

            raise ValueError(
                "Could not process this image: "
                f"{exc}"
            ) from exc

        # --------------------------------------------------
        # CLEAN OCR
        # --------------------------------------------------

        raw_ocr_text = (
            self._clean_ocr_output(
                result.text or ""
            )
        )

        text = (
            self._strip_ocr_noise(
                raw_ocr_text
            )
        )

        description = (
            self._clean_ocr_output(
                result.description or ""
            )
        )

        # --------------------------------------------------
        # CONDITIONAL MATH EXTRACTION
        # --------------------------------------------------

        equation_lines: list[
            str
        ] = []

        description_mentions_math = (
            not text
            and bool(
                re.search(
                    r"\b(equation|formula|mathematical)\b",
                    description,
                    re.IGNORECASE,
                )
            )
        )

        if (
            not skip_math_ocr
            and (
                (raw_ocr_text and self._contains_math_signal(raw_ocr_text))
                or description_mentions_math
            )
        ):

            logger.info(
                "[MATH] Mathematical signal detected "
                "in image OCR."
            )

            try:

                pil_image = (
                    Image.open(
                        io.BytesIO(
                            content
                        )
                    )
                    .convert("RGB")
                )

                equation_lines = (
                    self._detect_equations(
                        pil_image
                    )
                )

                logger.info(
                    "[MATH] Found %d validated equation(s).",
                    len(equation_lines),
                )

            except Exception as exc:

                logger.warning(
                    "[MATH] Equation extraction failed: %s",
                    exc,
                )

                equation_lines = []

        else:

            logger.info(
                "[MATH] No mathematical signal detected. "
                "Skipping Pix2Tex."
            )

        # ==================================================
        # PRIORITY 1: VALID MATHEMATICAL OUTPUT
        # ==================================================

        if equation_lines:

            math_text = (
                "\n\n"
                .join(
                    equation_lines
                )
            )

            meta = dict(
                result.meta or {}
            )

            meta.update(
                {
                    "confidence": (
                        result.confidence
                    ),
                    "has_text": True,
                    "has_description": False,
                    "math_detected": True,
                    "math_source": "pix2tex",
                }
            )

            return (
                math_text,
                {
                    "source_type": "math",
                    "confidence": (
                        result.confidence
                    ),
                    "has_text": True,
                    "has_description": False,
                    "description": None,
                    "meta": meta,
                    "math_extraction_used": True,
                    "equations_found": len(
                        equation_lines
                    ),
                },
            )

        # ==================================================
        # PRIORITY 2: NORMAL OCR TEXT
        # ==================================================

        if (
            result.has_text
            and text
        ):

            meta = dict(
                result.meta or {}
            )

            meta.update(
                {
                    "confidence": (
                        result.confidence
                    ),
                    "has_text": True,
                    "has_description": bool(
                        description
                    ),
                }
            )

            combined_text = text

            # Only append image description for normal
            # non-mathematical images.
            if description:

                combined_text = (
                    f"{combined_text}\n\n"
                    "Image description: "
                    f"{description}"
                )

            return (
                combined_text,
                {
                    "source_type": (
                        result.source_type
                    ),
                    "confidence": (
                        result.confidence
                    ),
                    "has_text": True,
                    "has_description": bool(
                        description
                    ),
                    "description": (
                        description
                        or result.description
                    ),
                    "meta": meta,
                    "math_extraction_used": False,
                    "equations_found": 0,
                },
            )

        # ==================================================
        # PRIORITY 3: IMAGE DESCRIPTION
        # ==================================================

        if description:

            meta = dict(
                result.meta or {}
            )

            meta.update(
                {
                    "confidence": (
                        result.confidence
                    ),
                    "has_text": False,
                    "has_description": True,
                    "description_source": (
                        "Florence"
                    ),
                }
            )

            return (
                description,
                {
                    "source_type": (
                        result.source_type
                    ),
                    "confidence": (
                        result.confidence
                    ),
                    "has_text": False,
                    "has_description": True,
                    "description": description,
                    "meta": meta,
                    "math_extraction_used": False,
                    "equations_found": 0,
                },
            )

        # ==================================================
        # NOTHING EXTRACTED
        # ==================================================

        raise ValueError(
            result.description
            or (
                "No reliable text or image "
                "description could be extracted."
            )
        )

    # ======================================================
    # PDF EQUATION EXTRACTION
    # ======================================================

    @staticmethod
    def _merge_math_rects(
        items: list[tuple[tuple[float, float, float, float], str]],
        gap_y: float = 24.0,
    ) -> list[tuple[pymupdf.Rect, str]]:
        """Merge vertically/horizontally adjacent math-candidate lines into unified boxes."""
        if not items:
            return []
        ordered = sorted(items, key=lambda item: (item[0][1], item[0][0]))
        merged: list[tuple[pymupdf.Rect, str]] = []
        for bbox, text in ordered:
            rect = pymupdf.Rect(bbox)
            placed = False
            for idx, (cur_rect, cur_text) in enumerate(merged):
                v_gap = max(0.0, max(cur_rect.y0, rect.y0) - min(cur_rect.y1, rect.y1))
                h_overlap = min(cur_rect.x1, rect.x1) - max(cur_rect.x0, rect.x0)
                h_gap = max(0.0, -h_overlap)
                if v_gap <= gap_y and h_gap <= 60.0:
                    merged[idx] = (cur_rect | rect, f"{cur_text} {text}".strip())
                    placed = True
                    break
            if not placed:
                merged.append((rect, text))
        return merged

    @staticmethod
    def _point_in_any_rect(cx: float, cy: float, rects: list[pymupdf.Rect]) -> bool:
        return any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in rects)

    def _find_pdf_equation_bands(
        self,
        page,
        table_rects: list[pymupdf.Rect] | None = None,
        page_dict: dict | None = None,
    ) -> list[dict]:
        """
        Detect display-equation vertical bands on a typed PDF page.

        Groups lines whose vertical intervals overlap or sit within 6 pt so
        multi-line fractions, summations, products, and argmax limits remain
        a single crop box while stacked consecutive equations stay separate.
        Right-aligned equation tags such as "(5.12)" are excluded from the
        Pix2Tex crop box so they do not pollute LaTeX recognition.
        """
        if page_dict is not None:
            data = page_dict
        else:
            try:
                data = page.get_text("dict")
            except Exception:
                return []

        blocked = table_rects or []
        pw = page.rect.width
        lines: list[tuple[tuple[float, float, float, float], str, bool, list[dict]]] = []
        lefts: list[float] = []

        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                spans = line.get("spans", [])
                text = "".join(span.get("text", "") for span in spans).strip()
                bbox = line.get("bbox")
                if not (text and bbox):
                    continue

                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                if blocked and self._point_in_any_rect(cx, cy, blocked):
                    continue

                has_math_font = any(
                    self._MATH_FONT_RE.search(span.get("font", ""))
                    for span in spans
                )
                lines.append((bbox, text, has_math_font, spans))
                if len(text) >= 35 and not self._ALGO_LINE_RE.match(text):
                    lefts.append(round(bbox[0] / 4.0) * 4.0)

        if not lines:
            return []

        body_left = max(set(lefts), key=lefts.count) if lefts else 72.0

        # Group lines into vertical bands (6 pt gap keeps stacked equations apart
        # while merging multi-line fractions/summations/limits into one band).
        lines.sort(key=lambda item: (item[0][1], item[0][0]))
        bands: list[dict] = []
        for bbox, text, has_math_font, spans in lines:
            y0, y1 = bbox[1], bbox[3]
            if bands and y0 <= bands[-1]["y1"] + 6.0:
                bands[-1]["y1"] = max(bands[-1]["y1"], y1)
                bands[-1]["items"].append((bbox, text, has_math_font, spans))
            else:
                bands.append(
                    {
                        "y0": y0,
                        "y1": y1,
                        "items": [(bbox, text, has_math_font, spans)],
                    }
                )

        # Fetch vector drawings lazily only if we actually detect equation bands.
        drawings = None
        detected: list[dict] = []

        for band in bands:
            items = band["items"]
            tags: list[tuple[tuple[float, float, float, float], str]] = []
            content: list[tuple[tuple[float, float, float, float], str, bool, list[dict]]] = []

            for bbox, text, has_math_font, spans in items:
                if self._EQ_TAG_RE.match(text) and bbox[0] >= pw * 0.72:
                    tags.append((bbox, text))
                else:
                    content.append((bbox, text, has_math_font, spans))

            if not content:
                continue

            if any(
                self._ALGO_LINE_RE.match(it[1]) or "←" in it[1] or "▷" in it[1]
                for it in content
            ):
                continue

            joined = " ".join(it[1] for it in content).strip()
            if not joined or re.fullmatch(r"\d{1,4}", joined):
                continue

            min_x0 = min(it[0][0] for it in content)
            max_x1 = max(it[0][2] for it in content)
            any_math_font = any(it[2] for it in content)
            has_eq_op = bool(self._DISPLAY_MATH_OP_RE.search(joined))
            is_indented = min_x0 >= body_left + 30.0
            prose_words = self._count_prose_words(joined)

            is_tagged_eq = bool(tags) and (has_eq_op or any_math_font)
            is_indented_math_eq = (
                is_indented and any_math_font and has_eq_op and prose_words <= 3
            )
            has_full_width_prose_line = any(
                it[0][0] <= body_left + 12.0 and len(it[1]) >= 50
                for it in content
            )
            is_fallback_eq = (
                len(content) <= 4
                and min_x0 >= body_left
                and prose_words <= 3
                and not has_full_width_prose_line
                and self._is_math_candidate_text(joined)
            )

            if not (is_tagged_eq or is_indented_math_eq or is_fallback_eq):
                continue

            crop_rect = pymupdf.Rect(
                min_x0,
                min(it[0][1] for it in content),
                max_x1,
                max(it[0][3] for it in content),
            )

            if drawings is None:
                try:
                    drawings = page.get_drawings()
                except Exception:
                    drawings = []

            has_fraction_bar = False
            for dr in drawings:
                dr_r = dr["rect"]
                if (
                    dr_r.height <= 3.0
                    and dr_r.width >= 8.0
                    and dr_r.y0 >= crop_rect.y0 - 4.0
                    and dr_r.y1 <= crop_rect.y1 + 4.0
                    and dr_r.x0 >= crop_rect.x0 - 10.0
                    and dr_r.x1 <= crop_rect.x1 + 10.0
                ):
                    crop_rect |= dr_r
                    has_fraction_bar = True

            full_band_rect = pymupdf.Rect(crop_rect)
            for t_bbox, _ in tags:
                full_band_rect |= pymupdf.Rect(t_bbox)

            tag_str = tags[0][1] if tags else ""
            ordered_content = sorted(content, key=lambda it: (it[0][1], it[0][0]))
            native_text = " ".join(it[1] for it in ordered_content).strip()
            spans_list = [sp for it in ordered_content for sp in it[3]]
            has_cmex_font = any(
                "CMEX" in sp.get("font", "").upper() for sp in spans_list
            )
            has_special_glyphs = bool(
                re.search(r"[∑∏∫√]", native_text)
            )
            is_simple_single_line = (
                len(content) == 1
                and crop_rect.height <= 16.5
                and not has_cmex_font
                and not has_fraction_bar
                and not has_special_glyphs
            )

            detected.append(
                {
                    "crop_rect": crop_rect,
                    "full_band_rect": full_band_rect,
                    "tag": tag_str,
                    "native_text": native_text,
                    "spans": spans_list,
                    "is_simple_single_line": is_simple_single_line,
                }
            )

        return detected

    @staticmethod
    def _clean_pix2tex_latex(latex: str, native_text: str) -> str:
        """
        Repair predictable Pix2Tex spacing/OCR typos using the PDF's native
        text string as a cross-check.
        """
        if not latex:
            return latex

        # Collapse spaced multi-letter subscripts (e.g. _{o c r} -> _{ocr}, _{B E R T} -> _{BERT}).
        latex = re.sub(
            r"_\{([A-Za-z](?:\s+[A-Za-z]){2,})\}",
            lambda m: "_{" + re.sub(r"\s+", "", m.group(1)) + "}",
            latex,
        )

        nt = native_text or ""
        nt_low = nt.lower()

        if "%" in nt:
            latex = re.sub(
                r"100\s*(?:\\forall\s*c|9_\{?0\}?|\^\{?9\}?\\!\\underline\{\{\{\\gamma_\{0\}\}\}\})",
                r"100\\%",
                latex,
            )
        if "softmax" in nt_low:
            latex = re.sub(r"sof[a-z]*max", "softmax", latex, flags=re.IGNORECASE)
        if "sim(" in nt_low:
            latex = re.sub(r"\\(?:mathrm|operatorname)\{[Ss]in\}\s*\(", r"\\mathrm{sim}(", latex)
            latex = re.sub(r"\\sin\s*\(", r"\\mathrm{sim}(", latex)
        if "arg max" in nt_low:
            latex = re.sub(
                r"\{?\\mathrm\{are\}\}?(?:_\{[^}]*\})?\{?\\mathrm\{nax\}\}?|\\arg_\{([^}]+)\}\\mathrm\{n\}\\!\\mathrm\{ax\}",
                lambda m: f"\\arg\\max_{{{m.group(1)}}}" if m.group(1) else "\\arg\\max",
                latex,
            )
        if "rouge-n" in nt_low:
            latex = re.sub(r"\\mathrm\{ROUGE\.?\}[.\s]*[mn]\b", r"\\mathrm{ROUGE}\\text{-}n", latex)
        if "text" in nt_low:
            latex = re.sub(r"\\mathrm\{te\}x\\mathrm\{t\}", r"\\mathrm{text}", latex)
        if "ˆc" in nt:
            latex = re.sub(r"\{\\dot\{c\}\}|\\dot\{c\}|\\dot\s+c\b", r"\\hat{c}", latex)
        if "ˆp" in nt:
            latex = re.sub(r"\{\\dot\{p\}\}|\\dot\{p\}|\\dot\s+p\b", r"\\hat{p}", latex)
        if "gram" in nt_low:
            latex = re.sub(
                r"\\mathrm\{s\\in\\mathrm\{y\}~\\?\s*g\s*r\s*a\s*m\}",
                r"\\mathrm{gram}",
                latex,
            )
            latex = re.sub(r"\\mathrm\{g\s*r\s*a\s*m\}", r"\\mathrm{gram}", latex)
        if "middleware" in nt_low:
            latex = re.sub(r"middteware", "middleware", latex, flags=re.IGNORECASE)
        if "match" in nt_low:
            latex = re.sub(
                r"(Count\}?_\{?)m\s*a\s*t\s*t\s*e?\s*h(\}?)",
                r"\1match\2",
                latex,
                flags=re.IGNORECASE,
            )
            latex = re.sub(
                r"\\mathrm\{Count\}_\{m\s*a\s*t\s*t\s*e?\s*h\}",
                r"\\mathrm{Count}_{match}",
                latex,
                flags=re.IGNORECASE,
            )

        return latex.strip()

    def _extract_page_equations(
        self,
        page,
        table_rects: list[pymupdf.Rect] | None = None,
        remaining_budget: int = 25,
        page_dict: dict | None = None,
        skip_math_ocr: bool = False,
    ) -> tuple[list[dict], int]:
        """
        Extract display equations from typed PDFs as positioned entries.

        Simple single-line equations are formatted directly from PDF spans
        (exact characters, zero Pix2Tex latency/hallucinations). Complex 2D
        equations are rendered at 140 DPI (retry 120 DPI) for Pix2Tex unless
        `skip_math_ocr=True`.

        Returns (entries, crops_used) where each entry is:
            {"y0": float, "rect": pymupdf.Rect, "equation_line": str}
        """
        bands = self._find_pdf_equation_bands(
            page,
            table_rects=table_rects,
            page_dict=page_dict,
        )
        if not bands:
            return [], 0

        crop_limit = 0 if skip_math_ocr else min(16, max(0, remaining_budget))
        crops_used = 0
        entries: list[dict] = []

        for band in bands:
            crop_rect = band["crop_rect"]
            full_band_rect = band["full_band_rect"]
            tag = band["tag"]
            native_text = band["native_text"]

            if len(native_text) < 3:
                continue

            latex = ""
            if band.get("is_simple_single_line"):
                latex = self._spans_to_simple_latex(band.get("spans", []))

            if not latex and crops_used < crop_limit:
                # Tall multi-line equations (e.g., double-summation fractions)
                # decode most reliably at 110 DPI first, falling back to 120/100 DPI.
                if crop_rect.height >= 45.0:
                    attempts = [
                        (110, 8, 6),
                        (120, 8, 6),
                        (100, 6, 4),
                    ]
                else:
                    attempts = [
                        (self.VECTOR_RENDER_DPI, 10, 8),
                        (120, 8, 6),
                    ]
                native_compact_len = len(re.sub(r"\s+", "", native_text))
                min_expected_len = max(4, int(native_compact_len * 0.45))
                best_latex = ""
                best_len = -1
                did_count = False
                for dpi, pad_x, pad_y in attempts:
                    padded = pymupdf.Rect(
                        crop_rect.x0 - pad_x,
                        crop_rect.y0 - pad_y,
                        crop_rect.x1 + pad_x,
                        crop_rect.y1 + pad_y,
                    )
                    padded &= page.rect
                    if padded.width < 40 or padded.height < 12:
                        break
                    if not did_count:
                        crops_used += 1
                        did_count = True
                    try:
                        pixmap = page.get_pixmap(
                            dpi=dpi,
                            clip=padded,
                            alpha=False,
                        )
                        image = self._pixmap_to_pil(pixmap)
                        cand = self._detect_single_equation(image)
                        if cand:
                            cand = self._clean_pix2tex_latex(cand, native_text)
                    except Exception as exc:
                        logger.warning("PDF equation extraction failed: %s", exc)
                        cand = ""
                    if cand:
                        cand_len = len(re.sub(r"\\[a-zA-Z]+|[{}\s]", "", cand))
                        if cand_len > best_len:
                            best_latex = cand
                            best_len = cand_len
                        if cand_len >= min_expected_len:
                            break
                latex = best_latex

            if latex:
                formatted = (
                    f"Equation: {latex} \\quad {tag}"
                    if tag
                    else f"Equation: {latex}"
                )
                entries.append(
                    {
                        "y0": full_band_rect.y0,
                        "rect": full_band_rect,
                        "equation_line": formatted,
                    }
                )
            elif crop_rect.height <= 18.0 and native_text:
                formatted = (
                    f"Equation: {native_text} \\quad {tag}"
                    if tag
                    else f"Equation: {native_text}"
                )
                entries.append(
                    {
                        "y0": full_band_rect.y0,
                        "rect": full_band_rect,
                        "equation_line": formatted,
                    }
                )
            # If Pix2Tex failed on a tall multi-line equation, omit the entry so
            # its native text stays in place rather than being silently deleted.

        return entries, crops_used

    def _extract_page_text_with_equations(
        self,
        page,
        table_rects: list[pymupdf.Rect] | None,
        eq_entries: list[dict],
        page_dict: dict | None = None,
    ) -> str:
        """
        Rebuild page text with extracted equations interleaved IN PLACE
        at their exact vertical reading order, excluding table regions and
        the raw text belonging to replaced equation bands.
        """
        blocked_tables = table_rects or []
        blocked_eqs = [
            pymupdf.Rect(
                e["rect"].x0 - 2.0,
                e["rect"].y0 - 2.0,
                e["rect"].x1 + 2.0,
                e["rect"].y1 + 2.0,
            )
            for e in eq_entries
        ]

        items: list[tuple[float, str, str]] = []
        for entry in eq_entries:
            items.append((entry["y0"], "eq", entry["equation_line"]))

        data = page_dict if page_dict is not None else page.get_text("dict")
        col_lines, _ = self._extract_column_aware_lines_from_dict(
            data,
            page.rect.width,
            blocked_rects=blocked_tables + blocked_eqs,
        )
        for order_idx, (y_key, text) in enumerate(col_lines):
            # Offset keeps column reading order ahead of plain y-sort when equations exist.
            items.append((order_idx * 1.0, "text", text))
        if eq_entries:
            # Interleave equations by y position only on single-column pages.
            items = []
            for entry in eq_entries:
                items.append((entry["y0"], "eq", entry["equation_line"]))
            for block in data.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    bbox = line.get("bbox")
                    if not bbox:
                        continue
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    if blocked_tables and self._point_in_any_rect(cx, cy, blocked_tables):
                        continue
                    if blocked_eqs and self._point_in_any_rect(cx, cy, blocked_eqs):
                        continue
                    text = "".join(span.get("text", "") for span in line.get("spans", []))
                    if text.strip():
                        items.append((bbox[1], "text", text))
            items.sort(key=lambda it: it[0])

        parts: list[str] = []
        prose_buf: list[str] = []

        def _flush_prose():
            if not prose_buf:
                return
            seg = self._remove_repeated_page_noise("\n".join(prose_buf)).strip()
            if seg:
                parts.append(seg)
            prose_buf.clear()

        for _, kind, content in items:
            if kind == "text":
                prose_buf.append(content)
            else:
                _flush_prose()
                parts.append(content)
        _flush_prose()

        return "\n\n".join(parts)

    # ======================================================
    # MULTI-COLUMN & HEADER/FOOTER HELPERS
    # ======================================================

    @classmethod
    def _extract_column_aware_lines_from_dict(
        cls,
        data: dict,
        page_width: float,
        blocked_rects: list[pymupdf.Rect] | None = None,
    ) -> tuple[list[tuple[float, str]], bool]:
        """
        Return lines ordered top-to-bottom for single-column pages, or
        top full-width -> left column -> right column -> bottom full-width
        for 2-column pages.
        """
        blocked = blocked_rects or []
        raw_lines: list[tuple[tuple[float, float, float, float], str]] = []
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox")
                if not bbox:
                    continue
                if blocked:
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    if cls._point_in_any_rect(cx, cy, blocked):
                        continue
                text = "".join(span.get("text", "") for span in line.get("spans", []))
                if text.strip():
                    raw_lines.append((bbox, text))

        if not raw_lines:
            return [], False

        mid_left = page_width * 0.52
        mid_right = page_width * 0.48
        left_col = [it for it in raw_lines if it[0][2] <= mid_left]
        right_col = [it for it in raw_lines if it[0][0] >= mid_right]
        spanning = [
            it for it in raw_lines
            if not (it[0][2] <= mid_left or it[0][0] >= mid_right)
        ]

        is_multi_col = (
            len(left_col) >= 6
            and len(right_col) >= 6
            and (len(spanning) / len(raw_lines)) < 0.25
        )
        if not is_multi_col:
            raw_lines.sort(key=lambda it: (it[0][1], it[0][0]))
            return [(it[0][1], it[1]) for it in raw_lines], False

        col_start_y = min(
            min(it[0][1] for it in left_col),
            min(it[0][1] for it in right_col),
        )
        top_span = sorted([it for it in spanning if it[0][1] < col_start_y], key=lambda it: (it[0][1], it[0][0]))
        bot_span = sorted([it for it in spanning if it[0][1] >= col_start_y], key=lambda it: (it[0][1], it[0][0]))
        left_col.sort(key=lambda it: (it[0][1], it[0][0]))
        right_col.sort(key=lambda it: (it[0][1], it[0][0]))

        ordered = top_span + left_col + right_col + bot_span
        return [(float(idx), it[1]) for idx, it in enumerate(ordered)], True

    @classmethod
    def _extract_column_aware_lines(
        cls,
        page,
        blocked_rects: list[pymupdf.Rect] | None = None,
    ) -> tuple[list[tuple[float, str]], bool]:
        try:
            data = page.get_text("dict")
        except Exception:
            return [], False
        return cls._extract_column_aware_lines_from_dict(
            data,
            page.rect.width,
            blocked_rects=blocked_rects,
        )

    @staticmethod
    def _strip_repeated_headers_footers(
        page_entries: list[tuple[int, str]],
    ) -> tuple[list[tuple[int, str]], int]:
        """
        Strip identical short running headers/footers appearing across >= 60%
        of pages (minimum 3 pages) in PDFs with >= 4 pages.
        """
        if len(page_entries) < 4:
            return page_entries, 0

        from collections import Counter

        def _is_candidate(line: str) -> bool:
            s = line.strip()
            if not s or len(s) > 80:
                return False
            if s.startswith(("[Page", "[Table]", "Equation:", "Algorithm ")):
                return False
            return True

        first_counts: Counter = Counter()
        last_counts: Counter = Counter()
        split_pages: list[tuple[int, list[str]]] = []
        for pno, body in page_entries:
            lines = [ln for ln in body.split("\n")]
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            if non_empty:
                if _is_candidate(non_empty[0]):
                    first_counts[non_empty[0]] += 1
                if len(non_empty) > 1 and _is_candidate(non_empty[-1]):
                    last_counts[non_empty[-1]] += 1
            split_pages.append((pno, lines))

        min_pages = max(3, int(len(page_entries) * 0.60 + 0.9999))
        headers = {k for k, v in first_counts.items() if v >= min_pages}
        footers = {k for k, v in last_counts.items() if v >= min_pages}
        if not headers and not footers:
            return page_entries, 0

        stripped_count = 0
        out: list[tuple[int, str]] = []
        for pno, lines in split_pages:
            # Strip first matching non-empty line if it's a running header.
            first_idx = next((i for i, ln in enumerate(lines) if ln.strip()), None)
            if first_idx is not None and lines[first_idx].strip() in headers:
                lines[first_idx] = ""
                stripped_count += 1
            last_idx = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].strip()), None)
            if last_idx is not None and lines[last_idx].strip() in footers:
                lines[last_idx] = ""
                stripped_count += 1
            rebuilt = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
            out.append((pno, rebuilt))
        return out, stripped_count

    # ======================================================
    # PDF EXTRACTION
    # ======================================================

    def _extract_pdf(
        self,
        content: bytes,
        skip_math_ocr: bool = False,
    ):

        try:

            document = pymupdf.open(
                stream=content,
                filetype="pdf",
            )

        except Exception as exc:

            raise ValueError(
                f"Could not open PDF: {exc}"
            ) from exc

        pages: list[str] = []
        raw_page_entries: list[tuple[int, str, str]] = []  # (page_no, header_tag, body)

        typed_pages = 0
        ocr_pages = 0
        blank_pages = 0
        equations_found = 0
        tables_found = 0
        remaining_eq_budget = self.MAX_PDF_EQUATION_CROPS

        empty_pages: list[int] = []
        low_volume_pages: list[int] = []
        ocr_fallback_pages: list[int] = []
        failed_pages: list[dict] = []
        equation_extraction_failures = 0
        table_extraction_failures = 0
        multi_column_pages: list[int] = []

        total_pages = len(
            document
        )

        try:

            for page_number, page in enumerate(
                document,
                start=1,
            ):

                # ==========================================
                # NATIVE TEXT
                # ==========================================

                raw_text = (
                    page.get_text(
                        "text"
                    )
                    or ""
                )

                cleaned_text = (
                    self._remove_repeated_page_noise(
                        raw_text
                    )
                    .strip()
                )

                if (
                    len(cleaned_text)
                    >= self.MIN_TYPED_CHARS_PER_PAGE
                ):

                    try:
                        page_tables, table_rects = self._extract_page_tables(page)
                    except Exception as exc:
                        table_extraction_failures += 1
                        logger.warning("Table extraction failed on page %d: %s", page_number, exc)
                        page_tables, table_rects = [], []

                    try:
                        page_dict = page.get_text("dict")
                    except Exception:
                        page_dict = None

                    if page_dict is not None:
                        col_lines, is_multi_col = self._extract_column_aware_lines_from_dict(
                            page_dict,
                            page.rect.width,
                            blocked_rects=table_rects,
                        )
                    else:
                        col_lines, is_multi_col = self._extract_column_aware_lines(
                            page,
                            blocked_rects=table_rects,
                        )
                    if is_multi_col:
                        multi_column_pages.append(page_number)
                        col_raw = "\n".join(txt for _, txt in col_lines)
                        cleaned_text = (
                            self._remove_repeated_page_noise(col_raw).strip()
                            or cleaned_text
                        )
                    elif table_rects:
                        dedup_raw = self._extract_text_excluding_rects(
                            page, table_rects
                        )
                        cleaned_text = (
                            self._remove_repeated_page_noise(dedup_raw).strip()
                            or cleaned_text
                        )

                    try:
                        page_equations, eq_crops = self._extract_page_equations(
                            page,
                            table_rects=table_rects,
                            remaining_budget=remaining_eq_budget,
                            page_dict=page_dict,
                            skip_math_ocr=skip_math_ocr,
                        )
                    except Exception as exc:
                        equation_extraction_failures += 1
                        logger.warning("Equation extraction failed on page %d: %s", page_number, exc)
                        page_equations, eq_crops = [], 0
                    remaining_eq_budget = max(0, remaining_eq_budget - eq_crops)

                    if page_equations:
                        interleaved = self._extract_page_text_with_equations(
                            page,
                            table_rects=table_rects,
                            eq_entries=page_equations,
                            page_dict=page_dict,
                        )
                        body_text = interleaved
                        equations_found += len(page_equations)
                    else:
                        body_text = cleaned_text

                    if page_tables:
                        body_text = (
                            body_text.rstrip()
                            + "\n\n"
                            + "\n\n".join(page_tables)
                        )
                        tables_found += len(page_tables)

                    if len(body_text.strip()) < 60:
                        low_volume_pages.append(page_number)

                    raw_page_entries.append((page_number, f"[Page {page_number}]", body_text))
                    typed_pages += 1

                    continue

                # ==========================================
                # CHECK EMBEDDED IMAGE
                # ==========================================

                has_embedded_image = bool(
                    page.get_images(
                        full=True
                    )
                )

                if not has_embedded_image:

                    blank_pages += 1
                    empty_pages.append(page_number)

                    continue

                # ==========================================
                # RENDER PAGE
                # ==========================================

                dpi = (
                    self._get_ocr_dpi()
                )

                try:

                    pixmap = (
                        page.get_pixmap(
                            dpi=dpi,
                            alpha=False,
                        )
                    )

                    page_image = self._pixmap_to_pil(pixmap)

                except Exception as exc:
                    failed_pages.append({"page": page_number, "stage": "render", "error": str(exc)})
                    raise ValueError(
                        "Could not render PDF "
                        f"page {page_number}: "
                        f"{exc}"
                    ) from exc

                # ==========================================
                # OCR
                # ==========================================

                try:

                    ocr_text = self._recognize_page_ocr_cached(page_image)

                except RuntimeError as exc:
                    failed_pages.append({"page": page_number, "stage": "ocr", "error": str(exc)})
                    raise ValueError(
                        str(exc)
                    ) from exc

                except Exception as exc:
                    failed_pages.append({"page": page_number, "stage": "ocr", "error": str(exc)})
                    raise ValueError(
                        "Could not OCR PDF "
                        f"page {page_number}: "
                        f"{exc}"
                    ) from exc

                ocr_text = (
                    self._clean_ocr_output(
                        ocr_text
                    )
                )

                ocr_text = (
                    self._strip_ocr_noise(
                        ocr_text
                    )
                )

                # ==========================================
                # CONDITIONAL MATH
                # ==========================================

                equation_lines: list[
                    str
                ] = []

                if (
                    not skip_math_ocr
                    and ocr_text
                    and self._contains_math_signal(
                        ocr_text
                    )
                ):

                    logger.info(
                        "[MATH] PDF page %d contains "
                        "a mathematical signal.",
                        page_number,
                    )

                    try:
                        equation_lines = (
                            self._detect_equations(
                                page_image
                            )
                        )
                    except Exception as exc:
                        equation_extraction_failures += 1
                        logger.warning("OCR page equation extraction failed on page %d: %s", page_number, exc)
                        equation_lines = []

                if equation_lines:

                    ocr_without_math = (
                        self._remove_math_candidate_lines(
                            ocr_text
                        )
                    )

                    ocr_text = (
                        ocr_without_math.rstrip()
                    )

                    if ocr_text:

                        ocr_text += "\n\n"

                    ocr_text += "\n".join(
                        equation_lines
                    )

                    equations_found += len(
                        equation_lines
                    )

                # ==========================================
                # PRESERVE PAGE
                # ==========================================

                if ocr_text:
                    if len(ocr_text.strip()) < 60:
                        low_volume_pages.append(page_number)
                    ocr_fallback_pages.append(page_number)
                    raw_page_entries.append(
                        (page_number, f"[Page {page_number} - scanned, OCR]", ocr_text)
                    )
                    ocr_pages += 1

                else:

                    blank_pages += 1
                    empty_pages.append(page_number)

        finally:

            document.close()

        # Strip identical running headers/footers across multi-page PDFs.
        stripped_entries, repeated_stripped = self._strip_repeated_headers_footers(
            [(pno, body) for pno, _, body in raw_page_entries]
        )
        headers_by_pno = {pno: hdr for pno, hdr, _ in raw_page_entries}
        for pno, body in stripped_entries:
            if body.strip():
                pages.append(f"{headers_by_pno[pno]}\n{body}")

        # ==================================================
        # ASSEMBLE PDF
        # ==================================================

        text = (
            "\n\n"
            .join(pages)
            .strip()
        )

        if not text:

            raise ValueError(
                "No extractable or recognizable "
                "text was found in this PDF."
            )

        return (
            text,
            {
                "source_type": "pdf",
                "page_count": total_pages,
                "processed_pages": len(
                    pages
                ),
                "typed_pages": typed_pages,
                "ocr_pages": ocr_pages,
                "blank_pages": blank_pages,
                "math_extraction_used": (
                    equations_found > 0
                ),
                "equations_found": (
                    equations_found
                ),
                "tables_found": (
                    tables_found
                ),
                "diagnostics": {
                    "empty_pages": empty_pages,
                    "low_volume_pages": low_volume_pages,
                    "ocr_fallback_pages": ocr_fallback_pages,
                    "failed_pages": failed_pages,
                    "equation_extraction_failures": equation_extraction_failures,
                    "table_extraction_failures": table_extraction_failures,
                    "multi_column_pages": multi_column_pages,
                    "repeated_headers_footers_stripped": repeated_stripped,
                    "math_ocr_skipped": bool(skip_math_ocr),
                },
            },
        )

    # ======================================================
    # DOCX EXTRACTION (STDLIB ZIP + XML)
    # ======================================================

    @staticmethod
    def _format_markdown_table(rows: list[list[str]]) -> str:
        cleaned_rows: list[list[str]] = []
        for row in rows:
            cells = [
                " ".join(
                    re.sub(
                        r"([A-Za-z])-\s*\n\s*([a-z])",
                        r"\1\2",
                        cell or "",
                    ).split()
                ).replace("|", "\\|")
                for cell in row
            ]
            if any(cells):
                cleaned_rows.append(cells)

        if len(cleaned_rows) < 2:
            return ""

        col_count = max(len(r) for r in cleaned_rows)
        if col_count < 2:
            return ""

        padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
        header = "| " + " | ".join(padded[0]) + " |"
        sep = "| " + " | ".join(["---"] * col_count) + " |"
        body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
        return "\n".join([header, sep, *body])

    def _extract_docx(self, content: bytes):
        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if "word/document.xml" not in archive.namelist():
                    raise ValueError("Invalid .docx file: missing word/document.xml.")
                xml_bytes = archive.read("word/document.xml")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not open .docx file: {exc}") from exc

        try:
            root = ET.fromstring(xml_bytes)
        except Exception as exc:
            raise ValueError(f"Could not parse .docx content: {exc}") from exc

        body = root.find(f"{w_ns}body")
        if body is None:
            raise ValueError("Invalid .docx file: missing document body.")

        blocks: list[str] = []
        paragraph_count = 0
        tables_found = 0

        for child in body:
            if child.tag == f"{w_ns}p":
                parts: list[str] = []
                for elem in child.iter():
                    if elem.tag == f"{w_ns}t" and elem.text:
                        parts.append(elem.text)
                    elif elem.tag == f"{w_ns}tab":
                        parts.append(" ")
                    elif elem.tag == f"{w_ns}br":
                        parts.append("\n")
                text = " ".join("".join(parts).split())
                if text:
                    blocks.append(text)
                    paragraph_count += 1
            elif child.tag == f"{w_ns}tbl":
                rows: list[list[str]] = []
                for tr in child.findall(f"{w_ns}tr"):
                    cells: list[str] = []
                    for tc in tr.findall(f"{w_ns}tc"):
                        cell_parts = [
                            t.text
                            for t in tc.iter(f"{w_ns}t")
                            if t.text
                        ]
                        cells.append(" ".join("".join(cell_parts).split()))
                    rows.append(cells)
                md = self._format_markdown_table(rows)
                if md:
                    blocks.append(f"[Table]\n{md}")
                    tables_found += 1

        full_text = "\n\n".join(blocks).strip()
        if not full_text:
            raise ValueError("No extractable text was found in this .docx file.")

        return (
            full_text,
            {
                "source_type": "docx",
                "tables_found": tables_found,
                "paragraph_count": paragraph_count,
                "diagnostics": {
                    "empty_pages": [],
                    "low_volume_pages": [],
                    "ocr_fallback_pages": [],
                    "failed_pages": [],
                    "equation_extraction_failures": 0,
                    "table_extraction_failures": 0,
                    "multi_column_pages": [],
                    "repeated_headers_footers_stripped": 0,
                },
            },
        )

    # ======================================================
    # PDF TABLE EXTRACTION
    # ======================================================

    def _extract_page_tables(
        self, page
    ) -> tuple[list[str], list[pymupdf.Rect]]:
        # Fast-path skip: pages without vector lines/rectangles cannot have bordered tables.
        try:
            if not page.get_drawings():
                return [], []
        except Exception:
            pass

        try:
            finder = page.find_tables()
            tables = finder.tables if finder else []
        except Exception as exc:
            logger.debug("PDF table detection skipped: %s", exc)
            return [], []

        formatted: list[str] = []
        rects: list[pymupdf.Rect] = []
        for table in tables:
            try:
                rows = table.extract()
            except Exception:
                continue
            if not rows or len(rows) < 2:
                continue
            md = self._format_markdown_table(rows)
            if md:
                formatted.append(f"[Table]\n{md}")
                try:
                    rects.append(pymupdf.Rect(table.bbox))
                except Exception:
                    pass
        return formatted, rects

    @classmethod
    def _extract_text_excluding_rects(
        cls,
        page,
        rects: list[pymupdf.Rect],
    ) -> str:
        """Extract native text lines while skipping lines inside extracted table rects."""
        try:
            data = page.get_text("dict")
        except Exception:
            return page.get_text("text") or ""

        lines_out: list[str] = []
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox")
                if bbox:
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0
                    if cls._point_in_any_rect(cx, cy, rects):
                        continue
                text = "".join(
                    span.get("text", "") for span in line.get("spans", [])
                )
                if text.strip():
                    lines_out.append(text)
        return "\n".join(lines_out)

    # ======================================================
    # PIXMAP -> PIL (ZERO-PNG-ROUNDTRIP)
    # ======================================================

    @staticmethod
    def _pixmap_to_pil(pixmap) -> Image.Image:
        """Convert a PyMuPDF pixmap directly to an RGB PIL image."""
        if pixmap.n == 3 and pixmap.alpha == 0:
            return Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )
        return Image.open(
            io.BytesIO(pixmap.tobytes("png"))
        ).convert("RGB")

    # ======================================================
    # OCR DPI
    # ======================================================

    @classmethod
    def _get_ocr_dpi(
        cls,
    ) -> int:

        value = os.environ.get(
            "OCR_RENDER_DPI"
        )

        if value:

            try:

                dpi = int(
                    value
                )

                if (
                    100
                    <= dpi
                    <= 300
                ):
                    return dpi

            except ValueError:

                pass

        return (
            cls.DEFAULT_OCR_RENDER_DPI
        )

    # ======================================================
    # CLEAN OCR OUTPUT
    # ======================================================

    @staticmethod
    def _clean_ocr_output(
        text: str,
    ) -> str:

        if not text:
            return ""

        text = (
            text
            .replace(
                "\r\n",
                "\n",
            )
            .replace(
                "\r",
                "\n",
            )
        )

        text = "\n".join(
            line.rstrip()
            for line in text.split(
                "\n"
            )
        )

        text = re.sub(
            r"[ \t]+",
            " ",
            text,
        )

        text = re.sub(
            r"\s+([,.;:!?])",
            r"\1",
            text,
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text,
        )

        return text.strip()

    # ======================================================
    # PDF PAGE NUMBER NOISE
    # ======================================================

    @staticmethod
    def _remove_repeated_page_noise(
        text: str,
    ) -> str:

        if not text:
            return ""

        text = (
            text
            .replace(
                "\r\n",
                "\n",
            )
            .replace(
                "\r",
                "\n",
            )
        )

        # Rejoin PDF line-break hyphenated words before collapsing whitespace
        # (e.g. "de-\nsigned" -> "designed", "Lan-\nguage" -> "Language").
        text = re.sub(
            r"([A-Za-z])-\s*\n\s*([a-z])",
            r"\1\2",
            text,
        )

        # Collapse Table-of-Contents dotted leaders (". . . . .").
        text = re.sub(
            r"(?:\.\s*){4,}",
            " ",
            text,
        )

        # Remove isolated Arabic page numbers on first, middle, or last lines.
        text = re.sub(
            r"(?m)^\s*\d{1,4}\s*$",
            "",
            text,
        )

        # Remove isolated lowercase Roman-numeral front-matter page footers.
        text = re.sub(
            r"(?m)^\s*(?:i{1,3}|iv|vi{0,3}|ix|xi{0,3})\s*$",
            "",
            text,
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text,
        )

        return text.strip()