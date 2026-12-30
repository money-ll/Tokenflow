import asyncio
import io
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from PIL import Image, ImageDraw
from starlette.datastructures import UploadFile

from app.api.routes import optimize
from app.services.extractor import InputExtractor
from app.services.pipeline import TokenFlowPipeline


def _make_eq_image(color="black"):
    img = Image.new("RGB", (180, 60), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 170, 50], outline=color, width=2)
    return img


def test_pix2tex_crop_cache_hits_and_lru_bounds():
    ext = InputExtractor(max_eq_cache_entries=2, cache_db_path="")
    img1 = _make_eq_image("black")
    img2 = _make_eq_image("blue")
    img3 = _make_eq_image("red")
    calls = []

    def fake_extract(image):
        calls.append(1)
        return SimpleNamespace(latex=r"x^{2} + 1 = 0", bbox=(0, 0, 180, 60))

    with patch.object(ext._math_extractor, "extract_full_image", side_effect=fake_extract):
        r1 = ext._detect_single_equation(img1)
        r2 = ext._detect_single_equation(img1)
        r3 = ext._detect_single_equation(img2)
        r4 = ext._detect_single_equation(img3)

    assert r1 == r2 == r3 == r4 == r"x^{2} + 1 = 0"
    assert len(calls) == 3  # img1 second call was a cache hit
    stats = ext.eq_cache_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 3
    assert stats["entries"] <= 2

    ext.clear_eq_cache()
    assert ext.eq_cache_stats()["entries"] == 0


def test_spans_to_simple_latex_handles_hat_membership_and_greek():
    spans = [
        {"text": "ˆ", "size": 12.0, "bbox": (10, 10, 14, 22)},
        {"text": "p", "size": 12.0, "bbox": (10, 12, 16, 24)},
        {"text": " = softmax(", "size": 12.0, "bbox": (16, 12, 80, 24)},
        {"text": "f", "size": 12.0, "bbox": (80, 12, 86, 24)},
        {"text": "θ", "size": 8.0, "bbox": (86, 18, 92, 26)},
        {"text": "(I)) ∈ ", "size": 12.0, "bbox": (92, 12, 120, 24)},
        {"text": "R", "size": 12.0, "bbox": (120, 12, 128, 24)},
        {"text": "C", "size": 8.0, "bbox": (128, 10, 134, 18)},
    ]
    latex = InputExtractor._spans_to_simple_latex(spans)
    assert r"\hat{p}" in latex
    assert r"_{\theta}" in latex
    assert r"\in" in latex
    assert r"^{C}" in latex


def test_skip_math_ocr_fast_mode_skips_pix2tex_and_keeps_text():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "TokenFlow evaluates compression metrics reliably.")
    page.insert_text((140, 130), "x = (a + b) / c")
    page.insert_text((500, 130), "(1)")
    page.insert_text((72, 190), "Trailing paragraph explains evaluation criteria clearly.")
    pdf_bytes = doc.tobytes()
    doc.close()

    pipe = TokenFlowPipeline()
    with patch.object(
        pipe.extractor._math_extractor,
        "extract_full_image",
        side_effect=AssertionError("Pix2Tex must not be invoked when skip_math_ocr=True"),
    ):
        res = pipe.process(
            "fast.pdf",
            pdf_bytes,
            target_reduction=0.45,
            skip_math_ocr=True,
        )
    assert res["source"]["diagnostics"]["math_ocr_skipped"] is True
    assert "evaluation criteria" in res["original_text"].lower()


def test_route_accepts_skip_math_ocr_flag():
    async def _call():
        uf = UploadFile(
            file=io.BytesIO(b"TokenFlow processes text files fast with skip_math_ocr enabled."),
            filename="fast.txt",
        )
        return await optimize(
            file=uf,
            query="",
            target_reduction=0.45,
            evaluate=False,
            use_abstractive=False,
            max_tokens=None,
            reserved_tokens=0,
            system_prompt="",
            tokenizer_name=None,
            skip_math_ocr=True,
            llm_provider=None,
            llm_model=None,
            llm_api_key=None,
        )

    res = asyncio.run(_call())
    assert res["source"]["diagnostics"]["math_ocr_skipped"] is True
