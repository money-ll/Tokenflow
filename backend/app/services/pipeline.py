import re
import time
import hashlib
from datetime import datetime, timezone

from app.services.extractor import InputExtractor
from app.services.optimizer import SemanticOptimizer
from app.services.tokenizer import TokenCounter
from app.services.section_selector import SectionSelector
from app.services.evaluator import evaluator
from app.services.abstractive import abstractive_summarizer


class TokenFlowPipeline:
    # Pure letters-digits-letters, no symbols -- optimizer.py's
    # tokenizer (safe_stopword_reduction) always splits digits away
    # from letter runs and rejoins everything with single spaces, so
    # any placeholder containing punctuation/brackets gets corrupted.
    # This format always splits into exactly 3 tokens in the same
    # order -- PREFIX, digits, SUFFIX -- so the restore regex just
    # tolerates the inserted spaces. Shared by BOTH equations and
    # diagrams so both survive optimization the same way.
    _PLACEHOLDER_PREFIX = "TFPROTECTEDSTART"
    _PLACEHOLDER_SUFFIX = "TFPROTECTEDEND"
    _PLACEHOLDER_RE = re.compile(
        rf"{_PLACEHOLDER_PREFIX}\s*(\d+)\s*{_PLACEHOLDER_SUFFIX}\.?"
    )

    # Matches a single "Equation: <latex>" line.
    _EQUATION_LINE_RE = re.compile(r"^Equation:\s*(.+)$")

    # Matches a full "[DIAGRAM_START] ... [DIAGRAM_END]" block,
    # including the fenced ```mermaid ... ``` content inside it.
    # DOTALL so '.' matches newlines -- diagram blocks are multi-line.
    _DIAGRAM_BLOCK_RE = re.compile(
        r"\[DIAGRAM_START\](.*?)\[DIAGRAM_END\]",
        re.DOTALL,
    )

    def __init__(self):
        self.extractor = InputExtractor()
        self.optimizer = SemanticOptimizer()
        self.counter = TokenCounter()
        self.section_selector = SectionSelector()

    def process(
        self,
        filename,
        content,
        query="",
        target_reduction=0.45,
        evaluate=False,
        use_abstractive=False,
    ):
        t_start = time.perf_counter()
        raw_text, source_meta = self.extractor.extract(filename, content)
        extraction_ms = (time.perf_counter() - t_start) * 1000
        return self._optimize_extracted(
            filename=filename,
            raw_text=raw_text,
            source_meta=source_meta,
            query=query,
            target_reduction=target_reduction,
            evaluate=evaluate,
            use_abstractive=use_abstractive,
            extraction_ms=extraction_ms,
        )

    def process_multi(
        self,
        files,
        query="",
        target_reduction=0.45,
        evaluate=False,
        use_abstractive=False,
    ):
        """Extract multiple heterogeneous files, fuse into one context, and optimize."""
        if not files:
            raise ValueError("At least one file is required.")
        if len(files) == 1:
            fname, content = files[0]
            return self.process(
                filename=fname,
                content=content,
                query=query,
                target_reduction=target_reduction,
                evaluate=evaluate,
                use_abstractive=use_abstractive,
            )

        t_start = time.perf_counter()
        blocks = []
        file_summaries = []
        equations_total = 0
        tables_total = 0
        typed_pages_total = 0
        ocr_pages_total = 0
        blank_pages_total = 0
        math_used = False
        diagram_used = False

        for fname, content in files:
            text, meta = self.extractor.extract(fname, content)
            blocks.append(f"[Source: {fname}]\n{text}")
            file_summaries.append(
                {
                    "filename": fname,
                    "source_type": meta.get("source_type", "unknown"),
                }
            )
            equations_total += int(meta.get("equations_found", 0) or 0)
            tables_total += int(meta.get("tables_found", 0) or 0)
            typed_pages_total += int(meta.get("typed_pages", 0) or 0)
            ocr_pages_total += int(meta.get("ocr_pages", 0) or 0)
            blank_pages_total += int(meta.get("blank_pages", 0) or 0)
            if meta.get("math_extraction_used"):
                math_used = True
            if meta.get("diagram_extraction_used"):
                diagram_used = True

        extraction_ms = (time.perf_counter() - t_start) * 1000
        fused_text = "\n\n".join(blocks)
        label = f"{len(files)} files ({files[0][0]}, ...)"
        source_meta = {
            "source_type": "multimodal",
            "file_count": len(files),
            "files": file_summaries,
            "typed_pages": typed_pages_total,
            "ocr_pages": ocr_pages_total,
            "blank_pages": blank_pages_total,
            "equations_found": equations_total,
            "tables_found": tables_total,
            "math_extraction_used": math_used,
            "diagram_extraction_used": diagram_used,
        }
        return self._optimize_extracted(
            filename=label,
            raw_text=fused_text,
            source_meta=source_meta,
            query=query,
            target_reduction=target_reduction,
            evaluate=evaluate,
            use_abstractive=use_abstractive,
            extraction_ms=extraction_ms,
        )

    def _optimize_extracted(
        self,
        filename,
        raw_text,
        source_meta,
        query="",
        target_reduction=0.45,
        evaluate=False,
        use_abstractive=False,
        extraction_ms=0.0,
    ):
        t_opt_start = time.perf_counter()

        # If the query is asking to be restricted to one section (e.g.
        # "only give me the introduction, summarized"), slice the
        # document down to that section BEFORE compression, so both the
        # token counts and the optimized output reflect just that
        # section rather than the whole document.
        working_text = raw_text
        section_info = None
        requested_section = self.section_selector.detect_requested_section(query)
        if requested_section:
            section_text = self.section_selector.extract_section(raw_text, requested_section)
            if section_text:
                working_text = section_text
                section_info = {"requested": requested_section, "found": True}
            else:
                section_info = {"requested": requested_section, "found": False}

        raw_tokens = self.counter.count(working_text)

        text_for_compression = working_text
        protected_blocks = []

        if source_meta.get("math_extraction_used") or source_meta.get(
            "diagram_extraction_used"
        ):
            text_for_compression, protected_blocks = (
                self._inline_protected_blocks(working_text)
            )

        optimized = self.optimizer.optimize(
            text_for_compression,
            target_reduction=target_reduction,
            query=query,
        )

        context = optimized["text"]
        stages = dict(optimized["stages"])
        abstractive_used = False
        abstractive_error = None

        # Optional BART abstractive refinement (runs while protected blocks are
        # still placeholders so equations/diagrams are never rewritten).
        if use_abstractive:
            context, abstractive_used, abstractive_error = (
                abstractive_summarizer.summarize(
                    context,
                    target_reduction=target_reduction,
                )
            )
            if abstractive_used:
                stages["abstractive"] = context

        if protected_blocks:
            context, missing = self._restore_protected_blocks(
                context, protected_blocks
            )
            if missing:
                context = (
                    context.rstrip()
                    + "\n\n"
                    + "\n\n".join(missing)
                )
            stages["raw"] = working_text
            stages["final"] = context
        t_compressed = time.perf_counter()

        if query.strip():
            assembled = (
                "TASK: " + query.strip() + "\n"
                "CONTEXT: " + context
            )
        else:
            assembled = context

        optimized_tokens = self.counter.count(assembled)
        reduction = self.counter.reduction_rate(raw_tokens, optimized_tokens)
        stage_tokens = {
            name: self.counter.count(value)
            for name, value in stages.items()
        }
        t_assembled = time.perf_counter()

        # Evaluation computes ROUGE-1/2/L + cached BERTScore F1 only when asked.
        evaluation = None
        evaluation_ms = None
        if evaluate:
            t_eval_start = time.perf_counter()
            evaluation = evaluator.evaluate_optimization(
                working_text, context, reduction
            )
            evaluation_ms = round((time.perf_counter() - t_eval_start) * 1000, 1)

        t_end = time.perf_counter()
        compression_ms = (t_compressed - t_opt_start) * 1000
        assembly_ms = (t_assembled - t_compressed) * 1000
        total_ms = extraction_ms + ((t_end - t_opt_start) * 1000)

        digest = hashlib.sha1(
            (filename + str(datetime.now(timezone.utc).timestamp())).encode()
        ).hexdigest()[:12]

        # Diagram blocks always start with "```mermaid"; equation
        # blocks always start with "$$". Cheap discriminator, no need
        # to carry two separate lists through the restore machinery.
        diagrams_count = sum(
            1 for b in protected_blocks if b.startswith("```mermaid")
        )
        equations_count = len(protected_blocks) - diagrams_count

        strategy = {
            "negation_safe": True,
            "semantic_selection": True,
            "phrase_compaction": True,
            "near_duplicate_removal": True,
            "query_aware_ranking": optimized.get("query_aware", False),
            "grammar_preserving_light_mode": optimized.get("light_mode", False),
            "abstractive_model": abstractive_used,
            "handwriting_recognition": source_meta.get("source_type")
            == "handwritten",
            "ocr_fallback_used": source_meta.get("ocr_pages", 0) > 0,
            "equation_preservation": equations_count > 0,
            "diagram_preservation": diagrams_count > 0,
            "table_extraction": source_meta.get("tables_found", 0) > 0,
        }
        if abstractive_error:
            strategy["abstractive_error"] = abstractive_error

        return {
            "id": digest,
            "filename": filename,
            "source": source_meta,
            "section": section_info,
            "original_text": working_text,
            "optimized_text": context,
            "assembled_prompt": assembled,
            "evaluation": evaluation,
            "llm_response": None,
            "metrics": {
                "original_tokens": raw_tokens,
                "optimized_tokens": optimized_tokens,
                "token_reduction_rate": reduction,
                "original_sentence_count": optimized["original_sentence_count"],
                "optimized_sentence_count": optimized["optimized_sentence_count"],
                "duplicate_sentences_removed": optimized["duplicate_sentences_removed"],
                "equations_preserved": equations_count,
                "diagrams_preserved": diagrams_count,
                "stage_tokens": stage_tokens,
                "latency_ms": {
                    "extraction": round(extraction_ms, 1),
                    "compression": round(compression_ms, 1),
                    "assembly": round(assembly_ms, 1),
                    "evaluation": evaluation_ms,
                    "llm_inference": None,
                    "total": round(total_ms, 1),
                },
            },
            "strategy": strategy,
        }

    def sensitivity_analysis(
        self,
        filename,
        content,
        query="",
        targets=None,
        include_bertscore=False,
    ):
        """
        Sweep multiple compression targets on the same extracted document to
        characterize the TRR vs ROUGE/BERTScore quality tradeoff (Section 5.9.5).
        """
        if targets is None:
            targets = [0.2, 0.35, 0.5, 0.65, 0.8]

        raw_text, source_meta = self.extractor.extract(filename, content)

        working_text = raw_text
        section_info = None
        requested_section = self.section_selector.detect_requested_section(query)
        if requested_section:
            section_text = self.section_selector.extract_section(
                raw_text, requested_section
            )
            if section_text:
                working_text = section_text
                section_info = {"requested": requested_section, "found": True}
            else:
                section_info = {"requested": requested_section, "found": False}

        raw_tokens = self.counter.count(working_text)
        text_for_compression = working_text
        protected_blocks = []
        if source_meta.get("math_extraction_used") or source_meta.get(
            "diagram_extraction_used"
        ):
            text_for_compression, protected_blocks = (
                self._inline_protected_blocks(working_text)
            )

        points = []
        for target in targets:
            t0 = time.perf_counter()
            optimized = self.optimizer.optimize(
                text_for_compression,
                target_reduction=target,
                query=query,
            )
            context = optimized["text"]
            if protected_blocks:
                context, missing = self._restore_protected_blocks(
                    context, protected_blocks
                )
                if missing:
                    context = context.rstrip() + "\n\n" + "\n\n".join(missing)
            comp_ms = round((time.perf_counter() - t0) * 1000, 1)

            opt_tokens = self.counter.count(context)
            trr = self.counter.reduction_rate(raw_tokens, opt_tokens)
            ev = evaluator.evaluate_optimization(
                working_text,
                context,
                trr,
                include_bertscore=include_bertscore,
            )
            points.append(
                {
                    "target_reduction": round(float(target), 2),
                    "optimized_tokens": opt_tokens,
                    "token_reduction_rate": trr,
                    "rouge1_f1": ev["rouge1_f1"],
                    "rouge2_f1": ev["rouge2_f1"],
                    "rougeL_f1": ev["rougeL_f1"],
                    "bertscore_f1": ev["bertscore_f1"],
                    "compression_ms": comp_ms,
                }
            )

        return {
            "filename": filename,
            "source": source_meta,
            "section": section_info,
            "original_tokens": raw_tokens,
            "points": points,
        }

    @classmethod
    def _extract_equations(cls, text):
        """Compatibility helper used by tests and external callers."""
        equations = []
        kept = []
        for line in text.splitlines():
            match = cls._EQUATION_LINE_RE.match(line.strip())
            if match:
                equations.append(f"Equation: {match.group(1).strip()}")
            elif line.strip():
                kept.append(line.strip())
        return "\n".join(kept), equations

    @classmethod
    def _inline_protected_blocks(cls, text):
        """
        Replace every "Equation: <latex>" line AND every
        "[DIAGRAM_START]...[DIAGRAM_END]" block with a single-line
        placeholder token IN PLACE, so optimization sees a marker at
        each block's original position instead of losing it, and so
        the optimizer's line/sentence-based logic never sees (and
        can't corrupt) raw LaTeX or Mermaid syntax.

        Diagram blocks are extracted FIRST -- since they span multiple
        lines, extracting them before the line-by-line equation pass
        prevents any internal diagram line from being misread as an
        "Equation:" line.

        Returns (text_with_placeholders, blocks) where blocks[i] is
        the exact, fully-formatted string placeholder i stands in for
        -- "$$...$$" for equations, "```mermaid...```" for diagrams.
        """
        blocks = []

        def _diagram_sub(match):
            mermaid_content = match.group(1).strip()
            formatted = f"```mermaid\n{mermaid_content}\n```"
            idx = len(blocks)
            blocks.append(formatted)
            return f"\n{cls._PLACEHOLDER_PREFIX}{idx}{cls._PLACEHOLDER_SUFFIX}.\n"

        text = cls._DIAGRAM_BLOCK_RE.sub(_diagram_sub, text)

        out_lines = []
        for line in text.split("\n"):
            m = cls._EQUATION_LINE_RE.match(line.strip())
            if m:
                latex = m.group(1).strip()
                formatted = f"$${latex}$$"
                idx = len(blocks)
                blocks.append(formatted)
                out_lines.append(
                    f"\n{cls._PLACEHOLDER_PREFIX}{idx}{cls._PLACEHOLDER_SUFFIX}.\n"
                )
            else:
                out_lines.append(line)

        return "\n".join(out_lines), blocks

    @classmethod
    def _restore_protected_blocks(cls, text, blocks):
        """
        Swap placeholders back for their original (formatted) block
        strings. Tolerates whitespace the optimizer's tokenizer may
        have inserted between the placeholder's letter/digit segments.

        Returns (restored_text, missing) -- blocks whose placeholder
        wasn't found at all (the optimizer dropped that sentence
        entirely) get appended by the caller instead of silently lost.
        """
        found = set()

        def _sub(match):
            idx = int(match.group(1))
            found.add(idx)
            return f"\n\n{blocks[idx]}\n\n"

        restored = cls._PLACEHOLDER_RE.sub(_sub, text)
        restored = re.sub(r"[ \t]+\n", "\n", restored)
        restored = re.sub(r"\n[ \t]+", "\n", restored)
        restored = re.sub(r"\n{3,}", "\n\n", restored).strip()
        missing = [b for i, b in enumerate(blocks) if i not in found]
        return restored, missing