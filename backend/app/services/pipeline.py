import re
import time
import hashlib
import threading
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
        self.counter = TokenCounter()
        self.optimizer = SemanticOptimizer(counter=self.counter)
        self.section_selector = SectionSelector()
        self._tokenizer_lock = threading.Lock()
        self._counters: dict[str, TokenCounter] = {self.counter.encoding_name: self.counter}
        self._optimizers: dict[str, SemanticOptimizer] = {self.counter.encoding_name: self.optimizer}

    def _get_counter_and_optimizer(
        self,
        tokenizer_name: str | None = None,
    ) -> tuple[TokenCounter, SemanticOptimizer]:
        if not tokenizer_name or not tokenizer_name.strip():
            return self.counter, self.optimizer
        key = tokenizer_name.strip().lower()
        with self._tokenizer_lock:
            if key in self._counters:
                return self._counters[key], self._optimizers[key]
            counter = TokenCounter(encoding_name=tokenizer_name)
            canonical = counter.encoding_name
            if canonical in self._counters:
                self._counters[key] = self._counters[canonical]
                self._optimizers[key] = self._optimizers[canonical]
                return self._counters[canonical], self._optimizers[canonical]
            opt = SemanticOptimizer(counter=counter)
            self._counters[canonical] = counter
            self._optimizers[canonical] = opt
            self._counters[key] = counter
            self._optimizers[key] = opt
            return counter, opt

    def process(
        self,
        filename,
        content,
        query="",
        target_reduction=0.45,
        evaluate=False,
        use_abstractive=False,
        max_tokens=None,
        reserved_tokens: int = 0,
        system_prompt: str = "",
        tokenizer_name: str | None = None,
        skip_math_ocr: bool = False,
    ):
        if reserved_tokens is not None and int(reserved_tokens) < 0:
            raise ValueError("reserved_tokens must be a non-negative integer.")
        t_start = time.perf_counter()
        raw_text, source_meta = self.extractor.extract(
            filename,
            content,
            skip_math_ocr=bool(skip_math_ocr),
        )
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
            max_tokens=max_tokens,
            reserved_tokens=int(reserved_tokens or 0),
            system_prompt=system_prompt or "",
            tokenizer_name=tokenizer_name,
        )

    def process_multi(
        self,
        files,
        query="",
        target_reduction=0.45,
        evaluate=False,
        use_abstractive=False,
        max_tokens=None,
        reserved_tokens: int = 0,
        system_prompt: str = "",
        tokenizer_name: str | None = None,
        skip_math_ocr: bool = False,
    ):
        """Extract multiple heterogeneous files, fuse into one context, and optimize."""
        if not files:
            raise ValueError("At least one file is required.")
        if reserved_tokens is not None and int(reserved_tokens) < 0:
            raise ValueError("reserved_tokens must be a non-negative integer.")
        if len(files) == 1:
            fname, content = files[0]
            return self.process(
                filename=fname,
                content=content,
                query=query,
                target_reduction=target_reduction,
                evaluate=evaluate,
                use_abstractive=use_abstractive,
                max_tokens=max_tokens,
                reserved_tokens=int(reserved_tokens or 0),
                system_prompt=system_prompt or "",
                tokenizer_name=tokenizer_name,
                skip_math_ocr=bool(skip_math_ocr),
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
            text, meta = self.extractor.extract(
                fname,
                content,
                skip_math_ocr=bool(skip_math_ocr),
            )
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
            max_tokens=max_tokens,
            reserved_tokens=int(reserved_tokens or 0),
            system_prompt=system_prompt or "",
            tokenizer_name=tokenizer_name,
        )

    @staticmethod
    def _assemble_prompt(context: str, query: str = "") -> str:
        cleaned_query = (query or "").strip()
        if cleaned_query:
            return f"TASK: {cleaned_query}\nCONTEXT: {context}"
        return context

    @classmethod
    def _restore_stage_text(cls, stage_text: str, protected_blocks: list[str]) -> str:
        if not protected_blocks:
            return stage_text
        restored, missing = cls._restore_protected_blocks(stage_text, protected_blocks)
        if missing:
            restored = restored.rstrip() + "\n\n" + "\n\n".join(missing)
        return restored

    def _trim_to_fit(
        self,
        placeholder_context: str,
        query: str,
        max_tokens: int,
        protected_blocks: list[str],
        ranked_optional: list[tuple[float, int, str]] | None,
        light_mode: bool,
        reserved_tokens: int = 0,
        counter: TokenCounter | None = None,
        optimizer: SemanticOptimizer | None = None,
    ) -> tuple[str, bool, bool, str | None]:
        """
        Enforce a hard `max_tokens` context-window budget on the complete
        assembled prompt (including any downstream reserved system-prompt tokens)
        without ever discarding or truncating protected blocks.

        Returns (restored_context, trimmed_to_fit, protected_exceeds, warning).
        """
        cnt = counter or self.counter
        opt = optimizer or self.optimizer
        reserved = max(0, int(reserved_tokens or 0))
        current_restored = self._restore_stage_text(placeholder_context, protected_blocks)
        if cnt.count(self._assemble_prompt(current_restored, query)) + reserved <= max_tokens:
            return current_restored, False, False, None

        overhead_tokens = cnt.count(self._assemble_prompt("", query)) + reserved
        protected_only = "\n\n".join(protected_blocks) if protected_blocks else ""
        if overhead_tokens >= max_tokens:
            warning = (
                f"Query, prompt wrappers, and reserved system tokens ({overhead_tokens} tokens) "
                f"exceed max_tokens ({max_tokens})."
            )
            if protected_blocks:
                warning += " All protected blocks were preserved intact."
            return protected_only, True, bool(protected_blocks), warning

        working_ph = placeholder_context

        # Pass A: If light mode skipped stopword pruning, try safe pruning first.
        if light_mode:
            pruned_ph = opt.restore_readability(
                opt.safe_stopword_reduction(working_ph)
            )
            pruned_restored = self._restore_stage_text(pruned_ph, protected_blocks)
            if cnt.count(self._assemble_prompt(pruned_restored, query)) + reserved <= max_tokens:
                return pruned_restored, True, False, None
            working_ph = pruned_ph

        # Build sentence list keeping protected placeholders strictly mandatory.
        sentences = opt.split_sentences(working_ph)
        score_map: dict[str, float] = {}
        if ranked_optional:
            for score, _, s in ranked_optional:
                score_map[s] = score
                score_map[opt.restore_readability(s)] = score
                reduced_s = opt.safe_stopword_reduction(s)
                score_map[reduced_s] = score
                score_map[opt.restore_readability(reduced_s)] = score

        mandatory_positions = {
            i for i, s in enumerate(sentences) if self._PLACEHOLDER_RE.search(s)
        }
        optional_positions = [
            i for i in range(len(sentences)) if i not in mandatory_positions
        ]
        q_info = opt.parse_query(query)
        fallback_rel = [0.0] * len(sentences)
        if any(sentences[i] not in score_map for i in optional_positions) and q_info["is_specific"]:
            fallback_rel = opt.compute_query_relevance(sentences, q_info)

        def _drop_key(i: int) -> tuple[float, int]:
            return (score_map.get(sentences[i], fallback_rel[i]), -i)

        # In general summarization mode, preserve one anchor body sentence per
        # non-front-matter section until all secondary/front-matter sentences
        # have been trimmed, preventing tight budgets from wiping out whole
        # chapters such as System Limitations or Evaluation Results.
        if not q_info["is_specific"] and len(optional_positions) > 1:
            from app.services.optimizer import _is_heading_sentence

            sec_ids, front_ids = opt._assign_sections(sentences)
            opt_set = set(optional_positions)
            best_body: dict[int, tuple[float, int]] = {}
            best_any: dict[int, tuple[float, int]] = {}
            for pos in optional_positions:
                sid = sec_ids[pos]
                if sid in front_ids:
                    continue
                if re.fullmatch(r"\[Page\s+\d+[^\]]*\]", sentences[pos].strip()):
                    continue
                sc = score_map.get(sentences[pos], fallback_rel[pos])
                if sid not in best_any or sc > best_any[sid][0]:
                    best_any[sid] = (sc, pos)
                if not _is_heading_sentence(sentences[pos]):
                    if sid not in best_body or sc > best_body[sid][0]:
                        best_body[sid] = (sc, pos)
            anchors = {
                best_body[sid][1] if sid in best_body else best_any[sid][1]
                for sid in best_any
            } & opt_set
            tier_secondary = sorted((p for p in optional_positions if p not in anchors), key=_drop_key)
            tier_anchors = sorted((p for p in optional_positions if p in anchors), key=_drop_key)
            optional_drop_order = tier_secondary + tier_anchors
        else:
            optional_drop_order = sorted(optional_positions, key=_drop_key)

        # Pass B: Drop lowest-priority optional sentences until the prompt fits.
        active = set(range(len(sentences)))
        for drop_idx in optional_drop_order:
            active.discard(drop_idx)
            kept = [sentences[i] for i in sorted(active)]
            cand_ph = opt._join_sentences(kept) if kept else ""
            cand_restored = self._restore_stage_text(cand_ph, protected_blocks)
            if cnt.count(self._assemble_prompt(cand_restored, query)) + reserved <= max_tokens:
                return cand_restored, True, False, None

        # Pass C: If protected blocks alone (+ wrappers + reservation) still overflow, keep all
        # protected blocks intact and report honestly.
        if protected_blocks:
            prot_restored = protected_only
            prot_total = cnt.count(self._assemble_prompt(prot_restored, query)) + reserved
            if prot_total > max_tokens:
                warning = (
                    f"Protected content and prompt overhead ({prot_total} tokens) exceed "
                    f"max_tokens ({max_tokens}); all protected blocks were preserved intact."
                )
                return prot_restored, True, True, warning

        # Otherwise trim the single highest-priority optional sentence at word
        # boundaries (never touching protected blocks).
        if optional_drop_order:
            best_idx = optional_drop_order[-1]
            best_words = sentences[best_idx].split()
            lo, hi = 0, len(best_words)
            best_restored = protected_only
            while lo <= hi:
                mid = (lo + hi) // 2
                snippet = (" ".join(best_words[:mid]).rstrip(" ,;:") + "…") if mid > 0 else ""
                kept = []
                for i in sorted(mandatory_positions | ({best_idx} if snippet else set())):
                    kept.append(snippet if i == best_idx else sentences[i])
                cand_ph = opt._join_sentences(kept) if kept else ""
                cand_restored = self._restore_stage_text(cand_ph, protected_blocks)
                if cnt.count(self._assemble_prompt(cand_restored, query)) + reserved <= max_tokens:
                    best_restored = cand_restored
                    lo = mid + 1
                else:
                    hi = mid - 1
            final_total = cnt.count(self._assemble_prompt(best_restored, query)) + reserved
            if final_total <= max_tokens:
                return best_restored, True, False, None

        final_restored = protected_only
        final_total = cnt.count(self._assemble_prompt(final_restored, query)) + reserved
        protected_exceeds = bool(protected_blocks and final_total > max_tokens)
        warning = (
            f"Unable to fit content within max_tokens ({max_tokens}); "
            f"effective total is {final_total} tokens."
        )
        return final_restored, True, protected_exceeds, warning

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
        max_tokens=None,
        reserved_tokens: int = 0,
        system_prompt: str = "",
        tokenizer_name: str | None = None,
    ):
        if reserved_tokens is not None and int(reserved_tokens) < 0:
            raise ValueError("reserved_tokens must be a non-negative integer.")
        counter, optimizer = self._get_counter_and_optimizer(tokenizer_name)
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

        raw_assembled = self._assemble_prompt(working_text, query)
        raw_tokens = counter.count(raw_assembled)
        raw_content_tokens = counter.count(working_text)
        wrapper_tokens = counter.count(self._assemble_prompt("", query))
        system_prompt_tokens = counter.count(system_prompt) if system_prompt else 0
        total_reserved = int(reserved_tokens or 0) + system_prompt_tokens
        overhead_tokens = wrapper_tokens + total_reserved
        available_context_tokens = (
            max(0, int(max_tokens) - overhead_tokens)
            if max_tokens is not None
            else None
        )

        text_for_compression = working_text
        protected_blocks = []

        if (
            source_meta.get("math_extraction_used")
            or source_meta.get("diagram_extraction_used")
            or source_meta.get("tables_found", 0) > 0
            or "Algorithm " in working_text
        ):
            text_for_compression, protected_blocks = (
                self._inline_protected_blocks(working_text)
            )

        optimized = optimizer.optimize(
            text_for_compression,
            target_reduction=target_reduction,
            query=query,
            protected_blocks=protected_blocks,
            max_context_tokens=available_context_tokens,
            raw_content_tokens=raw_content_tokens,
        )

        context = optimized["text"]
        stages = dict(optimized["stages"])
        budget_meta = optimized.get("budget_meta") or {}
        abstractive_used = False
        abstractive_error = None

        # Optional BART abstractive refinement receives grammatical source prose
        # (before stopword removal) with protected blocks still as placeholders.
        if use_abstractive:
            bart_source = optimizer.restore_readability(
                stages.get("semantic_selection", context)
            )
            bart_out, abstractive_used, abstractive_error = (
                abstractive_summarizer.summarize(
                    bart_source,
                    target_reduction=target_reduction,
                    query=query,
                )
            )
            if abstractive_used:
                context = bart_out
                stages["abstractive"] = context

        trimmed_to_fit = False
        trim_protected_exceeds = False
        trim_warning = None
        if max_tokens is not None:
            context, trimmed_to_fit, trim_protected_exceeds, trim_warning = (
                self._trim_to_fit(
                    placeholder_context=context,
                    query=query,
                    max_tokens=int(max_tokens),
                    protected_blocks=protected_blocks,
                    ranked_optional=optimized.get("ranked_optional"),
                    light_mode=bool(optimized.get("light_mode")),
                    reserved_tokens=total_reserved,
                    counter=counter,
                    optimizer=optimizer,
                )
            )
        elif protected_blocks:
            context = self._restore_stage_text(context, protected_blocks)
        t_compressed = time.perf_counter()

        assembled = self._assemble_prompt(context, query)
        actual_content_tokens = counter.count(context)
        optimized_tokens = counter.count(assembled)
        effective_total_tokens = optimized_tokens + total_reserved
        reduction = counter.reduction_rate(raw_tokens, optimized_tokens)

        requested_content_tokens = int(
            budget_meta.get("requested_content_tokens", actual_content_tokens)
        )
        protected_tokens = int(budget_meta.get("protected_tokens", 0))
        protected_exceeds = bool(
            budget_meta.get("protected_exceeds_budget", False)
            or trim_protected_exceeds
        )

        if max_tokens is not None:
            budget_achieved = effective_total_tokens <= int(max_tokens)
        else:
            budget_achieved = (
                (not protected_exceeds)
                and (actual_content_tokens <= requested_content_tokens)
            )

        budget_warning = trim_warning
        if not budget_warning and protected_exceeds:
            budget_warning = (
                f"Protected content ({protected_tokens} tokens) prevents reaching "
                f"requested budget ({requested_content_tokens} tokens); "
                f"all protected blocks were preserved intact."
            )
        elif not budget_warning and not budget_achieved:
            budget_warning = (
                f"Actual content ({actual_content_tokens} tokens) exceeded "
                f"requested target ({requested_content_tokens} tokens)."
            )

        budget_info = {
            "requested_max_tokens": int(max_tokens) if max_tokens is not None else None,
            "requested_content_tokens": requested_content_tokens,
            "available_context_tokens": available_context_tokens,
            "protected_tokens": protected_tokens,
            "overhead_tokens": overhead_tokens,
            "reserved_prompt_tokens": total_reserved,
            "actual_content_tokens": actual_content_tokens,
            "final_prompt_tokens": optimized_tokens,
            "effective_total_tokens": effective_total_tokens,
            "tokenizer": counter.encoding_name,
            "budget_achieved": budget_achieved,
            "protected_exceeds_budget": protected_exceeds,
            "trimmed_to_fit": trimmed_to_fit,
            "warning": budget_warning,
        }

        measured_stages = {"raw": raw_assembled}
        for name in (
            "normalized",
            "phrase_compaction",
            "deduplicated",
            "semantic_selection",
            "safe_word_reduction",
        ):
            if name in stages:
                stage_text = self._restore_stage_text(stages[name], protected_blocks)
                measured_stages[name] = self._assemble_prompt(stage_text, query)
        if abstractive_used and "abstractive" in stages:
            stage_text = self._restore_stage_text(stages["abstractive"], protected_blocks)
            measured_stages["abstractive"] = self._assemble_prompt(stage_text, query)
        measured_stages["final"] = assembled

        stage_tokens = {
            name: counter.count(value)
            for name, value in measured_stages.items()
        }
        t_assembled = time.perf_counter()

        # Pure-Python ROUGE-1/2/L runs in <20 ms so always populate it;
        # slow CPU BERTScore runs only when `evaluate=True`.
        evaluation = None
        evaluation_ms = None
        if working_text.strip():
            t_eval_start = time.perf_counter()
            evaluation = evaluator.evaluate_optimization(
                working_text,
                context,
                reduction,
                include_bertscore=bool(evaluate),
            )
            evaluation["factual_consistency"] = optimizer.validate_factual_consistency(
                working_text,
                context,
            )
            evaluation_ms = round((time.perf_counter() - t_eval_start) * 1000, 1)

        t_end = time.perf_counter()
        compression_ms = (t_compressed - t_opt_start) * 1000
        assembly_ms = (t_assembled - t_compressed) * 1000
        total_ms = extraction_ms + ((t_end - t_opt_start) * 1000)

        digest = hashlib.sha1(
            (filename + str(datetime.now(timezone.utc).timestamp())).encode()
        ).hexdigest()[:12]

        # Diagram blocks start with "```mermaid"; equation blocks start with "$$".
        # Algorithms and tables are also protected but must not inflate equation counts.
        diagrams_count = sum(
            1 for b in protected_blocks if b.startswith("```mermaid")
        )
        equations_count = sum(
            1 for b in protected_blocks if b.startswith("$$")
        )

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
                "budget": budget_info,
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
        skip_math_ocr: bool = False,
    ):
        """
        Sweep multiple compression targets on the same extracted document to
        characterize the TRR vs ROUGE/BERTScore quality tradeoff (Section 5.9.5).
        """
        if targets is None:
            targets = [0.2, 0.35, 0.5, 0.65, 0.8]

        raw_text, source_meta = self.extractor.extract(
            filename,
            content,
            skip_math_ocr=bool(skip_math_ocr),
        )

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

        raw_tokens = self.counter.count(self._assemble_prompt(working_text, query))
        raw_content_tokens = self.counter.count(working_text)
        text_for_compression = working_text
        protected_blocks = []
        if (
            source_meta.get("math_extraction_used")
            or source_meta.get("diagram_extraction_used")
            or source_meta.get("tables_found", 0) > 0
            or "Algorithm " in working_text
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
                protected_blocks=protected_blocks,
                raw_content_tokens=raw_content_tokens,
            )
            context = optimized["text"]
            if protected_blocks:
                context = self._restore_stage_text(context, protected_blocks)
            comp_ms = round((time.perf_counter() - t0) * 1000, 1)

            assembled_context = self._assemble_prompt(context, query)
            opt_tokens = self.counter.count(assembled_context)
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

        def _register_block(formatted: str) -> str:
            idx = len(blocks)
            blocks.append(formatted)
            return f"\n{cls._PLACEHOLDER_PREFIX}{idx}{cls._PLACEHOLDER_SUFFIX}.\n"

        def _diagram_sub(match):
            mermaid_content = match.group(1).strip()
            return _register_block(f"```mermaid\n{mermaid_content}\n```")

        text = cls._DIAGRAM_BLOCK_RE.sub(_diagram_sub, text)

        lines = text.split("\n")
        out_lines = []
        i = 0
        n = len(lines)
        while i < n:
            stripped = lines[i].strip()

            # Protect Markdown tables emitted as "[Table]\n| ... |"
            if stripped == "[Table]" and i + 1 < n and lines[i + 1].strip().startswith("|"):
                tbl_lines = [lines[i]]
                j = i + 1
                while j < n and lines[j].strip().startswith("|"):
                    tbl_lines.append(lines[j])
                    j += 1
                out_lines.append(_register_block("\n".join(tbl_lines).strip()))
                i = j
                continue

            # Protect pseudocode Algorithm blocks (Algorithm N ... Require/Ensure/numbered steps)
            if re.match(r"^Algorithm\s+\d+\b", stripped):
                algo_lines = [lines[i]]
                j = i + 1
                has_pseudocode = False
                while j < n:
                    nxt = lines[j].strip()
                    if not nxt:
                        break
                    is_kw = bool(
                        re.match(
                            r"^(?:Require:|Ensure:|\d+:\s|if\b|else\b|elif\b|for\b|while\b|end\b|return\b|Append\b|tokens\()",
                            nxt,
                        )
                    )
                    if is_kw or (has_pseudocode and ("←" in nxt or "▷" in nxt)):
                        if re.match(r"^(?:Require:|Ensure:|\d+:\s)", nxt):
                            has_pseudocode = True
                        algo_lines.append(lines[j])
                        j += 1
                        if re.match(r"^(?:\d+:\s*)?return\b", nxt):
                            break
                    elif has_pseudocode and len(algo_lines) <= 25 and not re.match(r"^(?:\[Page\s+\d+|\d+\.\d+\s|Chapter\s+\d+)", nxt):
                        # Wrapped continuation line of a Require/Ensure/step line
                        if len(nxt) <= 95:
                            algo_lines.append(lines[j])
                            j += 1
                        else:
                            break
                    else:
                        break
                if has_pseudocode and len(algo_lines) >= 2:
                    out_lines.append(_register_block("\n".join(algo_lines).strip()))
                    i = j
                    continue

            m = cls._EQUATION_LINE_RE.match(stripped)
            if m:
                latex = m.group(1).strip()
                out_lines.append(_register_block(f"$${latex}$$"))
                i += 1
                continue

            out_lines.append(lines[i])
            i += 1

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