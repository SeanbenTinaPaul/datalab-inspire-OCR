"""Forge Evals Engine: side-by-side variant comparison across fast, balanced, and accurate modes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from datalab_ocr.backends.pdf_text import extract_document_pages
from datalab_ocr.config import CONVERT_MODE_PROFILES, EXTRACTION_MODE_PROFILES
from datalab_ocr.pipeline.orchestrator import PipelineOrchestrator
from datalab_ocr.schema import (
    EvalDifference,
    EvalDifferencesResponse,
    EvalField,
    EvalResponse,
    EvalVariant,
    EvalVariantResult,
)


def _normalize_word(word: str) -> str:
    return re.sub(r"^[^\w$]+|[^\w%]+$", "", word.lower())


def _canonical_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return f"{float(val):.4f}".rstrip("0").rstrip(".")
    return re.sub(r"\s+", " ", str(val)).strip().lower()


class ForgeEvalsEngine:
    """Runs 2-4 mode variants on documents and adjudicates differences against PDF text layer or ground truth."""

    def __init__(self, orchestrator: PipelineOrchestrator | None = None) -> None:
        self.orchestrator = orchestrator or PipelineOrchestrator()
        self._evals: dict[int, EvalResponse] = {}

    def run_eval(
        self,
        pipeline_id: str,
        files: list[tuple[int, Path]],
        variants: list[EvalVariant] | None = None,
    ) -> EvalResponse:
        """Compare 2-4 mode variants on `files` and return an EvalResponse."""
        pl = self.orchestrator.get_pipeline(pipeline_id)
        has_extract = any(s.type == "extract" for s in pl.steps)

        if not variants:
            if has_extract:
                variants = [
                    EvalVariant(name="Fast", steps={"extract": {"extraction_mode": "fast"}, "convert": {"mode": "fast"}}),
                    EvalVariant(name="Balanced", steps={"extract": {"extraction_mode": "balanced"}, "convert": {"mode": "balanced"}}),
                    EvalVariant(name="Accurate", steps={"extract": {"extraction_mode": "accurate"}, "convert": {"mode": "accurate"}}),
                ]
            else:
                variants = [
                    EvalVariant(name="Fast", steps={"convert": {"mode": "fast"}}),
                    EvalVariant(name="Balanced", steps={"convert": {"mode": "balanced"}}),
                    EvalVariant(name="Accurate", steps={"convert": {"mode": "accurate"}}),
                ]

        variant_names = [v.name for v in variants]
        wins = [0] * len(variants)
        decided_total = 0
        undecided_total = 0
        timings: list[list[float]] = [[] for _ in variants]
        diffs_by_file: dict[int, EvalDifferencesResponse] = {}

        for file_id, file_path in files:
            # Run every variant
            step_outputs: list[Any] = []
            for v_idx, var in enumerate(variants):
                execution = self.orchestrator.run_pipeline(pipeline_id, file_path, overrides=var.steps)
                last_step_idx = len(execution.steps) - 1
                res = self.orchestrator.get_step_result(execution.execution_id, last_step_idx)
                step_outputs.append(res)
                spp = (res.runtime or 0.01) / max(1, res.page_count or 1)
                timings[v_idx].append(spp)

            pages, _ = extract_document_pages(file_path, dpi=144)
            text_layer_words = [
                {_normalize_word(w.text) for w in p.words if _normalize_word(w.text)}
                for p in pages
            ]

            differences: list[EvalDifference] = []
            eval_fields: list[EvalField] = []

            if has_extract:
                # Compare extracted fields across variants
                parsed_jsons = [
                    json.loads(res.extraction_schema_json or "{}") for res in step_outputs
                ]
                all_keys = sorted(
                    {
                        k
                        for d in parsed_jsons
                        for k in d
                        if not k.endswith("_citations") and not k.endswith("_meta") and not k.endswith("_score")
                    }
                )
                for key in all_keys:
                    vals = [d.get(key) for d in parsed_jsons]
                    eval_fields.append(EvalField(path=key, values=[str(v) for v in vals]))
                    canon_vals = [_canonical_value(v) for v in vals]
                    if len(set(canon_vals)) <= 1:
                        continue
                    # Judge using verification PASS metadata or text-layer presence
                    winner_idxs = []
                    for i, d in enumerate(parsed_jsons):
                        meta = d.get(f"{key}_meta") or {}
                        ver = meta.get("verification") or {}
                        if ver.get("status") == "PASS":
                            winner_idxs.append(i)
                    if not winner_idxs:
                        for i, cv in enumerate(canon_vals):
                            if cv and any(cv in " ".join(tl) for tl in text_layer_words):
                                winner_idxs.append(i)
                    if winner_idxs:
                        decided_total += 1
                        for wi in winner_idxs:
                            wins[wi] += 1
                        verdict = "decided"
                    else:
                        undecided_total += 1
                        verdict = "unclear"

                    differences.append(
                        EvalDifference(
                            page=0,
                            before=str(vals[0]),
                            after=str(vals[-1]),
                            readings=[str(v) for v in vals],
                            winners=winner_idxs,
                            verdict=verdict,
                            decided_by="pdf_text_layer" if text_layer_words else "vision_judge",
                            weight=1.0,
                            question=key,
                        )
                    )
            else:
                # Compare converted markdown word-by-word per page against text layer
                for p_idx, tl_set in enumerate(text_layer_words):
                    var_word_lists = [
                        re.findall(r"\b\w+\b", (res.markdown or "").lower())
                        for res in step_outputs
                    ]
                    var_sets = [set(wl) for wl in var_word_lists]
                    disagreed = sorted(
                        w for w in tl_set
                        if len({w in vs for vs in var_sets}) > 1
                    )
                    for w in disagreed[:40]:
                        winner_idxs = [i for i, vs in enumerate(var_sets) if w in vs]
                        if winner_idxs:
                            decided_total += 1
                            for wi in winner_idxs:
                                wins[wi] += 1
                            differences.append(
                                EvalDifference(
                                    page=p_idx,
                                    before="",
                                    after=w,
                                    readings=[w if i in winner_idxs else "(omitted)" for i in range(len(variants))],
                                    winners=winner_idxs,
                                    verdict="decided",
                                    decided_by="pdf_text_layer",
                                    weight=1.0,
                                )
                            )

            diffs_by_file[file_id] = EvalDifferencesResponse(
                file_id=file_id,
                variant_names=variant_names,
                differences=differences,
                fields=eval_fields,
            )

        variant_results: list[EvalVariantResult] = []
        for idx, var in enumerate(variants):
            conv_mode = var.steps.get("convert", {}).get("mode", "balanced")
            ext_mode = var.steps.get("extract", {}).get("extraction_mode")
            rate = CONVERT_MODE_PROFILES.get(conv_mode, CONVERT_MODE_PROFILES["balanced"]).rate_per_1k_cents
            if ext_mode and ext_mode in EXTRACTION_MODE_PROFILES:
                rate += EXTRACTION_MODE_PROFILES[ext_mode].rate_per_1k_cents
            share = round(wins[idx] / decided_total, 3) if decided_total > 0 else 1.0
            avg_spp = round(sum(timings[idx]) / max(1, len(timings[idx])), 4)
            variant_results.append(
                EvalVariantResult(
                    name=var.name,
                    steps=var.steps,
                    status="completed",
                    share=share,
                    won=wins[idx],
                    decided=decided_total,
                    undecided=undecided_total,
                    documents_compared=len(files),
                    documents_total=len(files),
                    convert_settings=var.steps.get("convert", {}),
                    extract_settings=var.steps.get("extract", {}),
                    rate_per_1000_pages_cents=rate,
                    seconds_per_page=avg_spp,
                )
            )

        best_var = max(variant_results, key=lambda v: (v.share or 0.0, -(v.rate_per_1000_pages_cents or 0.0)))
        eval_id = len(self._evals) + 1
        resp = EvalResponse(
            eval_id=eval_id,
            pipeline_id=pipeline_id,
            pipeline_name=pl.name,
            pipeline_version=pl.active_version,
            compared_step="extract" if has_extract else "convert",
            file_ids=[fid for fid, _ in files],
            status="completed",
            variants=variant_results,
            differences_by_file=diffs_by_file,
            recommendation=f"{best_var.name} reads these documents best (share={best_var.share}).",
        )
        self._evals[eval_id] = resp
        return resp

    def get_eval(self, eval_id: int) -> EvalResponse:
        if eval_id not in self._evals:
            raise KeyError(f"Eval not found: {eval_id}")
        return self._evals[eval_id]

    def get_differences(self, eval_id: int, file_id: int) -> EvalDifferencesResponse:
        ev = self.get_eval(eval_id)
        if file_id not in ev.differences_by_file:
            raise KeyError(f"File {file_id} not found in Eval {eval_id}")
        return ev.differences_by_file[file_id]
