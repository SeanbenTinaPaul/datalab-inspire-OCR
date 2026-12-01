"""End-to-end 2-Phase Dual-GPU & Colab A100 OCR Orchestrator."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from chem_rag_builder.chem_miner import extract_cas_candidates
from dual_gpu_ocr.backends import (
    OCRBackendRunner,
    RealGPUOCRBackendRunner,
    RepairCandidateOutcome,
    ReverifyOutcome,
    resolve_llama_server_bin,
)
from dual_gpu_ocr.chandra_parser import (
    ChandraBlock,
    apply_repairs_to_blocks,
    assemble_document_html,
    assemble_document_markdown,
    is_blank_page,
    parse_chandra_layout_html,
    render_page_html,
    render_page_markdown,
    render_page_with_crops_markdown,
)
from dual_gpu_ocr.config import (
    ModelInventory,
    PipelineConfig,
    ProfileName,
    discover_models,
    load_pipeline_config,
)
from dual_gpu_ocr.pdf_render import RenderedPage, crop_block_image, render_pdf_pages
from dual_gpu_ocr.triage import (
    FlaggedBlockRecord,
    OptionalOCRErrorDetector,
    append_ledger_records,
    triage_page,
)
from rag_correction_plug.plug_api import GroundedCorrectionPlugin
from rag_correction_plug.runtime import RAGSettings, load_settings


class PipelineRunResult(BaseModel):
    """Summary returned by `DualGPUOrchestrator.run()`."""

    source_file: str
    doc_name: str
    output_dir: Path
    markdown_path: Path
    html_path: Path
    with_crops_markdown_path: Path
    json_path: Path
    perf_summary_path: Path
    audit_ledger_path: Path
    total_pages_processed: int
    flagged_blocks_count: int
    auto_verified_count: int
    require_human_review_count: int
    elapsed_seconds: float
    perf_summary: dict[str, Any] = Field(default_factory=dict)


class DualGPUOrchestrator:
    """Orchestrates Phase 1 Dual-OCR + CPU Triage, clean GPU swap, Phase 2 A/B repair & closed-loop re-verify."""

    def __init__(
        self,
        *,
        pipeline_config: PipelineConfig | None = None,
        rag_settings: RAGSettings | None = None,
        inventory: ModelInventory | None = None,
        backend: OCRBackendRunner | None = None,
        rag_plugin: GroundedCorrectionPlugin | None = None,
        llama_server_bin: Path | None = None,
        profile: ProfileName = "colab-a100",
    ) -> None:
        self.config = pipeline_config or load_pipeline_config()
        self.rag_settings = rag_settings or load_settings()
        self.profile = profile
        self.inventory = inventory or discover_models(None, self.config, profile=profile)
        self.llama_server_bin = llama_server_bin or resolve_llama_server_bin()
        self.backend: OCRBackendRunner = backend or RealGPUOCRBackendRunner(
            self.llama_server_bin, profile=profile
        )
        self._rag_plugin = rag_plugin

    def _get_rag_plugin(self) -> GroundedCorrectionPlugin:
        if self._rag_plugin is None:
            # Override ONNX dirs if discovered in Drive/local inventory
            if self.inventory.onnx_bge_m3_dir:
                self.rag_settings.onnx_bge_m3_dir = self.inventory.onnx_bge_m3_dir
            if self.inventory.onnx_reranker_dir:
                self.rag_settings.onnx_reranker_dir = self.inventory.onnx_reranker_dir
            self._rag_plugin = GroundedCorrectionPlugin(settings=self.rag_settings)
        return self._rag_plugin

    def run(
        self,
        pdf_path: str | Path,
        *,
        output_dir: str | Path | None = None,
        dpi: int | None = None,
        page_range: str | None = None,
        ab_test: bool | None = None,
        skip_phase2: bool = False,
    ) -> PipelineRunResult:
        t_start = time.perf_counter()
        src_pdf = Path(pdf_path).resolve()
        if not src_pdf.exists():
            raise FileNotFoundError(f"Input PDF not found: {src_pdf}")

        doc_stem = src_pdf.stem
        out_cfg = self.config.output_format
        out_root = Path(output_dir or out_cfg.output_dir).resolve()
        crops_dir = out_root / "crops"
        work_dir = out_root / "_work"
        pages_dir = work_dir / "pages"
        logs_dir = out_root / "logs"
        out_root.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        md_path = out_root / out_cfg.artifacts.markdown.format(doc_stem=doc_stem)
        html_path = out_root / out_cfg.artifacts.html.format(doc_stem=doc_stem)
        with_crops_path = out_root / out_cfg.artifacts.with_crops_markdown.format(doc_stem=doc_stem)
        json_path = out_root / out_cfg.artifacts.json_artifact.format(doc_stem=doc_stem)
        perf_path = out_root / f"{doc_stem}_perf_summary.json"
        ledger_path = out_root / "phase1_audit_ledger.jsonl"
        if ledger_path.exists():
            ledger_path.unlink()

        render_dpi = dpi or self.config.phase1.pdf_render.default_dpi
        use_ab = self.config.phase2.gpu0_repair_server.ab_test_enabled if ab_test is None else ab_test
        rules = out_cfg.markdown_html_rules

        # Stage 0: Render PDF pages once on CPU (0 VRAM)
        t_r0 = time.perf_counter()
        rendered_pages: list[RenderedPage] = render_pdf_pages(
            src_pdf, pages_dir, dpi=render_dpi, page_range=page_range
        )
        render_s = round(time.perf_counter() - t_r0, 3)

        # Stage 1A: Phase-1 Model 1 (Chandra-OCR-2, sole layout authority, isolated OS process)
        t_m1_0 = time.perf_counter()
        m1_results = self.backend.run_phase1_model1(
            rendered_pages, self.inventory, self.config, work_dir, logs_dir
        )
        m1_s = round(time.perf_counter() - t_m1_0, 3)
        m1_by_page = {r.page_num: r for r in m1_results}

        # Stage 1B: Phase-1 Model 2 (Blind Typhoon OCR V2 2B)
        t_m2_0 = time.perf_counter()
        m2_results = self.backend.run_phase1_model2(
            rendered_pages, self.inventory, self.config, work_dir, logs_dir
        )
        m2_s = round(time.perf_counter() - t_m2_0, 3)
        m2_by_page = {r.page_num: r for r in m2_results}

        # Stage 1C: CPU Alignment & Deterministic Triage (0 VRAM)
        t_tri0 = time.perf_counter()
        rag_plugin = self._get_rag_plugin()
        err_detector = OptionalOCRErrorDetector(self.inventory.ocr_error_detector)

        page_blocks_map: dict[int, list[ChandraBlock]] = {}
        page_blank_map: dict[int, bool] = {}
        all_flagged: list[FlaggedBlockRecord] = []
        triage_issue_totals: dict[str, int] = {}
        incremental_md_parts: list[tuple[int, str, bool]] = []
        incremental_html_parts: list[tuple[int, str, bool]] = []

        for page in rendered_pages:
            pnum = page.page_num
            m1 = m1_by_page.get(pnum)
            m2 = m2_by_page.get(pnum)
            blocks = parse_chandra_layout_html(
                m1.raw_html if m1 else "",
                page_num=pnum,
                page_width=page.width,
                page_height=page.height,
                bbox_scale=rules.bbox_scale,
            )
            blank = is_blank_page(blocks)
            page_blocks_map[pnum] = blocks
            page_blank_map[pnum] = blank

            # Incremental Phase-1 write for crash recovery
            p_md = render_page_markdown(
                blocks,
                keep_header_footer=rules.keep_header_footer,
                sanitize_mug=rules.sanitize_latex_mug,
            )
            p_html = render_page_html(blocks, keep_header_footer=rules.keep_header_footer)
            incremental_md_parts.append((pnum, p_md, blank))
            incremental_html_parts.append((pnum, p_html, blank))
            if rules.incremental_phase1_write:
                md_path.write_text(assemble_document_markdown(incremental_md_parts, out_cfg), encoding="utf-8")
                html_path.write_text(assemble_document_html(incremental_html_parts, out_cfg), encoding="utf-8")

            tri = triage_page(
                page_num=pnum,
                blocks=blocks,
                model2_plain_text=m2.plain_text if m2 else "",
                config=self.config.phase1.cpu_triage,
                rag_plugin=rag_plugin,
                error_detector=err_detector,
                keep_header_footer=rules.keep_header_footer,
            )
            all_flagged.extend(tri.flagged_blocks)
            for k, v in tri.issue_counts.items():
                triage_issue_totals[k] = triage_issue_totals.get(k, 0) + v

            append_ledger_records(
                ledger_path,
                [
                    {
                        "page_num": pnum,
                        "model1_block_count": len(blocks),
                        "model2_plain_chars": len(m2.plain_text) if m2 else 0,
                        "model2_truncated": m2.recovered_truncated if m2 else False,
                        "model2_loop": m2.repetition_loop_detected if m2 else False,
                        "flagged_count": len(tri.flagged_blocks),
                        "flagged_blocks": [f.model_dump() for f in tri.flagged_blocks],
                    }
                ],
            )
        triage_s = round(time.perf_counter() - t_tri0, 3)

        # Stage 2: Selective Hybrid-RAG + Multimodal A/B Repair + Closed-Loop Re-Verification
        t_p2_0 = time.perf_counter()
        repair_tasks: list[dict[str, Any]] = []
        grounded_blocks_out: list[dict[str, Any]] = []
        page_img_cache: dict[int, Image.Image] = {}
        flag_counter_per_page: dict[int, int] = {}

        if not skip_phase2 and all_flagged:
            for fl in all_flagged:
                pnum = fl.page_num
                flag_counter_per_page[pnum] = flag_counter_per_page.get(pnum, 0) + 1
                f_idx = flag_counter_per_page[pnum]
                if pnum not in page_img_cache:
                    page_obj = next(p for p in rendered_pages if p.page_num == pnum)
                    page_img_cache[pnum] = Image.open(page_obj.image_path).convert("RGB")

                pad_px = out_cfg.visual_cropping.flagged_crop_pad_px
                crop_img = crop_block_image(
                    page_img_cache[pnum],
                    fl.bbox_norm,
                    pad_px=pad_px,
                    bbox_scale=rules.bbox_scale,
                )
                crop_name = f"{doc_stem}_p{pnum:02d}_flag{f_idx:02d}_{fl.preprocess_mode}.png"
                crop_path = crops_dir / crop_name
                crop_img.save(crop_path, format="PNG")

                ocr_block_dict = {
                    "id": fl.block_id,
                    "block_type": fl.category,
                    "html": fl.raw_html,
                    "text": fl.raw_text,
                }
                grounded_req = rag_plugin.build_grounded_correction_request(ocr_block_dict)
                grounded_blocks_out.append(
                    {
                        "page_num": pnum,
                        "block_id": fl.block_id,
                        "issues": fl.issues,
                        "crop_path": f"crops/{crop_name}",
                        "grounding_payload": grounded_req.get("grounding_payload", {}),
                    }
                )
                repair_tasks.append(
                    {
                        "page_num": pnum,
                        "block_idx": fl.block_idx,
                        "block_id": fl.block_id,
                        "category": fl.category,
                        "crop_path": crop_path,
                        "crop_rel": f"crops/{crop_name}",
                        "raw_text": fl.raw_text,
                        "raw_html": fl.raw_html,
                        "model2_aligned_text": fl.model2_aligned_text,
                        "issues": fl.issues,
                        "details": fl.details,
                        "grounded_request": grounded_req,
                    }
                )

        candidate_specs: list[tuple[str, Path, Path]] = []
        if not skip_phase2 and repair_tasks:
            if self.inventory.gemma4_gguf and self.inventory.gemma4_mmproj:
                candidate_specs.append(
                    ("gemma4_26b_a4b_qat", self.inventory.gemma4_gguf, self.inventory.gemma4_mmproj)
                )
            if (use_ab or not candidate_specs) and self.inventory.qwen36_gguf and self.inventory.qwen36_mmproj:
                candidate_specs.append(
                    ("qwen36_35b_a3b", self.inventory.qwen36_gguf, self.inventory.qwen36_mmproj)
                )

        cand_outcomes: dict[str, list[RepairCandidateOutcome]] = {}
        cand_timings: dict[str, float] = {}
        for cname, mpath, mmpath in candidate_specs:
            tc0 = time.perf_counter()
            cand_outcomes[cname] = self.backend.run_phase2_candidate(
                cname, mpath, mmpath, repair_tasks, self.config, logs_dir
            )
            cand_timings[cname] = round(time.perf_counter() - tc0, 3)

        # Select primary repaired candidate per block & run closed-loop re-verification
        reverify_tasks: list[dict[str, Any]] = []
        nominated: list[tuple[str, RepairCandidateOutcome | None]] = []
        for idx, task in enumerate(repair_tasks):
            best_name = "none"
            best_out: RepairCandidateOutcome | None = None
            for cname, _, _ in candidate_specs:
                out_item = cand_outcomes[cname][idx]
                if out_item.parse_ok and out_item.corrected_text.strip():
                    if best_out is None:
                        best_name, best_out = cname, out_item
                    elif best_out.requires_human_review and not out_item.requires_human_review:
                        best_name, best_out = cname, out_item
                elif best_out is None:
                    best_name, best_out = cname, out_item
            nominated.append((best_name, best_out))
            reverify_tasks.append(
                {
                    **task,
                    "repaired_text": best_out.corrected_text if best_out else task["raw_text"],
                }
            )

        t_rev0 = time.perf_counter()
        reverify_outcomes: list[ReverifyOutcome] = (
            self.backend.run_closed_loop_reverify(
                reverify_tasks, self.inventory, self.config, work_dir, logs_dir
            )
            if (not skip_phase2 and reverify_tasks and self.config.phase2.gpu1_closed_loop_reverify.enabled)
            else []
        )
        reverify_s = round(time.perf_counter() - t_rev0, 3)

        repair_results_out: list[dict[str, Any]] = []
        accepted_repairs_by_page: dict[int, dict[str, str]] = {}
        auto_verified_count = 0
        require_review_count = 0

        for idx, task in enumerate(repair_tasks):
            sel_name, sel_out = nominated[idx]
            rev_out = reverify_outcomes[idx] if idx < len(reverify_outcomes) else None
            repaired_txt = sel_out.corrected_text.strip() if sel_out else ""

            # Deterministic CAS mod-10 gate on repaired output
            cas_bad = [c for c in extract_cas_candidates(repaired_txt) if not c.is_valid]
            can_auto_pass = bool(
                sel_out
                and sel_out.parse_ok
                and repaired_txt
                and not sel_out.requires_human_review
                and sel_out.confidence_flag in ("HIGH", "MEDIUM")
                and not cas_bad
                and (rev_out is None or rev_out.verdict == "PASS")
            )
            review_status = "AUTO_VERIFIED" if can_auto_pass else "REQUIRE_HUMAN_REVIEW"
            if can_auto_pass:
                auto_verified_count += 1
                if task["block_idx"] >= 0:
                    accepted_repairs_by_page.setdefault(task["page_num"], {})[task["block_id"]] = repaired_txt
            else:
                require_review_count += 1

            ab_payload = {
                cname: cand_outcomes[cname][idx].model_dump()
                for cname, _, _ in candidate_specs
            }
            repair_results_out.append(
                {
                    "page_num": task["page_num"],
                    "block_idx": task["block_idx"],
                    "block_id": task["block_id"],
                    "crop_path": task["crop_rel"],
                    "issues": task["issues"],
                    "selected_candidate": sel_name,
                    "accepted_text": repaired_txt if can_auto_pass else "",
                    "review_status": review_status,
                    "requires_human_review": not can_auto_pass,
                    "cas_validation_ok": len(cas_bad) == 0,
                    "closed_loop_reverify": rev_out.model_dump() if rev_out else None,
                    "candidates": ab_payload,
                }
            )

        # If Phase 2 was skipped or had no candidates, flagged blocks count toward human review
        if skip_phase2 or not candidate_specs:
            require_review_count += len(all_flagged) - len(repair_results_out)
        phase2_s = round(time.perf_counter() - t_p2_0, 3)

        # Post-Phase-2 Write-Back into final .md, .html, and _with_crops.md
        if rules.apply_phase2_repairs_to_final_outputs:
            for pnum, rep_map in accepted_repairs_by_page.items():
                if pnum in page_blocks_map:
                    apply_repairs_to_blocks(page_blocks_map[pnum], rep_map)

        final_md_pages: list[tuple[int, str, bool]] = []
        final_html_pages: list[tuple[int, str, bool]] = []
        final_crops_pages: list[tuple[int, str, bool]] = []
        visual_crop_paths: list[str] = []

        for page in rendered_pages:
            pnum = page.page_num
            blocks = page_blocks_map[pnum]
            blank = page_blank_map[pnum]
            final_md_pages.append(
                (
                    pnum,
                    render_page_markdown(
                        blocks,
                        keep_header_footer=rules.keep_header_footer,
                        sanitize_mug=rules.sanitize_latex_mug,
                    ),
                    blank,
                )
            )
            final_html_pages.append(
                (pnum, render_page_html(blocks, keep_header_footer=rules.keep_header_footer), blank)
            )
            if pnum not in page_img_cache:
                page_img_cache[pnum] = Image.open(page.image_path).convert("RGB")
            crops_md, saved = render_page_with_crops_markdown(
                blocks,
                page_num=pnum,
                page_image=page_img_cache[pnum],
                doc_stem=doc_stem,
                crops_dir=crops_dir,
                cfg=out_cfg,
            )
            final_crops_pages.append((pnum, crops_md, blank))
            visual_crop_paths.extend(f"crops/{p.name}" for p in saved)

        for img_obj in page_img_cache.values():
            img_obj.close()

        md_path.write_text(assemble_document_markdown(final_md_pages, out_cfg), encoding="utf-8")
        html_path.write_text(assemble_document_html(final_html_pages, out_cfg), encoding="utf-8")
        with_crops_path.write_text(assemble_document_markdown(final_crops_pages, out_cfg), encoding="utf-8")

        elapsed_total = round(time.perf_counter() - t_start, 3)

        # Build canonical {doc_stem}.json (12 required top-level keys)
        pages_json: list[dict[str, Any]] = []
        flagged_by_page: dict[int, list[dict[str, Any]]] = {}
        for fl in all_flagged:
            flagged_by_page.setdefault(fl.page_num, []).append(
                {
                    "page_num": fl.page_num,
                    "block_idx": fl.block_idx,
                    "category": fl.category,
                    "bbox_norm": fl.bbox_norm,
                    "raw_text": fl.raw_text,
                    "raw_html": fl.raw_html,
                    "min_prob": fl.min_prob,
                    "issues": fl.issues,
                    "details": fl.details,
                    "preprocess_mode": fl.preprocess_mode,
                }
            )

        for page in rendered_pages:
            pnum = page.page_num
            blocks = page_blocks_map[pnum]
            pages_json.append(
                {
                    "page_num": pnum,
                    "width": page.width,
                    "height": page.height,
                    "is_blank": page_blank_map[pnum],
                    "blocks": [
                        {
                            "block_idx": b.block_idx,
                            "block_id": b.block_id,
                            "category": b.category,
                            "bbox_norm": b.bbox_norm,
                            "bbox_px": b.bbox_px,
                            "html": b.html,
                            "text": b.text,
                            "min_prob": b.min_prob,
                            "mean_prob": b.mean_prob,
                            "min_logprob": b.min_logprob,
                        }
                        for b in blocks
                    ],
                    "flagged_regions": flagged_by_page.get(pnum, []),
                }
            )

        phase2_active = bool(not skip_phase2 and candidate_specs and repair_results_out)
        review_status_doc = "AUTO_VERIFIED" if require_review_count == 0 else "REQUIRE_HUMAN_REVIEW"
        doc_json = {
            "source_file": str(src_pdf),
            "doc_name": src_pdf.name,
            "pipeline_profile": self.profile,
            "dpi": render_dpi,
            "total_pages_processed": len(rendered_pages),
            "phase2_vlm_active": phase2_active,
            "elapsed_seconds": elapsed_total,
            "outputs": {
                "markdown": md_path.name,
                "html": html_path.name,
                "with_crops_markdown": with_crops_path.name,
                "json": json_path.name,
                "crops": visual_crop_paths,
                "audit_ledger": ledger_path.name,
            },
            "pages": pages_json,
            "repair_results": repair_results_out,
            "grounded_blocks": grounded_blocks_out,
            "review_summary": {
                "status": review_status_doc,
                "total_flagged": len(all_flagged),
                "AUTO_VERIFIED": auto_verified_count,
                "REQUIRE_HUMAN_REVIEW": require_review_count,
                "issue_counts": triage_issue_totals,
            },
        }
        json_path.write_text(json.dumps(doc_json, ensure_ascii=False, indent=2), encoding="utf-8")

        # Build performance & A/B evaluation summary
        ab_summary: dict[str, Any] = {}
        for cname, _, _ in candidate_specs:
            outs = cand_outcomes[cname]
            n_tot = len(outs)
            n_ok = sum(1 for o in outs if o.parse_ok)
            n_high = sum(1 for o in outs if o.confidence_flag == "HIGH")
            n_med = sum(1 for o in outs if o.confidence_flag == "MEDIUM")
            n_rev = sum(1 for o in outs if o.requires_human_review)
            ab_summary[cname] = {
                "total_blocks": n_tot,
                "total_elapsed_s": cand_timings.get(cname, 0.0),
                "sec_per_block": round(cand_timings.get(cname, 0.0) / max(1, n_tot), 3),
                "json_parse_ok": n_ok,
                "confidence_high": n_high,
                "confidence_medium": n_med,
                "requires_human_review": n_rev,
            }
        if len(candidate_specs) >= 2:
            c0, c1 = candidate_specs[0][0], candidate_specs[1][0]
            agree = sum(
                1
                for a, b in zip(cand_outcomes[c0], cand_outcomes[c1])
                if re.sub(r"\s+", " ", a.corrected_text.strip())
                == re.sub(r"\s+", " ", b.corrected_text.strip())
            )
            ab_summary["agreement_rate"] = round(agree / max(1, len(repair_tasks)), 4)

        perf_summary = {
            "profile": self.profile,
            "doc_name": src_pdf.name,
            "pages": len(rendered_pages),
            "dpi": render_dpi,
            "timings_seconds": {
                "pdf_render_cpu": render_s,
                "phase1_model1_chandra": m1_s,
                "phase1_model2_typhoon": m2_s,
                "phase1_cpu_triage": triage_s,
                "phase2_total": phase2_s,
                "phase2_reverify": reverify_s,
                "total_elapsed": elapsed_total,
            },
            "peak_vram_gib": {
                "phase1_model1_chandra": max((r.peak_vram_gib for r in m1_results), default=0.0),
                "phase1_model2_typhoon": max((r.peak_vram_gib for r in m2_results), default=0.0),
                **{
                    f"phase2_{cname}": max((o.peak_vram_gib for o in outs), default=0.0)
                    for cname, outs in cand_outcomes.items()
                },
            },
            "phase1_stats": {
                "chandra_total_blocks": sum(len(v) for v in page_blocks_map.values()),
                "typhoon_truncated_recoveries": sum(1 for r in m2_results if r.recovered_truncated),
                "typhoon_repetition_loops": sum(1 for r in m2_results if r.repetition_loop_detected),
            },
            "triage_stats": {
                "total_flagged_blocks": len(all_flagged),
                "issue_counts": triage_issue_totals,
            },
            "phase2_ab_summary": ab_summary,
            "review_summary": doc_json["review_summary"],
            "inventory": self.inventory.summary_dict(),
        }
        perf_path.write_text(json.dumps(perf_summary, ensure_ascii=False, indent=2), encoding="utf-8")

        return PipelineRunResult(
            source_file=str(src_pdf),
            doc_name=src_pdf.name,
            output_dir=out_root,
            markdown_path=md_path,
            html_path=html_path,
            with_crops_markdown_path=with_crops_path,
            json_path=json_path,
            perf_summary_path=perf_path,
            audit_ledger_path=ledger_path,
            total_pages_processed=len(rendered_pages),
            flagged_blocks_count=len(all_flagged),
            auto_verified_count=auto_verified_count,
            require_human_review_count=require_review_count,
            elapsed_seconds=elapsed_total,
            perf_summary=perf_summary,
        )
