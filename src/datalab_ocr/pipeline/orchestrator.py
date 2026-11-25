"""Pipeline orchestration mirroring Datalab /api/v1/pipelines (convert -> segment -> extract)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datalab_ocr.config import Settings, get_settings
from datalab_ocr.pipeline.converter import ConvertProcessor
from datalab_ocr.pipeline.extractor import ExtractProcessor
from datalab_ocr.schema import (
    ConvertOptions,
    ExtractOptions,
    MarkerFinalResponse,
    PipelineDefinition,
    PipelineExecutionResponse,
    PipelineExecutionStepResponse,
    PipelineStep,
)

DEFAULT_INVOICE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string", "description": "Invoice ID or number"},
        "invoice_date": {"type": "string", "description": "Invoice issue date"},
        "due_date": {"type": "string", "description": "Payment due date"},
        "po_number": {"type": "string", "description": "Purchase order number"},
        "vendor_name": {"type": "string", "description": "Vendor or company name"},
        "bill_to": {"type": "string", "description": "Customer or billed organization name"},
        "subtotal": {"type": "number", "description": "Subtotal amount before tax"},
        "tax": {"type": "number", "description": "Sales tax amount"},
        "total_due": {"type": "number", "description": "Total amount due"},
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "Line item description"},
                    "quantity": {"type": "number", "description": "Quantity"},
                    "unit": {"type": "string", "description": "Unit of measure"},
                    "unit_price": {"type": "number", "description": "Price per unit"},
                    "amount": {"type": "number", "description": "Line total amount"},
                },
            },
        },
    },
    "required": ["invoice_number", "total_due"],
}


class PipelineOrchestrator:
    """Manages Datalab-compatible versioned pipelines and step-by-step checkpoint execution."""

    def __init__(
        self,
        settings: Settings | None = None,
        converter: ConvertProcessor | None = None,
        extractor: ExtractProcessor | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.converter = converter or ConvertProcessor(settings=self.settings)
        self.extractor = extractor or ExtractProcessor(settings=self.settings, converter=self.converter)
        self._pipelines: dict[str, PipelineDefinition] = {}
        self._executions: dict[str, PipelineExecutionResponse] = {}
        self._step_results: dict[tuple[str, int], MarkerFinalResponse] = {}
        self._seed_default_pipelines()

    def _seed_default_pipelines(self) -> None:
        """Seed pipeline pl_YiNs8T5rQaJ- ('tin's first pipeline') captured from Datalab Playground."""
        self._pipelines["pl_YiNs8T5rQaJ-"] = PipelineDefinition(
            id=165842,
            pipeline_id="pl_YiNs8T5rQaJ-",
            name="tin's first pipeline",
            steps=[
                PipelineStep(type="convert", settings={}),
                PipelineStep(
                    type="extract",
                    settings={
                        "extraction_mode": "accurate",
                        "citation_granularity": "phrase",
                        "page_schema": json.dumps(DEFAULT_INVOICE_SCHEMA),
                    },
                ),
            ],
            is_saved=True,
            archived=False,
            active_version=0,
        )

    def list_pipelines(self) -> list[PipelineDefinition]:
        return [p for p in self._pipelines.values() if not p.archived]

    def get_pipeline(self, pipeline_id: str) -> PipelineDefinition:
        if pipeline_id not in self._pipelines:
            raise KeyError(f"Pipeline not found: {pipeline_id}")
        return self._pipelines[pipeline_id]

    def create_pipeline(self, steps: list[PipelineStep], name: str | None = None) -> PipelineDefinition:
        pid = "pl_" + hashlib.sha256(f"{datetime.now(timezone.utc).isoformat()}:{len(self._pipelines)}".encode()).hexdigest()[:11]
        pl = PipelineDefinition(
            id=len(self._pipelines) + 1,
            pipeline_id=pid,
            name=name or "New Extract pipeline",
            steps=steps,
            is_saved=bool(name),
        )
        self._pipelines[pid] = pl
        return pl

    def update_pipeline(self, pipeline_id: str, steps: list[PipelineStep]) -> PipelineDefinition:
        pl = self.get_pipeline(pipeline_id)
        pl.steps = steps
        pl.updated = datetime.now(timezone.utc)
        pl.draft_differs = True
        return pl

    def save_pipeline(self, pipeline_id: str, name: str) -> PipelineDefinition:
        pl = self.get_pipeline(pipeline_id)
        pl.name = name
        pl.is_saved = True
        pl.draft_differs = False
        pl.updated = datetime.now(timezone.utc)
        return pl

    def run_pipeline(
        self,
        pipeline_id: str,
        file_path: str | Path,
        overrides: dict[str, dict[str, Any]] | None = None,
    ) -> PipelineExecutionResponse:
        """Execute all steps in a pipeline sequentially, forwarding checkpoints across steps."""
        pl = self.get_pipeline(pipeline_id)
        exec_id = "exec_" + hashlib.sha256(f"{pipeline_id}:{file_path}:{datetime.now(timezone.utc).isoformat()}".encode()).hexdigest()[:16]
        overrides = overrides or {}

        exec_steps: list[PipelineExecutionStepResponse] = []
        last_checkpoint_id: str | None = None
        last_convert_mode: str = "accurate"

        for idx, step in enumerate(pl.steps):
            started = datetime.now(timezone.utc)
            merged_settings = {**step.settings, **overrides.get(step.type, {})}

            if step.type == "convert":
                # If an extract step follows with balanced/accurate, Datalab defaults convert to accurate
                has_balanced_or_accurate_extract = any(
                    s.type == "extract"
                    and (overrides.get("extract", {}).get("extraction_mode") or s.settings.get("extraction_mode", "balanced"))
                    in ("balanced", "accurate")
                    for s in pl.steps[idx + 1 :]
                )
                default_mode = "accurate" if has_balanced_or_accurate_extract else "balanced"
                mode = merged_settings.get("mode") or merged_settings.get("output_mode") or default_mode
                last_convert_mode = mode
                conv_opts = ConvertOptions(
                    mode=mode,
                    output_format=merged_settings.get("output_format", "markdown,html,json,chunks"),
                    save_checkpoint=True,
                    merge_cross_page=bool(merged_settings.get("merge_cross_page", False)),
                    paginate=bool(merged_settings.get("paginate", False)),
                    word_bboxes=bool(merged_settings.get("word_bboxes", False)),
                    extras=str(merged_settings.get("extras", "")),
                    additional_config=merged_settings.get("additional_config", {}),
                )
                res, _ = self.converter.process(file_path, conv_opts)
                last_checkpoint_id = res.checkpoint_id
                self._step_results[(exec_id, idx)] = res
                exec_steps.append(
                    PipelineExecutionStepResponse(
                        step_index=idx,
                        step_type="convert",
                        status="completed",
                        lookup_key=f"{exec_id}:step:{idx}",
                        started_at=started,
                        finished_at=datetime.now(timezone.utc),
                        checkpoint_id=last_checkpoint_id,
                        checkpoint_reused=False,
                    )
                )

            elif step.type == "extract":
                schema_raw = merged_settings.get("page_schema") or DEFAULT_INVOICE_SCHEMA
                ext_opts = ExtractOptions(
                    page_schema=schema_raw,
                    mode=merged_settings.get("mode") or last_convert_mode,  # type: ignore[arg-type]
                    extraction_mode=merged_settings.get("extraction_mode", "balanced"),
                    citation_granularity=merged_settings.get("citation_granularity", "block"),
                    output_format=merged_settings.get("output_format", "markdown,html,json,chunks"),
                    checkpoint_id=last_checkpoint_id,
                )
                res = self.extractor.process(ext_opts, file_path=None if last_checkpoint_id else file_path)
                self._step_results[(exec_id, idx)] = res
                exec_steps.append(
                    PipelineExecutionStepResponse(
                        step_index=idx,
                        step_type="extract",
                        status="completed",
                        lookup_key=f"{exec_id}:step:{idx}",
                        started_at=started,
                        finished_at=datetime.now(timezone.utc),
                        checkpoint_id=last_checkpoint_id,
                        checkpoint_reused=bool(last_checkpoint_id),
                    )
                )

        execution = PipelineExecutionResponse(
            progress_percent=100,
            execution_id=exec_id,
            pipeline_id=pipeline_id,
            pipeline_version=pl.active_version,
            status="completed",
            steps=exec_steps,
            started_at=exec_steps[0].started_at if exec_steps else datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )
        self._executions[exec_id] = execution
        return execution

    def get_execution(self, execution_id: str) -> PipelineExecutionResponse:
        if execution_id not in self._executions:
            raise KeyError(f"Execution not found: {execution_id}")
        return self._executions[execution_id]

    def get_step_result(self, execution_id: str, step_index: int) -> MarkerFinalResponse:
        key = (execution_id, step_index)
        if key not in self._step_results:
            raise KeyError(f"Step result not found: {execution_id} step {step_index}")
        return self._step_results[key]
