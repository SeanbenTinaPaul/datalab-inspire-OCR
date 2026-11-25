"""Tests for PipelineOrchestrator (pl_YiNs8T5rQaJ-) and ForgeEvalsEngine."""

from __future__ import annotations

import json
from pathlib import Path

from datalab_ocr.config import Settings
from datalab_ocr.pipeline.evals import ForgeEvalsEngine
from datalab_ocr.pipeline.orchestrator import PipelineOrchestrator


def test_seeded_pipeline_pl_YiNs8T5rQaJ_end_to_end(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    orch = PipelineOrchestrator(settings=isolated_settings)
    pl = orch.get_pipeline("pl_YiNs8T5rQaJ-")
    assert pl.name == "tin's first pipeline"
    assert [s.type for s in pl.steps] == ["convert", "extract"]
    assert pl.steps[1].settings["extraction_mode"] == "accurate"
    assert pl.steps[1].settings["citation_granularity"] == "phrase"

    execution = orch.run_pipeline("pl_YiNs8T5rQaJ-", invoice_pdf)
    assert execution.status == "completed"
    assert execution.progress_percent == 100
    assert len(execution.steps) == 2
    assert execution.steps[0].checkpoint_id is not None
    assert execution.steps[1].checkpoint_reused is True

    step0 = orch.get_step_result(execution.execution_id, 0)
    step1 = orch.get_step_result(execution.execution_id, 1)
    assert step0.parse_quality_score == 5.0
    extracted = json.loads(step1.extraction_schema_json or "{}")
    assert extracted["invoice_number"] == "HP-2026-0418"
    assert extracted["invoice_number_citations"][0]["text"] == "HP-2026-0418"
    assert extracted["invoice_number_meta"]["verification"]["status"] == "PASS"


def test_forge_evals_compares_fast_balanced_accurate(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    orch = PipelineOrchestrator(settings=isolated_settings)
    engine = ForgeEvalsEngine(orchestrator=orch)
    ev = engine.run_eval("pl_YiNs8T5rQaJ-", [(1, invoice_pdf)])

    assert ev.status == "completed"
    assert ev.compared_step == "extract"
    assert [v.name for v in ev.variants] == ["Fast", "Balanced", "Accurate"]
    assert all(v.seconds_per_page is not None for v in ev.variants)

    diffs = engine.get_differences(ev.eval_id, 1)
    assert diffs.variant_names == ["Fast", "Balanced", "Accurate"]
    assert any(f.path == "invoice_number" for f in diffs.fields)
