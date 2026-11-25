"""Integration tests for FastAPI endpoints mirroring Datalab REST API & Playground."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from datalab_ocr.api.server import create_app
from datalab_ocr.config import Settings


def test_api_health_convert_extract_and_pipeline_endpoints(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    app = create_app(settings=isolated_settings)
    client = TestClient(app)

    # 1. Health
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok"}

    # 2. Convert + poll + checkpoint reuse
    with invoice_pdf.open("rb") as f:
        r_conv = client.post(
            "/api/v1/convert",
            files={"file": ("sample.pdf", f, "application/pdf")},
            data={
                "mode": "balanced",
                "output_format": "markdown,html,json,chunks",
                "save_checkpoint": "true",
            },
        )
    assert r_conv.status_code == 200
    check_url = r_conv.json()["request_check_url"]

    conv_final = client.get(check_url).json()
    assert conv_final["status"] == "complete"
    assert conv_final["success"] is True
    checkpoint_id = conv_final["checkpoint_id"]
    assert checkpoint_id is not None

    # 3. Extract using checkpoint_id in accurate + phrase mode
    schema = {
        "type": "object",
        "properties": {
            "invoice_number": {"type": "string"},
            "total_due": {"type": "number"},
        },
    }
    r_ext = client.post(
        "/api/v1/extract",
        data={
            "checkpoint_id": checkpoint_id,
            "page_schema": json.dumps(schema),
            "extraction_mode": "accurate",
            "citation_granularity": "phrase",
        },
    )
    assert r_ext.status_code == 200
    assert r_ext.json()["checkpoint_reused"] is True
    ext_final = client.get(r_ext.json()["request_check_url"]).json()
    extracted = json.loads(ext_final["extraction_schema_json"])
    assert extracted["invoice_number"] == "HP-2026-0418"
    assert extracted["invoice_number_citations"][0]["score"] == 1.0
    assert extracted["invoice_number_meta"]["verification"]["status"] == "PASS"

    # 4. Run seeded pipeline pl_YiNs8T5rQaJ- via REST API
    r_run = client.post(
        "/api/v1/pipelines/pl_YiNs8T5rQaJ-/run",
        data={"sample_slug": "sample-invoice"},
    )
    assert r_run.status_code == 200
    exec_id = r_run.json()["execution_id"]
    r_step = client.get(f"/api/v1/pipelines/executions/{exec_id}/steps/1/result")
    assert r_step.status_code == 200
    step_data = json.loads(r_step.json()["extraction_schema_json"])
    assert step_data["total_due"] == 6823.41

    # 5. Playground HTML UI
    r_ui = client.get("/app/playground/pipeline/pl_YiNs8T5rQaJ-/extract")
    assert r_ui.status_code == 200
    assert "pl_YiNs8T5rQaJ-" in r_ui.text
