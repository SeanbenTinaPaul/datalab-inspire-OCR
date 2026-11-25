"""Tests for ExtractProcessor across fast, balanced, and accurate modes + phrase citations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from datalab_ocr.backends.vlm_service import VLMService
from datalab_ocr.config import Settings
from datalab_ocr.pipeline.converter import ConvertProcessor
from datalab_ocr.pipeline.extractor import ExtractProcessor, count_schema_scalar_fields
from datalab_ocr.pipeline.orchestrator import DEFAULT_INVOICE_SCHEMA
from datalab_ocr.schema import ConvertOptions, ExtractOptions


def test_fast_mode_confidence_scores_and_block_citations(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    ext = ExtractProcessor(settings=isolated_settings)
    res = ext.process(
        ExtractOptions(
            page_schema=DEFAULT_INVOICE_SCHEMA,
            extraction_mode="fast",
            citation_granularity="block",
        ),
        file_path=invoice_pdf,
    )
    assert res.extraction_mode == "fast"
    assert res.extraction_scoring_status == "complete"
    assert res.extraction_score_average is not None and res.extraction_score_average >= 4.0

    data = json.loads(res.extraction_schema_json or "{}")
    assert data["invoice_number"] == "HP-2026-0418"
    assert isinstance(data["invoice_number_citations"], list)
    assert data["invoice_number_citations"][0].startswith("/page/0/")
    assert 1 <= data["invoice_number_score"]["score"] <= 5
    assert "invoice_number_meta" not in data


def test_balanced_and_accurate_phrase_citations_and_verification_meta(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    ext = ExtractProcessor(settings=isolated_settings)
    res = ext.process(
        ExtractOptions(
            page_schema=DEFAULT_INVOICE_SCHEMA,
            extraction_mode="accurate",
            mode="accurate",
            citation_granularity="phrase",
            save_checkpoint=True,
        ),
        file_path=invoice_pdf,
    )
    assert res.extraction_mode == "accurate"
    assert res.extraction_score_average is None  # Mutual exclusivity with balanced/accurate _meta
    assert res.checkpoint_id is not None

    data = json.loads(res.extraction_schema_json or "{}")
    assert data["invoice_number"] == "HP-2026-0418"
    assert data["vendor_name"] == "Harbor & Pine Field Services, LLC"
    assert data["bill_to"] == "Lakeside Water District"
    assert data["subtotal"] == 6303.38
    assert data["tax"] == 520.03
    assert data["total_due"] == 6823.41
    assert len(data["line_items"]) == 6
    assert data["line_items"][0]["quantity"] == 12

    # Verify phrase-level citation structure & pixel bounding box
    inv_cits = data["invoice_number_citations"]
    assert isinstance(inv_cits, list) and len(inv_cits) >= 1
    c0 = inv_cits[0]
    assert c0["block"].startswith("/page/0/")
    assert c0["page"] == 0
    assert c0["text"] == "HP-2026-0418"
    assert c0["score"] == 1.0
    assert isinstance(c0["offset"], int) and c0["length"] == len("HP-2026-0418")
    assert len(c0["bbox"]) == 4 and c0["bbox"][2] > c0["bbox"][0]

    # Currency formatting variant ($6,823.41 -> 6823.41) still gets score == 1.0
    total_cit = data["total_due_citations"][0]
    assert total_cit["score"] == 1.0
    assert "$6,823.41" in total_cit["text"]

    # Independent verification _meta
    meta = data["invoice_number_meta"]
    assert meta["extraction_status"] == "EXTRACTED"
    assert meta["verification"]["status"] == "PASS"
    assert data["line_items_meta"]["verification"]["status"] == "PASS"


def test_checkpoint_reuse_skips_reparsing(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    conv = ConvertProcessor(settings=isolated_settings)
    conv_res, _ = conv.process(
        invoice_pdf,
        ConvertOptions(mode="balanced", output_format="markdown,chunks", save_checkpoint=True),
    )
    assert conv_res.checkpoint_id is not None

    ext = ExtractProcessor(settings=isolated_settings, converter=conv)
    ext_res = ext.process(
        ExtractOptions(
            page_schema={"type": "object", "properties": {"po_number": {"type": "string"}}},
            checkpoint_id=conv_res.checkpoint_id,
            extraction_mode="balanced",
            citation_granularity="phrase",
        ),
        file_path=None,
    )
    data = json.loads(ext_res.extraction_schema_json or "{}")
    assert data["po_number"] == "LWD-PO-7731"
    assert data["po_number_meta"]["verification"]["status"] == "PASS"


def test_accurate_mode_triggers_repair_pass_on_verification_failure(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    """Verify Accurate mode automatically repairs FAIL_FIX values on second pass."""

    class _FlawedThenFixedVLM(VLMService):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings=settings)
            self.extract_calls = 0

        def extract_structured(
            self,
            document_context: str,
            page_schema: dict[str, Any],
            page_images: list[Image.Image] | None = None,
            repair_feedback: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            self.extract_calls += 1
            base = super().extract_structured(document_context, page_schema, page_images, repair_feedback)
            if self.extract_calls == 1 and "invoice_number" in base:
                base["invoice_number"] = "WRONG-9999"
            return base

        def verify_extraction(
            self,
            document_context: str,
            page_schema: dict[str, Any],
            extracted_payload: dict[str, Any],
            page_images: list[Image.Image] | None = None,
            check_completeness: bool = False,
        ) -> dict[str, Any]:
            res = super().verify_extraction(document_context, page_schema, extracted_payload, page_images, check_completeness)
            if extracted_payload.get("invoice_number") == "WRONG-9999":
                res["invoice_number"] = {
                    "status": "FAIL_FIX",
                    "feedback": "Document shows HP-2026-0418, not WRONG-9999.",
                }
            return res

    vlm = _FlawedThenFixedVLM(isolated_settings)
    ext = ExtractProcessor(settings=isolated_settings, vlm_service=vlm)
    res = ext.process(
        ExtractOptions(
            page_schema={"type": "object", "properties": {"invoice_number": {"type": "string"}}},
            extraction_mode="accurate",
            citation_granularity="phrase",
        ),
        file_path=invoice_pdf,
    )
    assert vlm.extract_calls == 2
    data = json.loads(res.extraction_schema_json or "{}")
    assert data["invoice_number"] == "HP-2026-0418"
    assert data["invoice_number_meta"]["verification"]["status"] == "PASS"


def test_schema_750_field_limit_enforcement(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    huge_props = {f"field_{i}": {"type": "string"} for i in range(751)}
    schema = {"type": "object", "properties": huge_props}
    assert count_schema_scalar_fields(schema) == 751
    ext = ExtractProcessor(settings=isolated_settings)
    try:
        ext.process(ExtractOptions(page_schema=schema), file_path=invoice_pdf)
        assert False, "Expected ValueError for >750 fields"
    except ValueError as exc:
        assert "750" in str(exc)


def test_local_backend_placeholders_no_cloud_api(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    """Verify cloud API keys are removed and local inference placeholders stay safe by default."""
    assert hasattr(isolated_settings, "gemini_api_key") is False
    assert hasattr(isolated_settings, "openai_api_key") is False

    default_vlm = VLMService(isolated_settings)
    assert default_vlm.active_provider_name() == "deterministic-local"

    for backend in ("hf-local", "ollama", "llama-cpp"):
        cfg = Settings(
            cache_dir=isolated_settings.cache_dir,
            local_backend=backend,  # type: ignore[arg-type]
            enable_live_local_inference=False,
        )
        vlm = VLMService(cfg)
        assert vlm.active_provider_name() == "deterministic-local"
        info = vlm.configured_backend_info()
        assert info["selected_local_backend"] == backend
        assert info["active_runtime_backend"] == "deterministic-local"
        assert info["enable_live_local_inference"] is False

        ext = ExtractProcessor(settings=cfg, vlm_service=vlm)
        res = ext.process(
            ExtractOptions(page_schema={"type": "object", "properties": {"invoice_number": {"type": "string"}}}),
            file_path=invoice_pdf,
        )
        assert (res.metadata or {}).get("backend") == "deterministic-local"
        assert (res.metadata or {}).get("local_inference_config", {}).get("selected_local_backend") == backend
