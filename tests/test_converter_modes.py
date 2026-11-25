"""Tests for ConvertProcessor across lite, fast, balanced, and accurate modes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from datalab_ocr.backends.base import OCRBackend
from datalab_ocr.backends.pdf_text import extract_document_pages, judge_text_layer_quality
from datalab_ocr.backends.vlm_service import VLMService
from datalab_ocr.config import Settings
from datalab_ocr.pipeline.converter import ConvertProcessor
from datalab_ocr.schema import ConvertOptions, ParsedBlock


class _StubVLMService(VLMService):
    """Test double simulating external VLM OCR & table rewrite calls."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings=settings)
        self.ocr_page_calls = 0
        self.rewrite_table_calls = 0

    def active_provider_name(self) -> str:
        return "stub-vlm"

    def ocr_page(self, image: Image.Image, page_index: int, exact_transcription: bool = False) -> list[ParsedBlock]:
        self.ocr_page_calls += 1
        return [
            ParsedBlock(
                id=f"/page/{page_index}/Text/0",
                block_type="Text",
                html="<p>SCANNED DOCUMENT - NO TEXT LAYER Invoice no.: SCN-9901</p>",
                page=page_index,
                polygon=[[0.0, 0.0], [float(image.width), 0.0], [float(image.width), float(image.height)], [0.0, float(image.height)]],
                bbox=[0.0, 0.0, float(image.width), float(image.height)],
                plain_text="SCANNED DOCUMENT - NO TEXT LAYER Invoice no.: SCN-9901",
            )
        ]

    def rewrite_table_html(self, crop: Image.Image, current_html: str) -> str:
        self.rewrite_table_calls += 1
        return current_html


def test_lite_mode_rejects_addons_and_checkpoints() -> None:
    with pytest.raises(ValueError, match="Lite mode does not support"):
        ConvertOptions(mode="lite", word_bboxes=True)
    with pytest.raises(ValueError, match="Lite mode does not support"):
        ConvertOptions(mode="lite", save_checkpoint=True)
    with pytest.raises(ValueError, match="Lite mode does not support"):
        ConvertOptions(mode="lite", extras="table_cell_bboxes")


def test_invoice_conversion_balanced_and_accurate_structure(
    isolated_settings: Settings, invoice_pdf: Path
) -> None:
    conv = ConvertProcessor(settings=isolated_settings)
    opts = ConvertOptions(
        mode="balanced",
        output_format="markdown,html,json,chunks",
        save_checkpoint=True,
        word_bboxes=True,
        add_block_ids=True,
        extras="table_cell_bboxes",
    )
    res, _ = conv.process(invoice_pdf, opts)

    assert res.success is True
    assert res.status == "complete"
    assert res.page_count == 1
    assert res.parse_quality_score is not None and res.parse_quality_score >= 4.5
    assert res.checkpoint_id is not None and res.checkpoint_id.startswith("checkpoint_")

    # Verify Markdown contains table & invoice fields, and strips <span data-bbox>
    assert res.markdown is not None
    assert "Harbor & Pine Field Services, LLC" in res.markdown
    assert "HP-2026-0418" in res.markdown
    assert "<span data-bbox" not in res.markdown
    assert "\\$6,823.41" in res.markdown

    # Verify HTML emits word_bboxes spans and block IDs
    assert res.html is not None
    assert "data-bbox=" in res.html
    assert "data-confidence=" in res.html
    assert "data-block-id=" in res.html

    # Verify Chunks and JSON tree blocks
    assert res.chunks is not None
    blocks = res.chunks["blocks"]
    assert any(b["block_type"] == "Table" and "colspan" in b["html"] for b in blocks)
    assert any(b["id"].startswith("/page/0/") for b in blocks)
    assert res.json_data is not None
    assert res.json_data["children"][0]["block_type"] == "Page"


def test_multipage_header_footer_and_cross_page_table_merge(
    isolated_settings: Settings, multipage_table_pdf: Path
) -> None:
    conv = ConvertProcessor(settings=isolated_settings)

    # Default hides PageHeader/PageFooter from markdown/html while keeping them in chunks
    res_no_merge, _ = conv.process(
        multipage_table_pdf,
        ConvertOptions(mode="balanced", output_format="markdown,chunks", merge_cross_page=False),
    )
    assert res_no_merge.page_count == 2
    assert "Quarterly Audit Report" not in (res_no_merge.markdown or "")
    assert "Page 1 of 2" not in (res_no_merge.markdown or "")
    chunk_types = {b["block_type"] for b in res_no_merge.chunks["blocks"]}  # type: ignore[index]
    assert "PageHeader" in chunk_types
    assert "PageFooter" in chunk_types

    # merge_cross_page merges continuation table and keeps headers/footers when requested
    res_merged, _ = conv.process(
        multipage_table_pdf,
        ConvertOptions(
            mode="accurate",
            output_format="markdown,html,chunks",
            merge_cross_page=True,
            additional_config={"keep_pageheader_in_output": True, "keep_pagefooter_in_output": True},
        ),
    )
    assert "Quarterly Audit Report" in (res_merged.markdown or "")
    assert 'data-merged-pages="0,1"' in (res_merged.html or "")
    merged_tables = [b for b in res_merged.chunks["blocks"] if b["block_type"] == "Table"]  # type: ignore[index]
    assert len(merged_tables) == 1
    assert "North Basin" in merged_tables[0]["html"]
    assert "West Valley" in merged_tables[0]["html"]


def test_scanned_and_garbled_pages_trigger_vlm_routing(
    isolated_settings: Settings, scanned_pdf: Path, garbled_pdf: Path
) -> None:
    stub = _StubVLMService(isolated_settings)
    conv = ConvertProcessor(settings=isolated_settings, vlm_service=stub)

    # Lite mode never calls VLM even on scanned PDF
    conv.process(scanned_pdf, ConvertOptions(mode="lite"))
    assert stub.ocr_page_calls == 0

    # Balanced mode routes scanned PDF to VLM
    res_scan, _ = conv.process(scanned_pdf, ConvertOptions(mode="balanced", output_format="markdown,chunks"))
    assert stub.ocr_page_calls == 1
    assert "SCN-9901" in (res_scan.markdown or "")

    # Garbled PDF text quality < 0.80 triggers VLM in balanced mode
    pages_g, _ = extract_document_pages(garbled_pdf, dpi=144)
    assert judge_text_layer_quality(pages_g[0].words, pages_g[0].image, pages_g[0].raw_text) < 0.80
    conv.process(garbled_pdf, ConvertOptions(mode="balanced"))
    assert stub.ocr_page_calls == 2
