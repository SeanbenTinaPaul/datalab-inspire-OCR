"""Unit and end-to-end mock tests for `dual_gpu_ocr`."""

from __future__ import annotations

import json
import shutil
import socket
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from dual_gpu_ocr.backends import (
    Model1PageResult,
    Model2PageResult,
    RepairCandidateOutcome,
    ReverifyOutcome,
    _pick_free_loopback_port,
)
from dual_gpu_ocr.checkpoint import (
    PHASE1_M1_FILE,
    CheckpointStore,
    phase2_candidate_filename,
    read_jsonl_tolerant,
    repair_task_key,
)
from dual_gpu_ocr.chandra_parser import (
    apply_repairs_to_blocks,
    assemble_document_html,
    assemble_document_markdown,
    parse_chandra_layout_html,
    render_page_html,
    render_page_markdown,
    render_page_with_crops_markdown,
)
from dual_gpu_ocr.config import ModelInventory, PipelineConfig, discover_models, load_pipeline_config
from dual_gpu_ocr.orchestrator import DualGPUOrchestrator
from dual_gpu_ocr.pdf_render import RenderedPage, parse_page_range, upscale_min_long
from dual_gpu_ocr.triage import check_table_arithmetic, triage_page
from dual_gpu_ocr.typhoon_parser import (
    detect_repeat_token,
    parse_typhoon_elements,
    typhoon_elements_to_plain_text,
)
from rag_correction_plug.plug_api import GroundedCorrectionPlugin
from rag_correction_plug.runtime import RAGSettings


def _touch(path: Path, text: str = "stub") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_discover_models_drive_tree(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _touch(root / "datalab-to-chandra-ocr-2" / "config.json", "{}")
    _touch(root / "datalab-to-chandra-ocr-2" / "model.safetensors", "w")

    _touch(root / "typhoon-ocr2-2b-GGUF" / "typhoon-ocr2-2b-f16.gguf")
    _touch(root / "typhoon-ocr2-2b-GGUF" / "typhoon-ocr2-2b-Q8_0.gguf")
    _touch(root / "typhoon-ocr2-2b-GGUF" / "mmproj-typhoon-ocr2-2b-f16.gguf")
    _touch(root / "typhoon-ocr2-2b-eagle3" / "model.safetensors", "draft")

    _touch(root / "P220-ThaiOCR-9B-GGUF" / "P220-ThaiOCR-9B-Q8_0.gguf")
    _touch(root / "P220-ThaiOCR-9B-GGUF" / "mmproj-P220-ThaiOCR-9B-F16.gguf")

    _touch(root / "gemma-4-26B-A4B-it-qat-GGUF" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    _touch(root / "gemma-4-26B-A4B-it-qat-GGUF" / "mtp-gemma-4-26B-A4B-it.gguf")
    _touch(root / "gemma-4-26B-A4B-it-qat-GGUF" / "mmproj-F16.gguf")
    _touch(root / "gemma-4-26B-A4B-it-qat-GGUF" / "mmproj-BF16.gguf")

    _touch(root / "Qwen3.6-35B-A3B-GGUF" / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    _touch(root / "Qwen3.6-35B-A3B-GGUF" / "mmproj-F16.gguf")

    _touch(root / "ocr_error_detection" / "config.json", "{}")
    _touch(root / "BAAI-bge-m3" / "onnx" / "model.onnx")

    cfg = load_pipeline_config()
    inv_rig2 = discover_models(root, cfg, profile="rig2")
    assert inv_rig2.chandra_ocr_2 is not None and inv_rig2.chandra_ocr_2.name == "datalab-to-chandra-ocr-2"
    assert inv_rig2.typhoon_ocr2_gguf is not None and inv_rig2.typhoon_ocr2_gguf.name == "typhoon-ocr2-2b-f16.gguf"
    assert inv_rig2.typhoon_ocr2_mmproj is not None and "mmproj" in inv_rig2.typhoon_ocr2_mmproj.name
    assert inv_rig2.p220_gguf is not None and inv_rig2.p220_mmproj is not None
    assert inv_rig2.gemma4_gguf is not None and "mtp" not in inv_rig2.gemma4_gguf.name
    assert inv_rig2.gemma4_mmproj is not None and inv_rig2.gemma4_mmproj.name == "mmproj-F16.gguf"
    assert inv_rig2.qwen36_gguf is not None and inv_rig2.qwen36_mmproj is not None
    assert inv_rig2.ocr_error_detector is not None
    assert inv_rig2.onnx_bge_m3_dir is not None


def test_pdf_helpers_and_upscale() -> None:
    assert parse_page_range("1-3, 5, 10-8", 12) == [1, 2, 3, 5, 8, 9, 10]
    small = Image.new("RGB", (600, 800), "white")
    up = upscale_min_long(small, min_long=1600)
    assert max(up.size) == 1600
    assert up.size == (1200, 1600)


def test_chandra_parser_all_formats_and_side_by_side_crops(tmp_path: Path) -> None:
    cfg = load_pipeline_config().output_format
    raw_html = """
    <div data-bbox="50 20 950 60" data-label="Page-Header"><p>Header Secret</p></div>
    <div data-bbox="50 80 950 140" data-label="Section-Header"><h1>1. Specification</h1></div>
    <div data-bbox="50 150 950 210" data-label="Text"><p>Limit is 5 \\mug/kg.</p></div>
    <div data-bbox="50 220 950 280" data-label="Equation-Block"><math display="block">C = 10 \\mug/L</math></div>
    <div data-bbox="50 300 450 550" data-label="Figure"><img alt="Chart A"/></div>
    <div data-bbox="520 320 920 560" data-label="Diagram"><img alt="Diagram B"/></div>
    <div data-bbox="50 600 950 800" data-label="Table"><table><tr><th>Item</th><th>Total</th></tr><tr><td>A</td><td>100</td></tr></table></div>
    """
    blocks = parse_chandra_layout_html(raw_html, page_num=1, page_width=1000, page_height=1000)
    assert len(blocks) == 7

    md = render_page_markdown(blocks, keep_header_footer=False, sanitize_mug=True)
    assert "Header Secret" not in md
    assert "## 1. Specification" in md
    assert "5 µg/kg" in md
    assert r"\mu\text{g}/L" in md
    assert "<table>" in md
    assert '<div data-bbox="50 300 450 550" data-label="Figure">' in md

    html_page = render_page_html(blocks, keep_header_footer=False)
    assert 'data-label="Section-Header"' in html_page
    assert "Page-Header" not in html_page

    page_img = Image.new("RGB", (1000, 1000), "white")
    draw = ImageDraw.Draw(page_img)
    draw.rectangle((50, 300, 450, 550), outline="black")
    draw.rectangle((520, 320, 920, 560), outline="blue")

    crops_dir = tmp_path / "crops"
    with_crops, saved = render_page_with_crops_markdown(
        blocks,
        page_num=1,
        page_image=page_img,
        doc_stem="sample",
        crops_dir=crops_dir,
        cfg=cfg,
    )
    assert len(saved) == 2
    assert all(p.exists() for p in saved)
    # Contiguous figures within y_tolerance=65 are placed in a 2-col HTML grid table
    assert '<td style="width: 50%' in with_crops
    assert "<figure><img src=" in with_crops

    doc_md = assemble_document_markdown([(1, md, False), (2, "Page 2", False)], cfg)
    assert doc_md.startswith("<!-- page 1 -->\n")
    assert "\n\n---\n\n<!-- page 2 -->\n" in doc_md

    doc_html = assemble_document_html([(1, html_page, False), (2, "", True)], cfg)
    assert "<!-- page 2 -->" not in doc_html

    patched = apply_repairs_to_blocks(blocks, {"/page/0/Text/2": "<p>Limit is 0.5 µg/kg.</p>"})
    assert patched == 1
    assert "0.5 µg/kg" in blocks[2].text


def test_typhoon_parser_truncation_and_loop_guard() -> None:
    good = '```json\n[{"bbox": [0, 0, 100, 50], "category": "header", "text": "H"}, {"bbox": [0, 60, 100, 200], "category": "text", "text": "ราคา 171.20 บาท"}]\n```'
    els, trunc = parse_typhoon_elements(good)
    assert not trunc and len(els) == 2
    plain = typhoon_elements_to_plain_text(els, keep_header_footer=False)
    assert plain == "ราคา 171.20 บาท"

    broken = '```json\n[{"bbox": [0, 0, 100, 50], "category": "text", "text": "บรรทัดแรก"}, {"bbox": [0, 60, 100, 100], "category": "text", "text": "กำลังวน'
    els_rec, trunc_rec = parse_typhoon_elements(broken)
    assert trunc_rec and len(els_rec) == 1
    assert els_rec[0]["text"] == "บรรทัดแรก"

    assert detect_repeat_token("abc " + ("วนซ้ำซ้ำ" * 10)) is True
    assert detect_repeat_token("Normal Thai document text.") is False


def test_cpu_triage_catches_all_error_modes(tmp_path: Path) -> None:
    rag_settings = RAGSettings.for_workspace(tmp_path)
    rag_plugin = GroundedCorrectionPlugin(settings=rag_settings)
    cfg = PipelineConfig().phase1.cpu_triage

    # 1. Numeric diff (177.20 vs 171.20)
    # 2. Thai diacritic diff (ไม้ vs ไม่)
    # 3. Invalid CAS mod 10 even when M1 == M2 (75-05-9 instead of 75-05-8)
    # 4. Table math mismatch (10 * 500 != 5500, and total sum 5500 != 9000)
    # 5. RAG fuzzy anomaly (Acetonitr1le vs Acetonitrile)
    # 6. Extra long span in Model 2 -> ITEMS_MISSING
    raw_html = """
    <div data-bbox="50 50 950 120" data-label="Text"><p>ราคากลาง 177.20 บาท และไม้ต้องยื่นซอง</p></div>
    <div data-bbox="50 130 950 200" data-label="Text"><p>Acetonitr1le CAS 75-05-9 HPLC grade</p></div>
    <div data-bbox="50 220 950 500" data-label="Table">
      <table>
        <tr><th>รายการ</th><th>จำนวน</th><th>ราคาต่อหน่วย</th><th>รวมเงิน</th></tr>
        <tr><td>A</td><td>10</td><td>500</td><td>5500</td></tr>
        <tr><td>B</td><td>2</td><td>100</td><td>200</td></tr>
        <tr><td colspan="3">รวมทั้งสิ้น</td><td>9000</td></tr>
      </table>
    </div>
    """
    blocks = parse_chandra_layout_html(raw_html, page_num=1, page_width=1000, page_height=1000)
    m2_plain = (
        "ราคากลาง 171.20 บาท และไม่ต้องยื่นซอง\n"
        "Acetonitr1le CAS 75-05-9 HPLC grade\n"
        "รายการ จำนวน ราคาต่อหน่วย รวมเงิน\n"
        "A 10 500 5500 B 2 100 200 รวมทั้งสิ้น 9000\n"
        "หมายเหตุสำคัญ: ผู้ยื่นข้อเสนอต้องส่งแคตตาล็อกฉบับจริงพร้อมรับรองสำเนาถูกต้องภายในวันเสนอราคา"
    )

    math_errs = check_table_arithmetic(blocks[2].html)
    assert len(math_errs) == 2

    res = triage_page(
        page_num=1,
        blocks=blocks,
        model2_plain_text=m2_plain,
        config=cfg,
        rag_plugin=rag_plugin,
    )
    all_issues = {iss for fl in res.flagged_blocks for iss in fl.issues}
    assert "NUMERIC_DIFF" in all_issues
    assert "THAI_DIACRITIC_DIFF" in all_issues
    assert "CAS_MOD10_INVALID" in all_issues
    assert "TABLE_MATH_MISMATCH" in all_issues
    assert "RAG_FUZZY_ANOMALY" in all_issues
    assert "ITEMS_MISSING" in all_issues


class _FakeBackend:
    """In-memory mock runner verifying Phase-1, Phase-2 A/B, and closed-loop re-verification."""

    def run_phase1_model1(
        self,
        pages: list[RenderedPage],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[Model1PageResult]:
        return [
            Model1PageResult(
                page_num=p.page_num,
                raw_html=(
                    '<div data-bbox="50 50 950 120" data-label="Section-Header"><h2>ประกาศกรมปศุสัตว์</h2></div>'
                    '<div data-bbox="50 140 950 220" data-label="Text"><p>วงเงินงบประมาณ 177.20 บาท</p></div>'
                    '<div data-bbox="50 240 950 320" data-label="Text"><p>Acetonitr1le CAS 75-05-9</p></div>'
                    '<div data-bbox="100 350 400 550" data-label="Figure"><img alt="Official Seal"/></div>'
                ),
                token_count=120,
                elapsed_s=0.1,
                peak_vram_gib=10.5,
            )
            for p in pages
        ]

    def run_phase1_model2(
        self,
        pages: list[RenderedPage],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[Model2PageResult]:
        plain = "ประกาศกรมปศุสัตว์\nวงเงินงบประมาณ 171.20 บาท\nAcetonitr1le CAS 75-05-9"
        return [
            Model2PageResult(
                page_num=p.page_num,
                raw_text=plain,
                plain_text=plain,
                elapsed_s=0.05,
                peak_vram_gib=4.2,
            )
            for p in pages
        ]

    def run_phase2_candidate(
        self,
        candidate_name: str,
        model_path: Path,
        mmproj_path: Path,
        tasks: list[dict[str, Any]],
        config: PipelineConfig,
        log_dir: Path,
    ) -> list[RepairCandidateOutcome]:
        outcomes: list[RepairCandidateOutcome] = []
        for task in tasks:
            if "177.20" in task["raw_text"]:
                outcomes.append(
                    RepairCandidateOutcome(
                        candidate_name=candidate_name,
                        model_file=model_path.name,
                        corrected_text="วงเงินงบประมาณ 171.20 บาท",
                        preserved_numeral_style="arabic",
                        confidence_flag="HIGH",
                        requires_human_review=False,
                        parse_ok=True,
                        elapsed_s=0.12,
                    )
                )
            else:
                outcomes.append(
                    RepairCandidateOutcome(
                        candidate_name=candidate_name,
                        model_file=model_path.name,
                        corrected_text="Acetonitrile CAS 75-05-8",
                        preserved_numeral_style="arabic",
                        matched_entities=["Acetonitrile"],
                        confidence_flag="HIGH",
                        requires_human_review=False,
                        parse_ok=True,
                        elapsed_s=0.15,
                    )
                )
        return outcomes

    def run_closed_loop_reverify(
        self,
        tasks: list[dict[str, Any]],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[ReverifyOutcome]:
        # First block passes verification; second block intentionally fails to verify escalation
        out: list[ReverifyOutcome] = []
        for idx, _ in enumerate(tasks):
            if idx == 0:
                out.append(ReverifyOutcome(verifier_name="typhoon-ocr2-2b", verdict="PASS", reason="Digits match crop", elapsed_s=0.05))
            else:
                out.append(ReverifyOutcome(verifier_name="typhoon-ocr2-2b", verdict="FAIL", reason="Escalate CAS edit", elapsed_s=0.05))
        return out


def test_orchestrator_end_to_end_mock_writeback(tmp_path: Path, scanned_pdf: Path) -> None:
    models_root = tmp_path / "drive_models"
    gemma_gguf = _touch(models_root / "gemma-4-26B" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    gemma_mm = _touch(models_root / "gemma-4-26B" / "mmproj-F16.gguf")
    qwen_gguf = _touch(models_root / "Qwen3.6-35B" / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    qwen_mm = _touch(models_root / "Qwen3.6-35B" / "mmproj-F16.gguf")

    pipe_cfg = load_pipeline_config()
    rag_settings = RAGSettings.for_workspace(tmp_path / "rag_ws")
    rag_plugin = GroundedCorrectionPlugin(settings=rag_settings)
    inv = ModelInventory(
        profile="colab-a100",
        models_root=models_root,
        gemma4_gguf=gemma_gguf,
        gemma4_mmproj=gemma_mm,
        qwen36_gguf=qwen_gguf,
        qwen36_mmproj=qwen_mm,
    )

    orch = DualGPUOrchestrator(
        pipeline_config=pipe_cfg,
        rag_settings=rag_settings,
        inventory=inv,
        backend=_FakeBackend(),
        rag_plugin=rag_plugin,
        profile="colab-a100",
    )
    out_dir = tmp_path / "out"
    res = orch.run(scanned_pdf, output_dir=out_dir, dpi=120, ab_test=True)

    assert res.markdown_path.exists()
    assert res.html_path.exists()
    assert res.with_crops_markdown_path.exists()
    assert res.json_path.exists()
    assert res.audit_ledger_path.exists()
    assert res.perf_summary_path.exists()

    # Check post-Phase-2 write-back applied verified block 1 (171.20) but NOT unverified block 2
    final_md = res.markdown_path.read_text(encoding="utf-8")
    final_html = res.html_path.read_text(encoding="utf-8")
    final_crops = res.with_crops_markdown_path.read_text(encoding="utf-8")
    assert "171.20" in final_md and "177.20" not in final_md
    assert "171.20" in final_html and "177.20" not in final_html
    assert "171.20" in final_crops and "177.20" not in final_crops
    assert "75-05-9" in final_md  # Rejected by closed-loop verifier -> left conservative for human review

    # Verify raw Phase-1 snapshot preserved in audit ledger & JSON
    ledger_text = res.audit_ledger_path.read_text(encoding="utf-8")
    assert "177.20" in ledger_text

    doc_json = json.loads(res.json_path.read_text(encoding="utf-8"))
    for req_key in pipe_cfg.output_format.model_dump():
        _ = req_key
    expected_top_keys = {
        "source_file",
        "doc_name",
        "pipeline_profile",
        "dpi",
        "total_pages_processed",
        "phase2_vlm_active",
        "elapsed_seconds",
        "outputs",
        "pages",
        "repair_results",
        "grounded_blocks",
        "review_summary",
    }
    assert expected_top_keys.issubset(set(doc_json.keys()))
    assert doc_json["review_summary"]["AUTO_VERIFIED"] == 1
    assert doc_json["review_summary"]["REQUIRE_HUMAN_REVIEW"] == 1
    assert res.auto_verified_count == 1
    assert res.require_human_review_count == 1
    assert any((out_dir / "crops").glob("*.png"))


def test_discover_models_exact_drive_category_layout_no_mmproj_leak(tmp_path: Path) -> None:
    """Mirror Google Drive `phase1_ocr/` + `phase2_repair/` layout; missing P220 mmproj must stay None."""
    root = tmp_path / "AI" / "model from HF" / "models"
    p1 = root / "phase1_ocr"
    p2 = root / "phase2_repair"

    _touch(p1 / "chandra-ocr-2" / "config.json", "{}")
    _touch(p1 / "chandra-ocr-2" / "model.safetensors", "w")
    _touch(p1 / "typhoon-ocr2-2b" / "config.json", "{}")
    _touch(p1 / "typhoon-ocr2-2b" / "model.safetensors", "w")
    _touch(p1 / "typhoon-ocr1.5-2b" / "config.json", "{}")
    _touch(p1 / "typhoon-ocr1.5-2b" / "model.safetensors", "w")

    _touch(p1 / "typhoon-ocr2-2b-gguf" / "typhoon-ocr2-2b-f16.gguf")
    _touch(p1 / "typhoon-ocr2-2b-gguf" / "mmproj-typhoon-ocr2-2b-f16.gguf")
    # p220 deliberately has no mmproj -> must NOT pick typhoon's mmproj from sibling folder
    _touch(p1 / "p220-thaiocr-9b-gguf" / "P220-ThaiOCR-9B-Q8_0.gguf")

    _touch(p2 / "gemma-4-26b-a4b-it-qat-gguf" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    _touch(p2 / "gemma-4-26b-a4b-it-qat-gguf" / "mmproj-F16.gguf")
    _touch(p2 / "qwen3.6-35b-a3b-gguf" / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    _touch(p2 / "qwen3.6-35b-a3b-gguf" / "mmproj-F16.gguf")

    inv = discover_models(root, load_pipeline_config(), profile="colab-l4")
    assert inv.profile == "colab-l4"
    assert inv.chandra_ocr_2 == p1 / "chandra-ocr-2"
    assert inv.typhoon_ocr2_safetensors == p1 / "typhoon-ocr2-2b"
    assert inv.typhoon_ocr15_safetensors == p1 / "typhoon-ocr1.5-2b"
    assert inv.typhoon_ocr2_gguf == p1 / "typhoon-ocr2-2b-gguf" / "typhoon-ocr2-2b-f16.gguf"
    assert inv.typhoon_ocr2_mmproj == p1 / "typhoon-ocr2-2b-gguf" / "mmproj-typhoon-ocr2-2b-f16.gguf"
    assert inv.p220_gguf == p1 / "p220-thaiocr-9b-gguf" / "P220-ThaiOCR-9B-Q8_0.gguf"
    assert inv.p220_mmproj is None
    assert inv.gemma4_gguf == p2 / "gemma-4-26b-a4b-it-qat-gguf" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"
    assert inv.gemma4_mmproj == p2 / "gemma-4-26b-a4b-it-qat-gguf" / "mmproj-F16.gguf"
    assert inv.qwen36_gguf == p2 / "qwen3.6-35b-a3b-gguf" / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
    assert inv.qwen36_mmproj == p2 / "qwen3.6-35b-a3b-gguf" / "mmproj-F16.gguf"


def test_pick_free_loopback_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = int(sock.getsockname()[1])
        fallback_port = _pick_free_loopback_port(busy_port, "127.0.0.1")
        assert fallback_port != busy_port
        assert fallback_port > 0
    assert _pick_free_loopback_port(0, "127.0.0.1") > 0


def test_triage_thai_digits_not_flagged_but_tone_diff_caught() -> None:
    cfg = PipelineConfig().phase1.cpu_triage

    digits_html = (
        '<div data-bbox="50 50 950 120" data-label="Text">'
        "<p>กำหนดยื่นข้อเสนอวันที่ ๒๑ สิงหาคม ๒๕๖๙</p>"
        "</div>"
    )
    digits_blocks = parse_chandra_layout_html(digits_html, page_num=1, page_width=1000, page_height=1000)
    res_digits = triage_page(
        page_num=1,
        blocks=digits_blocks,
        model2_plain_text="กำหนดยื่นข้อเสนอวันที่ 21 สิงหาคม 2569",
        config=cfg,
        rag_plugin=None,
    )
    assert res_digits.flagged_blocks == []

    tone_html = (
        '<div data-bbox="50 150 950 220" data-label="Text">'
        "<p>ผู้ยื่นขอเสนอต้องรับรองสำเนาถูกต้อง</p>"
        "</div>"
    )
    tone_blocks = parse_chandra_layout_html(tone_html, page_num=1, page_width=1000, page_height=1000)
    res_tone = triage_page(
        page_num=1,
        blocks=tone_blocks,
        model2_plain_text="ผู้ยื่นข้อเสนอต้องรับรองสำเนาถูกต้อง",
        config=cfg,
        rag_plugin=None,
    )
    issues = {iss for fl in res_tone.flagged_blocks for iss in fl.issues}
    assert "THAI_DIACRITIC_DIFF" in issues


def test_triage_procurement_url_ebidding_not_flagged_as_rag_anomaly(tmp_path: Path) -> None:
    rag_settings = RAGSettings.for_workspace(tmp_path)
    rag_plugin = GroundedCorrectionPlugin(settings=rag_settings)
    cfg = PipelineConfig().phase1.cpu_triage

    clause = (
        "ด้วยกรมปศุสัตว์ มีความประสงค์จะประกวดราคาซื้อครุภัณฑ์วิทยาศาสตร์ "
        "ด้วยวิธีประกวดราคาอิเล็กทรอนิกส์ (e-bidding) ผู้ยื่นข้อเสนอสามารถดูรายละเอียดได้ที่ "
        "https://qcontrol.dld.go.th หรือ www.gprocurement.go.th ภายในวันที่ ๒๒ สิงหาคม ๒๕๖๙"
    )
    raw_html = f'<div data-bbox="50 50 950 180" data-label="Text"><p>{clause}</p></div>'
    blocks = parse_chandra_layout_html(raw_html, page_num=1, page_width=1000, page_height=1000)
    res = triage_page(
        page_num=1,
        blocks=blocks,
        model2_plain_text=clause,
        config=cfg,
        rag_plugin=rag_plugin,
    )
    assert res.flagged_blocks == []

    iso_clause = "ปฏิบัติตามมาตรฐาน ISO/IEC 17025 ภายในวันที่ 22"
    iso_html = f'<div data-bbox="50 50 950 120" data-label="Text"><p>{iso_clause}</p></div>'
    iso_blocks = parse_chandra_layout_html(iso_html, page_num=1, page_width=1000, page_height=1000)
    res_iso = triage_page(
        page_num=1,
        blocks=iso_blocks,
        model2_plain_text=iso_clause,
        config=cfg,
        rag_plugin=rag_plugin,
    )
    for fl in res_iso.flagged_blocks:
        for cand in fl.details.get("rag_candidates", []):
            assert "cas_no" not in str(cand.get("via", "")).lower()


def test_checkpoint_resume_recovers_mid_run_across_all_stages(tmp_path: Path) -> None:
    multi_pdf = tmp_path / "multi.pdf"
    p_img = Image.new("RGB", (400, 500), "white")
    p_img.save(multi_pdf, "PDF", save_all=True, append_images=[p_img.copy()])

    models_root = tmp_path / "drive_models"
    gemma_gguf = _touch(models_root / "gemma-4-26B" / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    gemma_mm = _touch(models_root / "gemma-4-26B" / "mmproj-F16.gguf")
    qwen_gguf = _touch(models_root / "Qwen3.6-35B" / "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    qwen_mm = _touch(models_root / "Qwen3.6-35B" / "mmproj-F16.gguf")

    pipe_cfg = load_pipeline_config()
    rag_settings = RAGSettings.for_workspace(tmp_path / "rag_ws")
    rag_plugin = GroundedCorrectionPlugin(settings=rag_settings)
    inv = ModelInventory(
        profile="colab-a100",
        models_root=models_root,
        gemma4_gguf=gemma_gguf,
        gemma4_mmproj=gemma_mm,
        qwen36_gguf=qwen_gguf,
        qwen36_mmproj=qwen_mm,
    )

    class _CrashingBackend(_FakeBackend):
        def __init__(self) -> None:
            self.crash_mode: str | None = None
            self.ckpt: CheckpointStore | None = None
            self.m1_calls: list[list[int]] = []
            self.m2_calls: list[list[int]] = []
            self.p2_calls: list[tuple[str, int]] = []
            self.rev_calls: list[int] = []

        def set_checkpoint_store(self, store: CheckpointStore | None) -> None:
            self.ckpt = store

        def reset_counts(self) -> None:
            self.m1_calls.clear()
            self.m2_calls.clear()
            self.p2_calls.clear()
            self.rev_calls.clear()

        def run_phase1_model1(self, pages, inventory, config, work_dir, log_dir):
            self.m1_calls.append([p.page_num for p in pages])
            out = super().run_phase1_model1(pages, inventory, config, work_dir, log_dir)
            if self.crash_mode == "mid_m1":
                assert self.ckpt is not None
                self.ckpt.append_record(PHASE1_M1_FILE, out[0].model_dump())
                raise RuntimeError("Simulated Wi-Fi/VM loss mid Chandra")
            return out

        def run_phase1_model2(self, pages, inventory, config, work_dir, log_dir):
            self.m2_calls.append([p.page_num for p in pages])
            return super().run_phase1_model2(pages, inventory, config, work_dir, log_dir)

        def run_phase2_candidate(self, candidate_name, model_path, mmproj_path, tasks, config, log_dir):
            self.p2_calls.append((candidate_name, len(tasks)))
            out = super().run_phase2_candidate(
                candidate_name, model_path, mmproj_path, tasks, config, log_dir
            )
            if self.crash_mode == "mid_p2_b" and candidate_name == "qwen36_35b_a3b":
                assert self.ckpt is not None
                t0 = tasks[0]
                self.ckpt.append_record(
                    phase2_candidate_filename(candidate_name),
                    {"task_key": repair_task_key(t0["page_num"], t0["block_id"]), **out[0].model_dump()},
                )
                raise RuntimeError("Simulated crash mid Candidate B")
            return out

        def run_closed_loop_reverify(self, tasks, inventory, config, work_dir, log_dir):
            self.rev_calls.append(len(tasks))
            return super().run_closed_loop_reverify(tasks, inventory, config, work_dir, log_dir)

    backend = _CrashingBackend()
    orch = DualGPUOrchestrator(
        pipeline_config=pipe_cfg,
        rag_settings=rag_settings,
        inventory=inv,
        backend=backend,
        rag_plugin=rag_plugin,
        profile="colab-a100",
    )
    out_dir = tmp_path / "out_local"
    sync_dir = tmp_path / "drive_sync"

    # Run 1: crash after Chandra page 1
    backend.crash_mode = "mid_m1"
    with pytest.raises(RuntimeError, match="mid Chandra"):
        orch.run(multi_pdf, output_dir=out_dir, dpi=100, ab_test=True, resume=True, checkpoint_sync_dir=sync_dir)
    assert len(read_jsonl_tolerant(sync_dir / "_checkpoints" / PHASE1_M1_FILE)) == 1

    # Simulate local VM disk wipe + Run 2: resume Chandra (only page 2), crash mid Candidate B
    shutil.rmtree(out_dir)
    backend.reset_counts()
    backend.crash_mode = "mid_p2_b"
    with pytest.raises(RuntimeError, match="mid Candidate B"):
        orch.run(multi_pdf, output_dir=out_dir, dpi=100, ab_test=True, resume=True, checkpoint_sync_dir=sync_dir)
    assert backend.m1_calls == [[2]]
    assert backend.m2_calls == [[1, 2]]
    assert [c[0] for c in backend.p2_calls] == ["gemma4_26b_a4b_qat", "qwen36_35b_a3b"]
    total_flagged = backend.p2_calls[0][1]
    assert total_flagged >= 4

    # Simulate another local VM disk wipe + Run 3: resume only remaining Candidate B tasks + Reverify
    shutil.rmtree(out_dir)
    backend.reset_counts()
    backend.crash_mode = None
    res3 = orch.run(
        multi_pdf, output_dir=out_dir, dpi=100, ab_test=True, resume=True, checkpoint_sync_dir=sync_dir
    )
    assert backend.m1_calls == []
    assert backend.m2_calls == []
    assert backend.p2_calls == [("qwen36_35b_a3b", total_flagged - 1)]
    assert backend.rev_calls == [total_flagged]
    assert res3.total_pages_processed == 2

    # Run 4: full idempotent resume executes 0 backend calls
    backend.reset_counts()
    res4 = orch.run(
        multi_pdf, output_dir=out_dir, dpi=100, ab_test=True, resume=True, checkpoint_sync_dir=sync_dir
    )
    assert backend.m1_calls == []
    assert backend.m2_calls == []
    assert backend.p2_calls == []
    assert backend.rev_calls == []
    assert res4.perf_summary["resumed_from_checkpoint"] is True
    assert res4.perf_summary["resume_stats"]["m1_reused"] == 2
    assert res4.perf_summary["resume_stats"]["m2_reused"] == 2


def test_checkpoint_corrupt_tail_meta_mismatch_and_legacy_chandra_import(tmp_path: Path) -> None:
    corrupt_jsonl = tmp_path / "partial.jsonl"
    corrupt_jsonl.write_text(
        '{"page_num": 1, "raw_html": "<p>a</p>"}\n'
        '{"page_num": 2, "raw_html": "<p>b</p>"}\n'
        '{"page_num": 3, "raw_html": "truncated_no_brace',
        encoding="utf-8",
    )
    rows = read_jsonl_tolerant(corrupt_jsonl)
    assert [r["page_num"] for r in rows] == [1, 2]

    out_dir = tmp_path / "out"
    sync_dir = tmp_path / "sync"
    legacy = tmp_path / "chandra_results.jsonl"
    legacy.write_text(
        '{"page_num": 1, "raw_html": "<p>legacy</p>", "token_count": 5, "elapsed_s": 1.0, "peak_vram_gib": 9.5}\n'
        '{"page_num": 2, "raw_html": "half_written',
        encoding="utf-8",
    )

    store = CheckpointStore(out_dir, enabled=True, sync_dir=sync_dir)
    pulled = store.pull_from_sync(legacy_chandra_paths=[legacy])
    assert pulled.get("legacy_chandra_imported") == 1
    assert len(read_jsonl_tolerant(store.local_path_for(PHASE1_M1_FILE))) == 1
    assert len(read_jsonl_tolerant(store.sync_path_for(PHASE1_M1_FILE))) == 1

    store.validate_or_write_meta(pdf_name="ebid.pdf", pdf_size=12345, dpi=240, page_range="1")
    # Expanding page_range must succeed
    store.validate_or_write_meta(pdf_name="ebid.pdf", pdf_size=12345, dpi=240, page_range="1-17")
    # Different PDF or DPI must reject mismatched checkpoint
    with pytest.raises(ValueError, match="mismatch"):
        store.validate_or_write_meta(pdf_name="other.pdf", pdf_size=12345, dpi=240, page_range="1-17")
    with pytest.raises(ValueError, match="mismatch"):
        store.validate_or_write_meta(pdf_name="ebid.pdf", pdf_size=12345, dpi=150, page_range="1-17")


def test_colab_resumable_unassign_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    spec = importlib.util.spec_from_file_location(
        "colab_resumable_launch",
        Path(__file__).resolve().parents[1] / "scripts" / "colab_resumable_launch.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.delenv("TBE_RUNTIME_ADDR", raising=False)
    assert mod.request_colab_unassign() is False
    assert mod.request_colab_unassign("") is False

    seen_paths: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_port)
    thr = threading.Thread(target=server.serve_forever, daemon=True)
    thr.start()
    try:
        assert mod.request_colab_unassign(f"127.0.0.1:{port}") is True
        assert seen_paths == ["/unassign"]
    finally:
        server.shutdown()
        server.server_close()

    rc_status = mod.main(
        [
            "--status",
            "--output-dir",
            str(tmp_path / "out"),
            "--drive-sync-dir",
            str(tmp_path / "sync"),
            "--log-file",
            str(tmp_path / "run.log"),
            "--rc-file",
            str(tmp_path / "run.rc"),
            "--pid-file",
            str(tmp_path / "run.pid"),
        ]
    )
    assert rc_status == 0
