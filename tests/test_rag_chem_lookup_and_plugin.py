"""Unit tests for air-gap/CPU constraints, SQLite FTS5+DuckDB+RapidFuzz chem lookup, and Plug-In API."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from rag_correction_plug.ingest.normalizer import ThaiChemTokenizer
from rag_correction_plug.plug_api import GroundedCorrectionPlugin
from rag_correction_plug.retriever.chem_lookup import ChemicalEntityStore
from rag_correction_plug.retriever.models import (
    DeterministicHashEmbedder,
    create_embedder,
    create_reranker,
)
from rag_correction_plug.runtime import (
    RAGSettings,
    build_cpu_ort_session_options,
    enforce_offline_env,
    load_settings,
)
from rag_correction_plug.schemas import CorrectedBlock


def test_airgap_env_and_cpu_ort_session_options(tmp_path: Path) -> None:
    applied = enforce_offline_env()
    assert applied == {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "DO_NOT_TRACK": "1",
    }
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["DO_NOT_TRACK"] == "1"

    opts = build_cpu_ort_session_options(intra_op_num_threads=12, inter_op_num_threads=2)
    assert opts.intra_op_num_threads == 12
    assert opts.inter_op_num_threads == 2

    cfg = load_settings()
    assert cfg.intra_op_num_threads == 12
    assert cfg.inter_op_num_threads == 2
    assert cfg.providers == ["CPUExecutionProvider"]
    assert str(cfg.onnx_bge_m3_dir).replace("\\", "/").startswith("D:/Download_hub/")
    assert str(cfg.onnx_reranker_dir).replace("\\", "/").startswith("D:/Download_hub/")

    # Env overrides take precedence over YAML defaults
    custom_emb = tmp_path / "env_bge_m3"
    custom_rr = tmp_path / "env_rerank"
    prev_emb = os.environ.get("RAG_ONNX_BGE_M3_DIR")
    prev_rr = os.environ.get("RAG_ONNX_RERANKER_DIR")
    os.environ["RAG_ONNX_BGE_M3_DIR"] = str(custom_emb)
    os.environ["RAG_ONNX_RERANKER_DIR"] = str(custom_rr)
    try:
        cfg_env = load_settings()
        assert cfg_env.onnx_bge_m3_dir == custom_emb
        assert cfg_env.onnx_reranker_dir == custom_rr
    finally:
        if prev_emb is None:
            os.environ.pop("RAG_ONNX_BGE_M3_DIR", None)
        else:
            os.environ["RAG_ONNX_BGE_M3_DIR"] = prev_emb
        if prev_rr is None:
            os.environ.pop("RAG_ONNX_RERANKER_DIR", None)
        else:
            os.environ["RAG_ONNX_RERANKER_DIR"] = prev_rr

    ws_settings = RAGSettings.for_workspace(tmp_path, require_onnx_models=False)
    emb = create_embedder(ws_settings)
    rr = create_reranker(ws_settings)
    assert isinstance(emb, DeterministicHashEmbedder)
    assert emb.dim == 1024
    assert rr.backend_name == "deterministic-lexical-reranker"

    strict_settings = RAGSettings.for_workspace(
        tmp_path,
        onnx_bge_m3_dir=tmp_path / "missing_onnx_bge_m3",
        require_onnx_models=True,
    )
    with pytest.raises(FileNotFoundError):
        create_embedder(strict_settings)


def test_chem_lookup_sqlite_fts5_trigram_duckdb_and_rapidfuzz(tmp_path: Path) -> None:
    store = ChemicalEntityStore(
        sqlite_path=tmp_path / "chem.sqlite",
        duckdb_path=tmp_path / "chem.duckdb",
    )
    seeded = store.seed_default_analytical_chemistry_glossary()
    assert seeded >= 40
    stats = store.query_duckdb_stats()
    assert stats["total_entities"] >= 40
    assert stats["with_cas"] >= 38

    # Garbled CAS with 'I' instead of '1'
    hits_pb = store.lookup("Lead 7439-92-I")
    assert hits_pb and hits_pb[0].cas_no == "7439-92-1"

    # Garbled halide ion 'C1-' instead of 'Cl-'
    hits_cl = store.lookup("Chloride ion C1-")
    assert any(h.cas_no == "16887-00-6" for h in hits_cl)

    # Garbled Thai chemical name missing sara/karan marks
    hits_hcho = store.lookup("ฟอรมาลดีไฮด")
    assert hits_hcho and hits_hcho[0].cas_no == "50-00-0"

    # Garbled ISO code
    hits_iso = store.lookup("ISO/1EC 17O25")
    assert any("17025" in h.canonical_name for h in hits_iso)

    # Real DLD TOR/Spec C010 reagents & isotope internal standards (with subscripts / OCR typos)
    hits_meoh = store.lookup("Mcthanol CH₃OH LC/MS gracle")
    assert any(h.cas_no == "67-56-1" for h in hits_meoh)

    hits_ffd3 = store.lookup("F1orfenicol-D3")
    assert hits_ffd3 and hits_ffd3[0].cas_no == "2213400-85-0"

    hits_tpd3 = store.lookup("Thiamphenico1-methyl-d3")
    assert hits_tpd3 and hits_tpd3[0].cas_no == "2211914-19-9"


def test_grounded_correction_plugin_prompt_and_pydantic_output(tmp_path: Path) -> None:
    settings = RAGSettings.for_workspace(tmp_path)
    plugin = GroundedCorrectionPlugin(settings=settings)

    sop_doc = tmp_path / "moph_414_sop.md"
    sop_doc.write_text(
        "# ประกาศกระทรวงสาธารณสุข ฉบับที่ 414 และวิธีทดสอบมาตรฐาน ISO/IEC 17025:2017\n\n"
        "การตรวจวิเคราะห์โลหะหนัก ตะกั่ว (Lead, CAS 7439-92-1) ในน้ำบริโภคต้องไม่เกิน 0.01 mg/L.",
        encoding="utf-8",
    )
    plugin.ingest_file(sop_doc)

    # Upstream datalab-inspire-OCR ParsedBlock dict with garbled Thai+English OCR + Thai numerals
    ocr_block = {
        "id": "/page/0/Text/4",
        "block_type": "Text",
        "html": "<p>ผลการทดสอบ ตะกั้ว (Pb 7439-92-I) เท่ากับ ๐.๐๐๕ ug/L ตาม ISO/1EC 17O25</p>",
        "page": 0,
        "section_hierarchy": {"1": "ใบรับรองผลการวิเคราะห์ (COA)"},
    }

    req = plugin.build_grounded_correction_request(ocr_block)
    assert req["ocr_block_id"] == "/page/0/Text/4"
    assert req["preserved_numeral_style"] == "mixed"
    sys_msg = req["messages"][0]["content"]
    usr_msg = req["messages"][1]["content"]

    assert "Preserve each span's original numeral system" in sys_msg
    assert "Lead (Pb)" in usr_msg
    assert "7439-92-1" in usr_msg
    assert "moph_414_sop" in usr_msg
    assert req["response_format"]["json_schema"]["name"] == "CorrectedBlock"

    # Pure Thai-numeral block must emit explicit Thai numeral preservation rule
    thai_only_req = plugin.build_grounded_correction_request(
        {"id": "/page/0/Text/5", "block_type": "Text", "html": "<p>ตะกั่ว ๐.๐๐๕ ug/L</p>"}
    )
    assert thai_only_req["preserved_numeral_style"] == "thai"
    assert "Preserve Thai numerals (๐-๙)" in thai_only_req["messages"][0]["content"]

    # Verify schema-locked local loopback execution with MockTransport
    canned_response = CorrectedBlock(
        corrected_text="<p>ผลการทดสอบ ตะกั่ว (Pb 7439-92-1) เท่ากับ ๐.๐๐๕ µg/L ตาม ISO/IEC 17025:2017</p>",
        preserved_numeral_style="mixed",
        matched_entities=["CHEM-PB-001", "STD-ISO17025-019"],
        citation_doc_ids=[req["grounding_payload"]["references"][0]["chunk_id"]],
        confidence_flag="HIGH",
        requires_human_review=False,
    )

    def _mock_llm(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        assert "CorrectedBlock" in body
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": canned_response.model_dump_json()}}]},
        )

    result = plugin.correct_block_local(ocr_block, transport=httpx.MockTransport(_mock_llm))
    assert result.preserved_numeral_style == "mixed"
    assert "๐.๐๐๕" in result.corrected_text
    assert "7439-92-1" in result.corrected_text
    assert result.requires_human_review is False
