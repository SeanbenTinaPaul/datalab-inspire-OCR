"""Unit and integration tests for chem_rag_builder (OCR client, chem miner, and Hybrid RAG indexer)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from chem_rag_builder.chem_miner import (
    deduplicate_entities,
    extract_cas_candidates,
    extract_chemical_entities_from_text,
    extract_chemical_sections_markdown,
    is_valid_cas,
    normalize_molecular_formula,
    validate_cas_number,
)
from chem_rag_builder.ocr_client import (
    CheckpointRecord,
    GeminiOCRClient,
    OCRCheckpointStore,
    OCRQuotaExhaustedError,
    compute_sha256,
    load_ocr_env_config,
    markdown_to_marker_json,
    redact_secret,
)
from chem_rag_builder.rag_dataset import (
    build_hybrid_rag_index,
    configure_local_onnx_env,
    detect_local_onnx_models,
    discover_chem_corpus_documents,
    extract_chemical_grades,
    extract_molecular_formulas,
    extract_validated_cas_numbers,
    reembed_jsonl_to_lancedb,
    validate_cas_checksum,
)
from rag_correction_plug.ingest.parsers import parse_ocr_output
from rag_correction_plug.plug_api import GroundedCorrectionPlugin
from rag_correction_plug.retriever.chem_lookup import SEED_GLOSSARY_RECORDS, ChemicalEntityStore
from rag_correction_plug.runtime import RAGSettings


def _build_pdf(path: Path, text: str = "Acetonitrile CH3CN") -> Path:
    c = canvas.Canvas(str(path), pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 720, text)
    c.showPage()
    c.save()
    return path


def test_cas_mod10_validation_and_extraction() -> None:
    for rec in SEED_GLOSSARY_RECORDS:
        if rec["cas_no"] != "N/A":
            assert validate_cas_checksum(rec["cas_no"]), f"Seed CAS invalid: {rec['cas_no']}"
            assert is_valid_cas(rec["cas_no"]), f"chem_miner CAS invalid: {rec['cas_no']}"

    assert validate_cas_checksum("67-56-1") is True
    assert validate_cas_checksum("2213400-85-0") is True
    assert validate_cas_checksum("50-00-0") is True
    assert validate_cas_checksum("67-56-0") is False
    assert validate_cas_checksum("7439-92-9") is False
    assert validate_cas_checksum("00-00-0") is False
    assert validate_cas_checksum("01-23-4") is False
    assert validate_cas_checksum("N/A") is False

    bad_res = validate_cas_number("7439-92-9")
    assert bad_res.is_valid is False
    assert "checksum_mismatch" in bad_res.reason

    html_text = (
        "<table><thead><tr><th>สารเคมี</th><th>CAS</th><th>สูตร</th><th>เกรด</th></tr></thead>"
        "<tbody>"
        "<tr><td>Methanol (เมทานอล)</td><td>๖๗-๕๖-๑</td><td>$\\text{CH}_3\\text{OH}$</td><td>LC/MS grade</td></tr>"
        "<tr><td>Acetonitrile</td><td>75–05–8</td><td>CH₃CN</td><td>HPLC grade</td></tr>"
        "<tr><td>Bad checksum</td><td>75-05-9</td><td>N/A</td><td>AR grade</td></tr>"
        "</tbody></table>"
    )
    cas_list = extract_validated_cas_numbers(html_text)
    assert cas_list == ["67-56-1", "75-05-8"]
    miner_cas = extract_cas_candidates(html_text)
    assert [c.normalized for c in miner_cas if c.is_valid] == ["67-56-1", "75-05-8"]
    assert [c.normalized for c in miner_cas if not c.is_valid] == ["75-05-9"]

    assert "LC/MS grade" in extract_chemical_grades(html_text)
    assert "HPLC grade" in extract_chemical_grades(html_text)
    formulas = extract_molecular_formulas(html_text, known_formulas={"CH3OH", "CH3CN"})
    assert "CH3OH" in formulas
    assert "CH3CN" in formulas
    assert normalize_molecular_formula(r"$\text{CaCl}_2 \cdot 2\text{H}_2\text{O}$") == "CaCl2·2H2O"


def test_chemical_entity_and_table_extraction(tmp_path: Path) -> None:
    dld_c003_md = (
        "C003/67\n"
        "~~C003/68~~\n"
        "C003/69\n\n"
        "### รายละเอียดคุณลักษณะเฉพาะ\n"
        "Acetonitrile, Anhydrous 0.001 เปอร์เซ็นต์\n\n"
        "1. มีสูตรทางเคมีคือ $\\text{CH}_3\\text{CN}$ น้ำหนักโมเลกุล อยู่ในช่วง 41.03-41.07 กรัม/โมล\n"
        "2. มีความบริสุทธิ์ (Assay) ไม่น้อยกว่า 99.75 เปอร์เซ็นต์\n"
        "3. มีสารตกค้างหลังจากการระเหยแห้ง ไม่เกิน 0.0005 เปอร์เซ็นต์ และมีปริมาณน้ำ ไม่เกิน 0.001 เปอร์เซ็นต์\n"
    )
    entities_c003, stats_c003 = extract_chemical_entities_from_text(
        dld_c003_md,
        collection="spec-c1",
        stem="C003",
        catalog_title_hint="C003-69 Acetonitrile, Anhydrous 0.001 เปอร์เซ็นต์",
    )
    assert len(entities_c003) == 1
    ent = entities_c003[0]
    assert ent["canonical_name"] == "Acetonitrile, Anhydrous"
    assert ent["molecular_formula"] == "CH3CN"
    assert ent["thai_standard_name"] == "อะซิโตไนไตรล์"
    assert ent["source_standard"] == "DLD spec-c1 C003/69"
    assert "purity >= 99.75%" in ent["gov_standard_limit"]
    assert "water <= 0.001%" in ent["gov_standard_limit"]
    assert stats_c003.invalid_count == 0

    # Multi-item reagent table extraction with valid + invalid CAS check digits
    table_md = (
        "## Reagent & Residue List\n\n"
        "<table><thead><tr><th>Chemical Name</th><th>CAS No.</th><th>Formula</th><th>Grade</th><th>Limit</th></tr></thead>"
        "<tbody>"
        "<tr><td>Chloramphenicol (คลอแรมเฟนิคอล)</td><td>56-75-7</td><td>C11H12Cl2N2O5</td><td>Reference standard</td><td>MRL <= 0.15 µg/kg</td></tr>"
        "<tr><td>Bogus Reagent</td><td>56-75-9</td><td>C2H6O</td><td>AR grade</td><td>purity >= 99%</td></tr>"
        "</tbody></table>\n"
    )
    tbl_entities, tbl_stats = extract_chemical_entities_from_text(
        table_md,
        collection="spec-t",
        stem="T001",
    )
    assert tbl_stats.total_candidates == 2
    assert tbl_stats.valid_count == 1
    assert tbl_stats.invalid_count == 1
    by_name = {e["canonical_name"]: e for e in tbl_entities}
    assert by_name["Chloramphenicol"]["cas_no"] == "56-75-7"
    assert by_name["Bogus Reagent"]["cas_no"] == "N/A"  # rejected invalid mod-10 checksum

    deduped = deduplicate_entities(entities_c003 + tbl_entities, seed_records=SEED_GLOSSARY_RECORDS)
    store = ChemicalEntityStore(
        sqlite_path=tmp_path / "chem_glossary.sqlite",
        duckdb_path=tmp_path / "chem_analytics.duckdb",
    )
    store.seed_default_analytical_chemistry_glossary()
    store.upsert_entities(deduped)
    assert store.count_entities() >= 40 + len(deduped)
    duck_stats = store.query_duckdb_stats()
    assert duck_stats["total_entities"] == store.count_entities()


def test_equipment_chemical_section_filtering() -> None:
    equipment_md = (
        "# เครื่องโครมาโทกราฟีของเหลวสมรรถนะสูง (HPLC-MS/MS)\n\n"
        "## ส่วนวิเคราะห์สารเคมีและประสิทธิภาพ\n\n"
        "ใช้ตรวจวิเคราะห์ Chloramphenicol (CAS 56-75-7, C11H12Cl2N2O5) และ Sulfamethazine (CAS 57-68-1) "
        "ด้วยคอลัมน์ C18 และสารละลายเคลื่อนที่ Acetonitrile LC-MS grade ค่า LOQ <= 0.15 µg/kg.\n\n"
        "<table><thead><tr><th>พารามิเตอร์</th><th>ข้อกำหนด</th></tr></thead>"
        "<tbody>"
        "<tr><td>Detector m/z range</td><td>50 - 2000 m/z, ESI+ / ESI-</td></tr>"
        "<tr><td>คอมพิวเตอร์และเครื่องพิมพ์</td><td>Intel Core i7, RAM 32 GB, SSD 1 TB, Printer, UPS</td></tr>"
        "</tbody></table>\n\n"
        "## การรับประกันและส่งมอบ\n\n"
        "รับประกันคุณภาพ 2 ปี กำหนดส่งมอบภายใน 90 วัน ณ สถานที่ที่กรมปศุสัตว์กำหนด พร้อมโต๊ะวางเครื่องและเก้าอี้\n"
        "(นายสมชาย ใจดี)\n"
        "ประธานกรรมการ\n"
    )
    res = extract_chemical_sections_markdown(
        equipment_md,
        collection="downloads_science",
        stem="69-112",
        title_hint="เครื่องโครมาโทกราฟีของเหลวสมรรถนะสูง (HPLC-MS/MS)",
    )
    assert res.is_chemical_relevant is True
    assert "Chloramphenicol" in res.markdown
    assert "56-75-7" in res.markdown
    assert "Detector m/z range" in res.markdown
    assert "Intel Core i7" not in res.markdown
    assert "รับประกันคุณภาพ 2 ปี" not in res.markdown
    assert "ประธานกรรมการ" not in res.markdown

    # Pure non-chemical admin/IT policy document must be rejected
    policy_md = (
        "# นโยบายคุ้มครองข้อมูลส่วนบุคคล (PDPA Policy)\n\n"
        "## คอมพิวเตอร์และระบบเครือข่าย\n\n"
        "การกำหนดสิทธิ์ผู้ใช้งานระบบสารสนเทศและนโยบายความมั่นคงปลอดภัยไซเบอร์\n"
    )
    policy_res = extract_chemical_sections_markdown(
        policy_md,
        collection="downloads_science",
        stem="PDPA_Policy",
    )
    assert policy_res.is_chemical_relevant is False


def test_mocked_env_ocr_client_retry_checkpoint_and_redaction(tmp_path: Path) -> None:
    fake_key = "AQ.AbCdEfGhIjKlMnOpQrStUvWxYz1234567890"
    env_file = tmp_path / ".env"
    env_file.write_text(
        "curl 'https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent' \\\n"
        f"  -H 'X-goog-api-key: {fake_key}' \\\n"
        "  -H 'Content-Type: application/json'\n",
        encoding="utf-8",
    )

    cfg = load_ocr_env_config(env_file)
    assert cfg.provider == "gemini"
    assert cfg.model == "gemini-flash-latest"
    assert cfg.parse_format == "curl"
    assert fake_key not in repr(cfg)
    assert fake_key not in json.dumps(cfg.redacted_info())
    assert fake_key not in redact_secret(f"error key={fake_key} failed", fake_key)

    pdf_path = _build_pdf(tmp_path / "C003.pdf", "C003 Acetonitrile CH3CN")
    pdf_sha = compute_sha256(pdf_path)

    # Simulate transient HTTP 429 + 503 before HTTP 200 success
    attempts = 0

    def _retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers.get("X-goog-api-key") == fake_key
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "per minute rate limit"}})
        if attempts == 2:
            return httpx.Response(503, json={"error": {"message": "service unavailable"}})
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-flash-latest",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        "<!-- page: 1 -->\n\n"
                                        "# C003/69 Acetonitrile, Anhydrous\n\n"
                                        "<table><thead><tr><th>Parameter</th><th>Spec</th></tr></thead>"
                                        "<tbody><tr><td>Formula</td><td>CH3CN</td></tr></tbody></table>"
                                    )
                                }
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 45, "totalTokenCount": 165},
            },
        )

    async def _noop_sleep(_delay: float) -> None:
        return None

    client = GeminiOCRClient(
        cfg,
        max_rpm=0,
        min_interval_sec=0.0,
        max_retries=3,
        base_backoff_sec=0.0,
        transport=httpx.MockTransport(_retry_handler),
        sleep_fn=_noop_sleep,
    )
    ocr_res = asyncio.run(client.ocr_pdf_file(pdf_path, collection="spec-c1"))
    assert attempts == 3
    assert "Acetonitrile" in ocr_res.markdown
    assert ocr_res.total_tokens == 165

    # Verify Marker JSON & MD outputs parse cleanly through rag_correction_plug.ingest.parsers.parse_ocr_output
    md_out = tmp_path / "ocr_outputs" / "spec-c1" / "C003.md"
    json_out = tmp_path / "ocr_outputs" / "spec-c1" / "C003.json"
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(ocr_res.markdown, encoding="utf-8")
    json_out.write_text(json.dumps(ocr_res.marker_json, ensure_ascii=False), encoding="utf-8")

    parsed_md = parse_ocr_output(md_out)
    parsed_json = parse_ocr_output(json_out)
    assert "Acetonitrile" in parsed_md.raw_markdown_html
    assert "CH3CN" in parsed_json.raw_markdown_html
    assert "<table" in parsed_json.raw_markdown_html

    # Verify SHA-256 checkpoint store behavior
    ckpt_store = OCRCheckpointStore(tmp_path / "ocr_checkpoint.sqlite")
    ckpt_store.upsert(
        CheckpointRecord(
            source_path=str(pdf_path),
            collection="spec-c1",
            stem="C003",
            source_sha256=pdf_sha,
            extraction_method="gemini_ocr",
            status="completed",
            page_count=1,
            md_path=str(md_out),
            json_path=str(json_out),
            total_tokens=165,
        )
    )
    assert ckpt_store.is_completed(pdf_path, pdf_sha) is True
    assert ckpt_store.is_completed(pdf_path, "different_sha") is False

    # Verify daily quota wall raises OCRQuotaExhaustedError immediately without leaking secret
    def _quota_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": f"GenerateRequestsPerDayPerProjectPerModel quota exceeded for {fake_key}"}},
        )

    quota_client = GeminiOCRClient(
        cfg,
        max_rpm=0,
        min_interval_sec=0.0,
        max_retries=2,
        base_backoff_sec=0.0,
        transport=httpx.MockTransport(_quota_handler),
        sleep_fn=_noop_sleep,
    )
    with pytest.raises(OCRQuotaExhaustedError) as exc_info:
        asyncio.run(quota_client.ocr_pdf_file(pdf_path, collection="spec-c1"))
    assert fake_key not in str(exc_info.value)

    # Verify _exhausted_models skips daily-exhausted/404 models on subsequent PDFs
    called_models: list[str] = []

    def _failover_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        model_name = url.split("/models/")[1].split(":")[0]
        called_models.append(model_name)
        if model_name == "model-a":
            return httpx.Response(429, json={"error": {"message": "GenerateRequestsPerDayPerProjectPerModel exceeded"}})
        if model_name == "model-b":
            return httpx.Response(404, json={"error": {"message": "model not found"}})
        return httpx.Response(
            200,
            json={
                "modelVersion": model_name,
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "# OK"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
        )

    failover_client = GeminiOCRClient(
        cfg,
        max_rpm=0,
        min_interval_sec=0.0,
        max_retries=0,
        model_override="model-a",
        fallback_models=("model-b", "model-c"),
        transport=httpx.MockTransport(_failover_handler),
        sleep_fn=_noop_sleep,
    )
    res1 = asyncio.run(failover_client.ocr_pdf_file(pdf_path, collection="spec-c1"))
    res2 = asyncio.run(failover_client.ocr_pdf_file(pdf_path, collection="spec-c1"))
    assert res1.model_used == "model-c"
    assert res2.model_used == "model-c"
    assert called_models == ["model-a", "model-b", "model-c", "model-c"]

    # Verify HTTP 402 hard-stops immediately without trying fallbacks
    calls_402: list[str] = []

    def _prepay_handler(request: httpx.Request) -> httpx.Response:
        calls_402.append(str(request.url))
        return httpx.Response(402, json={"error": {"message": "Your prepayment credits are depleted."}})

    client_402 = GeminiOCRClient(
        cfg,
        max_rpm=0,
        min_interval_sec=0.0,
        max_retries=1,
        model_override="model-a",
        fallback_models=("model-c",),
        transport=httpx.MockTransport(_prepay_handler),
        sleep_fn=_noop_sleep,
    )
    with pytest.raises(OCRQuotaExhaustedError) as exc_402:
        asyncio.run(client_402.ocr_pdf_file(pdf_path, collection="spec-c1"))
    assert exc_402.value.reason == "prepay_credits_depleted"
    assert len(calls_402) == 1


def test_detect_and_configure_local_onnx_env(tmp_path: Path) -> None:
    hub = tmp_path / "Download_hub"
    bge_onnx = hub / "hf_cache" / "hub" / "BAAI-bge-m3" / "onnx"
    bge_onnx.mkdir(parents=True)
    (bge_onnx / "model.onnx").write_bytes(b"fake-onnx")
    sf_dir = hub / "hf_cache" / "hub" / "BAAI-bge-reranker-v2-m3-safetensors"
    sf_dir.mkdir(parents=True)
    (sf_dir / "model.safetensors").write_bytes(b"fake-sf")

    detected = detect_local_onnx_models(search_roots=[hub])
    assert detected["bge_m3_onnx_dir"] == str(bge_onnx)
    assert detected["bge_reranker_onnx_dir"] is None
    assert detected["bge_reranker_safetensors_dir"] == str(sf_dir)

    prev_bge = os.environ.pop("RAG_ONNX_BGE_M3_DIR", None)
    prev_rr = os.environ.pop("RAG_ONNX_RERANKER_DIR", None)
    try:
        configured = configure_local_onnx_env(search_roots=[hub])
        assert os.environ.get("RAG_ONNX_BGE_M3_DIR") == str(bge_onnx)
        assert configured["RAG_ONNX_RERANKER_DIR"] is None
    finally:
        if prev_bge is None:
            os.environ.pop("RAG_ONNX_BGE_M3_DIR", None)
        else:
            os.environ["RAG_ONNX_BGE_M3_DIR"] = prev_bge
        if prev_rr is None:
            os.environ.pop("RAG_ONNX_RERANKER_DIR", None)
        else:
            os.environ["RAG_ONNX_RERANKER_DIR"] = prev_rr


def test_rag_dataset_indexing_portable_jsonl_and_real_dld_queries(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    spec_c1_dir = ws / "data" / "chem_corpus" / "ocr_outputs" / "spec-c1"
    sections_dir = ws / "data" / "chem_corpus" / "chemical_sections_md"
    spec_c1_dir.mkdir(parents=True)
    (sections_dir / "downloads_science").mkdir(parents=True)

    # C003 in real DLD LaTeX + Thai format, plus .json sibling that must not double-index
    (spec_c1_dir / "C003.md").write_text(
        "<!-- page: 1 -->\n\nC003/69\n\n### รายละเอียดคุณลักษณะเฉพาะ\n"
        "Acetonitrile, Anhydrous 0.001 เปอร์เซ็นต์\n\n"
        "1. มีสูตรทางเคมีคือ $\\text{CH}_3\\text{CN}$ น้ำหนักโมเลกุล 41.03-41.07 กรัม/โมล\n"
        "2. มีความบริสุทธิ์ (Assay) ไม่น้อยกว่า 99.75 เปอร์เซ็นต์\n",
        encoding="utf-8",
    )
    (spec_c1_dir / "C003.json").write_text(json.dumps({"markdown": "duplicate json should be ignored"}), encoding="utf-8")

    # C010 Methanol HTML table spec
    (spec_c1_dir / "C010.md").write_text(
        "# แบบ บก.๐๖ เมทานอล (Methanol)\n\n"
        "<table><thead><tr><th>รายการ</th><th>CAS No.</th><th>สูตรเคมี</th><th>เกรด</th><th>ขีดจำกัด</th></tr></thead>"
        "<tbody><tr><td>Methanol</td><td>67-56-1</td><td>CH₃OH</td><td>LC/MS grade</td><td>ความบริสุทธิ์ >= 99.9% น้ำหนักโมเลกุล 32.04 กรัม/โมล</td></tr></tbody>"
        "</table>\n",
        encoding="utf-8",
    )

    # C019 tert-Butyl methyl ether must NOT inherit Diethyl ether's CAS via generic "ether" synonym
    (spec_c1_dir / "C019.md").write_text(
        "### รายละเอียดคุณลักษณะเฉพาะ\ntert-Butyl methyl ether, AR grade\n"
        "สูตรทางเคมี $\\text{C}_5\\text{H}_{12}\\text{O}$ ความบริสุทธิ์ไม่น้อยกว่า 99 เปอร์เซ็นต์\n",
        encoding="utf-8",
    )

    # downloads_science curated equipment chemical section
    (sections_dir / "downloads_science" / "69-112.md").write_text(
        "# DLD downloads_science 69-112: ชุดเครื่องมือวิเคราะห์ HPLC-MS/MS\n\n"
        "ใช้ตรวจวิเคราะห์ Chloramphenicol (คลอแรมเฟนิคอล, CAS 56-75-7, C11H12Cl2N2O5) "
        "โดยใช้สารละลายมาตรฐาน Florfenicol-D3 (CAS 2213400-85-0) และ Acetonitrile HPLC grade "
        "ค่า LOQ <= 0.15 µg/kg.\n",
        encoding="utf-8",
    )

    # Non-chemical policy file in spec-c1 must be skipped when listed as non_chemical in corpus_manifest.jsonl
    (spec_c1_dir / "PDPA_Policy.md").write_text("# PDPA Policy\nPersonal data protection.", encoding="utf-8")
    manifest_path = ws / "data" / "chem_corpus" / "corpus_manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"collection": "spec-c1", "stem": "PDPA_Policy", "chem_tier": "non_chemical"}) + "\n",
        encoding="utf-8",
    )

    discovered = discover_chem_corpus_documents(
        ocr_spec_c1_dir=spec_c1_dir,
        chemical_sections_dir=sections_dir,
        base_dir=ws,
    )
    assert len(discovered) == 4
    assert [d.spec_code for d in discovered] == ["69-112", "C003", "C010", "C019"]

    settings = RAGSettings.for_workspace(ws)
    jsonl_out = ws / "data" / "chem_corpus" / "hybrid_rag_chunks.jsonl"
    summary = build_hybrid_rag_index(
        settings=settings,
        ocr_spec_c1_dir=spec_c1_dir,
        chemical_sections_dir=sections_dir,
        output_jsonl_path=jsonl_out,
    )
    assert summary["documents_discovered"] == 4
    assert summary["status_counts"]["inserted"] == 4
    assert summary["total_chunks_lancedb"] >= 4
    assert summary["portable_jsonl_chunks"] == summary["total_chunks_lancedb"]
    assert summary["errors"] == []

    # Incremental second run must skip unchanged docs cleanly
    summary_second = build_hybrid_rag_index(
        settings=settings,
        ocr_spec_c1_dir=spec_c1_dir,
        chemical_sections_dir=sections_dir,
        output_jsonl_path=jsonl_out,
    )
    assert summary_second["status_counts"]["unchanged"] == 4
    assert summary_second["status_counts"]["inserted"] == 0

    rows = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == summary["portable_jsonl_chunks"]
    by_spec = {r["spec_code"]: r for r in rows}

    assert "CH3CN" in by_spec["C003"]["formulas"]
    assert "75-05-8" in by_spec["C003"]["cas_numbers"]
    assert "67-56-1" in by_spec["C010"]["cas_numbers"]
    assert "LC/MS grade" in by_spec["C010"]["grades"]
    assert "CH3OH" in by_spec["C010"]["formulas"]
    assert by_spec["C010"]["contains_table"] is True
    assert "60-29-7" not in by_spec["C019"]["cas_numbers"]
    assert "AR grade" in by_spec["C019"]["grades"]
    assert by_spec["69-112"]["collection"] == "downloads_science"
    assert by_spec["69-112"]["is_chemical_focused"] is True

    # Verify one-step Rig 2 re-embedding + end-to-end GroundedCorrectionPlugin queries
    rig2_ws = tmp_path / "rig2_ws"
    rig2_settings = RAGSettings.for_workspace(rig2_ws)
    reembed_res = reembed_jsonl_to_lancedb(jsonl_out, settings=rig2_settings)
    assert reembed_res["reembedded_chunks"] == len(rows)
    assert reembed_res["documents_restored"] == 4

    plugin = GroundedCorrectionPlugin(settings=rig2_settings)
    grounding_meoh = plugin.retrieve_grounding_context("Methanol 67-56-1 LC/MS grade CH3OH")
    assert any(e.cas_no == "67-56-1" for e in grounding_meoh.entities)
    assert any("67-56-1" in r.raw_content for r in grounding_meoh.references)
    assert grounding_meoh.references[0].metadata.get("spec_code") == "C010"

    grounding_acn = plugin.retrieve_grounding_context("อะซิโตไนไตรล์ Acetonitrile CH3CN 75-05-8")
    assert any(e.cas_no == "75-05-8" for e in grounding_acn.entities)
    assert any("Acetonitrile" in r.raw_content for r in grounding_acn.references)

    grounding_th = plugin.retrieve_grounding_context("คลอแรมเฟนิคอล 56-75-7", surrounding_context="HPLC-MS/MS")
    assert any(e.cas_no == "56-75-7" for e in grounding_th.entities)
    assert any("56-75-7" in r.raw_content for r in grounding_th.references)


def test_audit_and_recover_ocr_status_audit_and_dedup(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "audit_and_recover_ocr.py"
    spec = importlib.util.spec_from_file_location("audit_and_recover_ocr", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ws = tmp_path / "ws_audit"
    corpus_dir = ws / "data" / "chem_corpus"
    ocr_dir = corpus_dir / "ocr_outputs"
    ocr_dir.mkdir(parents=True)
    (ws / ".env").write_text("GEMINI_API_KEY=AQ.FakeSecretValueForTestingOnly123456\n", encoding="utf-8")

    # Build 2 byte-identical PDFs: donor completed + duplicate pending recovery
    pdf_a = _build_pdf(tmp_path / "donor.pdf", "Acetonitrile C003")
    pdf_b = tmp_path / "dup.pdf"
    pdf_b.write_bytes(pdf_a.read_bytes())
    sha = compute_sha256(pdf_a)

    md_a = ocr_dir / "spec-c1" / "C003.md"
    js_a = ocr_dir / "spec-c1" / "C003.json"
    md_a.parent.mkdir(parents=True, exist_ok=True)
    md_text = "<!-- page: 1 -->\n\n# C003 Acetonitrile CH3CN\n\nPurity >= 99.75% CAS 75-05-8 (๒๕๖๙)"
    md_a.write_text(md_text, encoding="utf-8")
    js_a.write_text(
        json.dumps(
            markdown_to_marker_json(
                md_text,
                source_path=pdf_a,
                source_sha256=sha,
                collection="spec-c1",
                extraction_method="gemini_ocr",
                usage={"finish_reasons": ["STOP"]},
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    store = OCRCheckpointStore(corpus_dir / "ocr_checkpoint.sqlite")
    store.upsert(
        CheckpointRecord(
            source_path=str(pdf_a),
            collection="spec-c1",
            stem="C003",
            source_sha256=sha,
            chem_tier="chem_core",
            extraction_method="gemini_ocr",
            status="completed",
            page_count=1,
            md_path=str(md_a),
            json_path=str(js_a),
            model_used="gemini-3.5-flash-lite",
        )
    )
    store.upsert(
        CheckpointRecord(
            source_path=str(pdf_b),
            collection="spec-t",
            stem="DUP1",
            source_sha256=sha,
            chem_tier="non_chemical",
            extraction_method="failed",
            status="failed",
            page_count=1,
            error="transient dns",
        )
    )

    manifest_rows = [
        {"source_path": str(pdf_a), "collection": "spec-c1", "stem": "C003", "chem_tier": "chem_core", "sha256": sha},
        {"source_path": str(pdf_b), "collection": "spec-t", "stem": "DUP1", "chem_tier": "non_chemical", "sha256": sha},
    ]
    (corpus_dir / "corpus_manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8"
    )

    st_before = mod.collect_status(ws)
    assert st_before["manifest"]["total_pdfs"] == 2
    assert st_before["ocr_checkpoint"]["by_status"] == {"completed": 1, "failed": 1}

    dedup_res = mod.recover_dedup(ws)
    assert dedup_res == {"recovered_count": 1, "recovered": ["spec-t/DUP1"]}

    audit_res = mod.run_audit(ws)
    assert audit_res["completed_checked"] == 2
    assert audit_res["parse_empty_count"] == 0
    assert audit_res["secret_hit_count"] == 0

    rendered = mod.render_samples(ws, count=2, out_dir=corpus_dir / "_audit_pngs")
    assert len(rendered["rendered"]) == 2
    assert all(Path(item["png"]).exists() for item in rendered["rendered"])
