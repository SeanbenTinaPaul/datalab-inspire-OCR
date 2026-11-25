"""Unit tests for multi-format parsers (.docx/.xlsx/OCR JSON), LanceDB upsert, and VLM figure captioner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from openpyxl import Workbook
from openpyxl.drawing.image import Image as OpenpyxlImage
from PIL import Image

from rag_correction_plug.ingest.chunker import TableSafeChunker
from rag_correction_plug.ingest.figure_captioner import FigureCaptioner
from rag_correction_plug.ingest.indexer import IncrementalLanceIndexer
from rag_correction_plug.ingest.normalizer import ThaiChemTokenizer
from rag_correction_plug.ingest.parsers import parse_document, parse_xlsx
from rag_correction_plug.retriever.hybrid_rag import HybridRAGRetriever
from rag_correction_plug.retriever.models import create_embedder, create_reranker
from rag_correction_plug.runtime import RAGSettings


def _build_minimal_pdf_bytes(text: str = "") -> bytes:
    stream_data = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n".encode("latin-1") if text else b""
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
            + stream_data
            + b"endstream\nendobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


def _make_sample_png(path: Path) -> Path:
    img = Image.new("RGB", (64, 48), color=(30, 110, 180))
    img.save(path, format="PNG")
    return path


def test_multiformat_parsers_docx_xlsx_and_ocr_json(tmp_path: Path) -> None:
    figures_dir = tmp_path / "figures"
    png_path = _make_sample_png(tmp_path / "chromatogram.png")

    # 1. Synthetic .docx with table & embedded image (parsed natively via python-docx fallback)
    docx_path = tmp_path / "qa_sop.docx"
    d = DocxDocument()
    d.add_heading("SOP-01: Lead Analysis by ICP-MS", level=1)
    d.add_paragraph("Reference limit for drinking water: <= 0.01 mg/L per MOPH No. 414.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Analyte"
    tbl.cell(0, 1).text = "CAS"
    tbl.cell(1, 0).text = "Lead (Pb)"
    tbl.cell(1, 1).text = "7439-92-1"
    d.add_picture(str(png_path))
    d.save(str(docx_path))

    parsed_docx = parse_document(docx_path, figures_dir=figures_dir, prefer_docling=False)
    assert parsed_docx.doc_type == "docx"
    assert "7439-92-1" in parsed_docx.raw_markdown_html
    assert "<table" in parsed_docx.raw_markdown_html
    assert len(parsed_docx.figures) == 1
    assert Path(parsed_docx.figures[0].image_path).exists()

    # 2. Synthetic multi-sheet .xlsx preserving colspan/rowspan and embedded image
    xlsx_path = tmp_path / "lab_results.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "HeavyMetals"
    ws["A1"] = "Sample Group"
    ws["B1"] = ""
    ws.merge_cells("A1:B1")
    ws["C1"] = "Result"
    ws["A2"] = "Water"
    ws["B2"] = "Lead (7439-92-1)"
    ws["C2"] = "0.004 mg/L"
    ws["B3"] = "Cadmium (7440-43-9)"
    ws["C3"] = "0.001 mg/L"
    ws.merge_cells("A2:A3")
    ws.add_image(OpenpyxlImage(str(png_path)), "E2")
    wb.save(str(xlsx_path))

    parsed_xlsx = parse_xlsx(xlsx_path, figures_dir=figures_dir)
    assert parsed_xlsx.doc_type == "xlsx"
    soup = BeautifulSoup(parsed_xlsx.raw_markdown_html, "lxml")
    assert soup.find(attrs={"colspan": "2"}) is not None
    assert soup.find(attrs={"rowspan": "2"}) is not None
    assert len(parsed_xlsx.figures) >= 1
    assert Path(parsed_xlsx.figures[0].image_path).exists()

    # 3. Upstream datalab-inspire-OCR Marker JSON
    ocr_json_path = tmp_path / "marker_out.json"
    ocr_json_path.write_text(
        json.dumps(
            {
                "checkpoint_id": "ckpt_001",
                "chunks": {
                    "blocks": [
                        {
                            "id": "/page/0/SectionHeader/0",
                            "block_type": "SectionHeader",
                            "html": "<h1>Certificate of Analysis</h1>",
                        },
                        {
                            "id": "/page/0/Table/1",
                            "block_type": "Table",
                            "html": "<table><thead><tr><th>Compound</th><th>MRL</th></tr></thead><tbody><tr><td>Chloramphenicol</td><td>0.15 µg/kg</td></tr></tbody></table>",
                        },
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    parsed_json = parse_document(ocr_json_path, figures_dir=figures_dir)
    assert parsed_json.doc_type == "ocr_json"
    assert "Chloramphenicol" in parsed_json.raw_markdown_html
    assert "<table" in parsed_json.raw_markdown_html


def test_incremental_lancedb_upsert_and_hybrid_rrf_search(tmp_path: Path) -> None:
    settings = RAGSettings.for_workspace(tmp_path)
    tokenizer = ThaiChemTokenizer(settings.custom_dict_path)
    embedder = create_embedder(settings)
    reranker = create_reranker(settings)
    indexer = IncrementalLanceIndexer(settings=settings, embedder=embedder, tokenizer=tokenizer)
    retriever = HybridRAGRetriever(
        settings=settings,
        indexer=indexer,
        embedder=embedder,
        reranker=reranker,
        tokenizer=tokenizer,
    )

    sop_md = tmp_path / "sop_lead.md"
    sop_md.write_text(
        "# SOP-ICP-MS-01\n\n"
        "การวิเคราะห์ตะกั่ว Lead (CAS 7439-92-1) ในตัวอย่างน้ำบริโภค "
        "ค่าขีดจำกัดมาตรฐาน MOPH 414 คือ 0.01 mg/L (10 µg/L).\n\n"
        + ("รายละเอียดภาคผนวกควบคุมคุณภาพ " * 200),
        encoding="utf-8",
    )

    res1 = indexer.ingest_file(sop_md)
    assert res1.status == "inserted"
    assert res1.chunks_written >= 1
    assert indexer.count_chunks() == res1.chunks_written

    # Second run with identical bytes skips re-embedding
    res2 = indexer.ingest_file(sop_md)
    assert res2.status == "unchanged"
    assert res2.chunks_written == 0

    # Updating the file to smaller content deletes stale chunks and replaces them cleanly
    sop_md.write_text(
        "# SOP-ICP-MS-01 (Rev 2)\n\n"
        "ตะกั่ว Lead CAS 7439-92-1 ปรับวิธีทดสอบเป็น EPA 200.8 ขีดจำกัด 0.005 mg/L.",
        encoding="utf-8",
    )
    res3 = indexer.ingest_file(sop_md)
    assert res3.status == "updated"
    assert res3.chunks_written == 1
    assert indexer.count_chunks() == 1

    hits, diag = retriever.search("ตะกั่ว 7439-92-1", surrounding_context="MOPH 0.005 mg/L", top_k=3)
    assert len(hits) == 1
    assert "EPA 200.8" in hits[0].raw_content
    assert "0.005 mg/L" in hits[0].raw_content
    assert diag["mode"] == "hybrid_rrf"


def test_figure_captioner_airgap_and_mocked_loopback(tmp_path: Path) -> None:
    # Block external hosts
    try:
        FigureCaptioner(base_url="https://api.openai.com/v1")
        assert False, "Expected ValueError for non-loopback host"
    except ValueError as exc:
        assert "air-gap" in str(exc).lower()

    png_path = _make_sample_png(tmp_path / "gc_ms_peak.png")

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith("http://127.0.0.1:8080/v1/chat/completions")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "LC-MS/MS chromatogram showing Chloramphenicol peak at RT 4.12 min (0.15 µg/kg MRL)."
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(_mock_handler)
    captioner = FigureCaptioner(base_url="http://127.0.0.1:8080/v1", transport=transport)
    fig = asyncio.run(captioner.caption_figure(png_path, context_hint="DLD SOP"))
    assert "Chloramphenicol" in fig.caption_text
    assert fig.image_path == str(png_path.resolve())


def test_dld_multirow_excel_thead_and_pdf_routing(tmp_path: Path) -> None:
    figures_dir = tmp_path / "figures"

    # 1. Multi-row title banner + 2-row merged header Excel sheet (mirrors DLD ตาราง 3 layout)
    xlsx_path = tmp_path / "dld_tor_table.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "ตาราง3"
    ws["A1"] = "ตารางที่ 3 สรุปผู้เสนอราคาที่ได้รับการคัดเลือก"
    ws.merge_cells("A1:D1")
    ws["A2"] = "โครงการประกวดราคาซื้อวัสดุวิทยาศาสตร์ จำนวน 22 รายการ"
    ws.merge_cells("A2:D2")

    # 2-row column header (rows 3-4)
    ws["A3"] = "ลำดับ"
    ws.merge_cells("A3:A4")
    ws["B3"] = "รายการสารเคมี"
    ws.merge_cells("B3:B4")
    ws["C3"] = "วงเงินประมาณการ"
    ws.merge_cells("C3:D3")
    ws["C4"] = "ราคา/หน่วย"
    ws["D4"] = "รวมเป็นเงิน"

    for i in range(1, 18):
        r = 4 + i
        ws.cell(r, 1, i)
        ws.cell(r, 2, f"Methanol LC/MS grade (Item {i}, CAS 67-56-1)")
        ws.cell(r, 3, 299.60)
        ws.cell(r, 4, 299.60 * i)
    wb.save(str(xlsx_path))

    parsed_xlsx = parse_xlsx(xlsx_path, figures_dir=figures_dir)
    assert "### ตารางที่ 3 สรุปผู้เสนอราคา" in parsed_xlsx.raw_markdown_html
    soup = BeautifulSoup(parsed_xlsx.raw_markdown_html, "lxml")
    thead = soup.find("thead")
    assert thead is not None
    thead_rows = thead.find_all("tr")
    assert len(thead_rows) == 2
    assert "วงเงินประมาณการ" in thead.get_text(" ", strip=True)
    assert "ราคา/หน่วย" in thead.get_text(" ", strip=True)

    tokenizer = ThaiChemTokenizer()
    chunker = TableSafeChunker(max_tokens=160, overlap_tokens=20, repeat_thead=True)
    table_chunks = chunker.chunk_document(parsed_xlsx, tokenizer)
    assert len(table_chunks) >= 2
    for ch in table_chunks:
        ch_soup = BeautifulSoup(ch.raw_content, "lxml")
        assert len(ch_soup.find("thead").find_all("tr")) == 2

    # 2. Digital vs scanned PDF routing (0 GB VRAM CPU check)
    ingest_dir = tmp_path / "pdf_drop"
    ingest_dir.mkdir()
    scanned_pdf = ingest_dir / "scanned_tor.pdf"
    scanned_pdf.write_bytes(_build_minimal_pdf_bytes(""))
    digital_pdf = ingest_dir / "digital_spec.pdf"
    digital_pdf.write_bytes(
        _build_minimal_pdf_bytes("Methanol LC/MS grade CAS 67-56-1 ISO/IEC 17025:2017")
    )

    settings = RAGSettings.for_workspace(tmp_path / "rag_ws", prefer_docling=False)
    embedder = create_embedder(settings)
    indexer = IncrementalLanceIndexer(settings=settings, embedder=embedder, tokenizer=tokenizer)
    results = indexer.ingest_directory(ingest_dir)
    by_name = {Path(r.source_path).name: r for r in results}

    assert by_name["scanned_tor.pdf"].status == "needs_ocr"
    assert by_name["scanned_tor.pdf"].chunks_written == 0
    assert by_name["digital_spec.pdf"].status == "inserted"
    assert by_name["digital_spec.pdf"].chunks_written == 1
