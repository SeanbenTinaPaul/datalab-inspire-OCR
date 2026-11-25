"""Unit tests for Thai/analytical-chemistry normalization, PyThaiNLP custom dict, and table-safe chunking."""

from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup

from rag_correction_plug.ingest.chunker import TableSafeChunker
from rag_correction_plug.ingest.normalizer import (
    ThaiChemTokenizer,
    build_dual_text_fields,
    detect_numeral_style,
    normalize_chem_thai_text,
)
from rag_correction_plug.schemas import ParsedDocument


def test_thai_numeral_detection_and_chem_normalization() -> None:
    thai_txt = "มาตรฐานน้ำดื่ม ตะกั่ว ≤ ๐.๐๑๐ ug/L ตามประกาศ ๔๑๔ – ทดสอบ"
    assert detect_numeral_style(thai_txt) == "thai"
    assert detect_numeral_style("Lead 7439-92-1 = 0.01 mg/kg") == "arabic"
    assert detect_numeral_style("ฉบับที่ ๑ / 2026") == "mixed"
    assert detect_numeral_style("Chloramphenicol residue") == "none"

    norm = normalize_chem_thai_text(thai_txt, preserve_thai_digits=False)
    assert "0.010" in norm
    assert "414" in norm
    assert "µg/L" in norm
    assert " – " not in norm
    assert "-" in norm

    preserved = normalize_chem_thai_text("ค่า ๐.๐๕ ug/L", preserve_thai_digits=True)
    assert "๐.๐๕" in preserved
    assert "µg/L" in preserved

    subscripts = normalize_chem_thai_text("สูตรทางเคมี CH₃OH และ Na₂HPO₄ เกรด LC/MS")
    assert "CH3OH" in subscripts
    assert "Na2HPO4" in subscripts


def test_pythainlp_custom_dictionary_preserves_chem_and_iso_terms() -> None:
    dict_path = Path(__file__).resolve().parents[1] / "config" / "custom_chem_thai_words.txt"
    tokenizer = ThaiChemTokenizer(custom_dict_path=dict_path)

    sample = (
        "สำนักตรวจสอบคุณภาพสินค้าปศุสัตว์ การตรวจวิเคราะห์คลอแรมเฟนิคอล (CAS 56-75-7) ฟอร์มาลดีไฮด์ "
        "Florfenicol-D3 และ Methanol LC/MS grade ในตัวอย่าง ๕๐๐ ug/kg ตามมาตรฐาน ISO/IEC 17025:2017"
    )
    raw, bm25, style = build_dual_text_fields(sample, tokenizer)
    assert style == "mixed"
    assert detect_numeral_style("ในตัวอย่าง ๕๐๐ ug/kg") == "thai"
    assert "๕๐๐" in raw
    assert "56-75-7" in bm25
    assert "500" in bm25
    assert "µg/kg" in bm25
    assert "ISO/IEC 17025:2017" in bm25
    assert "สำนักตรวจสอบคุณภาพสินค้าปศุสัตว์" in bm25
    assert "Florfenicol-D3" in bm25
    assert "LC/MS grade" in bm25
    assert "คลอแรมเฟนิคอล" in bm25
    assert "ฟอร์มาลดีไฮด์" in bm25


def test_table_safe_chunking_preserves_small_tables_and_repeats_thead_on_split() -> None:
    dict_path = Path(__file__).resolve().parents[1] / "config" / "custom_chem_thai_words.txt"
    tokenizer = ThaiChemTokenizer(custom_dict_path=dict_path)
    chunker = TableSafeChunker(max_tokens=160, overlap_tokens=30, repeat_thead=True)

    # Build a doc with a short table plus an oversized table containing rowspan groups
    rows_html = []
    for i in range(1, 16):
        if i % 3 == 1:
            rows_html.append(
                f'<tr><td rowspan="2">Group-{i}</td><td>Analyte {i} (C11H12Cl2N2O5)</td><td>{i * 0.5:.2f} µg/kg</td></tr>'
            )
            rows_html.append(
                f"<tr><td>Analyte {i}-QC</td><td>PASS</td></tr>"
            )
        else:
            rows_html.append(
                f"<tr><td>Single-{i}</td><td>Nitrate {i}</td><td>{i}.0 mg/L</td></tr>"
            )

    oversized_table = (
        "<table>"
        "<thead><tr><th>Group</th><th>Parameter &amp; Formula</th><th>Limit</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )
    doc = ParsedDocument(
        doc_id="sop_table_test",
        source_path="/tmp/sop.md",
        doc_type="ocr_md",
        file_sha256="deadbeef" * 8,
        title="SOP-LAB-17025",
        raw_markdown_html=f"# Analytical QA Manual\n\n## Heavy Metals Table\n\n{oversized_table}",
    )

    chunks = chunker.chunk_document(doc, tokenizer)
    assert len(chunks) >= 2
    for ch in chunks:
        assert ch.contains_table is True
        assert "Heavy Metals Table" in ch.header_path
        soup = BeautifulSoup(ch.raw_content, "lxml")
        tbl = soup.find("table")
        assert tbl is not None
        thead = tbl.find("thead")
        assert thead is not None
        assert "Parameter" in thead.get_text(" ", strip=True)
        # Verify no rowspan=2 group was split across chunks
        for td in tbl.find_all("td"):
            if td.get("rowspan") == "2":
                tr = td.find_parent("tr")
                assert tr is not None and tr.find_next_sibling("tr") is not None
