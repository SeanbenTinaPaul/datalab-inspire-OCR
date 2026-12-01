"""0-VRAM CPU alignment & deterministic triage (diff, ITEMS_MISSING, CAS mod-10, table math, RAG anomaly)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from chem_rag_builder.chem_miner import extract_cas_candidates
from dual_gpu_ocr.chandra_parser import (
    HEADER_FOOTER_LABELS,
    VISUAL_LABELS,
    ChandraBlock,
)
from dual_gpu_ocr.config import CPUTriageConfig
from rag_correction_plug.ingest.normalizer import detect_numeral_style, normalize_chem_thai_text

_NUM_TOKEN_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_THAI_CONSONANT_ONLY_RE = re.compile(r"[ก-ฮ]+")
# Exclude Thai digits (\u0e50-\u0e59) so ๒๑ vs 21 only triggers NUMERIC_DIFF, not THAI_DIACRITIC_DIFF.
_THAI_FULL_RE = re.compile(r"[\u0e01-\u0e2e\u0e30-\u0e3a\u0e40-\u0e4e]+")
_PAGE_NO_ONLY_RE = re.compile(r"^(?:หน้า\s*)?\d+\s*(?:/\s*\d+|จาก\s*\d+)?$|^-\s*\d+\s*-$")
_URL_OR_PROCURE_NOISE_RE = re.compile(r"(?:https?://\S+|www\.\S+|\be-?bidding\b)", re.IGNORECASE)
_CAS_PATTERN_RE = re.compile(r"\b\d{2,7}-\d{2}-\d\b")
_THAI_CHEM_TRIGGER_RE = re.compile(
    r"(?:กรด|ด่าง|สารเคมี|สารละลาย|สารมาตรฐาน|โลหะหนัก|ตะกั่ว|ปรอท|แคดเมียม|สารหนู|"
    r"ไนเตรต|ซัลเฟต|คลอไรด์|ฟอสเฟต|แอมโมเนีย|ไนโตรเจน|เมทานอล|เอทานอล|อะซิโตไนไตรล์|"
    r"เมลามีน|ฟอร์มาลดีไฮด์|ไซยาไนด์|ฟอร์มาลิน)"
)
_CHEM_TRIGGER_RE = re.compile(
    r"(?:\bCAS\b|\d{2,7}-\d{2}-\d|ISO\s*/\s*IEC|"
    r"\b(?:HPLC|UHPLC|LC[\s/-]?MS|GC[\s/-]?MS|ICP(?:-[A-Z]+)?|FTIR|AOAC|APHA|EPA|ASTM|USP|"
    r"ppm|ppb|ppt|mg/L|µg/L|ug/L|ng/mL|mg/kg|µg/kg|ug/kg|mol/L|AR\s*grade|HPLC\s*grade|pH)\b|"
    r"\b[A-Za-z0-9-]{3,}(?:itr[1il]le|itrile|phenol|benzene|toluene|methanol|ethanol|acetone|"
    r"hexane|formalin|amide|amine|azole|oxide|acid|sulfate|sulphate|nitrate|chloride|"
    r"bromide|phosphate|acetate|carbonate|cyanide|ium|ate|ide|anol)\b|"
    r"กรด|ด่าง|สารเคมี|สารละลาย|สารมาตรฐาน|โลหะหนัก|ตะกั่ว|ปรอท|แคดเมียม|สารหนู|"
    r"ไนเตรต|ซัลเฟต|คลอไรด์|ฟอสเฟต|แอมโมเนีย|ไนโตรเจน|เมทานอล|เอทานอล|อะซิโตไนไตรล์|"
    r"เมลามีน|ฟอร์มาลดีไฮด์|ไซยาไนด์|ฟอร์มาลิน)",
    re.IGNORECASE,
)
_TOTAL_ROW_RE = re.compile(
    r"(?:รวมทั้งสิ้น|รวมเป็นเงิน|ราคารวม|รวมสุทธิ|รวมทั้งหมด|\bgrand\s*total\b|\bsubtotal\b|\btotal\b|^รวม\b)",
    re.IGNORECASE,
)


class FlaggedBlockRecord(BaseModel):
    """Single flagged region queued for Phase-2 Multimodal + Hybrid-RAG repair."""

    page_num: int
    block_idx: int
    block_id: str
    category: str
    bbox_norm: list[int]
    raw_text: str
    raw_html: str
    model2_aligned_text: str = ""
    min_prob: float | None = None
    issues: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    preprocess_mode: str = "crop_pad12"
    similarity_score: float | None = None


class PageTriageResult(BaseModel):
    """Summary of CPU deterministic triage for one page."""

    page_num: int
    total_blocks: int
    flagged_blocks: list[FlaggedBlockRecord] = Field(default_factory=list)
    issue_counts: dict[str, int] = Field(default_factory=dict)
    items_missing_spans: list[str] = Field(default_factory=list)


def _normalize_for_align(text: str) -> str:
    norm = normalize_chem_thai_text(text or "", preserve_thai_digits=False)
    return re.sub(r"\s+", " ", norm).strip()


def _extract_numeric_tokens(text: str) -> list[str]:
    norm = normalize_chem_thai_text(text or "", preserve_thai_digits=False)
    tokens: list[str] = []
    for raw in _NUM_TOKEN_RE.findall(norm):
        cleaned = raw.replace(",", "")
        if cleaned.endswith("."):
            cleaned = cleaned[:-1]
        if cleaned:
            tokens.append(cleaned)
    return tokens


def _expand_to_word_bounds(text: str, start: int, end: int) -> str:
    n = len(text)
    s = max(0, min(start, n))
    e = max(s, min(end, n))
    while s > 0 and not text[s - 1].isspace():
        s -= 1
    while e < n and not text[e].isspace():
        e += 1
    return text[s:e].strip()


def _thai_diacritic_mismatch(m1_text: str, m2_text: str) -> bool:
    """Detect differing Thai tone marks/vowels when consonants are nearly identical."""
    m1_norm = normalize_chem_thai_text(m1_text or "", preserve_thai_digits=False)
    m2_norm = normalize_chem_thai_text(m2_text or "", preserve_thai_digits=False)
    m1_full = "".join(_THAI_FULL_RE.findall(m1_norm))
    m2_full = "".join(_THAI_FULL_RE.findall(m2_norm))
    if len(m1_full) < 6 or len(m2_full) < 6 or m1_full == m2_full:
        return False
    m1_cons = "".join(_THAI_CONSONANT_ONLY_RE.findall(m1_norm))
    m2_cons = "".join(_THAI_CONSONANT_ONLY_RE.findall(m2_norm))
    if not m1_cons or not m2_cons:
        return False
    cons_sim = fuzz.ratio(m1_cons, m2_cons)
    full_sim = fuzz.ratio(m1_full, m2_full)
    # Require full-character similarity to trail consonant similarity so a single swapped/dropped
    # tone mark in long Thai clauses is caught while isolated consonant diffs are handled elsewhere.
    return cons_sim >= 96.0 and (full_sim + 0.3) < cons_sim


def _parse_cell_float(cell_text: str) -> float | None:
    norm = normalize_chem_thai_text(cell_text or "", preserve_thai_digits=False).strip()
    if not norm:
        return None
    # Reject dates, CAS numbers, and multi-hyphen codes
    if re.search(r"\d+[-/]\d+[-/]\d+", norm):
        return None
    cleaned = re.sub(r"(?:บาท|baht|thb|usd|\$)", "", norm, flags=re.IGNORECASE).strip()
    if not re.fullmatch(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", cleaned):
        return None
    try:
        return float(cleaned.replace(",", ""))
    except ValueError:
        return None


def check_table_arithmetic(html_str: str) -> list[str]:
    """Verify row products (qty * unit_price == subtotal) and column total rows in HTML tables."""
    if not html_str or "<table" not in html_str.lower():
        return []
    soup = BeautifulSoup(html_str, "html.parser")
    findings: list[str] = []

    for tbl_idx, tbl in enumerate(soup.find_all("table")):
        rows = tbl.find_all("tr")
        if len(rows) < 2:
            continue

        grid: list[list[str]] = []
        has_span = False
        for tr in rows:
            cells = tr.find_all(["th", "td"], recursive=False)
            row_vals: list[str] = []
            for cell in cells:
                if int(cell.get("colspan", 1)) > 1 or int(cell.get("rowspan", 1)) > 1:
                    has_span = True
                row_vals.append(cell.get_text(" ", strip=True))
            if row_vals:
                grid.append(row_vals)

        if len(grid) < 2:
            continue

        # Identify column roles from first header row when column count is consistent
        headers_low = [h.lower() for h in grid[0]]
        qty_col = next((i for i, h in enumerate(headers_low) if any(k in h for k in ("จำนวน", "qty", "quantity"))), None)
        price_col = next(
            (i for i, h in enumerate(headers_low) if any(k in h for k in ("ราคาต่อหน่วย", "unit price", "หน่วยละ"))),
            None,
        )
        amt_col = next(
            (i for i, h in enumerate(headers_low) if any(k in h for k in ("รวมเงิน", "เป็นเงิน", "จำนวนเงิน", "amount", "subtotal", "ราคารวม"))),
            None,
        )

        # Row-wise product check when explicit qty/price/amount columns exist
        if qty_col is not None and price_col is not None and amt_col is not None:
            for r_idx, row in enumerate(grid[1:], start=1):
                if _TOTAL_ROW_RE.search(" ".join(row)):
                    continue
                if max(qty_col, price_col, amt_col) >= len(row):
                    continue
                q = _parse_cell_float(row[qty_col])
                p = _parse_cell_float(row[price_col])
                a = _parse_cell_float(row[amt_col])
                if q is not None and p is not None and a is not None and a > 0:
                    expected = q * p
                    tol = max(0.05, 0.005 * abs(expected))
                    if abs(expected - a) > tol:
                        findings.append(
                            f"table[{tbl_idx}] row {r_idx}: {q} * {p} = {expected:.2f} != {a:.2f}"
                        )

        # Column sum check on explicit Total/รวม rows (only on non-colspan aligned grids or right-aligned last col)
        if not has_span and len({len(r) for r in grid}) == 1 and len(grid[0]) >= 2:
            ncols = len(grid[0])
            for c_idx in range(ncols):
                running_vals: list[float] = []
                for r_idx, row in enumerate(grid[1:], start=1):
                    row_joined = " ".join(row)
                    val = _parse_cell_float(row[c_idx])
                    if _TOTAL_ROW_RE.search(row_joined):
                        if val is not None and len(running_vals) >= 2:
                            col_sum = sum(running_vals)
                            tol = max(0.05, 0.005 * max(abs(col_sum), abs(val), 1.0))
                            if abs(col_sum - val) > tol:
                                findings.append(
                                    f"table[{tbl_idx}] col {c_idx} total row {r_idx}: sum={col_sum:.2f} != reported={val:.2f}"
                                )
                        break
                    if val is not None:
                        running_vals.append(val)
        else:
            # Handle colspan summary rows by checking rightmost numeric column
            right_vals: list[float] = []
            for r_idx, row in enumerate(grid[1:], start=1):
                if not row:
                    continue
                row_joined = " ".join(row)
                val = _parse_cell_float(row[-1])
                if _TOTAL_ROW_RE.search(row_joined):
                    if val is not None and len(right_vals) >= 2:
                        col_sum = sum(right_vals)
                        tol = max(0.05, 0.005 * max(abs(col_sum), abs(val), 1.0))
                        if abs(col_sum - val) > tol:
                            findings.append(
                                f"table[{tbl_idx}] last-col total row {r_idx}: sum={col_sum:.2f} != reported={val:.2f}"
                            )
                    break
                if val is not None:
                    right_vals.append(val)

    return findings


class OptionalOCRErrorDetector:
    """Lazy CPU DistilBERT garbled-text scorer (`datalab-to/ocr_error_detection`)."""

    def __init__(self, model_dir: Path | None) -> None:
        self.model_dir = model_dir
        self._pipeline: Any = None
        self._load_failed = False

    def is_available(self) -> bool:
        return self.model_dir is not None and self.model_dir.exists() and not self._load_failed

    def score_error_prob(self, text: str) -> float | None:
        if not text or len(text.strip()) < 15 or not self.is_available():
            return None
        if self._pipeline is None:
            try:
                from transformers import pipeline

                self._pipeline = pipeline(
                    "text-classification",
                    model=str(self.model_dir),
                    tokenizer=str(self.model_dir),
                    device=-1,
                    local_files_only=True,
                )
            except Exception:
                self._load_failed = True
                return None
        try:
            res = self._pipeline(text[:1024], truncation=True)
            if isinstance(res, list) and res:
                item = res[0]
                label = str(item.get("label", "")).upper()
                score = float(item.get("score", 0.0))
                # Typical labels: LABEL_1 / ERROR / GARBLED vs LABEL_0 / CLEAN
                if "ERR" in label or "GARB" in label or label.endswith("_1"):
                    return score
                return 1.0 - score
        except Exception:
            return None
        return None


def triage_page(
    *,
    page_num: int,
    blocks: list[ChandraBlock],
    model2_plain_text: str,
    config: CPUTriageConfig,
    rag_plugin: Any | None = None,
    error_detector: OptionalOCRErrorDetector | None = None,
    keep_header_footer: bool = False,
) -> PageTriageResult:
    """Run all 0-VRAM deterministic triage checks on a single page."""
    m2_norm = _normalize_for_align(model2_plain_text)
    covered = [False] * len(m2_norm)
    flagged: list[FlaggedBlockRecord] = []
    issue_counts: dict[str, int] = {}

    band_low, band_high = (
        (float(config.rag_anomaly_score_band[0]), float(config.rag_anomaly_score_band[1]))
        if len(config.rag_anomaly_score_band) >= 2
        else (55.0, 98.0)
    )

    last_text_block: ChandraBlock | None = None

    for blk in blocks:
        if blk.category == "Blank-Page":
            continue
        if not keep_header_footer and blk.category in HEADER_FOOTER_LABELS:
            continue
        if blk.category in VISUAL_LABELS:
            continue

        last_text_block = blk
        issues: list[str] = []
        details: dict[str, Any] = {}
        b_norm = _normalize_for_align(blk.text)
        m2_slice = ""
        sim_score: float | None = None

        if not b_norm:
            issues.append("MODEL1_EMPTY")
        elif m2_norm:
            if len(b_norm) <= len(m2_norm):
                aln = fuzz.partial_ratio_alignment(b_norm, m2_norm)
                if aln is not None:
                    sim_score = round(float(aln.score), 2)
                    if sim_score >= 60.0:
                        for pos in range(max(0, aln.dest_start), min(len(m2_norm), aln.dest_end)):
                            covered[pos] = True
                        m2_slice = _expand_to_word_bounds(m2_norm, aln.dest_start, aln.dest_end)
            else:
                sim_score = round(float(fuzz.ratio(b_norm, m2_norm)), 2)
                if sim_score >= 60.0:
                    for pos in range(len(m2_norm)):
                        covered[pos] = True
                    m2_slice = m2_norm

            if m2_slice:
                m1_nums = _extract_numeric_tokens(b_norm)
                m2_nums = _extract_numeric_tokens(m2_slice)
                if m1_nums != m2_nums:
                    issues.append("NUMERIC_DIFF")
                    details["numeric_diff"] = {"m1": m1_nums, "m2": m2_nums}

                m1_style = detect_numeral_style(blk.text)
                if m1_style != "none" and detect_numeral_style(model2_plain_text) == "thai" and m1_style == "arabic":
                    # Preserve numeral fidelity notice only when block is Thai context
                    details["numeral_style_m1"] = m1_style

                if len(b_norm) >= 8 and sim_score is not None and sim_score < 92.0:
                    issues.append("TEXT_DIFF")
                    details["similarity"] = sim_score

                if _thai_diacritic_mismatch(blk.text, m2_slice):
                    issues.append("THAI_DIACRITIC_DIFF")
            elif len(b_norm) >= 8:
                issues.append("TEXT_DIFF")
                details["similarity"] = sim_score

        # 2. CAS mod-10 check (catches correlated errors even if M1 == M2)
        if config.enable_cas_mod10_check:
            cas_results = extract_cas_candidates(f"{blk.text}\n{m2_slice}")
            invalid_cas = [
                {"raw": c.raw, "normalized": c.normalized, "reason": c.reason}
                for c in cas_results
                if not c.is_valid
            ]
            if invalid_cas:
                issues.append("CAS_MOD10_INVALID")
                details["invalid_cas"] = invalid_cas

        # 3. Table arithmetic reconciliation
        if config.enable_table_arithmetic_check and (blk.category == "Table" or "<table" in blk.html.lower()):
            math_errs = check_table_arithmetic(blk.html)
            if math_errs:
                issues.append("TABLE_MATH_MISMATCH")
                details["table_math_errors"] = math_errs

        # 4. RAG fuzzy glossary anomaly band [55, 98]
        if config.enable_rag_fuzzy_anomaly_check and rag_plugin is not None:
            rag_query_text = re.sub(r"\s+", " ", _URL_OR_PROCURE_NOISE_RE.sub(" ", blk.text)).strip()
            if rag_query_text and _CHEM_TRIGGER_RE.search(rag_query_text):
                has_cas_pattern = bool(_CAS_PATTERN_RE.search(rag_query_text))
                has_thai_chem = bool(_THAI_CHEM_TRIGGER_RE.search(rag_query_text))
                raw_ents = rag_plugin.chem_store.lookup(
                    rag_query_text,
                    top_k=3,
                    score_cutoff=band_low,
                )
                ents = [
                    e
                    for e in raw_ents
                    if not ("cas_no" in str(e.matched_via).lower() and not has_cas_pattern)
                    and not (
                        str(e.matched_via) == "rapidfuzz:thai_standard_name"
                        and float(e.match_score) < 75.0
                        and not has_thai_chem
                    )
                ]
                if ents:
                    top_score = float(ents[0].match_score)
                    if band_low <= top_score <= band_high:
                        issues.append("RAG_FUZZY_ANOMALY")
                        details["rag_candidates"] = [
                            {
                                "chem_id": e.chem_id,
                                "canonical_name": e.canonical_name,
                                "cas_no": e.cas_no,
                                "score": e.match_score,
                                "via": e.matched_via,
                            }
                            for e in ents
                        ]

        # 5. Optional DistilBERT OCR error detector on CPU
        if error_detector is not None and error_detector.is_available():
            err_prob = error_detector.score_error_prob(blk.text)
            if err_prob is not None and err_prob >= 0.75:
                issues.append("GARBLED_TEXT")
                details["ocr_error_prob"] = round(err_prob, 4)

        if issues:
            dedup_issues = list(dict.fromkeys(issues))
            for iss in dedup_issues:
                issue_counts[iss] = issue_counts.get(iss, 0) + 1
            flagged.append(
                FlaggedBlockRecord(
                    page_num=page_num,
                    block_idx=blk.block_idx,
                    block_id=blk.block_id,
                    category=blk.category,
                    bbox_norm=blk.bbox_norm,
                    raw_text=blk.text,
                    raw_html=blk.html,
                    model2_aligned_text=m2_slice,
                    min_prob=blk.min_prob,
                    issues=dedup_issues,
                    details=details,
                    similarity_score=sim_score,
                )
            )

    # 6. Check uncovered spans in Model 2 plain text -> ITEMS_MISSING
    missing_spans: list[str] = []
    if config.flag_items_missing and m2_norm:
        idx = 0
        n = len(m2_norm)
        while idx < n:
            if covered[idx]:
                idx += 1
                continue
            end = idx
            while end < n and not covered[end]:
                end += 1
            span = m2_norm[idx:end].strip(" ,.;:-")
            non_ws = len(re.sub(r"\s+", "", span))
            if non_ws >= 25 and not _PAGE_NO_ONLY_RE.match(span):
                missing_spans.append(span)
            idx = end

        if missing_spans:
            issue_counts["ITEMS_MISSING"] = issue_counts.get("ITEMS_MISSING", 0) + len(missing_spans)
            page_idx = max(0, page_num - 1)
            for s_idx, span in enumerate(missing_spans):
                # Synthetic full-page missing-item flag (never overwrites an unrelated text block)
                flagged.append(
                    FlaggedBlockRecord(
                        page_num=page_num,
                        block_idx=-1,
                        block_id=f"/page/{page_idx}/Missing/{s_idx}",
                        category="Text",
                        bbox_norm=[0, 0, 1000, 1000],
                        raw_text="",
                        raw_html="",
                        model2_aligned_text=span,
                        issues=["ITEMS_MISSING"],
                        details={
                            "missing_span": span,
                            "missing_span_index": s_idx,
                            "nearest_block_id": last_text_block.block_id if last_text_block else None,
                        },
                        preprocess_mode="fullpage_missing_pad12",
                    )
                )

    return PageTriageResult(
        page_num=page_num,
        total_blocks=len(blocks),
        flagged_blocks=flagged,
        issue_counts=issue_counts,
        items_missing_spans=missing_spans,
    )


def append_ledger_records(ledger_path: Path, records: list[dict[str, Any]]) -> None:
    """Append JSONL audit records to `data/phase1_audit_ledger.jsonl`."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
