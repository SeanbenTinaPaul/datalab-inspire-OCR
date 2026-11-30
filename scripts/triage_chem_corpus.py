"""Triage all DLD specification PDFs across `downloads` and `downloads_science`.

Inspects every PDF using `pypdfium2` + text-quality heuristics (page count,
selectable characters, broken Thai PUA/CMap glyphs `\uf700-\uf7ff`, garbled runs,
and table indicators), enriches with official DLD catalog titles when reachable
(with deterministic offline fallback), and writes:
  - data/chem_corpus/corpus_manifest.jsonl
  - data/chem_corpus/corpus_summary.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import unicodedata

from bs4 import BeautifulSoup
import httpx
import pypdfium2 as pdfium


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOWNLOADS_DIR = Path(r"E:\side_projects\spec_downloader\downloads")
DEFAULT_SCIENCE_DIR = Path(r"E:\side_projects\spec_downloader\downloads_science")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "chem_corpus"

DLD_CATALOG_URLS: dict[str, str] = {
    "spec-c1": "https://qcontrol.dld.go.th/index.php/th/dawnhold/spekh/spekh-wasdu-withyasastr/spec-c1",
    "spec-g": "https://qcontrol.dld.go.th/index.php/th/dawnhold/spekh/spekh-wasdu-withyasastr/spec-g",
    "spec-t": "https://qcontrol.dld.go.th/index.php/th/dawnhold/spekh/spekh-wasdu-withyasastr/spec-t",
    "spec-khruphanth-withyasastr-pi-2569": (
        "https://qcontrol.dld.go.th/index.php/th/dawnhold/spekh/"
        "spekh-khruphanth-withyasastr/spec-khruphanth-withyasastr-pi-2569"
    ),
}

_THAI_RE = re.compile(r"[\u0e00-\u0e7f]")
_THAI_PUA_RE = re.compile(r"[\uf700-\uf7ff]")
_ALL_PUA_RE = re.compile(r"[\ue000-\uf8ff]")
_GARBLED_RUN_RE = re.compile(
    r"(?:[\uf700-\uf7ff]{2,}|\ufffd{2,}|/cid:\d+|\?{3,}|[\x00-\x08\x0b\x0c\x0e-\x1f]{2,})"
)
_LONE_COMBINING_RE = re.compile(r"(?:^|\s)[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")
_MULTI_COL_LINE_RE = re.compile(r"\S\s{3,}\S|\t|\|")
_TABLE_KEYWORD_RE = re.compile(
    r"(?:<table\b|ลำดับที่?|รายการ|คุณลักษณะเฉพาะ|หน่วยนับ?|หมายเหตุ|ข้อกำหนดทางเทคนิค)",
    re.IGNORECASE,
)

# Policy / non-technical boilerplate filename markers
_POLICY_FILENAME_TOKENS = ("pdpa", "policy", "krut_", "privacy", "cookie")

# Table-driven keyword rules for chem_tier classification (lowercased substrings)
SPEC_T_CORE_KEYWORDS: tuple[str, ...] = (
    "hplc", "uhplc", "gc column", "guard column", "tlc plate", "immunoaffinity",
    "spe ", "solid phase", "florisil", "kieselguhr", "reversed phase", "solid loader",
    "silica column", "activated carbon column", "เรซิ่น", "imac",
    "reagent", "eluent", "calibration", "tuning solution", "setup solution",
    "reference material", "standardisation", "buffer", "dye", "surfactant",
    "staining medium", "soaking solution", "rinse solution", "clean solution",
    "detergent", "enzyme", "liquid nitrogen", "oxygen gas", "น้ำยา", "สารละลาย",
    "ตัวทำละลาย", "adjustment sample", "particle control sample", "zero liquid",
    "icp-ms", "lc-ms", "gc-ms", "amalgamator", "catalyst tube", "sample heating tube",
    "sample boats", "electrode", "nebulizer", "torch", "alumina injector", "filament",
    "ferrule", "baffle liner", "inlet liner", "septum", "knitted reactor", "glass traps",
    "gas clean", "หลอดย่อยตัวอย่าง", "valve rotor", "valve stator", "needle seal",
    "heater assy", "extraction cup", "stainless steel union", "peek tube", "fingertight fitting",
    "mass spectrometer",
)
SPEC_T_SECONDARY_KEYWORDS: tuple[str, ...] = (
    "extraction beaker", "melting point", "syringe", "vacuum manifold",
    "cap filtration", "screw cap", "peristaltic pump tubing", "roughing pump oil",
    "front end cleaning", "gc vial tip", "จานหมุน", "ปลอกนิรภัย", "nebulizer cleaner",
)
SPEC_T_NON_CHEM_KEYWORDS: tuple[str, ...] = (
    "dsub", "adaptor for", "adapter for", "ring sieve", "distance seive", "immersion prt",
)

SPEC_G_CORE_KEYWORDS: tuple[str, ...] = (
    "colistin", "corticosteroid", "ractopamine", "sulfamethazine", "chloramphenicol",
    "fluoroquinolones", "ivermectin", "sulfonamides", "tetracycline", "beta-lactams",
    "macrolides", "neomycin", "aminoglycosides", "β-agonists", "b-agonist", "melamine",
    "carazolol", "promazine", "aflatoxin", "alkaline phosphatase", "สารต้านจุลชีพในน้ำนม",
    "ph electrode", "ph indicator", "activated carbon filter", "แผ่นกรองไอระเหยสารเคมี",
    "mobile phase safety", "concentrated acids", "กรดเข้มข้น", "acetone wash bottle",
    "methanol wash bottle", "ethanol wash bottle", "distilled water wash bottle",
    "pfas analysis", "bicinchoninc acid", "bicinchoninic acid",
)
SPEC_G_SECONDARY_KEYWORDS: tuple[str, ...] = (
    "burette", "volumetric flask", "volumetric pipette", "volumetric pipete",
    "graduated pipette", "separatory funnel", "evaporating dish", "weighing bottle",
    "desiccator", "autosampler", "recovery vial", "vial, amber", "glass insert",
    "membrane filter", "filter paper", "glass microfiber", "crimp cap",
    "กระดาษชั่งสาร", "กระดาษดูดซับสาร", "dispenser", "waste exhaust filter",
    "wase safety", "หน้ากากกรอง", "cuvette", "dna", "pcr", "primer", "ไพรเมอร์",
    "โพรบ", "probe", "ligase", "restriction enzyme", "vector", "antibody",
    "anti-", "พลาสมิด", "flow cell", "sequencing", "dialysis membrane",
    "animo acid", "amino acid", "ดีเอ็นเอ", "สารพันธุกรรม", "charm analyzer",
)

SCIENCE_CORE_KEYWORDS: tuple[str, ...] = (
    "uhplc", "hplc", "liquid chromatography", "ลิควิดโครมาโตกราฟ",
    "lc-ms-ms", "lc-ms/ms", "gc-ms", "icp-ms", "icp-oes", "maldi-tof",
    "มัลดิทอฟแมสสเปกโตรมิเตอร์", "spectrophotometer", "การดูดกลืนแสง",
    "refractive index detector", "ความเป็นกรด-ด่าง", "ความเป็นกรดด่าง",
    "ค่าการนำไฟฟ้า", "ปริมาณออกซิเจน", "วิเคราะห์โลหะหนัก",
    "สารต้องห้ามยาสัตว์และสารตกค้าง", "สารประกอบในอาหารสัตว์",
)
SCIENCE_SECONDARY_KEYWORDS: tuple[str, ...] = (
    "fume hood", "ตู้ดูดไอ", "ตู้ดุดไอ", "ตู้เก็บสารเคมี", "ตู้เก็บสารละลายมาตรฐาน",
    "เครื่องชั่ง", "ตุ้มน้ำหนัก", "oiml", "ผลิตน้ำบริสุทธิ์", "ผลิตน้ำสำหรับห้องปฏิบัติการ", "reverse osmosis",
    "ตู้อบสุญญากาศ", "vacuum oven", "hot air oven", "ตู้อบความร้อน",
    "คลื่นความถี่สูง", "vortex", "เครื่องเขย่า", "บดลดขนาดอาหารสัตว์",
    "ตีบดผสมตัวอย่าง", "อ่างน้ำควบคุมอุณหภูมิ", "water bath", "ปั๊มแบบสุญญากาศ",
    "ดูดปล่อยสารละลาย", "crossflow filtration", "heat block",
)


@dataclass
class CatalogEntry:
    """Metadata scraped from a DLD specification index page."""

    code: str
    filename: str
    title: str
    collection: str


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def extract_catalog_code(filename: str, collection: str) -> str:
    """Derive canonical DLD spec code (e.g. `C003`, `G038`, `T504`, `69-58`) from filename."""
    stem = Path(filename).stem
    if collection in ("spec-c1", "spec-g", "spec-t"):
        m = re.match(r"^([CGT]\d{3})", stem, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    m_sci = re.match(r"^((?:dd)?69-\d+)", stem, re.IGNORECASE)
    if m_sci:
        return m_sci.group(1).lower()
    return stem


def fetch_dld_catalog(timeout: float = 20.0) -> dict[str, dict[str, CatalogEntry]]:
    """Fetch DLD catalog titles keyed by collection -> (`file:<name>` and `code:<code>`)."""
    catalog: dict[str, dict[str, CatalogEntry]] = {}
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for collection, url in DLD_CATALOG_URLS.items():
            entries: dict[str, CatalogEntry] = {}
            try:
                resp = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                resp.raise_for_status()
            except Exception as exc:
                print(f"[WARN] Could not fetch catalog for {collection}: {exc}", file=sys.stderr)
                catalog[collection] = entries
                continue

            soup = BeautifulSoup(resp.text, "lxml")
            for a in soup.find_all("a", href=True):
                href = str(a["href"])
                if not href.lower().endswith(".pdf"):
                    continue
                fname = href.split("/")[-1]
                if any(tok in fname.lower() for tok in _POLICY_FILENAME_TOKENS):
                    continue
                row_txt = (
                    a.parent.parent.get_text(" ", strip=True)
                    if a.parent and a.parent.parent
                    else a.get_text(" ", strip=True)
                )
                title = re.sub(r"\s*ดาวน์โหลด\s*$", "", row_txt).strip()
                if collection in ("spec-c1", "spec-g", "spec-t"):
                    m = re.match(r"^([CGT]\d{3})", title, re.IGNORECASE)
                    code = m.group(1).upper() if m else extract_catalog_code(fname, collection)
                else:
                    code = extract_catalog_code(fname, collection)
                entry = CatalogEntry(code=code, filename=fname, title=title, collection=collection)
                entries[f"file:{fname}"] = entry
                entries.setdefault(f"code:{code}", entry)
            catalog[collection] = entries
    return catalog


def _count_page_images(page: Any) -> int:
    """Count embedded image objects on a pypdfium2 page safely."""
    try:
        img_type = getattr(pdfium.raw, "FPDF_PAGEOBJ_IMAGE", 3)
        return sum(1 for obj in page.get_objects() if getattr(obj, "type", None) == img_type)
    except Exception:
        return 0


def inspect_pdf_text_quality(pdf_path: Path) -> dict[str, Any]:
    """Run pypdfium2 extraction + Thai PUA/garbled/table-indicator quality heuristics."""
    try:
        doc = pdfium.PdfDocument(str(pdf_path))
    except Exception as exc:
        return {
            "page_count": 0,
            "raw_char_count": 0,
            "selectable_char_count": 0,
            "chars_per_page": 0.0,
            "thai_char_count": 0,
            "broken_thai_pua_count": 0,
            "pua_ratio": 0.0,
            "replacement_char_count": 0,
            "garbled_runs": 0,
            "lone_thai_combining_count": 0,
            "table_indicator_count": 0,
            "has_table_indicators": False,
            "image_object_count": 0,
            "has_embedded_images": False,
            "ocr_status": "error",
            "ocr_reason": f"pdf_open_error: {exc}",
            "text_preview": "",
        }

    page_texts: list[str] = []
    image_count = 0
    try:
        page_count = len(doc)
        for idx in range(page_count):
            page = doc[idx]
            tp = page.get_textpage()
            try:
                txt = tp.get_text_range() or ""
                page_texts.append(txt)
                # Inspect image objects on page 1 or whenever text is sparse
                if idx == 0 or len(re.sub(r"\s+", "", txt)) < 80:
                    image_count += _count_page_images(page)
            finally:
                tp.close()
                page.close()
    finally:
        doc.close()

    if page_count == 0:
        return {
            "page_count": 0,
            "raw_char_count": 0,
            "selectable_char_count": 0,
            "chars_per_page": 0.0,
            "thai_char_count": 0,
            "broken_thai_pua_count": 0,
            "pua_ratio": 0.0,
            "replacement_char_count": 0,
            "garbled_runs": 0,
            "lone_thai_combining_count": 0,
            "table_indicator_count": 0,
            "has_table_indicators": False,
            "image_object_count": image_count,
            "has_embedded_images": image_count > 0,
            "ocr_status": "error",
            "ocr_reason": "zero_pages",
            "text_preview": "",
        }

    joined = unicodedata.normalize("NFC", "\n".join(page_texts))
    non_ws = len(re.sub(r"\s+", "", joined))
    chars_per_page = round(non_ws / max(1, page_count), 2)
    thai_chars = len(_THAI_RE.findall(joined))
    broken_pua = len(_THAI_PUA_RE.findall(joined))
    all_pua = len(_ALL_PUA_RE.findall(joined))
    pua_count = max(broken_pua, all_pua)
    pua_ratio = round(pua_count / max(1, non_ws), 4) if non_ws > 0 else 0.0
    repl_count = joined.count("\ufffd")
    garbled_runs = len(_GARBLED_RUN_RE.findall(joined))
    lone_comb = len(_LONE_COMBINING_RE.findall(joined))

    multi_col_lines = sum(1 for ln in joined.splitlines() if _MULTI_COL_LINE_RE.search(ln))
    table_kw_hits = len(_TABLE_KEYWORD_RE.findall(joined))
    table_indicator_count = multi_col_lines + table_kw_hits
    has_table_indicators = table_indicator_count > 0

    if non_ws == 0:
        ocr_status = "needs_ocr"
        ocr_reason = "zero_selectable_text"
    elif pua_count > 0:
        ocr_status = "needs_ocr"
        ocr_reason = "broken_thai_pua_cmap"
    elif repl_count > 0 or garbled_runs >= 3 or lone_comb >= 5:
        ocr_status = "needs_ocr"
        ocr_reason = "garbled_text_layer"
    elif non_ws < max(20, 25 * page_count) or (chars_per_page < 50 and image_count > 0):
        ocr_status = "needs_ocr"
        ocr_reason = "sparse_text_with_images" if image_count > 0 else "insufficient_selectable_text"
    else:
        ocr_status = "clean_digital_text"
        ocr_reason = "selectable_text_passed_quality_checks"

    preview = re.sub(r"\s+", " ", joined).strip()[:240]
    return {
        "page_count": page_count,
        "raw_char_count": len(joined),
        "selectable_char_count": non_ws,
        "chars_per_page": chars_per_page,
        "thai_char_count": thai_chars,
        "broken_thai_pua_count": broken_pua,
        "pua_ratio": pua_ratio,
        "replacement_char_count": repl_count,
        "garbled_runs": garbled_runs,
        "lone_thai_combining_count": lone_comb,
        "table_indicator_count": table_indicator_count,
        "has_table_indicators": has_table_indicators,
        "image_object_count": image_count,
        "has_embedded_images": image_count > 0,
        "ocr_status": ocr_status,
        "ocr_reason": ocr_reason,
        "text_preview": preview,
    }


def _match_keywords(text_low: str, keywords: tuple[str, ...]) -> str | None:
    for kw in keywords:
        if kw in text_low:
            return kw
    return None


def classify_chem_tier(
    *,
    collection: str,
    source_root: str,
    filename: str,
    catalog_title: str,
    text_preview: str,
) -> tuple[str, str]:
    """Classify a PDF into (`chem_core`, `chem_secondary`, `non_chemical`) with reason."""
    fname_low = filename.lower()
    if any(tok in fname_low for tok in _POLICY_FILENAME_TOKENS):
        return "non_chemical", "website_policy_boilerplate"

    if collection == "spec-c1":
        if re.match(r"^c\d+", fname_low):
            return "chem_core", "spec_c1_chemical_reagent_or_standard"
        return "non_chemical", "spec_c1_non_spec_doc"

    if "khruphanth" in collection or source_root == "downloads_science":
        if fname_low.startswith("dd69-"):
            return "non_chemical", "dld_committee_batch_notice"

    combined_low = f"{catalog_title} {text_preview}".lower()

    if collection == "spec-t":
        if kw := _match_keywords(combined_low, SPEC_T_NON_CHEM_KEYWORDS):
            return "non_chemical", f"spec_t_non_chemical_part:{kw}"
        if kw := _match_keywords(combined_low, SPEC_T_CORE_KEYWORDS):
            return "chem_core", f"spec_t_analytical_chem:{kw}"
        if kw := _match_keywords(combined_low, SPEC_T_SECONDARY_KEYWORDS):
            return "chem_secondary", f"spec_t_prep_consumable:{kw}"
        if not catalog_title and re.match(r"^t\d+", fname_low):
            return "chem_secondary", "spec_t_offline_unverified_toxicology_item"
        return "non_chemical", "spec_t_general_lab_part"

    if collection == "spec-g":
        if kw := _match_keywords(combined_low, SPEC_G_CORE_KEYWORDS):
            return "chem_core", f"spec_g_chem_kit_or_reagent:{kw}"
        if kw := _match_keywords(combined_low, SPEC_G_SECONDARY_KEYWORDS):
            return "chem_secondary", f"spec_g_labware_or_bio_reagent:{kw}"
        if not catalog_title and re.match(r"^g\d+", fname_low):
            return "chem_secondary", "spec_g_offline_unverified_supply_item"
        return "non_chemical", "spec_g_general_or_microbiology_supply"

    if "khruphanth" in collection or source_root == "downloads_science":
        if kw := _match_keywords(combined_low, SCIENCE_CORE_KEYWORDS):
            return "chem_core", f"science_analytical_chem_instrument:{kw}"
        if kw := _match_keywords(combined_low, SCIENCE_SECONDARY_KEYWORDS):
            return "chem_secondary", f"science_chem_prep_safety_or_balance:{kw}"
        return "non_chemical", "science_non_chemical_or_bio_equipment"

    return "non_chemical", "unclassified_collection"


def scan_corpus(
    *,
    downloads_dir: Path,
    science_dir: Path,
    output_dir: Path,
    offline: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan all PDFs under downloads and downloads_science and emit manifest + summary."""
    catalog = {} if offline else fetch_dld_catalog()

    roots: list[tuple[str, Path]] = []
    if downloads_dir.exists():
        for sub in sorted(p for p in downloads_dir.iterdir() if p.is_dir()):
            roots.append(("downloads", sub))
    if science_dir.exists():
        for sub in sorted(p for p in science_dir.iterdir() if p.is_dir()):
            roots.append(("downloads_science", sub))

    records: list[dict[str, Any]] = []
    sha_groups: dict[str, list[str]] = defaultdict(list)

    for source_root, col_dir in roots:
        collection = col_dir.name
        col_catalog = catalog.get(collection, {})
        for pdf_path in sorted(col_dir.rglob("*.pdf")):
            sha = compute_sha256(pdf_path)
            sha_groups[sha].append(str(pdf_path))
            code = extract_catalog_code(pdf_path.name, collection)
            entry = col_catalog.get(f"file:{pdf_path.name}") or col_catalog.get(f"code:{code}")
            catalog_title = entry.title if entry else ""
            catalog_source = "dld_live_catalog" if entry else "filename_heuristic_only"

            metrics = inspect_pdf_text_quality(pdf_path)
            chem_tier, chem_reason = classify_chem_tier(
                collection=collection,
                source_root=source_root,
                filename=pdf_path.name,
                catalog_title=catalog_title,
                text_preview=metrics["text_preview"],
            )

            records.append(
                {
                    "source_path": str(pdf_path),
                    "rel_path": f"{source_root}/{collection}/{pdf_path.name}",
                    "source_root": source_root,
                    "collection": collection,
                    "filename": pdf_path.name,
                    "stem": pdf_path.stem,
                    "file_size_bytes": pdf_path.stat().st_size,
                    "sha256": sha,
                    "catalog_code": code,
                    "catalog_title": catalog_title,
                    "catalog_source": catalog_source,
                    "chem_tier": chem_tier,
                    "chem_tier_reason": chem_reason,
                    **metrics,
                }
            )

    # Annotate exact SHA-256 duplicates across collections (e.g. policy footer PDFs)
    for rec in records:
        paths = sha_groups[rec["sha256"]]
        rec["duplicate_group_size"] = len(paths)
        rec["is_duplicate_sha256"] = len(paths) > 1 and rec["source_path"] != paths[0]
        rec["canonical_duplicate_path"] = paths[0]

    # Build aggregate summary
    by_collection: dict[str, dict[str, Any]] = {}
    ocr_counts = Counter()
    tier_counts = Counter()
    root_counts = Counter()
    total_pages = 0
    unique_sha_count = len(sha_groups)

    for rec in records:
        col = rec["collection"]
        if col not in by_collection:
            by_collection[col] = {
                "source_root": rec["source_root"],
                "total_pdfs": 0,
                "total_pages": 0,
                "ocr_status": Counter(),
                "chem_tier": Counter(),
                "zero_selectable_text": 0,
                "broken_thai_pua_pdfs": 0,
                "table_indicator_pdfs": 0,
                "duplicate_pdfs": 0,
            }
        bucket = by_collection[col]
        bucket["total_pdfs"] += 1
        bucket["total_pages"] += rec["page_count"]
        bucket["ocr_status"][rec["ocr_status"]] += 1
        bucket["chem_tier"][rec["chem_tier"]] += 1
        if rec["selectable_char_count"] == 0 and rec["ocr_status"] != "error":
            bucket["zero_selectable_text"] += 1
        if rec["broken_thai_pua_count"] > 0:
            bucket["broken_thai_pua_pdfs"] += 1
        if rec["has_table_indicators"]:
            bucket["table_indicator_pdfs"] += 1
        if rec["is_duplicate_sha256"]:
            bucket["duplicate_pdfs"] += 1

        ocr_counts[rec["ocr_status"]] += 1
        tier_counts[rec["chem_tier"]] += 1
        root_counts[rec["source_root"]] += 1
        total_pages += rec["page_count"]

    summary: dict[str, Any] = {
        "downloads_dir": str(downloads_dir),
        "science_dir": str(science_dir),
        "catalog_mode": "offline" if offline else "dld_live_catalog_with_fallback",
        "total_pdfs": len(records),
        "unique_sha256_pdfs": unique_sha_count,
        "total_pages": total_pages,
        "by_source_root": dict(root_counts),
        "by_ocr_status": dict(ocr_counts),
        "by_chem_tier": dict(tier_counts),
        "collections": {
            col: {
                **vals,
                "ocr_status": dict(vals["ocr_status"]),
                "chem_tier": dict(vals["chem_tier"]),
            }
            for col, vals in sorted(by_collection.items())
        },
        "target_chem_core_samples": {
            col: [
                {"filename": r["filename"], "catalog_code": r["catalog_code"], "catalog_title": r["catalog_title"]}
                for r in records
                if r["collection"] == col and r["chem_tier"] == "chem_core"
            ][:5]
            for col in sorted(by_collection)
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "corpus_manifest.jsonl"
    summary_path = output_dir / "corpus_summary.json"

    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return records, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Triage DLD PDF corpus for OCR & chemical relevance.")
    parser.add_argument("--downloads-dir", type=Path, default=DEFAULT_DOWNLOADS_DIR)
    parser.add_argument("--science-dir", type=Path, default=DEFAULT_SCIENCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--offline", action="store_true", help="Skip fetching live DLD HTML catalog titles.")
    args = parser.parse_args(argv)

    _, summary = scan_corpus(
        downloads_dir=args.downloads_dir,
        science_dir=args.science_dir,
        output_dir=args.output_dir,
        offline=args.offline,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
