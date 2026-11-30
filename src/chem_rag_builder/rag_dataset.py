"""Chemical Hybrid RAG dataset builder, metadata enricher, LanceDB indexer, and portable JSONL exporter."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
from bs4 import BeautifulSoup

from rag_correction_plug.ingest.indexer import TABLE_NAME, _escape_sql_literal
from rag_correction_plug.ingest.normalizer import normalize_chem_thai_text
from rag_correction_plug.ingest.parsers import compute_file_sha256, parse_document
from rag_correction_plug.plug_api import GroundedCorrectionPlugin
from rag_correction_plug.runtime import PACKAGE_ROOT, RAGSettings, load_settings
from rag_correction_plug.schemas import DocumentChunk, IndexFileResult, ParsedDocument

DEFAULT_OCR_SPEC_C1_DIR = PACKAGE_ROOT / "data" / "chem_corpus" / "ocr_outputs" / "spec-c1"
DEFAULT_CHEMICAL_SECTIONS_DIR = PACKAGE_ROOT / "data" / "chem_corpus" / "chemical_sections_md"
DEFAULT_EXTRACTED_CHEMICALS_PATH = PACKAGE_ROOT / "data" / "chem_corpus" / "extracted_chemicals.jsonl"
DEFAULT_PORTABLE_JSONL_PATH = PACKAGE_ROOT / "data" / "chem_corpus" / "hybrid_rag_chunks.jsonl"

_CAS_STRICT_RE = re.compile(r"^(\d{2,7})-(\d{2})-(\d)$")
_CAS_CANDIDATE_RE = re.compile(r"\b(\d{2,7}-\d{2}-\d)\b")

_GRADE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:LC[-/]MS/MS|LC[-/]MS|HPLC|GC[-/]MS|GC|ICP[-/]MS|AR|ACS|USP|NF|UV)\s+grade\b", re.IGNORECASE),
    re.compile(r"\b(?:Analytical|Reagent|Spectroscopic|Molecular\s+biology|Trace\s+metal|Technical)\s+grade\b", re.IGNORECASE),
    re.compile(r"\bACS\s+reagent\b", re.IGNORECASE),
    re.compile(r"\b(?:Certified\s+Reference\s+Material|Primary\s+Standard|Internal\s+Standard)\b", re.IGNORECASE),
    re.compile(r"เกรด\s*(?:LC[-/]MS(?:/MS)?|HPLC|AR|ACS|วิเคราะห์|มาตรฐาน)"),
    re.compile(r"(?:สารมาตรฐานอ้างอิง|สารมาตรฐานภายใน)"),
)

_PERIODIC_ELEMENTS = (
    "He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|"
    "Rb|Sr|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|"
    "Dy|Ho|Er|Tm|Yb|Lu|Hf|Ta|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|Po|At|Rn|Fr|Ra|Ac|Th|Pa|Np|Pu|"
    "H|D|B|C|N|O|F|P|S|K|V|Y|I|W|U"
)
_FORMULA_SEGMENT_RE = rf"(?:(?:{_PERIODIC_ELEMENTS})(?:[1-9]\d*)?|\((?:{_PERIODIC_ELEMENTS}|[1-9]\d*)+\)[1-9]\d*)"
_FORMULA_RE = re.compile(
    rf"(?<![A-Za-z0-9/])({_FORMULA_SEGMENT_RE}{{2,}}(?:[·.](?:[1-9]\d*)?{_FORMULA_SEGMENT_RE}+)*[+-]?)(?![A-Za-z0-9])"
)
_FORMULA_STOPWORDS = frozenset(
    {
        "HPLC",
        "UPLC",
        "ELISA",
        "COP",
        "SOP",
        "COA",
        "TOR",
        "ISO",
        "ACFS",
        "MOPH",
        "DLD",
        "PCD",
        "DMSc",
        "BLQS",
        "CAS",
        "PBS",
        "Tris",
        "DNA",
        "RNA",
        "PCR",
        "UV",
        "Vis",
        "No",
        "In",
        "As",
        "Is",
        "At",
        "Of",
        "On",
        "Or",
        "To",
        "By",
        "For",
        "With",
        "From",
        "Part",
        "Type",
        "Line",
        "Page",
        "Item",
        "Code",
        "Spec",
        "Note",
        "Name",
        "Unit",
        "Mass",
        "High",
        "Pure",
        "Test",
        "Lab",
        "Lot",
        "Cat",
        "Ref",
        "Max",
        "Min",
        "Avg",
        "RSD",
        "LOD",
        "LOQ",
        "MDL",
        "MRL",
        "CRM",
        "RPM",
        "PSU",
        "USB",
        "LAN",
        "PDF",
        "CSV",
        "PNG",
        "UPS",
        "CPU",
        "RAM",
        "SSD",
    }
)

_ANALYTICAL_KEYWORDS_RE = re.compile(
    r"(?:"
    r"\b(?:CAS|HPLC|UHPLC|LC[-/]MS(?:/MS)?|GC[-/]MS(?:/MS)?|ICP[-/](?:MS|OES)|AAS|FTIR|NMR|UV[-/]Vis|"
    r"LOD|LOQ|MDL|MRL|RSD|CRM|assay|purity|reagent|analyte|mobile\s+phase|stationary\s+phase|"
    r"chromatograph(?:y|ic)|spectrophotometer|spectrometer|detector|wavelength|column|buffer|solvent|"
    r"degasser|autosampler|fluorescence|photodiode|refractive\s+index|mass\s+spectrom\w*|electrode|"
    r"conductivity|pH\s*meter|kjeldahl|karl\s+fischer|titrator|digestion|evaporator|"
    r"standard\s+solution|calibration|titration|m/z)\b"
    r"|สารเคมี|สารละลายมาตรฐาน|รีเอเจนต์|ตัวทำละลาย|โครมาโทกราฟี|สเปกโทร|ความบริสุทธิ์|"
    r"น้ำหนักโมเลกุล|ขีดจำกัด|ความเข้มข้น|คอลัมน์|ดีเทคเตอร์|เครื่องวิเคราะห์|ความเป็นกรด|ค่าการนำไฟฟ้า"
    r")",
    re.IGNORECASE,
)

_SKIP_GENERIC_TERMS = frozenset(
    {
        "ether",
        "acid",
        "alcohol",
        "water",
        "powder",
        "solution",
        "standard",
        "reagent",
        "buffer",
        "grade",
    }
)


def _has_onnx_weights(model_dir: Path) -> bool:
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    return any(
        candidate.exists()
        for candidate in (
            model_dir / "model_quantized.onnx",
            model_dir / "model.onnx",
            model_dir / "onnx" / "model_quantized.onnx",
            model_dir / "onnx" / "model.onnx",
        )
    )


def detect_local_onnx_models(
    search_roots: list[Path] | None = None,
) -> dict[str, str | None]:
    """Probe E: (and D: fallback) for local ONNX BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 weights."""
    roots = search_roots or [Path("E:/Download_hub"), Path("D:/Download_hub")]

    embed_candidates: list[Path] = []
    rerank_candidates: list[Path] = []
    safetensors_rerank: Path | None = None

    for root in roots:
        embed_candidates.extend(
            [
                root / "hf_cache" / "hub" / "BAAI-bge-m3" / "onnx",
                root / "hf_cache" / "hub" / "BAAI-bge-m3",
                root / "onnx_models" / "bge-m3",
            ]
        )
        rerank_candidates.extend(
            [
                root / "onnx_models" / "bge-reranker-v2-m3",
                root / "hf_cache" / "hub" / "BAAI-bge-reranker-v2-m3" / "onnx",
                root / "hf_cache" / "hub" / "BAAI-bge-reranker-v2-m3",
            ]
        )
        sf_dir = root / "hf_cache" / "hub" / "BAAI-bge-reranker-v2-m3-safetensors"
        if safetensors_rerank is None and sf_dir.exists():
            safetensors_rerank = sf_dir

    found_embed = next((str(p) for p in embed_candidates if _has_onnx_weights(p)), None)
    found_rerank = next((str(p) for p in rerank_candidates if _has_onnx_weights(p)), None)

    return {
        "bge_m3_onnx_dir": found_embed,
        "bge_reranker_onnx_dir": found_rerank,
        "bge_reranker_safetensors_dir": str(safetensors_rerank) if safetensors_rerank else None,
    }


def configure_local_onnx_env(
    search_roots: list[Path] | None = None,
    *,
    override: bool = False,
) -> dict[str, str | None]:
    """Set `RAG_ONNX_BGE_M3_DIR` / `RAG_ONNX_RERANKER_DIR` when ONNX weights exist locally."""
    detected = detect_local_onnx_models(search_roots=search_roots)
    if detected["bge_m3_onnx_dir"] and (override or not os.environ.get("RAG_ONNX_BGE_M3_DIR", "").strip()):
        os.environ["RAG_ONNX_BGE_M3_DIR"] = detected["bge_m3_onnx_dir"]
    if detected["bge_reranker_onnx_dir"] and (override or not os.environ.get("RAG_ONNX_RERANKER_DIR", "").strip()):
        os.environ["RAG_ONNX_RERANKER_DIR"] = detected["bge_reranker_onnx_dir"]
    return {
        **detected,
        "RAG_ONNX_BGE_M3_DIR": os.environ.get("RAG_ONNX_BGE_M3_DIR"),
        "RAG_ONNX_RERANKER_DIR": os.environ.get("RAG_ONNX_RERANKER_DIR"),
    }


def validate_cas_checksum(cas_no: str) -> bool:
    """Validate a CAS Registry Number using the official mod-10 check-digit algorithm."""
    cleaned = cas_no.strip()
    m = _CAS_STRICT_RE.match(cleaned)
    if not m:
        return False
    part1, part2, check_str = m.groups()
    if part1.startswith("0") or int(part1) < 50:
        return False
    digits = part1 + part2
    total = sum(int(ch) * (idx + 1) for idx, ch in enumerate(reversed(digits)))
    return (total % 10) == int(check_str)


def _strip_html_to_plain(text: str) -> str:
    out = re.sub(r"\$?\\begin\{array\}.*?\\end\{array\}\$?", " ", text or "", flags=re.DOTALL)
    out = re.sub(r"\\(?:cdot|bullet|times)\b", "·", out)
    out = out.replace(r"\%", "%").replace(r"\geq", ">=").replace(r"\ge", ">=").replace(r"\leq", "<=").replace(r"\le", "<=")
    for _ in range(4):
        updated = re.sub(r"\\(?:text|mathrm|mathbf|mathit|ce)\s*\{([^{}]*)\}", r"\1", out)
        if updated == out:
            break
        out = updated
    out = re.sub(r"[_^]\{([^}]+)\}|[_^]([0-9A-Za-z+\-])", lambda m: m.group(1) or m.group(2), out)
    out = out.replace("$", "")
    if "<" in out and ">" in out:
        out = BeautifulSoup(out, "lxml").get_text(" ", strip=True)
    return out


def extract_validated_cas_numbers(text: str) -> list[str]:
    """Extract and mod-10 validate all CAS Registry Numbers from raw or HTML/Thai text."""
    plain = _strip_html_to_plain(text)
    normalized = normalize_chem_thai_text(plain, preserve_thai_digits=False)
    seen: set[str] = set()
    out: list[str] = []
    for match in _CAS_CANDIDATE_RE.finditer(normalized):
        cas = match.group(1)
        if cas not in seen and validate_cas_checksum(cas):
            seen.add(cas)
            out.append(cas)
    return out


def extract_chemical_grades(text: str) -> list[str]:
    """Extract standardized analytical/reagent purity grades from text."""
    plain = _strip_html_to_plain(text)
    normalized = normalize_chem_thai_text(plain, preserve_thai_digits=False)
    seen_lower: set[str] = set()
    grades: list[str] = []
    for pattern in _GRADE_PATTERNS:
        for match in pattern.finditer(normalized):
            val = re.sub(r"\s+", " ", match.group(0)).strip()
            key = val.lower()
            if val and key not in seen_lower:
                seen_lower.add(key)
                grades.append(val)
    return grades


def extract_molecular_formulas(
    text: str,
    known_formulas: set[str] | None = None,
) -> list[str]:
    """Extract normalized molecular formulas while filtering acronyms and spec codes."""
    plain = _strip_html_to_plain(text)
    normalized = normalize_chem_thai_text(plain, preserve_thai_digits=False)
    seen: set[str] = set()
    formulas: list[str] = []

    if known_formulas:
        for kf in sorted(known_formulas, key=len, reverse=True):
            kf_norm = normalize_chem_thai_text(kf, preserve_thai_digits=False)
            if not kf_norm or kf_norm in ("N/A", "STD-17025", "ICP-MS"):
                continue
            if len(kf_norm) <= 2:
                # Require explicit element boundary e.g. "(Pb)" or standalone token
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(kf_norm)}(?![A-Za-z0-9])", plain):
                    if kf_norm not in seen:
                        seen.add(kf_norm)
                        formulas.append(kf_norm)
            elif kf_norm in normalized and kf_norm not in seen:
                seen.add(kf_norm)
                formulas.append(kf_norm)

    for match in _FORMULA_RE.finditer(normalized):
        cand = match.group(1)
        if cand in _FORMULA_STOPWORDS or cand.upper() in _FORMULA_STOPWORDS:
            continue
        # Require either at least one digit or >= 2 uppercase letters from real multi-element formulas
        has_digit = any(ch.isdigit() for ch in cand)
        upper_count = sum(1 for ch in cand if ch.isupper())
        if not has_digit and upper_count < 2:
            continue
        # Reject plain all-caps English words without digits unless in known_formulas
        if not has_digit and cand.isalpha() and cand.isupper() and (not known_formulas or cand not in known_formulas):
            continue
        if cand not in seen:
            seen.add(cand)
            formulas.append(cand)

    return formulas


@dataclass(slots=True)
class GlossaryEntityRecord:
    """Normalized chemical glossary entry used for fast chunk metadata enrichment."""

    chem_id: str
    cas_no: str
    canonical_name: str
    thai_standard_name: str
    molecular_formula: str
    synonyms: list[str] = field(default_factory=list)
    source_standard: str = ""


class GlossaryMetadataMatcher:
    """In-memory index over `chem_glossary.sqlite` and `extracted_chemicals.jsonl`."""

    def __init__(self, entities: list[GlossaryEntityRecord]) -> None:
        self.entities = entities
        self.by_cas: dict[str, list[GlossaryEntityRecord]] = {}
        self.known_formulas: set[str] = set()
        self.term_pairs: list[tuple[str, bool, GlossaryEntityRecord]] = []

        for ent in entities:
            if ent.cas_no and ent.cas_no != "N/A" and validate_cas_checksum(ent.cas_no):
                self.by_cas.setdefault(ent.cas_no, []).append(ent)
            if ent.molecular_formula and ent.molecular_formula not in ("N/A", "STD-17025", "ICP-MS"):
                self.known_formulas.add(normalize_chem_thai_text(ent.molecular_formula))

            primary_terms = [
                (ent.canonical_name, True),
                (ent.thai_standard_name, True),
                *((s, False) for s in ent.synonyms),
            ]
            for term, is_primary in primary_terms:
                norm = normalize_chem_thai_text(term, preserve_thai_digits=False).lower()
                if len(norm) >= 4 and not norm.startswith("std-") and norm not in _SKIP_GENERIC_TERMS:
                    self.term_pairs.append((norm, is_primary, ent))

        # Deduplicate longest-first for deterministic matching
        self.term_pairs.sort(key=lambda item: (len(item[0]), item[1]), reverse=True)

    @classmethod
    def from_sources(
        cls,
        sqlite_path: Path,
        extracted_jsonl_path: Path | None = None,
    ) -> "GlossaryMetadataMatcher":
        by_key: dict[str, GlossaryEntityRecord] = {}

        if sqlite_path.exists():
            with sqlite3.connect(sqlite_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT * FROM chemical_glossary").fetchall()
                for row in rows:
                    syns = [s.strip() for s in str(row["synonyms"] or "").split(";") if s.strip()]
                    rec = GlossaryEntityRecord(
                        chem_id=str(row["chem_id"]),
                        cas_no=str(row["cas_no"]),
                        canonical_name=str(row["canonical_name"]),
                        thai_standard_name=str(row["thai_standard_name"]),
                        molecular_formula=str(row["molecular_formula"]),
                        synonyms=syns,
                        source_standard=str(row["source_standard"] or ""),
                    )
                    by_key[rec.chem_id] = rec

        if extracted_jsonl_path and extracted_jsonl_path.exists():
            for raw_line in extracted_jsonl_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cid = str(item.get("chem_id") or "").strip()
                if not cid or cid in by_key:
                    continue
                raw_syns = item.get("synonyms") or ""
                if isinstance(raw_syns, list):
                    syns = [str(s).strip() for s in raw_syns if str(s).strip()]
                else:
                    syns = [s.strip() for s in str(raw_syns).split(";") if s.strip()]
                by_key[cid] = GlossaryEntityRecord(
                    chem_id=cid,
                    cas_no=str(item.get("cas_no") or "N/A"),
                    canonical_name=str(item.get("canonical_name") or ""),
                    thai_standard_name=str(item.get("thai_standard_name") or ""),
                    molecular_formula=str(item.get("molecular_formula") or ""),
                    synonyms=syns,
                    source_standard=str(item.get("source_standard") or ""),
                )

        return cls(list(by_key.values()))

    def enrich_chunk_metadata(
        self,
        raw_content: str,
        *,
        header_path: str = "",
        spec_code: str = "",
        collection: str = "",
        base_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract rich per-chunk chemical metadata (`cas_numbers`, `chemical_names`, `grades`, `formulas`, ...)."""
        combined = f"{header_path}\n{raw_content}".strip()
        plain = _strip_html_to_plain(combined)
        norm_lower = normalize_chem_thai_text(plain, preserve_thai_digits=False).lower()

        cas_numbers = extract_validated_cas_numbers(combined)
        grades = extract_chemical_grades(combined)
        formulas = extract_molecular_formulas(combined, known_formulas=self.known_formulas)

        chemical_names: list[str] = []
        seen_names: set[str] = set()
        matched_chem_ids: list[str] = []
        seen_cids: set[str] = set()

        def _add_entity(ent: GlossaryEntityRecord) -> None:
            if ent.chem_id not in seen_cids:
                seen_cids.add(ent.chem_id)
                matched_chem_ids.append(ent.chem_id)
            if ent.canonical_name and ent.canonical_name not in seen_names:
                seen_names.add(ent.canonical_name)
                chemical_names.append(ent.canonical_name)
            if ent.thai_standard_name and ent.thai_standard_name not in seen_names:
                seen_names.add(ent.thai_standard_name)
                chemical_names.append(ent.thai_standard_name)
            if (
                ent.molecular_formula
                and ent.molecular_formula not in ("N/A", "STD-17025", "ICP-MS")
                and ent.molecular_formula not in formulas
            ):
                formulas.append(ent.molecular_formula)

        for cas in cas_numbers:
            for ent in self.by_cas.get(cas, []):
                _add_entity(ent)

        for term_low, is_primary, ent in self.term_pairs:
            if term_low in norm_lower:
                # For pure ASCII terms, verify boundary so e.g. "ether" doesn't match "whether"
                if term_low.isascii():
                    if not re.search(rf"(?<![a-z0-9]){re.escape(term_low)}(?![a-z0-9])", norm_lower):
                        continue
                _add_entity(ent)
                if (
                    is_primary
                    and ent.cas_no
                    and ent.cas_no != "N/A"
                    and validate_cas_checksum(ent.cas_no)
                    and ent.cas_no not in cas_numbers
                ):
                    cas_numbers.append(ent.cas_no)

        has_chem_keywords = bool(_ANALYTICAL_KEYWORDS_RE.search(plain))
        is_chemical_focused = bool(
            cas_numbers
            or chemical_names
            or grades
            or formulas
            or has_chem_keywords
            or collection == "spec-c1"
        )

        merged: dict[str, Any] = dict(base_metadata or {})
        merged.update(
            {
                "spec_code": spec_code,
                "collection": collection,
                "cas_numbers": cas_numbers,
                "chemical_names": chemical_names,
                "grades": grades,
                "formulas": formulas,
                "matched_chem_ids": matched_chem_ids,
                "is_chemical_focused": is_chemical_focused,
            }
        )
        return merged


@dataclass(frozen=True, slots=True)
class CorpusSourceFile:
    """Resolved source file in the chemical corpus ready for ingestion."""

    path: Path
    collection: str
    spec_code: str
    relative_source_path: str


def _derive_spec_code(file_path: Path) -> str:
    stem = file_path.stem
    for suffix in ("_chem_section", "_chemical", "_chem"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def _safe_relative_path(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.name


def _load_non_chemical_keys(manifest_path: Path | None) -> set[tuple[str, str]]:
    if manifest_path is None or not manifest_path.exists():
        return set()
    skip: set[tuple[str, str]] = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(rec.get("chem_tier") or "") == "non_chemical":
            col = str(rec.get("collection") or "").strip()
            stem = str(rec.get("stem") or "").strip()
            if col and stem:
                skip.add((col, stem))
                if "khruphanth" in col or "downloads_science" in str(rec.get("source_root") or ""):
                    skip.add(("downloads_science", stem))
    return skip


def discover_chem_corpus_documents(
    *,
    ocr_spec_c1_dir: Path = DEFAULT_OCR_SPEC_C1_DIR,
    chemical_sections_dir: Path = DEFAULT_CHEMICAL_SECTIONS_DIR,
    base_dir: Path = PACKAGE_ROOT,
    manifest_path: Path | None = None,
) -> list[CorpusSourceFile]:
    """Discover all chemical spec docs (`ocr_outputs/spec-c1` + `chemical_sections_md/`).

    Deduplicates `.md` vs `.json` siblings (preferring `.md`), excludes `non_chemical`
    items listed in `corpus_manifest.jsonl`, and gives curated `chemical_sections_md/`
    files precedence if the same `(collection, spec_code)` appears in both directories.
    """
    resolved_manifest = (
        manifest_path
        if manifest_path is not None
        else (base_dir / "data" / "chem_corpus" / "corpus_manifest.jsonl")
    )
    non_chem_keys = _load_non_chemical_keys(resolved_manifest)
    selected: dict[tuple[str, str], CorpusSourceFile] = {}

    if ocr_spec_c1_dir.exists():
        # Group by relative stem so .md wins over .json for the same OCR conversion
        by_stem: dict[str, Path] = {}
        for p in sorted(ocr_spec_c1_dir.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in (".md", ".html", ".htm", ".json"):
                continue
            rel_key = p.relative_to(ocr_spec_c1_dir).with_suffix("").as_posix()
            existing = by_stem.get(rel_key)
            if existing is None or (existing.suffix.lower() == ".json" and ext == ".md"):
                by_stem[rel_key] = p

        for p in by_stem.values():
            spec_code = _derive_spec_code(p)
            collection = "spec-c1"
            if (collection, spec_code) in non_chem_keys or (collection, p.stem) in non_chem_keys:
                continue
            selected[(collection, spec_code)] = CorpusSourceFile(
                path=p.resolve(),
                collection=collection,
                spec_code=spec_code,
                relative_source_path=_safe_relative_path(p, base_dir),
            )

    if chemical_sections_dir.exists():
        by_rel_stem: dict[str, Path] = {}
        for p in sorted(chemical_sections_dir.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in (".md", ".html", ".htm", ".json"):
                continue
            rel_key = p.relative_to(chemical_sections_dir).with_suffix("").as_posix()
            existing = by_rel_stem.get(rel_key)
            if existing is None or (existing.suffix.lower() == ".json" and ext == ".md"):
                by_rel_stem[rel_key] = p

        for p in by_rel_stem.values():
            rel_parts = p.relative_to(chemical_sections_dir).parts
            collection = rel_parts[0] if len(rel_parts) >= 2 else "chemical_sections"
            spec_code = _derive_spec_code(p)
            if (collection, spec_code) in non_chem_keys or (collection, p.stem) in non_chem_keys:
                continue
            selected[(collection, spec_code)] = CorpusSourceFile(
                path=p.resolve(),
                collection=collection,
                spec_code=spec_code,
                relative_source_path=_safe_relative_path(p, base_dir),
            )

    return [selected[k] for k in sorted(selected)]


def _chunk_to_portable_record(chunk: DocumentChunk) -> dict[str, Any]:
    meta = dict(chunk.metadata)
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "source_path": chunk.source_path,
        "relative_source_path": str(meta.get("relative_source_path") or ""),
        "doc_type": chunk.doc_type,
        "file_sha256": chunk.file_sha256,
        "chunk_index": int(chunk.chunk_index),
        "header_path": chunk.header_path,
        "raw_content": chunk.raw_content,
        "bm25_tokens": chunk.bm25_tokens,
        "numeral_style": chunk.numeral_style,
        "contains_table": bool(chunk.contains_table),
        "image_paths": list(chunk.image_paths),
        "spec_code": str(meta.get("spec_code") or ""),
        "collection": str(meta.get("collection") or ""),
        "cas_numbers": list(meta.get("cas_numbers") or []),
        "chemical_names": list(meta.get("chemical_names") or []),
        "grades": list(meta.get("grades") or []),
        "formulas": list(meta.get("formulas") or []),
        "is_chemical_focused": bool(meta.get("is_chemical_focused", False)),
        "metadata": meta,
    }


def _row_to_portable_record(row: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    raw_img = row.get("image_paths_json") or "[]"
    raw_meta = row.get("metadata_json") or "{}"
    try:
        image_paths = json.loads(raw_img) if isinstance(raw_img, str) else list(raw_img)
    except Exception:
        image_paths = []
    try:
        meta = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta)
    except Exception:
        meta = {}

    source_path = str(row.get("source_path") or "")
    rel_src = str(meta.get("relative_source_path") or "")
    if not rel_src and source_path:
        rel_src = _safe_relative_path(Path(source_path), base_dir)
        meta["relative_source_path"] = rel_src

    return {
        "chunk_id": str(row["chunk_id"]),
        "doc_id": str(row["doc_id"]),
        "source_path": source_path,
        "relative_source_path": rel_src,
        "doc_type": str(row.get("doc_type") or ""),
        "file_sha256": str(row.get("file_sha256") or ""),
        "chunk_index": int(row.get("chunk_index") or 0),
        "header_path": str(row.get("header_path") or ""),
        "raw_content": str(row.get("raw_content") or ""),
        "bm25_tokens": str(row.get("bm25_tokens") or ""),
        "numeral_style": str(row.get("numeral_style") or "none"),
        "contains_table": bool(row.get("contains_table")),
        "image_paths": image_paths,
        "spec_code": str(meta.get("spec_code") or ""),
        "collection": str(meta.get("collection") or ""),
        "cas_numbers": list(meta.get("cas_numbers") or []),
        "chemical_names": list(meta.get("chemical_names") or []),
        "grades": list(meta.get("grades") or []),
        "formulas": list(meta.get("formulas") or []),
        "is_chemical_focused": bool(meta.get("is_chemical_focused", False)),
        "metadata": meta,
    }


def export_portable_jsonl(
    plugin: GroundedCorrectionPlugin,
    output_jsonl_path: Path = DEFAULT_PORTABLE_JSONL_PATH,
    *,
    base_dir: Path | None = None,
) -> int:
    """Export all chunks in LanceDB `rag_chunks` to portable `hybrid_rag_chunks.jsonl`."""
    output_jsonl_path = Path(output_jsonl_path).resolve()
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    root = (base_dir or plugin.settings.base_dir).resolve()

    table = plugin.indexer.get_table()
    if table is None:
        output_jsonl_path.write_text("", encoding="utf-8")
        return 0

    cols = [
        "chunk_id",
        "doc_id",
        "source_path",
        "doc_type",
        "file_sha256",
        "chunk_index",
        "header_path",
        "raw_content",
        "bm25_tokens",
        "numeral_style",
        "contains_table",
        "image_paths_json",
        "metadata_json",
    ]
    arrow_tbl = table.to_arrow()
    available_cols = [c for c in cols if c in arrow_tbl.column_names]
    rows = arrow_tbl.select(available_cols).to_pylist()
    rows.sort(key=lambda r: (str(r.get("source_path") or ""), int(r.get("chunk_index") or 0)))

    with output_jsonl_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            portable = _row_to_portable_record(row, root)
            fh.write(json.dumps(portable, ensure_ascii=False) + "\n")
    return len(rows)


def _flush_chunk_batch(
    plugin: GroundedCorrectionPlugin,
    pending_chunks: list[DocumentChunk],
    pending_docs: list[tuple[ParsedDocument, int]],
    deleted_doc_ids: list[str],
) -> None:
    if not pending_chunks and not pending_docs:
        return
    indexer = plugin.indexer
    table = indexer.get_table()

    if deleted_doc_ids and table is not None:
        # Delete in manageable IN(...) batches to keep filter strings short
        for i in range(0, len(deleted_doc_ids), 50):
            batch_ids = deleted_doc_ids[i : i + 50]
            quoted = ", ".join(f"'{_escape_sql_literal(did)}'" for did in batch_ids)
            table.delete(f"doc_id IN ({quoted})")

    if pending_chunks:
        records = indexer._chunks_to_records(pending_chunks)
        pa_tbl = pa.Table.from_pylist(records, schema=indexer._arrow_schema())
        if table is None:
            table = indexer._db.create_table(TABLE_NAME, data=pa_tbl)
        else:
            table.add(pa_tbl)

    for parsed_doc, chunk_count in pending_docs:
        indexer._upsert_manifest(
            source_path=parsed_doc.source_path,
            doc_id=parsed_doc.doc_id,
            file_sha256=parsed_doc.file_sha256,
            chunk_count=chunk_count,
            figure_count=len(parsed_doc.figures),
        )


def build_hybrid_rag_index(
    *,
    settings: RAGSettings | None = None,
    ocr_spec_c1_dir: Path | None = None,
    chemical_sections_dir: Path | None = None,
    extracted_chemicals_path: Path | None = None,
    output_jsonl_path: Path = DEFAULT_PORTABLE_JSONL_PATH,
    force: bool = False,
    rebuild: bool = False,
    batch_size: int = 128,
    search_onnx_roots: list[Path] | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Ingest chemical spec corpus into LanceDB (`rag_chunks`), update manifest, and export portable JSONL."""
    onnx_info: dict[str, str | None] = {}
    if settings is None:
        onnx_info = configure_local_onnx_env(search_roots=search_onnx_roots)
        settings = load_settings()
    else:
        onnx_info = {
            "bge_m3_onnx_dir": str(settings.onnx_bge_m3_dir),
            "bge_reranker_onnx_dir": str(settings.onnx_reranker_dir),
            "RAG_ONNX_BGE_M3_DIR": os.environ.get("RAG_ONNX_BGE_M3_DIR"),
            "RAG_ONNX_RERANKER_DIR": os.environ.get("RAG_ONNX_RERANKER_DIR"),
        }

    plugin = GroundedCorrectionPlugin(settings=settings)
    base_dir = settings.base_dir

    spec_c1_root = ocr_spec_c1_dir if ocr_spec_c1_dir is not None else (base_dir / "data" / "chem_corpus" / "ocr_outputs" / "spec-c1")
    sections_root = (
        chemical_sections_dir
        if chemical_sections_dir is not None
        else (base_dir / "data" / "chem_corpus" / "chemical_sections_md")
    )
    extracted_path = (
        extracted_chemicals_path
        if extracted_chemicals_path is not None
        else (base_dir / "data" / "chem_corpus" / "extracted_chemicals.jsonl")
    )

    if rebuild:
        existing_table = plugin.indexer.get_table()
        if existing_table is not None:
            plugin.indexer._db.drop_table(TABLE_NAME)
        with sqlite3.connect(settings.manifest_sqlite_path) as conn:
            conn.execute("DELETE FROM ingest_manifest")
            conn.commit()
        force = True

    sources = discover_chem_corpus_documents(
        ocr_spec_c1_dir=spec_c1_root,
        chemical_sections_dir=sections_root,
        base_dir=base_dir,
        manifest_path=manifest_path,
    )
    matcher = GlossaryMetadataMatcher.from_sources(
        settings.chem_sqlite_path,
        extracted_jsonl_path=extracted_path,
    )

    counts = {"inserted": 0, "updated": 0, "unchanged": 0, "skipped_empty": 0, "error": 0}
    collection_counts: dict[str, int] = {}
    errors: list[dict[str, str]] = []

    pending_chunks: list[DocumentChunk] = []
    pending_docs: list[tuple[ParsedDocument, int]] = []
    deleted_doc_ids: list[str] = []
    table = plugin.indexer.get_table()
    any_mutated = False

    for src in sources:
        collection_counts[src.collection] = collection_counts.get(src.collection, 0) + 1
        try:
            file_sha = compute_file_sha256(src.path)
            existing = plugin.indexer._get_manifest_entry(str(src.path))
            if existing and existing[1] == file_sha and not force and table is not None:
                counts["unchanged"] += 1
                continue

            parsed = parse_document(
                src.path,
                figures_dir=settings.figures_dir,
                prefer_docling=settings.prefer_docling,
            )
            if not parsed.raw_markdown_html.strip():
                counts["skipped_empty"] += 1
                continue

            parsed.metadata = {
                **parsed.metadata,
                "spec_code": src.spec_code,
                "collection": src.collection,
                "relative_source_path": src.relative_source_path,
            }
            doc_chunks = plugin.indexer.chunker.chunk_document(parsed, plugin.tokenizer)
            if not doc_chunks:
                counts["skipped_empty"] += 1
                continue

            for ch in doc_chunks:
                ch.metadata = matcher.enrich_chunk_metadata(
                    ch.raw_content,
                    header_path=ch.header_path,
                    spec_code=src.spec_code,
                    collection=src.collection,
                    base_metadata={
                        **ch.metadata,
                        "relative_source_path": src.relative_source_path,
                    },
                )

            if existing is not None or (force and table is not None):
                deleted_doc_ids.append(parsed.doc_id)
            if existing is not None:
                counts["updated"] += 1
            else:
                counts["inserted"] += 1

            pending_chunks.extend(doc_chunks)
            pending_docs.append((parsed, len(doc_chunks)))
            any_mutated = True

            if len(pending_chunks) >= batch_size:
                _flush_chunk_batch(plugin, pending_chunks, pending_docs, deleted_doc_ids)
                table = plugin.indexer.get_table()
                pending_chunks.clear()
                pending_docs.clear()
                deleted_doc_ids.clear()
        except Exception as exc:
            counts["error"] += 1
            errors.append({"source_path": str(src.path), "error": str(exc)})

    if pending_chunks or pending_docs:
        _flush_chunk_batch(plugin, pending_chunks, pending_docs, deleted_doc_ids)
        table = plugin.indexer.get_table()

    if any_mutated and table is not None and table.count_rows() > 0:
        plugin.indexer._ensure_fts_index(table)

    jsonl_count = export_portable_jsonl(plugin, output_jsonl_path=output_jsonl_path, base_dir=base_dir)
    total_chunks = plugin.indexer.count_chunks()

    return {
        "embedder_backend": plugin.embedder.backend_name,
        "embedder_dim": plugin.embedder.dim,
        "reranker_backend": plugin.reranker.backend_name,
        "onnx_detection": onnx_info,
        "glossary_entities": plugin.chem_store.count_entities(),
        "duckdb_stats": plugin.chem_store.query_duckdb_stats(),
        "documents_discovered": len(sources),
        "collections": collection_counts,
        "status_counts": counts,
        "total_chunks_lancedb": total_chunks,
        "portable_jsonl_chunks": jsonl_count,
        "portable_jsonl_path": str(Path(output_jsonl_path).resolve()),
        "lancedb_dir": str(settings.lancedb_dir),
        "manifest_sqlite_path": str(settings.manifest_sqlite_path),
        "errors": errors,
    }


def reembed_jsonl_to_lancedb(
    jsonl_path: Path = DEFAULT_PORTABLE_JSONL_PATH,
    *,
    settings: RAGSettings | None = None,
    batch_size: int = 64,
    search_onnx_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Rebuild LanceDB `rag_chunks` + native FTS + manifest in one step from portable JSONL (Rig 2 D:)."""
    jsonl_file = Path(jsonl_path).resolve()
    if not jsonl_file.exists():
        raise FileNotFoundError(f"Portable JSONL file not found: {jsonl_file}")

    if settings is None:
        configure_local_onnx_env(search_roots=search_onnx_roots)
        settings = load_settings()

    plugin = GroundedCorrectionPlugin(settings=settings)
    indexer = plugin.indexer

    existing_table = indexer.get_table()
    if existing_table is not None:
        indexer._db.drop_table(TABLE_NAME)
    with sqlite3.connect(settings.manifest_sqlite_path) as conn:
        conn.execute("DELETE FROM ingest_manifest")
        conn.commit()

    chunks: list[DocumentChunk] = []
    manifest_docs: dict[str, tuple[str, str, int]] = {}

    for raw_line in jsonl_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        meta = dict(rec.get("metadata") or {})
        for key in (
            "spec_code",
            "collection",
            "cas_numbers",
            "chemical_names",
            "grades",
            "formulas",
            "is_chemical_focused",
            "relative_source_path",
        ):
            if key in rec and key not in meta:
                meta[key] = rec[key]

        chunk = DocumentChunk(
            chunk_id=str(rec["chunk_id"]),
            doc_id=str(rec["doc_id"]),
            source_path=str(rec["source_path"]),
            doc_type=str(rec.get("doc_type") or "ocr_md"),
            file_sha256=str(rec.get("file_sha256") or ""),
            chunk_index=int(rec.get("chunk_index") or 0),
            header_path=str(rec.get("header_path") or ""),
            raw_content=str(rec["raw_content"]),
            bm25_tokens=str(rec.get("bm25_tokens") or plugin.tokenizer.to_bm25_string(str(rec["raw_content"]))),
            numeral_style=rec.get("numeral_style") or "none",
            contains_table=bool(rec.get("contains_table", False)),
            image_paths=list(rec.get("image_paths") or []),
            metadata=meta,
        )
        chunks.append(chunk)
        src_key = chunk.source_path
        prev = manifest_docs.get(src_key)
        manifest_docs[src_key] = (chunk.doc_id, chunk.file_sha256, (prev[2] if prev else 0) + 1)

    table = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        records = indexer._chunks_to_records(batch)
        pa_tbl = pa.Table.from_pylist(records, schema=indexer._arrow_schema())
        if table is None:
            table = indexer._db.create_table(TABLE_NAME, data=pa_tbl)
        else:
            table.add(pa_tbl)

    if table is not None and table.count_rows() > 0:
        indexer._ensure_fts_index(table)

    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(settings.manifest_sqlite_path) as conn:
        for src_path, (doc_id, sha, cnt) in manifest_docs.items():
            conn.execute(
                """
                INSERT INTO ingest_manifest (source_path, doc_id, file_sha256, chunk_count, figure_count, updated_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (src_path, doc_id, sha, cnt, now),
            )
        conn.commit()

    return {
        "embedder_backend": plugin.embedder.backend_name,
        "embedder_dim": plugin.embedder.dim,
        "reembedded_chunks": indexer.count_chunks(),
        "documents_restored": len(manifest_docs),
        "lancedb_dir": str(settings.lancedb_dir),
    }
