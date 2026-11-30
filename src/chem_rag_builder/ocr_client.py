"""Async, rate-limited, retry-hardened OCR client isolated from air-gapped runtime packages.

Reads endpoint/credentials safely from an external `.env` file (supporting `KEY=VALUE`,
JSON, raw token lines, or multi-line `curl` snippets), performs Gemini REST OCR with
high-resolution PDF understanding, extracts digital PDF text for fidelity benchmarking,
and stores SHA-256 checkpoints in SQLite alongside Marker-compatible `.md` and `.json`.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import html as html_lib
import io
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import time
from typing import Any, Callable, Awaitable
import unicodedata
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr
import pypdfium2 as pdfium


DEFAULT_ENV_PATH = Path(r"E:\side_projects\datalab-inspire-OCR\.env")

CHEM_OCR_PROMPT = """You are a precision OCR transcriber for Thai government technical specifications, analytical chemistry documents, scientific equipment TORs, and administrative notices.
Transcribe 100% of the document word-for-word, page by page, in exact reading order (ถอดข้อความทั้งหมดแบบคำต่อคำ เรียงตามลำดับหน้า ห้ามสรุปหรือตัดทอนเนื้อหา).

STRICT REQUIREMENTS:
1. Completeness: Transcribe 100% of visible text — headings, item numbers, paragraphs, lists, footnotes, official stamps, and handwritten annotations/dates/signatures. Never summarize, skip, abbreviate, or translate.
2. Output Format: Emit clean Markdown for headings (`#`, `##`, `###`), lists, and prose (do NOT add `<div style="...">` wrappers, inline CSS styles, or LaTeX `$...$` / `\\begin{array}` / `\\text{...}` wrappers). Emit ALL tables strictly as semantic HTML `<table>` elements with `<thead>...</thead>` and `<tbody>...</tbody>`.
3. Table Structure: Preserve merged cells accurately using exact `colspan="..."` and `rowspan="..."` attributes on `<th>` and `<td>` tags. Do NOT flatten multi-row headers or use Markdown pipe tables.
4. Numeral Fidelity: Preserve Thai numerals (`๐-๙`) vs Arabic numerals (`0-9`) strictly as printed on the page. Never convert Thai digits to Arabic digits or vice versa.
5. Thai Script Fidelity: Preserve exact Thai spelling, tone marks, vowels, and diacritics in Unicode NFC (never output broken PUA glyphs).
6. Chemical & Analytical Precision: Preserve verbatim all CAS Registry Numbers (e.g. `67-56-1`, `7664-93-9`), IUPAC/common/Thai chemical names, molecular formulas and hydrates in plain text/Unicode (e.g. `CH3CN`, `CaCl2·2H2O`, `H2SO4`, `H₂SO₄`, `CH3COONH4`), purity/assay grades (`AR`, `ACS`, `HPLC`, `LC-MS`, `LC/MS`, `GC-MS`, `ICP-MS`, `≥ 99.9%`), concentrations, units (`µg/L`, `mg/kg`, `mL`, `µL`, `g/mol`, `°C`, `nm`, `m/z`, `bar`, `psi`), packaging sizes, LOD/LOQ/MDL/precision specs, chromatographic columns, detectors, and wavelengths.
7. Page Markers: Prefix each page with `<!-- page: N -->` (where N is the 1-based page number in this PDF segment) without breaking semantic flow.
8. Return ONLY the transcribed Markdown/HTML document without commentary before or after, and without wrapping the entire output in ```markdown code fences."""

_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s*:\s*(\d+)\s*-->|^##\s*Page\s+(\d+)\s*$", re.IGNORECASE)
_OUTER_FENCE_RE = re.compile(r"^\s*```(?:markdown|md|html)?\s*\r?\n(.*?)\r?\n```\s*$", re.DOTALL | re.IGNORECASE)

_CAS_CANDIDATE_RE = re.compile(r"\b(\d{2,7})-(\d{2})-(\d)\b")
_PUA_RE = re.compile(r"[\ue000-\uf8ff]")
_THAI_PUA_RE = re.compile(r"[\uf700-\uf7ff]")
_Q_RUN_RE = re.compile(r"\?{3,}")
_LONE_THAI_COMBINING_RE = re.compile(r"(?:^|\s)[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")
_THAI_DIGIT_RE = re.compile(r"[๐-๙]")
_ARABIC_DIGIT_RE = re.compile(r"[0-9]")
_GRADE_RE = re.compile(
    r"\b(?:AR\s+grade|ACS(?:\s+grade)?|HPLC(?:\s+grade)?|LC[-/]MS(?:/MS)?(?:\s+grade)?|"
    r"GC[-/]MS(?:/MS)?|ICP[-/]MS|ICP[-/]OES|USP|EP|Analytical\s+Reagent|Reagent\s+Grade)\b",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"(?:µg|ug|mg|ng|pg|kg|g|mL|ml|µL|uL|L)\s*/\s*(?:L|mL|ml|kg|g|mol|100g)|"
    r"\b(?:g/mol|mg/L|µg/L|mg/kg|µg/kg|m/z|nm|°C|ºC|℃|ppm|ppb|ppt|MΩ·cm|rpm|psi|bar)\b"
)
_FORMULA_RE = re.compile(
    r"\b(?:[A-Z][a-z]?(?:[0-9₀-₉]+)?(?:[A-Z][a-z]?[0-9₀-₉]*|\([A-Za-z0-9₀-₉]+\)[0-9₀-₉]*)+)(?:·\d*H[2₂]O)?\b"
)


class OCRQuotaExhaustedError(RuntimeError):
    """Raised when the external OCR API hits a billing/daily quota or auth wall."""

    def __init__(self, message: str, *, status_code: int | None = None, reason: str = "") -> None:
        self.status_code = status_code
        self.reason = reason
        super().__init__(redact_secret(message))


class OCRTransientError(RuntimeError):
    """Raised when transient HTTP 429/5xx or transport retries are exhausted."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(redact_secret(message))


def redact_secret(text: str, api_key: str | None = None) -> str:
    """Scrub raw API keys, bearer tokens, and query-string keys from any string."""
    out = text or ""
    if api_key:
        out = out.replace(api_key, "<REDACTED>")
    out = re.sub(r"AIza[0-9A-Za-z_-]{10,}", "<REDACTED_KEY>", out)
    out = re.sub(r"AQ\.[0-9A-Za-z_-]{15,}", "<REDACTED_KEY>", out)
    out = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1<REDACTED>", out, flags=re.IGNORECASE)
    out = re.sub(r"(x-goog-api-key\s*[:=]\s*['\"]?)([^'\"\s,}]+)", r"\1<REDACTED>", out, flags=re.IGNORECASE)
    out = re.sub(r"(x-api-key\s*[:=]\s*['\"]?)([^'\"\s,}]+)", r"\1<REDACTED>", out, flags=re.IGNORECASE)
    out = re.sub(r"(authorization\s*[:=]\s*['\"]?bearer\s+)([^'\"\s,}]+)", r"\1<REDACTED>", out, flags=re.IGNORECASE)
    return out


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    path = Path(file_path)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def is_valid_cas(cas_no: str) -> bool:
    """Validate CAS Registry Number using the official mod-10 check-digit rule."""
    m = re.fullmatch(r"\s*(\d{2,7})-(\d{2})-(\d)\s*", cas_no or "")
    if not m:
        return False
    digits = m.group(1) + m.group(2)
    check_digit = int(m.group(3))
    checksum = sum(idx * int(ch) for idx, ch in enumerate(reversed(digits), start=1))
    return (checksum % 10) == check_digit


class OCREnvConfig(BaseModel):
    """Sanitized OCR endpoint configuration loaded from `.env` (secrets masked)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    provider: str = "gemini"
    endpoint_url: str
    base_url: str
    model: str
    auth_header: str = "X-goog-api-key"
    auth_prefix: str = ""
    api_key: SecretStr
    parse_format: str = "kv"
    env_path: str = ""

    def __repr__(self) -> str:
        return (
            f"OCREnvConfig(provider={self.provider!r}, model={self.model!r}, "
            f"endpoint_url={self.endpoint_url!r}, auth_header={self.auth_header!r}, "
            f"key_present=True, parse_format={self.parse_format!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def redacted_info(self) -> dict[str, Any]:
        """Return safe diagnostic metadata with zero raw secrets."""
        raw_key = self.api_key.get_secret_value()
        return {
            "provider": self.provider,
            "endpoint_url": self.endpoint_url,
            "base_url": self.base_url,
            "model": self.model,
            "auth_header": self.auth_header,
            "key_present": bool(raw_key),
            "key_length": len(raw_key),
            "parse_format": self.parse_format,
            "env_path": self.env_path,
        }

    def auth_headers(self) -> dict[str, str]:
        """Construct HTTP auth headers at request time only."""
        key = self.api_key.get_secret_value()
        val = f"{self.auth_prefix}{key}" if self.auth_prefix else key
        return {self.auth_header: val}

    def endpoint_for_model(self, model_name: str | None = None) -> str:
        """Resolve REST `:generateContent` URL for the configured or fallback model."""
        target = (model_name or self.model).strip()
        if "/models/" in self.endpoint_url:
            return re.sub(r"/models/[^:/?\s]+", f"/models/{target}", self.endpoint_url, count=1)
        if self.base_url:
            return f"{self.base_url}/v1beta/models/{target}:generateContent"
        return self.endpoint_url


def _strip_key_from_url(url: str) -> tuple[str, str | None]:
    parsed = urlparse(url)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    extracted_key: str | None = None
    if "key" in qs and qs["key"]:
        extracted_key = qs["key"][0].strip()
        del qs["key"]
    new_query = urlencode(qs, doseq=True)
    cleaned = urlunparse(parsed._replace(query=new_query))
    return cleaned, extracted_key


def _extract_model_from_url(url: str) -> str | None:
    m = re.search(r"/models/([^:/?\s\"']+)", url)
    return m.group(1) if m else None


def load_ocr_env_config(env_path: str | Path = DEFAULT_ENV_PATH) -> OCREnvConfig:
    """Safely parse `.env` supporting KEY=VALUE, JSON, curl snippets, or raw token lines."""
    path = Path(env_path)
    if not path.exists():
        raise FileNotFoundError(f"OCR .env file not found: {path}")

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError(f"OCR .env file is empty: {path}")

    endpoint_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    auth_header = "X-goog-api-key"
    auth_prefix = ""
    parse_format = "unknown"

    # 1. JSON format
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parse_format = "json"
                endpoint_url = obj.get("endpoint_url") or obj.get("OCR_ENDPOINT") or obj.get("endpoint")
                model = obj.get("model") or obj.get("OCR_MODEL") or obj.get("GEMINI_MODEL")
                api_key = (
                    obj.get("api_key")
                    or obj.get("GEMINI_API_KEY")
                    or obj.get("GOOGLE_API_KEY")
                    or obj.get("OCR_API_KEY")
                )
        except json.JSONDecodeError:
            pass

    # 2. KEY=VALUE lines (skipping JSON/curl lines that happen to contain '=')
    if parse_format == "unknown":
        kv_pairs: dict[str, str] = {}
        non_kv_lines: list[str] = []
        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            kv_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line)
            if kv_match:
                k = kv_match.group(1).strip()
                v = kv_match.group(2).strip().strip('"').strip("'")
                kv_pairs[k.upper()] = v
            else:
                non_kv_lines.append(line)

        if kv_pairs:
            parse_format = "kv"
            for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OCR_API_KEY", "API_KEY", "X_GOOG_API_KEY"):
                if kv_pairs.get(key_name):
                    api_key = kv_pairs[key_name]
                    break
            for ep_name in ("OCR_ENDPOINT", "GEMINI_ENDPOINT", "ENDPOINT_URL", "API_ENDPOINT"):
                if kv_pairs.get(ep_name):
                    endpoint_url = kv_pairs[ep_name]
                    break
            for m_name in ("OCR_MODEL", "GEMINI_MODEL", "MODEL"):
                if kv_pairs.get(m_name):
                    model = kv_pairs[m_name]
                    break

        # 3. Curl / non-KV lines (can complement KV or stand alone)
        if non_kv_lines:
            joined = " ".join(non_kv_lines)
            if "curl " in joined.lower() or "http://" in joined or "https://" in joined:
                if parse_format == "unknown":
                    parse_format = "curl"
                url_match = re.search(r"https?://[^\s'\"\\]+", joined)
                if url_match and not endpoint_url:
                    raw_url = url_match.group(0)
                    cleaned_url, query_key = _strip_key_from_url(raw_url)
                    endpoint_url = cleaned_url
                    if query_key and not api_key:
                        api_key = query_key

                # Extract headers such as -H 'X-goog-api-key: ...' or -H "Authorization: Bearer ..."
                for hdr_match in re.finditer(r"-H\s+(['\"])(.*?)\1", joined):
                    hdr_body = hdr_match.group(2)
                    if ":" not in hdr_body:
                        continue
                    h_name, h_val = hdr_body.split(":", 1)
                    h_name_clean = h_name.strip()
                    h_val_clean = h_val.strip()
                    low_name = h_name_clean.lower()
                    if low_name in ("x-goog-api-key", "x-api-key"):
                        auth_header = h_name_clean
                        auth_prefix = ""
                        if not api_key:
                            api_key = h_val_clean
                    elif low_name == "authorization":
                        auth_header = "Authorization"
                        if h_val_clean.lower().startswith("bearer "):
                            auth_prefix = "Bearer "
                            if not api_key:
                                api_key = h_val_clean[7:].strip()
                        else:
                            auth_prefix = ""
                            if not api_key:
                                api_key = h_val_clean

            # 4. Raw key line fallback
            if not api_key:
                for line in non_kv_lines:
                    token = line.strip().strip('"').strip("'")
                    if token.startswith("AIza") or (
                        len(token) >= 24
                        and not any(ch.isspace() for ch in token)
                        and not token.startswith(("-", "{", "[", "}"))
                    ):
                        api_key = token
                        if parse_format == "unknown":
                            parse_format = "raw_key"
                        break

    if endpoint_url:
        endpoint_url, q_key = _strip_key_from_url(endpoint_url)
        if q_key and not api_key:
            api_key = q_key
        if not model:
            model = _extract_model_from_url(endpoint_url)

    model = model or "gemini-flash-latest"
    if not endpoint_url:
        endpoint_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )

    if not api_key:
        raise ValueError(
            f"Could not find OCR API key/token in {path} (format={parse_format})."
        )

    parsed_ep = urlparse(endpoint_url)
    base_url = f"{parsed_ep.scheme}://{parsed_ep.netloc}" if parsed_ep.scheme and parsed_ep.netloc else ""
    provider = "gemini" if "generativelanguage.googleapis.com" in endpoint_url else "custom_http"

    return OCREnvConfig(
        provider=provider,
        endpoint_url=endpoint_url,
        base_url=base_url,
        model=model,
        auth_header=auth_header,
        auth_prefix=auth_prefix,
        api_key=SecretStr(api_key),
        parse_format=parse_format,
        env_path=str(path),
    )


def clean_ocr_markdown(raw_text: str) -> str:
    """Strip accidental outer Markdown fences and normalize Unicode NFC while keeping digits intact."""
    text = (raw_text or "").strip()
    m = _OUTER_FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    return unicodedata.normalize("NFC", text)


def _extract_response_text(payload: dict[str, Any]) -> tuple[str, str]:
    """Extract concatenated non-thought text and finishReason from Gemini generateContent JSON."""
    candidates = payload.get("candidates") or []
    if not candidates:
        prompt_fb = payload.get("promptFeedback") or {}
        block_reason = prompt_fb.get("blockReason") or "NO_CANDIDATES"
        raise OCRTransientError(f"Gemini returned no candidates (reason={block_reason}).")

    cand = candidates[0]
    finish_reason = str(cand.get("finishReason") or "STOP")
    parts = ((cand.get("content") or {}).get("parts") or [])
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        txt = part.get("text")
        if txt:
            texts.append(str(txt))
    joined = "\n".join(texts).strip()
    cleaned = clean_ocr_markdown(joined)
    if not cleaned:
        raise OCRTransientError(f"Gemini returned empty text (finishReason={finish_reason}).")
    return cleaned, finish_reason


def markdown_to_marker_json(
    markdown_text: str,
    *,
    source_path: str | Path,
    source_sha256: str,
    collection: str,
    extraction_method: str,
    page_count: int = 1,
    model_used: str = "",
    usage: dict[str, Any] | None = None,
    quality_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert Markdown + HTML `<table>` text into a `parse_ocr_output`-compatible JSON dict."""
    cleaned = clean_ocr_markdown(markdown_text)
    blocks: list[dict[str, Any]] = []
    current_page = 0
    block_counter = 0

    def next_id(btype: str, page_idx: int) -> str:
        nonlocal block_counter
        bid = f"/page/{page_idx}/{btype}/{block_counter}"
        block_counter += 1
        return bid

    cursor = 0
    segments: list[tuple[str, str]] = []
    for match in _TABLE_BLOCK_RE.finditer(cleaned):
        if match.start() > cursor:
            before = cleaned[cursor : match.start()].strip()
            if before:
                segments.append(("text", before))
        segments.append(("table", match.group(0).strip()))
        cursor = match.end()
    if cursor < len(cleaned):
        tail = cleaned[cursor:].strip()
        if tail:
            segments.append(("text", tail))

    for kind, seg in segments:
        if kind == "table":
            blocks.append(
                {
                    "id": next_id("Table", current_page),
                    "block_type": "Table",
                    "html": seg,
                    "page": current_page,
                }
            )
            continue

        for para in re.split(r"\n{2,}", seg):
            p = para.strip()
            if not p:
                continue
            pm = _PAGE_MARKER_RE.match(p)
            if pm:
                page_num = int(pm.group(1) or pm.group(2))
                current_page = max(0, page_num - 1)
                if p.startswith("<!--"):
                    continue

            prose_buf: list[str] = []

            def flush_prose() -> None:
                if not prose_buf:
                    return
                body = "\n".join(prose_buf).strip()
                prose_buf.clear()
                if not body:
                    return
                blocks.append(
                    {
                        "id": next_id("Text", current_page),
                        "block_type": "Text",
                        "markdown": body,
                        "html": f"<p>{html_lib.escape(body)}</p>",
                        "page": current_page,
                    }
                )

            for raw_ln in p.splitlines():
                ln_s = raw_ln.strip()
                pm_ln = _PAGE_MARKER_RE.match(ln_s)
                if pm_ln:
                    flush_prose()
                    page_num = int(pm_ln.group(1) or pm_ln.group(2))
                    current_page = max(0, page_num - 1)
                    if not ln_s.startswith("<!--"):
                        prose_buf.append(raw_ln)
                    continue
                hm = _HEADING_LINE_RE.match(ln_s)
                if hm:
                    flush_prose()
                    lvl = len(hm.group(1))
                    heading_txt = hm.group(2).strip()
                    blocks.append(
                        {
                            "id": next_id("SectionHeader", current_page),
                            "block_type": "SectionHeader",
                            "html": f"<h{lvl}>{html_lib.escape(heading_txt)}</h{lvl}>",
                            "markdown": ln_s,
                            "page": current_page,
                        }
                    )
                    continue
                prose_buf.append(raw_ln)
            flush_prose()

    checkpoint_id = f"{collection}_{Path(source_path).stem}_{source_sha256[:12]}"
    return {
        "status": "complete",
        "success": True,
        "checkpoint_id": checkpoint_id,
        "page_count": page_count,
        "markdown": cleaned,
        "chunks": {
            "blocks": blocks,
            "metadata": {
                "source_path": str(source_path),
                "source_sha256": source_sha256,
                "collection": collection,
                "extraction_method": extraction_method,
            },
        },
        "metadata": {
            "source_path": str(source_path),
            "source_sha256": source_sha256,
            "collection": collection,
            "extraction_method": extraction_method,
            "model_used": model_used,
            "usage": usage or {},
            "quality_metrics": quality_metrics or {},
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def score_chemical_representation(text: str) -> dict[str, Any]:
    """Score chemical, Thai-script, numeral, and HTML table fidelity of extracted text."""
    s = unicodedata.normalize("NFC", text or "")
    non_ws = len(re.sub(r"\s+", "", s))
    pua_count = len(_PUA_RE.findall(s))
    thai_pua_count = len(_THAI_PUA_RE.findall(s))
    replacement_count = s.count("\ufffd")
    q_run_count = len(_Q_RUN_RE.findall(s))
    lone_combining = len(_LONE_THAI_COMBINING_RE.findall(s))
    thai_digits = len(_THAI_DIGIT_RE.findall(s))
    arabic_digits = len(_ARABIC_DIGIT_RE.findall(s))
    html_tables = len(re.findall(r"<table\b", s, re.IGNORECASE))
    html_theads = len(re.findall(r"<thead\b", s, re.IGNORECASE))
    colspans = len(re.findall(r'colspan\s*=\s*["\']?\d+', s, re.IGNORECASE))
    rowspans = len(re.findall(r'rowspan\s*=\s*["\']?\d+', s, re.IGNORECASE))

    valid_cas: list[str] = []
    invalid_cas: list[str] = []
    for m in _CAS_CANDIDATE_RE.finditer(s):
        cas = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if is_valid_cas(cas):
            if cas not in valid_cas:
                valid_cas.append(cas)
        else:
            if cas not in invalid_cas:
                invalid_cas.append(cas)

    grade_hits = len(_GRADE_RE.findall(s))
    unit_hits = len(_UNIT_RE.findall(s))
    formula_hits = len(_FORMULA_RE.findall(s))

    # Composite chemical-fidelity heuristic for OCR vs digital benchmarking
    garble_penalty = (pua_count * 5.0) + (replacement_count * 5.0) + (q_run_count * 8.0) + (lone_combining * 1.5)
    fidelity_score = round(
        (min(non_ws, 20000) / 500.0)
        + (len(valid_cas) * 8.0)
        + (html_tables * 10.0)
        + (html_theads * 4.0)
        + ((colspans + rowspans) * 2.5)
        + (grade_hits * 2.0)
        + (min(unit_hits, 30) * 1.0)
        + (min(formula_hits, 20) * 1.5)
        - (len(invalid_cas) * 3.0)
        - garble_penalty,
        2,
    )

    return {
        "char_count": len(s),
        "non_ws_chars": non_ws,
        "pua_count": pua_count,
        "thai_pua_count": thai_pua_count,
        "replacement_char_count": replacement_count,
        "q_run_count": q_run_count,
        "lone_thai_combining_count": lone_combining,
        "thai_digit_count": thai_digits,
        "arabic_digit_count": arabic_digits,
        "html_table_count": html_tables,
        "html_thead_count": html_theads,
        "colspan_count": colspans,
        "rowspan_count": rowspans,
        "cas_valid_count": len(valid_cas),
        "cas_invalid_count": len(invalid_cas),
        "valid_cas_list": valid_cas,
        "grade_hits": grade_hits,
        "unit_hits": unit_hits,
        "formula_hits": formula_hits,
        "fidelity_score": fidelity_score,
    }


def extract_pdf_digital_text(pdf_path: str | Path) -> tuple[str, int, dict[str, Any]]:
    """Extract embedded text layer via pypdfium2 (0 VRAM) and compute quality metrics."""
    path = Path(pdf_path)
    pdf = pdfium.PdfDocument(str(path))
    try:
        page_count = len(pdf)
        parts: list[str] = [f"# {path.stem}"]
        for idx in range(page_count):
            page = pdf[idx]
            tp = page.get_textpage()
            try:
                txt = (tp.get_text_range() or "").strip()
            finally:
                tp.close()
                page.close()
            if txt:
                parts.append(f"<!-- page: {idx + 1} -->\n\n{unicodedata.normalize('NFC', txt)}")
    finally:
        pdf.close()

    md_text = "\n\n".join(parts)
    metrics = score_chemical_representation(md_text)
    return md_text, page_count, metrics


def _render_pdf_segment_pngs(pdf_bytes: bytes, dpi: int = 192) -> list[bytes]:
    """Render pages of a PDF segment to PNG bytes as a fallback when PDF mode triggers RECITATION."""
    src_pdf = pdfium.PdfDocument(pdf_bytes)
    images: list[bytes] = []
    scale = dpi / 72.0
    try:
        for idx in range(len(src_pdf)):
            page = src_pdf[idx]
            try:
                pil_img = page.render(scale=scale).to_pil().convert("RGB")
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                images.append(buf.getvalue())
            finally:
                page.close()
    finally:
        src_pdf.close()
    return images


def _split_pdf_bytes_chunks(pdf_bytes: bytes, max_pages_per_request: int) -> list[tuple[bytes, int, int]]:
    """Split a PDF byte buffer into `(chunk_bytes, start_page_1based, page_count)` segments."""
    src_pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        total_pages = len(src_pdf)
        if total_pages <= max_pages_per_request or max_pages_per_request <= 0:
            return [(pdf_bytes, 1, total_pages)]

        chunks: list[tuple[bytes, int, int]] = []
        for start in range(0, total_pages, max_pages_per_request):
            end = min(total_pages, start + max_pages_per_request)
            dst_pdf = pdfium.PdfDocument.new()
            try:
                dst_pdf.import_pages(src_pdf, pages=list(range(start, end)))
                buf = io.BytesIO()
                dst_pdf.save(buf)
                chunks.append((buf.getvalue(), start + 1, end - start))
            finally:
                dst_pdf.close()
        return chunks
    finally:
        src_pdf.close()


@dataclass
class CheckpointRecord:
    """Persistent SQLite checkpoint row for one source PDF."""

    source_path: str
    collection: str
    stem: str
    source_sha256: str
    extraction_method: str
    status: str  # "completed" | "failed" | "quota_blocked"
    chem_tier: str = ""
    triage_ocr_status: str = ""
    page_count: int = 0
    md_path: str = ""
    json_path: str = ""
    model_used: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    updated_at: str = ""


class OCRCheckpointStore:
    """SQLite-backed SHA-256 checkpoint store for idempotent batch OCR runs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ocr_checkpoints (
                    source_path TEXT PRIMARY KEY,
                    collection TEXT NOT NULL,
                    stem TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    chem_tier TEXT DEFAULT '',
                    triage_ocr_status TEXT DEFAULT '',
                    extraction_method TEXT NOT NULL,
                    status TEXT NOT NULL,
                    page_count INTEGER DEFAULT 0,
                    md_path TEXT DEFAULT '',
                    json_path TEXT DEFAULT '',
                    model_used TEXT DEFAULT '',
                    prompt_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    elapsed_seconds REAL DEFAULT 0.0,
                    quality_metrics_json TEXT DEFAULT '{}',
                    error TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, source_path: str | Path) -> CheckpointRecord | None:
        norm_path = str(Path(source_path).resolve())
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT source_path, collection, stem, source_sha256, chem_tier,
                       triage_ocr_status, extraction_method, status, page_count,
                       md_path, json_path, model_used, prompt_tokens, output_tokens,
                       total_tokens, elapsed_seconds, quality_metrics_json, error, updated_at
                FROM ocr_checkpoints
                WHERE source_path = ?
                """,
                (norm_path,),
            ).fetchone()
        if not row:
            return None
        try:
            metrics = json.loads(row[16] or "{}")
        except json.JSONDecodeError:
            metrics = {}
        return CheckpointRecord(
            source_path=row[0],
            collection=row[1],
            stem=row[2],
            source_sha256=row[3],
            chem_tier=row[4] or "",
            triage_ocr_status=row[5] or "",
            extraction_method=row[6],
            status=row[7],
            page_count=int(row[8] or 0),
            md_path=row[9] or "",
            json_path=row[10] or "",
            model_used=row[11] or "",
            prompt_tokens=int(row[12] or 0),
            output_tokens=int(row[13] or 0),
            total_tokens=int(row[14] or 0),
            elapsed_seconds=float(row[15] or 0.0),
            quality_metrics=metrics,
            error=row[17] or "",
            updated_at=row[18] or "",
        )

    def is_completed(self, source_path: str | Path, source_sha256: str) -> bool:
        rec = self.get(source_path)
        if not rec or rec.status != "completed" or rec.source_sha256 != source_sha256:
            return False
        md_ok = bool(rec.md_path) and Path(rec.md_path).exists() and Path(rec.md_path).stat().st_size > 0
        json_ok = bool(rec.json_path) and Path(rec.json_path).exists() and Path(rec.json_path).stat().st_size > 0
        return md_ok and json_ok

    def upsert(self, rec: CheckpointRecord) -> None:
        now = rec.updated_at or datetime.now(timezone.utc).isoformat()
        norm_path = str(Path(rec.source_path).resolve())
        safe_err = redact_secret(rec.error)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ocr_checkpoints (
                    source_path, collection, stem, source_sha256, chem_tier,
                    triage_ocr_status, extraction_method, status, page_count,
                    md_path, json_path, model_used, prompt_tokens, output_tokens,
                    total_tokens, elapsed_seconds, quality_metrics_json, error, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_path) DO UPDATE SET
                    collection = excluded.collection,
                    stem = excluded.stem,
                    source_sha256 = excluded.source_sha256,
                    chem_tier = excluded.chem_tier,
                    triage_ocr_status = excluded.triage_ocr_status,
                    extraction_method = excluded.extraction_method,
                    status = excluded.status,
                    page_count = excluded.page_count,
                    md_path = excluded.md_path,
                    json_path = excluded.json_path,
                    model_used = excluded.model_used,
                    prompt_tokens = excluded.prompt_tokens,
                    output_tokens = excluded.output_tokens,
                    total_tokens = excluded.total_tokens,
                    elapsed_seconds = excluded.elapsed_seconds,
                    quality_metrics_json = excluded.quality_metrics_json,
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (
                    norm_path,
                    rec.collection,
                    rec.stem,
                    rec.source_sha256,
                    rec.chem_tier,
                    rec.triage_ocr_status,
                    rec.extraction_method,
                    rec.status,
                    rec.page_count,
                    rec.md_path,
                    rec.json_path,
                    rec.model_used,
                    rec.prompt_tokens,
                    rec.output_tokens,
                    rec.total_tokens,
                    rec.elapsed_seconds,
                    json.dumps(rec.quality_metrics, ensure_ascii=False),
                    safe_err,
                    now,
                ),
            )
            conn.commit()

    def summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            by_status = dict(
                conn.execute("SELECT status, COUNT(*) FROM ocr_checkpoints GROUP BY status").fetchall()
            )
            by_collection = dict(
                conn.execute(
                    "SELECT collection, COUNT(*) FROM ocr_checkpoints WHERE status='completed' GROUP BY collection"
                ).fetchall()
            )
            by_method = dict(
                conn.execute(
                    "SELECT extraction_method, COUNT(*) FROM ocr_checkpoints WHERE status='completed' GROUP BY extraction_method"
                ).fetchall()
            )
            tok_row = conn.execute(
                "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(output_tokens), 0), COALESCE(SUM(total_tokens), 0) "
                "FROM ocr_checkpoints WHERE status='completed'"
            ).fetchone()
        return {
            "by_status": by_status,
            "completed_by_collection": by_collection,
            "completed_by_method": by_method,
            "prompt_tokens": int(tok_row[0] if tok_row else 0),
            "output_tokens": int(tok_row[1] if tok_row else 0),
            "total_tokens": int(tok_row[2] if tok_row else 0),
        }


class AsyncRateLimiter:
    """Async RPM spacing and shared backoff gate for concurrent API workers."""

    def __init__(
        self,
        max_rpm: float = 30.0,
        min_interval_sec: float | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if min_interval_sec is not None:
            self.min_interval = max(0.0, float(min_interval_sec))
        elif max_rpm > 0:
            self.min_interval = 60.0 / float(max_rpm)
        else:
            self.min_interval = 0.0
        self._sleep = sleep_fn
        self._lock = asyncio.Lock()
        self._next_allowed_at = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait_sec = self._next_allowed_at - now
            if wait_sec > 0:
                await self._sleep(wait_sec)
                now = time.monotonic()
            self._next_allowed_at = max(self._next_allowed_at, now) + self.min_interval

    async def push_cooldown(self, delay_sec: float) -> None:
        async with self._lock:
            target = time.monotonic() + max(0.0, delay_sec)
            if target > self._next_allowed_at:
                self._next_allowed_at = target


@dataclass
class OCRResult:
    """Structured OCR response for one PDF document."""

    markdown: str
    marker_json: dict[str, Any]
    page_count: int
    model_used: str
    extraction_method: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0
    quality_metrics: dict[str, Any] = field(default_factory=dict)


def _is_daily_quota_or_auth_block(status_code: int, body_text: str) -> tuple[bool, str]:
    """Classify unrecoverable auth/billing/daily quota limits vs retryable RPM/TPM limits."""
    low = (body_text or "").lower()
    if status_code in (401, 403):
        return True, f"auth_or_permission_{status_code}"
    if status_code == 402:
        return True, "prepay_credits_depleted"
    if status_code == 400 and ("api_key_invalid" in low or "api key not valid" in low):
        return True, "api_key_invalid"
    if status_code == 429:
        is_rpm_or_tpm = (
            "requestsperminute" in low
            or "tokensperminute" in low
            or "per minute" in low
            or "perminute" in low
        )
        if "requestsperday" in low or "perday" in low or "per_day" in low or "per day" in low:
            return True, "daily_quota_exhausted"
        if ("limit: 0" in low or '"quotavalue": "0"' in low) and not is_rpm_or_tpm:
            return True, "quota_limit_zero"
        if not is_rpm_or_tpm and ("credit" in low or "billing account" in low):
            return True, "billing_or_credit_cap"
    return False, ""


def _parse_retry_after(resp: httpx.Response, body_text: str = "") -> float | None:
    raw = resp.headers.get("Retry-After")
    if raw:
        try:
            return max(0.0, float(raw.strip()))
        except ValueError:
            pass
    m = re.search(r"please\s+retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", body_text or "", re.IGNORECASE)
    if m:
        try:
            return max(0.0, float(m.group(1)) + 0.5)
        except ValueError:
            pass
    m_detail = re.search(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', body_text or "", re.IGNORECASE)
    if m_detail:
        try:
            return max(0.0, float(m_detail.group(1)) + 0.5)
        except ValueError:
            pass
    return None


class GeminiOCRClient:
    """Async rate-limited Gemini REST OCR client isolated inside `chem_rag_builder`."""

    def __init__(
        self,
        config: OCREnvConfig,
        *,
        max_rpm: float = 30.0,
        min_interval_sec: float | None = None,
        concurrency: int = 2,
        max_retries: int = 5,
        base_backoff_sec: float = 2.0,
        max_backoff_sec: float = 60.0,
        timeout_seconds: float = 60.0,
        inline_max_bytes: int = 12 * 1024 * 1024,
        max_pages_per_request: int = 10,
        media_resolution: str | None = "MEDIA_RESOLUTION_HIGH",
        thinking_level: str | None = "low",
        thinking_budget: int | None = None,
        temperature: float | None = None,
        model_override: str | None = None,
        fallback_models: tuple[str, ...] | list[str] = ("gemini-3-flash-preview", "gemini-flash-lite-latest"),
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.config = config
        self.rate_limiter = AsyncRateLimiter(
            max_rpm=max_rpm,
            min_interval_sec=min_interval_sec,
            sleep_fn=sleep_fn,
        )
        self._semaphore = asyncio.Semaphore(max(1, concurrency))
        self.max_retries = max(0, max_retries)
        self.base_backoff_sec = max(0.0, base_backoff_sec)
        self.max_backoff_sec = max(self.base_backoff_sec, max_backoff_sec)
        self.timeout_seconds = timeout_seconds
        self.inline_max_bytes = inline_max_bytes
        self.max_pages_per_request = max_pages_per_request
        self.media_resolution = media_resolution
        self.thinking_level = thinking_level
        self.thinking_budget = thinking_budget
        self.temperature = temperature
        self.primary_model = (model_override or config.model).strip()
        self.fallback_models = tuple(
            m.strip() for m in fallback_models if m and m.strip() and m.strip() != self.primary_model
        )
        self._transport = transport
        self._sleep = sleep_fn
        self._client: httpx.AsyncClient | None = None
        self._exhausted_models: set[str] = set()
        self._last_quota_error: OCRQuotaExhaustedError | None = None

    async def __aenter__(self) -> "GeminiOCRClient":
        kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        self._client = httpx.AsyncClient(**kwargs)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _build_client_if_needed(self) -> tuple[httpx.AsyncClient, bool]:
        if self._client is not None:
            return self._client, False
        kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs), True

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        exp = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** attempt))
        jitter = random.uniform(0.0, min(1.0, exp * 0.25)) if exp > 0 else 0.0
        delay = exp + jitter
        if retry_after is not None:
            delay = max(delay, min(self.max_backoff_sec, retry_after))
        return delay

    async def _request_with_retry(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        content: bytes | None = None,
    ) -> httpx.Response:
        raw_key = self.config.api_key.get_secret_value()
        req_headers = {**self.config.auth_headers(), **(headers or {})}
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            await self.rate_limiter.acquire()
            try:
                resp = await client.request(
                    method,
                    url,
                    headers=req_headers,
                    json=json_body,
                    content=content,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise OCRTransientError(
                        f"Transport failure after {attempt + 1} attempts: {redact_secret(str(exc), raw_key)}"
                    ) from exc
                delay = self._compute_backoff(attempt)
                await self.rate_limiter.push_cooldown(delay)
                await self._sleep(delay)
                continue

            if resp.status_code < 400:
                return resp

            body_text = redact_secret(resp.text[:1500], raw_key)
            hard_block, reason = _is_daily_quota_or_auth_block(resp.status_code, body_text)
            if hard_block:
                raise OCRQuotaExhaustedError(
                    f"OCR API blocked ({resp.status_code} {reason}): {body_text}",
                    status_code=resp.status_code,
                    reason=reason,
                )

            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt >= self.max_retries:
                    if resp.status_code == 429:
                        raise OCRQuotaExhaustedError(
                            f"HTTP 429 rate/quota limit persisted after {attempt + 1} attempts: {body_text}",
                            status_code=429,
                            reason="rate_or_quota_exhausted",
                        )
                    raise OCRTransientError(
                        f"HTTP {resp.status_code} persisted after {attempt + 1} attempts: {body_text}",
                        status_code=resp.status_code,
                    )
                retry_after = _parse_retry_after(resp, body_text)
                delay = self._compute_backoff(attempt, retry_after=retry_after)
                await self.rate_limiter.push_cooldown(delay)
                await self._sleep(delay)
                continue

            # Other 4xx client error
            raise httpx.HTTPStatusError(
                f"HTTP {resp.status_code}: {body_text}",
                request=resp.request,
                response=resp,
            )

        raise OCRTransientError(f"Exhausted retries: {last_exc}")

    def _build_generate_payload(
        self,
        *,
        prompt: str,
        pdf_bytes: bytes | None = None,
        file_uri: str | None = None,
        png_pages: list[bytes] | None = None,
        include_media_resolution: bool = True,
        include_thinking_config: bool = True,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"text": prompt}]
        if png_pages:
            for png_bytes in png_pages:
                p: dict[str, Any] = {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64.b64encode(png_bytes).decode("ascii"),
                    }
                }
                if include_media_resolution and self.media_resolution:
                    p["mediaResolution"] = {"level": self.media_resolution}
                parts.append(p)
        else:
            media_part: dict[str, Any]
            if file_uri:
                media_part = {
                    "fileData": {
                        "mimeType": "application/pdf",
                        "fileUri": file_uri,
                    }
                }
            elif pdf_bytes is not None:
                media_part = {
                    "inlineData": {
                        "mimeType": "application/pdf",
                        "data": base64.b64encode(pdf_bytes).decode("ascii"),
                    }
                }
            else:
                raise ValueError("Either pdf_bytes, file_uri, or png_pages must be provided.")

            if include_media_resolution and self.media_resolution:
                media_part["mediaResolution"] = {"level": self.media_resolution}
            parts.append(media_part)

        gen_cfg: dict[str, Any] = {}
        if self.temperature is not None:
            gen_cfg["temperature"] = self.temperature
        if include_thinking_config:
            if self.thinking_level:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
            elif self.thinking_budget is not None:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}

        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
        }
        if gen_cfg:
            payload["generationConfig"] = gen_cfg
        return payload

    async def _upload_pdf_files_api(
        self,
        client: httpx.AsyncClient,
        pdf_bytes: bytes,
        display_name: str,
    ) -> tuple[str, str]:
        """Upload PDF via Gemini Files API resumable upload and return `(file_uri, file_name)`."""
        upload_endpoint = f"{self.config.base_url}/upload/v1beta/files"
        start_resp = await self._request_with_retry(
            client,
            "POST",
            upload_endpoint,
            headers={
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(pdf_bytes)),
                "X-Goog-Upload-Header-Content-Type": "application/pdf",
                "Content-Type": "application/json",
            },
            json_body={"file": {"display_name": display_name}},
        )
        upload_url = start_resp.headers.get("X-Goog-Upload-URL") or start_resp.headers.get("x-goog-upload-url")
        if not upload_url:
            raise OCRTransientError("Gemini Files API start response missing X-Goog-Upload-URL header.")

        fin_resp = await self._request_with_retry(
            client,
            "POST",
            upload_url,
            headers={
                "Content-Length": str(len(pdf_bytes)),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=pdf_bytes,
        )
        info = fin_resp.json().get("file") or {}
        file_uri = info.get("uri")
        file_name = info.get("name") or ""
        if not file_uri:
            raise OCRTransientError("Gemini Files API finalize response missing file.uri.")
        return str(file_uri), str(file_name)

    async def _delete_uploaded_file(self, client: httpx.AsyncClient, file_name: str) -> None:
        if not file_name:
            return
        try:
            url = f"{self.config.base_url}/v1beta/{file_name.lstrip('/')}"
            await client.delete(url, headers=self.config.auth_headers())
        except Exception:
            pass

    async def _ocr_single_segment(
        self,
        client: httpx.AsyncClient,
        pdf_bytes: bytes,
        *,
        display_name: str,
        prompt: str,
    ) -> tuple[str, str, dict[str, int], str]:
        uploaded_name = ""
        file_uri: str | None = None
        if len(pdf_bytes) > self.inline_max_bytes and self.config.base_url:
            file_uri, uploaded_name = await self._upload_pdf_files_api(client, pdf_bytes, display_name)

        try:
            candidate_models = [
                m for m in (self.primary_model, *self.fallback_models)
                if m not in self._exhausted_models
            ]
            if not candidate_models:
                if self._last_quota_error is not None:
                    raise self._last_quota_error
                raise OCRQuotaExhaustedError(
                    "All configured Gemini models are exhausted or unavailable.",
                    status_code=429,
                    reason="all_models_exhausted",
                )
            last_err: Exception | None = None
            for model_idx, model_name in enumerate(candidate_models):
                endpoint_url = self.config.endpoint_for_model(model_name)
                include_mr = self.media_resolution is not None
                include_tb = bool(self.thinking_level or self.thinking_budget is not None)
                for fallback_step in range(3):
                    payload = self._build_generate_payload(
                        prompt=prompt,
                        pdf_bytes=None if file_uri else pdf_bytes,
                        file_uri=file_uri,
                        include_media_resolution=include_mr,
                        include_thinking_config=include_tb,
                    )
                    try:
                        resp = await self._request_with_retry(
                            client,
                            "POST",
                            endpoint_url,
                            headers={"Content-Type": "application/json"},
                            json_body=payload,
                        )
                        data = resp.json()
                        text, finish_reason = _extract_response_text(data)
                        usage_raw = data.get("usageMetadata") or {}
                        usage = {
                            "prompt_tokens": int(usage_raw.get("promptTokenCount") or 0),
                            "output_tokens": int(usage_raw.get("candidatesTokenCount") or 0),
                            "total_tokens": int(usage_raw.get("totalTokenCount") or 0),
                        }
                        model_ver = str(data.get("modelVersion") or model_name)
                        return text, model_ver, usage, finish_reason
                    except httpx.HTTPStatusError as exc:
                        err_low = str(exc).lower()
                        if exc.response.status_code == 400 and fallback_step < 2:
                            changed = False
                            if include_mr and "mediaresolution" in err_low:
                                include_mr = False
                                changed = True
                            if include_tb and ("thinking" in err_low or "thinkingbudget" in err_low or "thinkinglevel" in err_low):
                                include_tb = False
                                changed = True
                            if not changed and (include_mr or include_tb):
                                include_mr = False
                                include_tb = False
                                changed = True
                            if changed:
                                continue
                        if exc.response.status_code == 404:
                            self._exhausted_models.add(model_name)
                            if model_idx < len(candidate_models) - 1:
                                last_err = exc
                                break
                        raise
                    except (OCRTransientError, OCRQuotaExhaustedError) as exc:
                        last_err = exc
                        if isinstance(exc, OCRQuotaExhaustedError):
                            if exc.reason in (
                                "prepay_credits_depleted",
                                "auth_or_permission_401",
                                "auth_or_permission_403",
                                "api_key_invalid",
                            ):
                                raise
                            if exc.reason in ("daily_quota_exhausted", "quota_limit_zero"):
                                self._exhausted_models.add(model_name)
                                self._last_quota_error = exc
                        if "RECITATION" in str(exc) and not file_uri:
                            try:
                                png_pages = _render_pdf_segment_pngs(pdf_bytes, dpi=192)
                                if png_pages:
                                    img_payload = self._build_generate_payload(
                                        prompt=prompt,
                                        png_pages=png_pages,
                                        include_media_resolution=include_mr,
                                        include_thinking_config=include_tb,
                                    )
                                    img_resp = await self._request_with_retry(
                                        client,
                                        "POST",
                                        endpoint_url,
                                        headers={"Content-Type": "application/json"},
                                        json_body=img_payload,
                                    )
                                    img_data = img_resp.json()
                                    img_text, img_finish = _extract_response_text(img_data)
                                    img_usage_raw = img_data.get("usageMetadata") or {}
                                    img_usage = {
                                        "prompt_tokens": int(img_usage_raw.get("promptTokenCount") or 0),
                                        "output_tokens": int(img_usage_raw.get("candidatesTokenCount") or 0),
                                        "total_tokens": int(img_usage_raw.get("totalTokenCount") or 0),
                                    }
                                    img_ver = str(img_data.get("modelVersion") or model_name)
                                    return img_text, img_ver, img_usage, img_finish
                            except Exception:
                                pass
                        if model_idx < len(candidate_models) - 1:
                            break
                        raise
            if last_err is not None:
                raise last_err
            raise OCRTransientError("Failed after all model and payload fallback attempts.")
        finally:
            if uploaded_name:
                await self._delete_uploaded_file(client, uploaded_name)

    async def ocr_pdf_file(
        self,
        pdf_path: str | Path,
        *,
        collection: str = "",
        prompt: str = CHEM_OCR_PROMPT,
    ) -> OCRResult:
        """Transcribe a local PDF via `.env` Gemini REST API and return Markdown + Marker JSON."""
        path = Path(pdf_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        t0 = time.monotonic()
        pdf_bytes = path.read_bytes()
        source_sha = hashlib.sha256(pdf_bytes).hexdigest()
        segments = _split_pdf_bytes_chunks(pdf_bytes, self.max_pages_per_request)
        total_pages = sum(seg[2] for seg in segments)

        client, should_close = self._build_client_if_needed()
        try:
            async with self._semaphore:
                md_parts: list[str] = []
                prompt_tokens = 0
                output_tokens = 0
                total_tokens = 0
                model_used = self.config.model
                finish_reasons: list[str] = []

                for idx, (seg_bytes, start_page, seg_pages) in enumerate(segments):
                    seg_prompt = prompt
                    if len(segments) > 1:
                        end_page = start_page + seg_pages - 1
                        seg_prompt = (
                            f"{prompt}\n\n"
                            f"NOTE: This segment corresponds to original PDF pages {start_page}..{end_page}. "
                            f"Label page markers starting at `<!-- page: {start_page} -->`."
                        )
                    seg_text, seg_model, seg_usage, seg_finish = await self._ocr_single_segment(
                        client,
                        seg_bytes,
                        display_name=f"{path.stem}_part{idx + 1}",
                        prompt=seg_prompt,
                    )
                    if seg_text:
                        md_parts.append(seg_text)
                    model_used = seg_model or model_used
                    prompt_tokens += seg_usage["prompt_tokens"]
                    output_tokens += seg_usage["output_tokens"]
                    total_tokens += seg_usage["total_tokens"]
                    finish_reasons.append(seg_finish)
        finally:
            if should_close:
                await client.aclose()

        combined_md = clean_ocr_markdown("\n\n".join(md_parts))
        elapsed = round(time.monotonic() - t0, 3)
        quality_metrics = score_chemical_representation(combined_md)
        usage_summary = {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "segments": len(segments),
            "finish_reasons": finish_reasons,
        }
        marker_json = markdown_to_marker_json(
            combined_md,
            source_path=path,
            source_sha256=source_sha,
            collection=collection or path.parent.name,
            extraction_method="gemini_ocr",
            page_count=total_pages,
            model_used=model_used,
            usage=usage_summary,
            quality_metrics=quality_metrics,
        )
        return OCRResult(
            markdown=combined_md,
            marker_json=marker_json,
            page_count=total_pages,
            model_used=model_used,
            extraction_method="gemini_ocr",
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            elapsed_seconds=elapsed,
            quality_metrics=quality_metrics,
        )


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically on the target drive via same-directory temp rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)
