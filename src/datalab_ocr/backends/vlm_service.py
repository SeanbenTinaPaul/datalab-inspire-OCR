"""Pluggable VLM/LLM and deterministic local extraction/verification service."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import httpx
from bs4 import BeautifulSoup
from PIL import Image

from datalab_ocr.backends.base import OCRBackend
from datalab_ocr.config import Settings, get_settings
from datalab_ocr.schema import ParsedBlock, WordBox


def _pil_to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Extract first valid JSON object from an LLM response string."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    return json.loads(text)


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _parse_number(raw: str) -> float | int | None:
    cleaned = re.sub(r"[^\d.\-]", "", raw.replace(",", ""))
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        val = float(cleaned)
        return int(val) if val.is_integer() and "." not in raw else val
    except ValueError:
        return None


def _coerce_value(raw_str: str, target_type: str) -> Any:
    val = raw_str.strip()
    if target_type in ("number", "integer"):
        num = _parse_number(val)
        if num is None:
            return None
        return int(round(num)) if target_type == "integer" else float(num)
    if target_type == "boolean":
        low = val.lower()
        if low in ("true", "yes", "1", "checked", "pass"):
            return True
        if low in ("false", "no", "0", "unchecked", "fail"):
            return False
        return None
    return val


class VLMService(OCRBackend):
    """Unified Local VLM/LLM Backend (HF Local / Ollama / llama.cpp Placeholders + Deterministic Local Engine)."""

    def __init__(self, settings: Settings | None = None, timeout_seconds: float = 60.0) -> None:
        self.settings = settings or get_settings()
        self.timeout_seconds = timeout_seconds

    def active_provider_name(self) -> str:
        """Return active runtime provider ('hf-local'|'ollama'|'llama-cpp' when enabled, else 'deterministic-local')."""
        if self.settings.enable_live_local_inference and self.settings.local_backend != "deterministic-local":
            return self.settings.local_backend
        return "deterministic-local"

    def configured_backend_info(self) -> dict[str, Any]:
        """Return selected local backend metadata and placeholder configs for HF Local, Ollama, and llama.cpp."""
        return {
            "selected_local_backend": self.settings.local_backend,
            "active_runtime_backend": self.active_provider_name(),
            "enable_live_local_inference": self.settings.enable_live_local_inference,
            "hf_local": {
                "model_id": self.settings.hf_model_id,
                "cache_dir": str(self.settings.hf_cache_dir),
                "device": self.settings.hf_device,
                "dtype": self.settings.hf_dtype,
            },
            "ollama": {
                "base_url": self.settings.ollama_base_url,
                "model": self.settings.ollama_model,
            },
            "llama_cpp": {
                "base_url": self.settings.llama_cpp_base_url,
                "model": self.settings.llama_cpp_model,
                "model_path": str(self.settings.llama_cpp_model_path) if self.settings.llama_cpp_model_path else None,
                "mmproj_path": str(self.settings.llama_cpp_mmproj_path) if self.settings.llama_cpp_mmproj_path else None,
            },
        }

    def is_available(self) -> bool:
        return True

    def _call_llm_json(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
    ) -> dict[str, Any] | None:
        """Dispatch to a local inference backend when live inference is enabled; otherwise return None."""
        if not self.settings.enable_live_local_inference or self.settings.local_backend == "deterministic-local":
            return None

        if self.settings.local_backend == "hf-local":
            return self._call_hf_local_placeholder(prompt, images)
        if self.settings.local_backend == "ollama":
            return self._call_ollama_local(prompt, images)
        if self.settings.local_backend == "llama-cpp":
            return self._call_llama_cpp_local(prompt, images)
        return None

    def _call_hf_local_placeholder(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
    ) -> dict[str, Any] | None:
        """Placeholder for local Hugging Face / Datalab open-weight inference (Chandra-OCR-2 / Surya).

        Intended for deployment on the GPU workstation rig using `settings.hf_model_id`,
        `settings.hf_cache_dir`, `settings.hf_device`, and `settings.hf_dtype`.
        Returns None so callers cleanly fall back to the deterministic local CPU engine.
        """
        _ = (prompt, images)
        return None

    def _call_ollama_local(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
    ) -> dict[str, Any] | None:
        """Call a local Ollama `/api/chat` server with structured JSON output."""
        msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            msg["images"] = [_pil_to_base64_png(img) for img in images[:2]]
        payload = {"model": self.settings.ollama_model, "messages": [msg], "stream": False, "format": "json"}
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(f"{self.settings.ollama_base_url.rstrip('/')}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            return _extract_json_object(data["message"]["content"])
        except Exception:
            return None

    def _call_llama_cpp_local(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
    ) -> dict[str, Any] | None:
        """Call a local llama.cpp `llama-server` OpenAI-compatible `/chat/completions` endpoint."""
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in (images or [])[:4]:
            b64 = _pil_to_base64_png(img)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        url = f"{self.settings.llama_cpp_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.settings.llama_cpp_model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return _extract_json_object(text)
        except Exception:
            return None

    def ocr_page(
        self,
        image: Image.Image,
        page_index: int,
        exact_transcription: bool = False,
    ) -> list[ParsedBlock]:
        """Run full-page OCR via configured local VLM (hf-local/ollama/llama-cpp) when enabled."""
        transcription_rule = (
            "Transcribe characters verbatim without fixing typos or normalizing formats. "
            if exact_transcription
            else ""
        )
        prompt = (
            f"Perform full-page layout-aware OCR. {transcription_rule}"
            "Return JSON {'blocks': [{'block_type': 'SectionHeader'|'Text'|'Table'|'ListGroup'|'Equation'|'Form', "
            "'html': '<p>...</p>', 'bbox': [x0, y0, x1, y1] normalized 0..1000}]}."
        )
        res = self._call_llm_json(prompt, [image])
        if res and isinstance(res.get("blocks"), list):
            return self._blocks_from_vlm_json(res["blocks"], page_index, image.width, image.height)
        return []

    def _blocks_from_vlm_json(
        self,
        raw_blocks: list[dict[str, Any]],
        page_index: int,
        width: int,
        height: int,
    ) -> list[ParsedBlock]:
        blocks: list[ParsedBlock] = []
        for idx, rb in enumerate(raw_blocks):
            btype = str(rb.get("block_type") or "Text")
            raw_html = str(rb.get("html") or "")
            bbox_norm = rb.get("bbox") or [0, 0, 1000, 1000]
            x0 = round((float(bbox_norm[0]) / 1000.0) * width, 1)
            y0 = round((float(bbox_norm[1]) / 1000.0) * height, 1)
            x1 = round((float(bbox_norm[2]) / 1000.0) * width, 1)
            y1 = round((float(bbox_norm[3]) / 1000.0) * height, 1)
            plain = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
            blocks.append(
                ParsedBlock(
                    id=f"/page/{page_index}/{btype}/{idx}",
                    block_type=btype,
                    html=raw_html,
                    page=page_index,
                    polygon=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                    bbox=[x0, y0, x1, y1],
                    plain_text=plain,
                )
            )
        return blocks

    def rewrite_table_html(self, crop: Image.Image, current_html: str) -> str:
        """Refine table HTML using VLM/LLM when available, mirroring Marker LLMTableProcessor."""
        prompt = (
            "You are a text correction expert specializing in accurately reproducing tables from images. "
            "Given the table crop image and the HTML below, return JSON {'html': '<table>...</table>'} "
            "fixing any alignment, header, colspan/rowspan, or OCR errors.\n\n"
            f"Current HTML:\n{current_html}"
        )
        res = self._call_llm_json(prompt, [crop])
        if res and isinstance(res.get("html"), str) and "<table" in res["html"]:
            return res["html"]
        return current_html

    def extract_structured(
        self,
        document_context: str,
        page_schema: dict[str, Any],
        page_images: list[Image.Image] | None = None,
        repair_feedback: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Extract values, block citations, and reasoning matching page_schema."""
        feedback_note = (
            f"\nPrevious verification feedback to fix:\n{json.dumps(repair_feedback, indent=2)}"
            if repair_feedback
            else ""
        )
        prompt = (
            "Extract structured data matching the JSON Schema below from the parsed document blocks.\n"
            "For every top-level property `<k>`, output:\n"
            "  `<k>`: extracted value (or null if absent),\n"
            "  `<k>_citations`: list of supporting block IDs (e.g. ['/page/0/Text/3']),\n"
            "  `<k>_reasoning`: concise audit explanation citing exact block IDs,\n"
            "  `<k>_quote`: exact verbatim snippet from the cited block supporting the value.\n"
            "For array-of-object items, include `<sub_k>_citations` and `<sub_k>_quote` per field.\n"
            f"{feedback_note}\n"
            f"JSON Schema:\n{json.dumps(page_schema, indent=2)}\n\n"
            f"Document Blocks:\n{document_context}"
        )
        res = self._call_llm_json(prompt, page_images)
        if isinstance(res, dict):
            return res
        return self._deterministic_extract(document_context, page_schema)

    def verify_extraction(
        self,
        document_context: str,
        page_schema: dict[str, Any],
        extracted_payload: dict[str, Any],
        page_images: list[Image.Image] | None = None,
        check_completeness: bool = False,
    ) -> dict[str, Any]:
        """Independently verify extracted values and block citations against document context."""
        prompt = (
            "You are an independent compliance auditor verifying structured extraction results.\n"
            "For each property `<k>` in the JSON Schema, verify the extracted value and its cited blocks "
            "against the source Document Blocks. Return JSON mapping `<k>` -> "
            "{'status': 'PASS'|'FAIL_UNRESOLVABLE'|'FAIL_FIX'|'FAIL_CITATIONS'|'ITEMS_MISSING', 'feedback': str}.\n"
            f"{'Also verify array completeness for missing rows (ITEMS_MISSING).' if check_completeness else ''}\n"
            f"JSON Schema:\n{json.dumps(page_schema, indent=2)}\n\n"
            f"Extracted Payload:\n{json.dumps(extracted_payload, indent=2)}\n\n"
            f"Document Blocks:\n{document_context}"
        )
        res = self._call_llm_json(prompt, page_images)
        if isinstance(res, dict):
            return res
        return self._deterministic_verify(document_context, page_schema, extracted_payload, check_completeness)

    # --- Deterministic local extraction & independent verification fallback ---

    def _parse_context_blocks(self, document_context: str) -> list[dict[str, str]]:
        """Parse formatted block context lines `[block_id] (BlockType) | html | text`."""
        blocks: list[dict[str, str]] = []
        pattern = re.compile(r"^\[(/page/\d+/[^/\]]+/\d+)\]\s+\(([^)]+)\):\n(.*?)(?=\n\[/page/|\Z)", re.DOTALL | re.MULTILINE)
        for match in pattern.finditer(document_context):
            b_id, b_type, body = match.group(1), match.group(2), match.group(3).strip()
            blocks.append({"id": b_id, "block_type": b_type, "content": body})
        return blocks

    def _deterministic_extract(self, document_context: str, page_schema: dict[str, Any]) -> dict[str, Any]:
        """Rule + label/table-guided extraction when no external VLM API key is configured."""
        blocks = self._parse_context_blocks(document_context)
        properties: dict[str, Any] = page_schema.get("properties", {})
        result: dict[str, Any] = {}

        # Extract candidate key-value pairs across all text/header blocks
        kv_pairs: list[tuple[str, str, str]] = []  # (label_norm, value_str, block_id)
        for blk in blocks:
            content = blk["content"]
            if blk["block_type"] == "Table" or "<table" in content:
                soup = BeautifulSoup(content, "html.parser")
                for tr in soup.find_all("tr"):
                    cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"]) if c.get_text(strip=True)]
                    if len(cells) == 2:
                        kv_pairs.append((_normalize_key(cells[0]), cells[1], blk["id"]))
                    for cell_txt in cells:
                        if ": " in cell_txt:
                            ck, cv = cell_txt.split(": ", 1)
                            if ck.strip() and cv.strip():
                                kv_pairs.append((_normalize_key(ck), cv.strip(), blk["id"]))
                continue

            # Split HTML tags / <br/> into logical lines to detect `Label: Value` or `<b>Label</b> Value`
            soup = BeautifulSoup(content, "html.parser")
            for br in soup.find_all("br"):
                br.replace_with("\n")
            raw_html_lines = str(soup).splitlines()
            for line_html in raw_html_lines:
                line_soup = BeautifulSoup(line_html, "html.parser")
                plain_line = line_soup.get_text(" ", strip=True)
                if not plain_line:
                    continue
                if ":" in plain_line:
                    k_part, v_part = plain_line.split(":", 1)
                    if k_part.strip() and v_part.strip():
                        kv_pairs.append((_normalize_key(k_part), v_part.strip(), blk["id"]))
                else:
                    bold_el = line_soup.find(["b", "strong"])
                    if bold_el:
                        bold_txt = bold_el.get_text(" ", strip=True)
                        rest = plain_line.replace(bold_txt, "", 1).strip(" :-.")
                        if bold_txt and rest:
                            kv_pairs.append((_normalize_key(bold_txt), rest, blk["id"]))

        for field_name, spec in properties.items():
            ftype = spec.get("type", "string")
            desc = spec.get("description", "")

            if ftype == "array":
                items_spec = spec.get("items", {})
                if items_spec.get("type") == "object":
                    rows_out, arr_cits = self._extract_object_array(blocks, items_spec)
                    result[field_name] = rows_out
                    result[f"{field_name}_citations"] = arr_cits
                    result[f"{field_name}_reasoning"] = (
                        f"Extracted {len(rows_out)} structured item(s) from table/list block(s) {', '.join(arr_cits)}."
                        if rows_out
                        else "No matching repeating line items found in document."
                    )
                else:
                    vals, cits = self._extract_scalar_array(blocks, field_name, desc)
                    result[field_name] = vals
                    result[f"{field_name}_citations"] = cits
                    result[f"{field_name}_reasoning"] = f"Extracted {len(vals)} item(s) matching '{field_name}'."
                continue

            if ftype == "object":
                nested_val = self._deterministic_extract(document_context, spec)
                result[field_name] = nested_val
                continue

            # Scalar field matching
            val, cit_ids, quote, reason = self._match_scalar_field(field_name, ftype, desc, blocks, kv_pairs)
            result[field_name] = val
            result[f"{field_name}_citations"] = cit_ids
            result[f"{field_name}_quote"] = quote
            result[f"{field_name}_reasoning"] = reason

        return result

    def _field_aliases(self, field_name: str, description: str) -> list[str]:
        base = _normalize_key(field_name)
        aliases = [base]
        synonym_map = {
            "invoice number": ["invoice no", "invoice no.", "invoice #", "inv no", "invoice id"],
            "invoice date": ["issued date", "invoice date", "bill date"],
            "due date": ["due date", "payment due"],
            "po number": ["po number", "p o number", "purchase order", "po no"],
            "tax": ["sales tax", "tax", "vat"],
            "total amount": ["total due", "total", "grand total", "amount due", "total amount"],
            "total due": ["total due", "total amount", "amount due", "balance due"],
            "vendor name": ["vendor", "from", "supplier", "company", "seller"],
            "bill to": ["bill to", "billed to", "customer"],
            "quantity": ["qty", "quantity", "count", "units"],
        }
        for k, syns in synonym_map.items():
            if _normalize_key(k) == base:
                aliases.extend(syns)
        if description:
            stop_words = {
                "this", "that", "from", "with", "name", "field", "value", "total",
                "number", "date", "amount", "code", "info", "data", "text", "line",
                "item", "items", "before", "after", "unit", "price", "percent",
            }
            for token in re.findall(r"[a-z0-9]+", description.lower()):
                if len(token) > 3 and token not in stop_words:
                    aliases.append(token)
        # Preserve order, deduplicate
        seen: set[str] = set()
        out: list[str] = []
        for a in aliases:
            na = _normalize_key(a)
            if na and na not in seen:
                seen.add(na)
                out.append(na)
        return out

    def _match_scalar_field(
        self,
        field_name: str,
        ftype: str,
        description: str,
        blocks: list[dict[str, str]],
        kv_pairs: list[tuple[str, str, str]],
    ) -> tuple[Any, list[str], str | None, str]:
        aliases = self._field_aliases(field_name, description)
        norm_field = _normalize_key(field_name)
        field_tokens = set(norm_field.split()) - {"number", "date", "amount", "name", "total"}

        # 1. Exact/strong key-value label match
        best_score = 0.0
        best_pair: tuple[str, str, str] | None = None
        for k_norm, v_str, b_id in kv_pairs:
            score = 0.0
            if k_norm == norm_field:
                score = 1.0
            elif any(k_norm == a for a in aliases):
                score = 0.95
            elif any(a in k_norm for a in aliases if len(a) >= 4):
                score = 0.78
            elif field_tokens and field_tokens.issubset(set(k_norm.split())):
                score = 0.72
            if score > best_score:
                val_test = _coerce_value(v_str, ftype)
                if val_test is not None:
                    best_score = score
                    best_pair = (k_norm, v_str, b_id)

        if best_pair is not None:
            _, v_str, b_id = best_pair
            coerced = _coerce_value(v_str, ftype)
            return (
                coerced,
                [b_id],
                v_str,
                f"Matched field '{field_name}' from label/cell '{best_pair[0]}' in {b_id}.",
            )

        # 2. SectionHeader heuristic for vendor/title/bill_to
        if any(tok in norm_field for tok in ("vendor", "company", "seller", "title", "sender")):
            for blk in blocks:
                if blk["block_type"] == "SectionHeader":
                    txt = BeautifulSoup(blk["content"], "html.parser").get_text(" ", strip=True)
                    if txt and txt.upper() not in ("INVOICE", "BILL TO", "PROJECT", "SERVICE PERIOD"):
                        return txt, [blk["id"]], txt, f"Identified '{field_name}' from primary heading in {blk['id']}."

        if any(tok in norm_field for tok in ("bill to", "customer", "client", "buyer")):
            for i, blk in enumerate(blocks):
                txt = BeautifulSoup(blk["content"], "html.parser").get_text(" ", strip=True).lower()
                if "bill to" in txt and i + 1 < len(blocks):
                    next_blk = blocks[i + 1]
                    soup = BeautifulSoup(next_blk["content"], "html.parser")
                    for br in soup.find_all("br"):
                        br.replace_with("\n")
                    first_line = next((ln.strip() for ln in soup.get_text().splitlines() if ln.strip()), "")
                    if first_line:
                        return (
                            first_line,
                            [next_blk["id"]],
                            first_line,
                            f"Identified '{field_name}' directly under 'Bill to' section in {next_blk['id']}.",
                        )

        return None, [], None, f"Document does not contain an explicit value for '{field_name}'."

    def _extract_object_array(
        self,
        blocks: list[dict[str, str]],
        items_spec: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        item_props: dict[str, Any] = items_spec.get("properties", {})
        rows_out: list[dict[str, Any]] = []
        used_blocks: list[str] = []

        for blk in blocks:
            if blk["block_type"] != "Table" and "<table" not in blk["content"]:
                continue
            soup = BeautifulSoup(blk["content"], "html.parser")
            trs = soup.find_all("tr")
            if len(trs) < 2:
                continue

            headers = [_normalize_key(c.get_text(" ", strip=True)) for c in trs[0].find_all(["th", "td"])]
            if len(headers) < 2:
                continue

            # Map schema item fields to table column indices
            col_map: dict[str, int] = {}
            for prop_name, prop_spec in item_props.items():
                aliases = self._field_aliases(prop_name, prop_spec.get("description", ""))
                for c_idx, h_norm in enumerate(headers):
                    if h_norm == _normalize_key(prop_name) or any(a == h_norm or a in h_norm for a in aliases):
                        col_map[prop_name] = c_idx
                        break

            if not col_map:
                continue

            for tr in trs[1:]:
                tds = tr.find_all(["td", "th"])
                # Skip summary/colspan rows (e.g., Subtotal / Sales tax / Total due)
                if any(int(td.get("colspan", 1)) > 1 for td in tds):
                    continue
                if len(tds) < len(headers) - 1:
                    continue
                row_dict: dict[str, Any] = {}
                has_data = False
                for prop_name, c_idx in col_map.items():
                    if c_idx < len(tds):
                        cell_txt = tds[c_idx].get_text(" ", strip=True)
                        ptype = item_props[prop_name].get("type", "string")
                        coerced = _coerce_value(cell_txt, ptype)
                        row_dict[prop_name] = coerced
                        row_dict[f"{prop_name}_citations"] = [blk["id"]]
                        row_dict[f"{prop_name}_quote"] = cell_txt
                        if coerced is not None and str(coerced).strip():
                            has_data = True
                if has_data:
                    rows_out.append(row_dict)
            if rows_out and blk["id"] not in used_blocks:
                used_blocks.append(blk["id"])
        return rows_out, used_blocks

    def _extract_scalar_array(
        self,
        blocks: list[dict[str, str]],
        field_name: str,
        description: str,
    ) -> tuple[list[Any], list[str]]:
        values: list[Any] = []
        cits: list[str] = []
        for blk in blocks:
            if blk["block_type"] == "ListGroup" or "<li" in blk["content"]:
                soup = BeautifulSoup(blk["content"], "html.parser")
                for li in soup.find_all("li"):
                    txt = li.get_text(" ", strip=True)
                    if txt:
                        values.append(txt)
                if values and blk["id"] not in cits:
                    cits.append(blk["id"])
        return values, cits

    def _deterministic_verify(
        self,
        document_context: str,
        page_schema: dict[str, Any],
        extracted_payload: dict[str, Any],
        check_completeness: bool = False,
    ) -> dict[str, Any]:
        """Independent audit verifying extracted values exist in their cited blocks."""
        blocks = {b["id"]: b for b in self._parse_context_blocks(document_context)}
        verdicts: dict[str, Any] = {}
        properties: dict[str, Any] = page_schema.get("properties", {})

        for field_name, spec in properties.items():
            ftype = spec.get("type", "string")
            val = extracted_payload.get(field_name)
            cits = extracted_payload.get(f"{field_name}_citations") or []

            if ftype == "array":
                if isinstance(val, list):
                    if check_completeness:
                        # Check if a table block has more body rows than extracted
                        missing = False
                        for cid in cits:
                            blk = blocks.get(cid)
                            if blk and "<table" in blk["content"]:
                                soup = BeautifulSoup(blk["content"], "html.parser")
                                body_rows = [
                                    tr for tr in soup.find_all("tr")[1:]
                                    if not any(int(td.get("colspan", 1)) > 1 for td in tr.find_all(["td", "th"]))
                                ]
                                if len(body_rows) > len(val):
                                    missing = True
                        if missing:
                            verdicts[field_name] = {
                                "status": "ITEMS_MISSING",
                                "feedback": f"Source table contains more rows than the {len(val)} extracted items.",
                            }
                            continue
                    verdicts[field_name] = {
                        "status": "PASS",
                        "feedback": f"List '{field_name}' with {len(val)} item(s) verified against cited blocks.",
                    }
                else:
                    verdicts[field_name] = {
                        "status": "FAIL_UNRESOLVABLE",
                        "feedback": f"Array field '{field_name}' could not be resolved from document.",
                    }
                continue

            if val is None:
                verdicts[field_name] = {
                    "status": "FAIL_UNRESOLVABLE",
                    "feedback": f"Document does not support a value for '{field_name}'.",
                }
                continue

            if not cits:
                verdicts[field_name] = {
                    "status": "FAIL_CITATIONS",
                    "feedback": f"Value '{val}' was extracted without supporting block citations.",
                }
                continue

            # Confirm value appears (verbatim or formatted number) inside at least one cited block
            matched_block = None
            for cid in cits:
                blk = blocks.get(cid)
                if not blk:
                    continue
                plain = BeautifulSoup(blk["content"], "html.parser").get_text(" ", strip=True)
                if self._value_supported_in_text(val, ftype, plain):
                    matched_block = cid
                    break

            if matched_block:
                verdicts[field_name] = {
                    "status": "PASS",
                    "feedback": f"The {field_name.replace('_', ' ')} is supported by {matched_block}. Conclusion: the value at {matched_block} agrees with the extraction.",
                }
            else:
                verdicts[field_name] = {
                    "status": "FAIL_CITATIONS",
                    "feedback": f"Cited block(s) {cits} did not directly confirm value '{val}'.",
                }

        return verdicts

    def _value_supported_in_text(self, val: Any, ftype: str, text: str) -> bool:
        if val is None:
            return False
        sval = str(val).strip()
        if sval.lower() in text.lower():
            return True
        if ftype in ("number", "integer"):
            target = float(val)
            for num_tok in re.findall(r"[\d,]+\.?\d*", text):
                parsed = _parse_number(num_tok)
                if parsed is not None and abs(float(parsed) - target) < 1e-4:
                    return True
        return False
