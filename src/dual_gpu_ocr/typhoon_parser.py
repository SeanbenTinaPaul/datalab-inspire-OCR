"""Typhoon OCR V2 2B prompt, JSON element parsing, repetition loop guard, and plain-text stripping.

Note: Typhoon OCR V2 bounding boxes are strictly ignored (`ignore_model2_bboxes: true`) so
Chandra-OCR-2 remains the sole layout & bounding-box authority in Phase 1.
"""

from __future__ import annotations

import json
import re
from typing import Any

from bs4 import BeautifulSoup

TYPHOON_V2_PROMPT = (
    "- Extract layout information from the provided PDF image.\n"
    "- For each layout element, output its bbox, category, and the text content within the bbox.\n"
    "- Bbox format: [x1, y1, x2, y2].\n"
    "- Allowed layout categories: ['header', 'title', 'text', 'figure', 'table', 'formula', "
    "'figure_caption', 'table_caption', 'formula_caption', 'figure_footnote', 'table_footnote', "
    "'page_footnote', 'footer'].\n"
    "- Text extraction and formatting:\n"
    "  1) For 'figure', the text field must be an empty string.\n"
    "  2) For 'formula', format text as LaTeX.\n"
    "  3) For 'table', format text as HTML.\n"
    "  4) For all other categories (e.g., text, title), format text as Markdown.\n"
    "- The output text must be exactly the original text from the image, with no translation or rewriting.\n"
    "- Sort all layout elements in human reading order.\n"
    "- Final output must be a single JSON object."
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)(?:\s*```|$)", re.DOTALL | re.IGNORECASE)
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MARKDOWN_DECOR_RE = re.compile(r"(\*{1,3}|_{1,2}|`)")


def detect_repeat_token(
    predicted_text: str,
    base_max_repeats: int = 4,
    window_size: int = 500,
    cut_from_end: int = 0,
    scaling_factor: float = 3.0,
) -> bool:
    """Detect trailing repetition loops in Typhoon/Chandra VLM outputs."""
    if not predicted_text:
        return False
    text = predicted_text[:-cut_from_end] if cut_from_end > 0 else predicted_text
    if not text:
        return False

    tail = text[-window_size:] if len(text) > window_size else text
    max_seq = len(tail) // 2
    for seq_len in range(1, max_seq + 1):
        candidate = tail[-seq_len:]
        if not candidate.strip():
            continue
        max_repeats = int(base_max_repeats * (1 + scaling_factor / seq_len))
        repeat_count = 0
        pos = len(tail) - seq_len
        while pos >= 0 and tail[pos : pos + seq_len] == candidate:
            repeat_count += 1
            pos -= seq_len
        if repeat_count > max_repeats:
            return True
    return False


def strip_thinking_blocks(raw: str) -> str:
    """Remove any accidental `<think>...</think>` blocks emitted by Qwen3.5 templates."""
    return _THINK_BLOCK_RE.sub("", raw or "").strip()


def parse_typhoon_elements(raw: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse Typhoon OCR V2 JSON layout list, recovering truncated outputs safely.

    Returns `(elements, recovered_truncated)`.
    """
    cleaned = strip_thinking_blocks(raw)
    if not cleaned:
        return [], False

    m = _JSON_FENCE_RE.search(cleaned)
    body = (m.group(1) if m else cleaned).strip()

    # Try full parse first (list or {"elements": [...]})
    for candidate_text in (body, cleaned):
        try:
            parsed = json.loads(candidate_text)
            if isinstance(parsed, list):
                return [el for el in parsed if isinstance(el, dict)], False
            if isinstance(parsed, dict):
                if isinstance(parsed.get("elements"), list):
                    return [el for el in parsed["elements"] if isinstance(el, dict)], False
                if "text" in parsed or "category" in parsed:
                    return [parsed], False
        except json.JSONDecodeError:
            pass

    # Recover truncated JSON array (common when repetition loop hits max_tokens)
    arr_start = body.find("[")
    if arr_start != -1:
        sub = body[arr_start:]
        for marker in ('{"bbox":', '{"category":', '{"text":'):
            cut = sub.rfind(marker)
            if cut > 0:
                prefix = sub[:cut].rstrip().rstrip(",") + "]"
                try:
                    parsed = json.loads(prefix)
                    if isinstance(parsed, list):
                        return [el for el in parsed if isinstance(el, dict)], True
                except json.JSONDecodeError:
                    pass

        # Last-resort regex extraction of completed text fields
        recovered: list[dict[str, Any]] = []
        for tm in re.finditer(r'"category"\s*:\s*"([^"]+)"[^}]*?"text"\s*:\s*"((?:[^"\\]|\\.)*)"', sub, re.DOTALL):
            try:
                txt_val = json.loads(f'"{tm.group(2)}"')
            except Exception:
                txt_val = tm.group(2)
            recovered.append({"category": tm.group(1), "text": txt_val})
        if recovered:
            return recovered, True

    return [], False


def _strip_markup_to_plain(text: str) -> str:
    if not text:
        return ""
    s = text
    if "<" in s and ">" in s:
        soup = BeautifulSoup(s, "html.parser")
        for tr in soup.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if cells:
                tr.replace_with("\n" + " ".join(c for c in cells if c) + "\n")
        for br in soup.find_all("br"):
            br.replace_with("\n")
        s = soup.get_text(" ", strip=False)
    s = _MARKDOWN_HEADING_RE.sub("", s)
    s = _MARKDOWN_DECOR_RE.sub("", s)
    lines = [re.sub(r"[^\S\r\n]+", " ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def typhoon_elements_to_plain_text(
    elements: list[dict[str, Any]],
    *,
    raw_fallback: str = "",
    keep_header_footer: bool = False,
) -> str:
    """Convert Typhoon OCR V2 elements to plain reading-order text, ignoring Model 2 bboxes."""
    if elements:
        skip = set() if keep_header_footer else {"header", "footer", "page_footnote"}
        parts: list[str] = []
        for el in elements:
            cat = str(el.get("category") or "text").lower()
            if cat in skip or cat == "figure":
                continue
            txt = str(el.get("text") or "").strip()
            plain = _strip_markup_to_plain(txt)
            if plain:
                parts.append(plain)
        if parts:
            return "\n\n".join(parts)

    fallback_clean = strip_thinking_blocks(raw_fallback)
    return _strip_markup_to_plain(fallback_clean)
