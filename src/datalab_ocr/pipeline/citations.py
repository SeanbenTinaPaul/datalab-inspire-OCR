"""Phrase-level and block-level citation grounding engine."""

from __future__ import annotations

import re
from typing import Any

from datalab_ocr.schema import ParsedBlock, PhraseCitation, WordBox


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _format_variants(value: Any, quote: str | None = None) -> list[tuple[str, float]]:
    """Generate candidate search substrings ordered from verbatim to normalized."""
    candidates: list[tuple[str, float]] = []
    if quote and quote.strip():
        candidates.append((quote.strip(), 1.0))

    if value is None:
        return candidates

    sval = str(value).strip()
    if sval:
        candidates.append((sval, 1.0))

    # Numeric / currency / comma formatting variants (Datalab treats formatting equivalence as score 1.0)
    if isinstance(value, (int, float)) or re.fullmatch(r"[\d,]+\.?\d*", sval):
        try:
            num = float(str(value).replace(",", ""))
            candidates.append((f"${num:,.2f}", 1.0))
            candidates.append((f"{num:,.2f}", 1.0))
            candidates.append((f"{num:.2f}", 1.0))
            candidates.append((f"${num:.2f}", 1.0))
            if num.is_integer():
                candidates.append((f"{int(num):,}", 1.0))
                candidates.append((f"{int(num)}", 1.0))
        except ValueError:
            pass

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[tuple[str, float]] = []
    for text, sc in candidates:
        if text not in seen:
            seen.add(text)
            unique.append((text, sc))
    return unique


def _words_in_span(words: list[WordBox], offset: int, length: int) -> list[WordBox]:
    """Return WordBoxes overlapping character range [offset, offset + length)."""
    span_end = offset + length
    matched: list[WordBox] = []
    for w in words:
        if w.char_end > offset and w.char_start < span_end:
            matched.append(w)
    return matched


def _group_line_bboxes(words: list[WordBox]) -> tuple[list[float] | None, list[list[float]] | None]:
    """Compute union bbox and optional multi-line bboxes from matched WordBoxes."""
    if not words:
        return None, None
    union = [
        round(min(w.bbox[0] for w in words), 1),
        round(min(w.bbox[1] for w in words), 1),
        round(max(w.bbox[2] for w in words), 1),
        round(max(w.bbox[3] for w in words), 1),
    ]
    # Group into visual lines by vertical center
    lines: list[list[WordBox]] = [[words[0]]]
    for w in words[1:]:
        prev = lines[-1][-1]
        prev_cy = (prev.bbox[1] + prev.bbox[3]) * 0.5
        cur_cy = (w.bbox[1] + w.bbox[3]) * 0.5
        line_h = max(4.0, prev.bbox[3] - prev.bbox[1])
        if abs(cur_cy - prev_cy) <= line_h * 0.65:
            lines[-1].append(w)
        else:
            lines.append([w])
    if len(lines) <= 1:
        return union, None
    line_boxes = [
        [
            round(min(w.bbox[0] for w in ln), 1),
            round(min(w.bbox[1] for w in ln), 1),
            round(max(w.bbox[2] for w in ln), 1),
            round(max(w.bbox[3] for w in ln), 1),
        ]
        for ln in lines
    ]
    return union, line_boxes


def locate_phrase_citation(
    block: ParsedBlock,
    value: Any,
    quote: str | None = None,
    value_index: int | None = None,
) -> PhraseCitation:
    """Locate the phrase backing `value` inside `block` and compute offset/length/bbox.

    Matches Datalab's phrase citation specification:
    - score = 1.0 when text matches up to case, spacing, number format, or date format.
    - Lower score (< 1.0) for partial/fuzzy token overlap.
    - When a value cannot be localized inside its block (e.g. boolean or computed total),
      returns PhraseCitation with only `block` and `page`.
    """
    block_text = block.plain_text or " ".join(w.text for w in block.words)
    if not block_text:
        return PhraseCitation(block=block.id, page=block.page, value_index=value_index)

    candidates = _format_variants(value, quote=quote)
    low_block = block_text.lower()

    # 1. Exact or case-insensitive substring search
    for cand, score in candidates:
        idx = block_text.find(cand)
        if idx == -1:
            idx = low_block.find(cand.lower())
        if idx != -1:
            matched_text = block_text[idx : idx + len(cand)]
            matched_words = _words_in_span(block.words, idx, len(cand))
            bbox, bboxes = _group_line_bboxes(matched_words)
            return PhraseCitation(
                block=block.id,
                page=block.page,
                text=matched_text,
                offset=idx,
                length=len(matched_text),
                score=score,
                bbox=bbox or block.bbox,
                bboxes=bboxes,
                value_index=value_index,
            )

    # 2. Close token overlap match (score < 1.0)
    target_str = quote or (str(value) if value is not None else "")
    tokens = [t for t in re.findall(r"[A-Za-z0-9$.-]+", target_str) if len(t) >= 2]
    if tokens and not isinstance(value, bool):
        hit_words = [w for w in block.words if any(t.lower() in w.text.lower() for t in tokens)]
        if hit_words:
            first_w, last_w = hit_words[0], hit_words[-1]
            offset = first_w.char_start
            length = max(1, last_w.char_end - first_w.char_start)
            matched_text = block_text[offset : offset + length]
            overlap_score = round(min(0.95, max(0.5, len(hit_words) / max(1, len(tokens)))), 2)
            bbox, bboxes = _group_line_bboxes(hit_words)
            return PhraseCitation(
                block=block.id,
                page=block.page,
                text=matched_text,
                offset=offset,
                length=length,
                score=overlap_score,
                bbox=bbox or block.bbox,
                bboxes=bboxes,
                value_index=value_index,
            )

    # Fallback for computed / boolean fields that have no verbatim phrase inside the block
    return PhraseCitation(block=block.id, page=block.page, value_index=value_index)
