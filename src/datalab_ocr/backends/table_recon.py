"""Deterministic CPU table reconstruction and confidence scoring (Marker table_recon style)."""

from __future__ import annotations

import html
import statistics
from dataclasses import dataclass

from datalab_ocr.schema import WordBox


@dataclass
class _CellSegment:
    text: str
    words: list[WordBox]
    x0: float
    y0: float
    x1: float
    y1: float
    is_bold: bool
    confidence: float


def _union_bbox(words: list[WordBox]) -> list[float]:
    return [
        round(min(w.bbox[0] for w in words), 1),
        round(min(w.bbox[1] for w in words), 1),
        round(max(w.bbox[2] for w in words), 1),
        round(max(w.bbox[3] for w in words), 1),
    ]


def _group_words_into_rows(words: list[WordBox]) -> list[list[WordBox]]:
    """Cluster words into horizontal table rows by vertical center overlap."""
    if not words:
        return []
    heights = [max(4.0, w.bbox[3] - w.bbox[1]) for w in words]
    y_tol = statistics.median(heights) * 0.55
    sorted_words = sorted(words, key=lambda w: ((w.bbox[1] + w.bbox[3]) * 0.5, w.bbox[0]))

    rows: list[list[WordBox]] = []
    current_row: list[WordBox] = [sorted_words[0]]
    current_y = (sorted_words[0].bbox[1] + sorted_words[0].bbox[3]) * 0.5

    for word in sorted_words[1:]:
        wy = (word.bbox[1] + word.bbox[3]) * 0.5
        if abs(wy - current_y) <= y_tol:
            current_row.append(word)
            current_y = sum((w.bbox[1] + w.bbox[3]) * 0.5 for w in current_row) / len(current_row)
        else:
            rows.append(sorted(current_row, key=lambda w: w.bbox[0]))
            current_row = [word]
            current_y = wy
    if current_row:
        rows.append(sorted(current_row, key=lambda w: w.bbox[0]))
    return rows


def _segment_row_into_cells(row_words: list[WordBox], gap_threshold: float) -> list[_CellSegment]:
    """Split a sorted row of words into contiguous cell segments at column gutters."""
    if not row_words:
        return []
    segments: list[list[WordBox]] = [[row_words[0]]]
    for w in row_words[1:]:
        prev = segments[-1][-1]
        gap = w.bbox[0] - prev.bbox[2]
        if gap > gap_threshold:
            segments.append([w])
        else:
            segments[-1].append(w)

    cells: list[_CellSegment] = []
    for seg in segments:
        bbox = _union_bbox(seg)
        bold_ratio = sum(1 for w in seg if w.is_bold) / len(seg)
        avg_conf = sum(w.confidence for w in seg) / len(seg)
        cells.append(
            _CellSegment(
                text=" ".join(w.text for w in seg),
                words=seg,
                x0=bbox[0],
                y0=bbox[1],
                x1=bbox[2],
                y1=bbox[3],
                is_bold=bold_ratio >= 0.6,
                confidence=round(avg_conf, 3),
            )
        )
    return cells


def _infer_column_intervals(row_segments: list[list[_CellSegment]]) -> list[tuple[float, float]]:
    """Infer canonical X-intervals [col_x0, col_x1] for table columns."""
    # Prefer segments from rows with the maximum or modal multi-column count
    counts = [len(segs) for segs in row_segments if len(segs) >= 2]
    if not counts:
        return []
    target_cols = max(counts)
    # Collect segments from rows that match target_cols (or >= target_cols - 1)
    anchor_rows = [segs for segs in row_segments if len(segs) == target_cols]
    if not anchor_rows:
        anchor_rows = [segs for segs in row_segments if len(segs) >= 2]

    # Build column bounds directly by column index if anchor_rows all share target_cols
    col_bounds: list[tuple[float, float]] = []
    for col_idx in range(target_cols):
        xs0 = [segs[col_idx].x0 for segs in anchor_rows if col_idx < len(segs)]
        xs1 = [segs[col_idx].x1 for segs in anchor_rows if col_idx < len(segs)]
        if xs0 and xs1:
            col_bounds.append((min(xs0), max(xs1)))

    # Ensure strictly non-overlapping midpoints between adjacent columns
    col_bounds.sort(key=lambda b: b[0])
    merged: list[tuple[float, float]] = []
    for c0, c1 in col_bounds:
        if not merged:
            merged.append((c0, c1))
            continue
        p0, p1 = merged[-1]
        if c0 <= p1:
            mid = (p1 + c0) * 0.5
            merged[-1] = (p0, min(p1, mid))
            merged.append((max(c0, mid), max(c1, mid + 1.0)))
        else:
            merged.append((c0, c1))
    return merged


def _assign_segment_columns(seg: _CellSegment, col_intervals: list[tuple[float, float]]) -> tuple[int, int]:
    """Map a cell segment [x0, x1] to (start_col, end_col) inclusive indices."""
    overlapping: list[int] = []
    for idx, (c0, c1) in enumerate(col_intervals):
        overlap = min(seg.x1, c1) - max(seg.x0, c0)
        if overlap > 2.0:
            overlapping.append(idx)
    if overlapping:
        return overlapping[0], overlapping[-1]

    # Nearest column by horizontal center
    seg_cx = (seg.x0 + seg.x1) * 0.5
    best_idx = min(
        range(len(col_intervals)),
        key=lambda i: abs(seg_cx - (col_intervals[i][0] + col_intervals[i][1]) * 0.5),
    )
    return best_idx, best_idx


def reconstruct_table_from_words(
    words: list[WordBox],
    include_cell_bboxes: bool = False,
) -> tuple[str, float]:
    """Reconstruct an HTML table from WordBox tokens and return (html, recon_score).

    Follows Datalab Marker's CPU table reconstruction heuristic: clusters rows,
    infers column intervals, detects colspans/headers, and scores structural
    regularity in [0.0, 1.0] so low-confidence tables trigger VLM fallback.
    """
    rows = _group_words_into_rows(words)
    if len(rows) < 2:
        plain = " ".join(w.text for w in words)
        return f"<table><tr><td>{html.escape(plain)}</td></tr></table>", 0.25

    heights = [max(4.0, w.bbox[3] - w.bbox[1]) for w in words]
    med_h = statistics.median(heights)
    gap_threshold = max(14.0, med_h * 1.15)

    row_segments = [_segment_row_into_cells(r, gap_threshold=gap_threshold) for r in rows]
    col_intervals = _infer_column_intervals(row_segments)
    if len(col_intervals) < 2:
        tr_parts = []
        for segs in row_segments:
            text = " ".join(s.text for s in segs)
            tr_parts.append(f"<tr><td>{html.escape(text)}</td></tr>")
        return f"<table>{''.join(tr_parts)}</table>", 0.35

    num_cols = len(col_intervals)
    html_rows: list[str] = []
    clean_rows = 0
    total_rows = len(row_segments)

    for row_idx, segs in enumerate(row_segments):
        row_bbox = _union_bbox([w for s in segs for w in s.words])
        row_conf = round(sum(s.confidence for s in segs) / max(1, len(segs)), 3)
        is_header_row = row_idx == 0 and (
            all(s.is_bold for s in segs)
            or (len(segs) == num_cols and not any(any(ch.isdigit() for ch in s.text) for s in segs))
        )
        tag = "th" if is_header_row else "td"

        # Map each segment to column range, resolving collisions greedily
        assigned: list[tuple[int, int, _CellSegment]] = []
        next_free_col = 0
        row_clean = True
        for seg_idx, seg in enumerate(segs):
            c_start, c_end = _assign_segment_columns(seg, col_intervals)
            if c_start < next_free_col:
                c_start = next_free_col
                c_end = max(c_start, c_end)
                row_clean = False
            # Special handling for summary/subtotal rows with 2 segments (label + right value)
            if len(segs) == 2 and num_cols >= 3 and seg_idx == 0 and c_end < num_cols - 2:
                # Span empty middle columns before the final right-aligned cell
                next_seg_start, _ = _assign_segment_columns(segs[1], col_intervals)
                if next_seg_start > c_end + 1:
                    c_end = next_seg_start - 1
            c_end = min(num_cols - 1, max(c_start, c_end))
            assigned.append((c_start, c_end, seg))
            next_free_col = c_end + 1

        if row_clean and next_free_col <= num_cols:
            clean_rows += 1

        cells_html: list[str] = []
        cursor = 0
        for c_start, c_end, seg in assigned:
            if c_start > cursor:
                empty_span = c_start - cursor
                span_attr = f' colspan="{empty_span}"' if empty_span > 1 else ""
                cells_html.append(f"<{tag}{span_attr}></{tag}>")
            colspan = c_end - c_start + 1
            attrs = f' colspan="{colspan}"' if colspan > 1 else ""
            if include_cell_bboxes:
                bbox_str = f"{seg.x0},{seg.y0},{seg.x1},{seg.y1}"
                attrs += f' data-bbox="{bbox_str}" data-confidence="{seg.confidence}"'
            content = html.escape(seg.text)
            if seg.is_bold and tag == "td":
                content = f"<b>{content}</b>"
            cells_html.append(f"<{tag}{attrs}>{content}</{tag}>")
            cursor = c_end + 1
        if cursor < num_cols:
            rem = num_cols - cursor
            span_attr = f' colspan="{rem}"' if rem > 1 else ""
            cells_html.append(f"<{tag}{span_attr}></{tag}>")

        tr_attrs = ""
        if include_cell_bboxes:
            tr_attrs = f' data-bbox="{row_bbox[0]},{row_bbox[1]},{row_bbox[2]},{row_bbox[3]}" data-confidence="{row_conf}"'
        html_rows.append(f"<tr{tr_attrs}>{''.join(cells_html)}</tr>")

    row_consistency = clean_rows / max(1, total_rows)
    multi_col_rows = sum(1 for segs in row_segments if len(segs) >= 2) / max(1, total_rows)
    recon_score = round(min(1.0, 0.55 * row_consistency + 0.45 * multi_col_rows), 4)
    return f"<table>{''.join(html_rows)}</table>", recon_score
