"""Hybrid document layout analysis & reading-order block segmentation."""

from __future__ import annotations

import html
import re
import statistics
from dataclasses import dataclass, field

from datalab_ocr.backends.base import ExtractedPage
from datalab_ocr.backends.table_recon import reconstruct_table_from_words
from datalab_ocr.schema import ParsedBlock, WordBox

_LIST_PREFIX_RE = re.compile(r"^(?:[\u2022\u2023\u25e6\u2043\-\*]|\(?\d+[\.\)])\s+")
_MATH_RE = re.compile(r"[=∑∫√±×÷≤≥≠≈∞αβγθλμπσΩ]|\\[a-zA-Z]+")
_PAGE_NUM_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*/\s*\d+|\s+of\s+\d+)?$", re.IGNORECASE)


@dataclass
class _LineSegment:
    """Contiguous horizontal run of words on a single visual baseline."""

    words: list[WordBox]
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    font_size: float
    is_bold: bool
    is_italic: bool
    y_row_id: int


@dataclass
class _ColumnRegion:
    """Group of vertically adjacent line segments in the same column/block."""

    lines: list[_LineSegment] = field(default_factory=list)
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0

    def add(self, seg: _LineSegment) -> None:
        if not self.lines:
            self.x0, self.y0, self.x1, self.y1 = seg.x0, seg.y0, seg.x1, seg.y1
        else:
            self.x0 = min(self.x0, seg.x0)
            self.y0 = min(self.y0, seg.y0)
            self.x1 = max(self.x1, seg.x1)
            self.y1 = max(self.y1, seg.y1)
        self.lines.append(seg)


def _bbox_to_polygon(bbox: list[float]) -> list[list[float]]:
    x0, y0, x1, y1 = bbox
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _segment_page_lines(words: list[WordBox]) -> tuple[list[list[_LineSegment]], float]:
    """Cluster words into Y-rows and split each Y-row at wide horizontal gutters."""
    if not words:
        return [], 10.0

    heights = [max(4.0, w.bbox[3] - w.bbox[1]) for w in words]
    med_h = statistics.median(heights)
    med_fs = statistics.median([w.font_size for w in words])
    y_tol = med_h * 0.55
    gutter_gap = max(24.0, med_h * 1.45)

    sorted_words = sorted(words, key=lambda w: ((w.bbox[1] + w.bbox[3]) * 0.5, w.bbox[0]))
    y_rows: list[list[WordBox]] = []
    cur_row = [sorted_words[0]]
    cur_y = (sorted_words[0].bbox[1] + sorted_words[0].bbox[3]) * 0.5

    for w in sorted_words[1:]:
        wy = (w.bbox[1] + w.bbox[3]) * 0.5
        if abs(wy - cur_y) <= y_tol:
            cur_row.append(w)
            cur_y = sum((x.bbox[1] + x.bbox[3]) * 0.5 for x in cur_row) / len(cur_row)
        else:
            y_rows.append(sorted(cur_row, key=lambda x: x.bbox[0]))
            cur_row = [w]
            cur_y = wy
    if cur_row:
        y_rows.append(sorted(cur_row, key=lambda x: x.bbox[0]))

    row_segments: list[list[_LineSegment]] = []
    for row_idx, rwords in enumerate(y_rows):
        groups: list[list[WordBox]] = [[rwords[0]]]
        for w in rwords[1:]:
            prev = groups[-1][-1]
            if w.bbox[0] - prev.bbox[2] > gutter_gap:
                groups.append([w])
            else:
                groups[-1].append(w)

        segs: list[_LineSegment] = []
        for g in groups:
            x0 = round(min(w.bbox[0] for w in g), 1)
            y0 = round(min(w.bbox[1] for w in g), 1)
            x1 = round(max(w.bbox[2] for w in g), 1)
            y1 = round(max(w.bbox[3] for w in g), 1)
            fs = statistics.median([w.font_size for w in g])
            bold = (sum(1 for w in g if w.is_bold) / len(g)) >= 0.7
            italic = (sum(1 for w in g if w.is_italic) / len(g)) >= 0.7
            segs.append(
                _LineSegment(
                    words=g,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    text=" ".join(w.text for w in g),
                    font_size=fs,
                    is_bold=bold,
                    is_italic=italic,
                    y_row_id=row_idx,
                )
            )
        row_segments.append(segs)
    return row_segments, med_fs


def _looks_tabular_row(segs: list[_LineSegment]) -> bool:
    """Heuristic check if a multi-segment Y-row resembles a table row."""
    if len(segs) >= 3:
        # Three or more horizontally separated segments on one row is strongly tabular
        # unless every segment is a prose key:value phrase.
        colon_count = sum(1 for s in segs if ": " in s.text)
        if colon_count >= 2:
            return False
        return True
    if len(segs) == 2:
        left_txt = segs[0].text.strip()
        right_txt = segs[1].text.strip()
        # Reject side-by-side prose / key-value metadata columns (e.g. address | Invoice no.: ...)
        if ": " in left_txt or ": " in right_txt:
            return False
        if len(segs[1].words) <= 3 and (
            any(ch.isdigit() for ch in right_txt) or "$" in right_txt or "%" in right_txt
        ):
            if segs[1].x0 - segs[0].x1 > 30.0:
                return True
    return False


def _detect_table_row_ranges(row_segments: list[list[_LineSegment]]) -> list[tuple[int, int]]:
    """Identify contiguous Y-row ranges [start_row, end_row] forming tables."""
    n = len(row_segments)
    ranges: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if _looks_tabular_row(row_segments[i]):
            j = i + 1
            while j < n and _looks_tabular_row(row_segments[j]):
                # Break if vertical gap between consecutive rows is disproportionately large
                prev_y1 = max(s.y1 for s in row_segments[j - 1])
                curr_y0 = min(s.y0 for s in row_segments[j])
                line_h = max(8.0, max(s.y1 - s.y0 for s in row_segments[j - 1]))
                if curr_y0 - prev_y1 > line_h * 2.5:
                    break
                j += 1
            # Require at least 3 rows, or 2 rows where >=1 row has >=3 columns
            if (j - i >= 3) or (j - i == 2 and any(len(row_segments[k]) >= 3 for k in range(i, j))):
                ranges.append((i, j - 1))
                i = j
                continue
        i += 1
    return ranges


def _horiz_overlap_ratio(a_x0: float, a_x1: float, b_x0: float, b_x1: float) -> float:
    inter = max(0.0, min(a_x1, b_x1) - max(a_x0, b_x0))
    union = max(1.0, min(a_x1 - a_x0, b_x1 - b_x0))
    return inter / union


def _render_line_html(seg: _LineSegment) -> str:
    """Render inline bold/italic runs for a single LineSegment."""
    parts: list[str] = []
    idx = 0
    words = seg.words
    while idx < len(words):
        w = words[idx]
        if w.is_bold and not seg.is_bold:
            bold_run = [w.text]
            idx += 1
            while idx < len(words) and words[idx].is_bold:
                bold_run.append(words[idx].text)
                idx += 1
            parts.append(f"<b>{html.escape(' '.join(bold_run))}</b>")
        elif w.is_italic and not seg.is_italic:
            it_run = [w.text]
            idx += 1
            while idx < len(words) and words[idx].is_italic:
                it_run.append(words[idx].text)
                idx += 1
            parts.append(f"<i>{html.escape(' '.join(it_run))}</i>")
        else:
            parts.append(html.escape(w.text))
            idx += 1
    return " ".join(parts)


def _assign_word_offsets(words: list[WordBox]) -> list[WordBox]:
    """Recompute character offsets (char_start, char_end) relative to block plain text."""
    cursor = 0
    updated: list[WordBox] = []
    for w in words:
        start = cursor
        end = start + len(w.text)
        cursor = end + 1
        updated.append(w.model_copy(update={"char_start": start, "char_end": end}))
    return updated


class HybridLayoutDetector:
    """Segments page words/images into canonical Datalab blocks in true reading order."""

    def detect_blocks(
        self,
        page: ExtractedPage,
        include_table_cell_bboxes: bool = False,
        include_list_item_bboxes: bool = False,
    ) -> list[ParsedBlock]:
        """Detect layout blocks on an ExtractedPage."""
        if page.is_blank or not page.words:
            return []

        row_segments, med_fs = _segment_page_lines(page.words)
        table_ranges = _detect_table_row_ranges(row_segments)
        table_row_map: dict[int, tuple[int, int]] = {}
        for r_start, r_end in table_ranges:
            for r in range(r_start, r_end + 1):
                table_row_map[r] = (r_start, r_end)

        # Group non-table segments into column-coherent blocks and interleave tables
        blocks_raw: list[tuple[str, list[_LineSegment], list[WordBox], str | None, float | None]] = []
        active_regions: list[_ColumnRegion] = []
        processed_table_starts: set[int] = set()

        def flush_regions() -> None:
            nonlocal active_regions
            # Sort active columns left-to-right, top-to-bottom for multi-column reading order
            active_regions.sort(key=lambda r: (round(r.x0 / 60.0), r.y0))
            for reg in active_regions:
                blocks_raw.extend(self._split_region_into_semantic_blocks(reg, page, med_fs, include_list_item_bboxes))
            active_regions = []

        prev_row_y1: float | None = None
        for row_idx, segs in enumerate(row_segments):
            row_y0 = min(s.y0 for s in segs)
            row_y1 = max(s.y1 for s in segs)
            if prev_row_y1 is not None and active_regions and (row_y0 - prev_row_y1) > med_fs * 2.2:
                flush_regions()
            prev_row_y1 = row_y1

            if row_idx in table_row_map:
                t_start, t_end = table_row_map[row_idx]
                if t_start not in processed_table_starts:
                    flush_regions()
                    processed_table_starts.add(t_start)
                    t_words: list[WordBox] = []
                    t_lines: list[_LineSegment] = []
                    for r in range(t_start, t_end + 1):
                        for s in row_segments[r]:
                            t_lines.append(s)
                            t_words.extend(s.words)
                    t_html, recon_score = reconstruct_table_from_words(
                        t_words,
                        include_cell_bboxes=include_table_cell_bboxes,
                    )
                    blocks_raw.append(("Table", t_lines, t_words, t_html, recon_score))
                continue

            for seg in segs:
                # Match segment to an existing active column region if vertically close & horizontally overlapping
                matched_reg: _ColumnRegion | None = None
                for reg in active_regions:
                    v_gap = seg.y0 - reg.y1
                    line_h = max(8.0, seg.y1 - seg.y0)
                    # Check horizontal proximity / same column
                    same_col = (
                        _horiz_overlap_ratio(seg.x0, seg.x1, reg.x0, reg.x1) > 0.15
                        or abs(seg.x0 - reg.x0) < 28.0
                    )
                    # Header change or excessive vertical gap starts a new block
                    is_heading = (seg.font_size >= med_fs * 1.15) or (seg.is_bold and len(seg.words) <= 6 and not reg.lines[-1].is_bold)
                    prev_is_heading = (reg.lines[-1].font_size >= med_fs * 1.15) or (reg.lines[-1].is_bold and len(reg.lines[-1].words) <= 6)
                    if same_col and v_gap <= line_h * 1.15 and not is_heading and not prev_is_heading:
                        matched_reg = reg
                        break
                if matched_reg is not None:
                    matched_reg.add(seg)
                else:
                    new_reg = _ColumnRegion()
                    new_reg.add(seg)
                    active_regions.append(new_reg)

        flush_regions()

        # Construct canonical ParsedBlock objects with section_hierarchy & IDs
        parsed_blocks: list[ParsedBlock] = []
        section_hierarchy: dict[str, str] = {}

        for idx, (b_type, lines, b_words, custom_html, recon_score) in enumerate(blocks_raw):
            block_id = f"/page/{page.page_index}/{b_type}/{idx}"
            bbox = [
                round(min(w.bbox[0] for w in b_words), 1),
                round(min(w.bbox[1] for w in b_words), 1),
                round(max(w.bbox[2] for w in b_words), 1),
                round(max(w.bbox[3] for w in b_words), 1),
            ]
            ordered_words = _assign_word_offsets(b_words)
            plain_text = " ".join(w.text for w in ordered_words)

            if b_type == "SectionHeader":
                level = self._heading_level(lines, med_fs)
                block_html = f"<h{level}>{html.escape(plain_text)}</h{level}>"
                # Prune deeper hierarchy levels and register current heading
                section_hierarchy = {
                    k: v for k, v in section_hierarchy.items() if int(k) < level
                }
                hierarchy_snapshot = dict(section_hierarchy)
                section_hierarchy[str(level)] = block_id
            else:
                hierarchy_snapshot = dict(section_hierarchy)
                block_html = custom_html if custom_html is not None else self._format_block_html(b_type, lines, include_list_item_bboxes)

            parsed_blocks.append(
                ParsedBlock(
                    id=block_id,
                    block_type=b_type,
                    html=block_html,
                    page=page.page_index,
                    polygon=_bbox_to_polygon(bbox),
                    bbox=bbox,
                    section_hierarchy=hierarchy_snapshot,
                    images={},
                    markdown=None,
                    inference_failed=False,
                    metadata=None,
                    words=ordered_words,
                    plain_text=plain_text,
                    recon_score=recon_score,
                )
            )
        return parsed_blocks

    def _heading_level(self, lines: list[_LineSegment], med_fs: float) -> int:
        fs = max(l.font_size for l in lines)
        ratio = fs / max(1.0, med_fs)
        if ratio >= 1.55:
            return 1
        if ratio >= 1.25:
            return 2
        if ratio >= 1.08:
            return 3
        return 3

    def _split_region_into_semantic_blocks(
        self,
        reg: _ColumnRegion,
        page: ExtractedPage,
        med_fs: float,
        include_list_item_bboxes: bool,
    ) -> list[tuple[str, list[_LineSegment], list[WordBox], str | None, float | None]]:
        """Classify a column region as PageHeader, PageFooter, SectionHeader, ListGroup, Equation, or Text."""
        lines = reg.lines
        words = [w for l in lines for w in l.words]
        full_text = " ".join(l.text for l in lines).strip()

        # PageHeader / PageFooter detection at extreme page margins
        if len(lines) <= 2 and reg.y1 < page.height * 0.075 and (_PAGE_NUM_RE.match(full_text) or len(words) <= 6):
            if max(l.font_size for l in lines) <= med_fs * 1.1:
                return [("PageHeader", lines, words, None, None)]
        if len(lines) <= 2 and reg.y0 > page.height * 0.925 and (_PAGE_NUM_RE.match(full_text) or len(words) <= 8):
            return [("PageFooter", lines, words, None, None)]

        # SectionHeader detection
        max_fs = max(l.font_size for l in lines)
        all_bold = all(l.is_bold for l in lines)
        if len(lines) <= 2 and len(words) <= 14:
            if max_fs >= med_fs * 1.12 or (all_bold and ":" not in full_text and not full_text.endswith(".")):
                return [("SectionHeader", lines, words, None, None)]

        # ListGroup detection
        if all(_LIST_PREFIX_RE.match(l.text) for l in lines) or (
            len(lines) >= 2 and sum(1 for l in lines if _LIST_PREFIX_RE.match(l.text)) >= len(lines) * 0.6
        ):
            return [("ListGroup", lines, words, None, None)]

        # Equation detection
        if len(lines) <= 2 and len(_MATH_RE.findall(full_text)) >= 2 and len(words) <= 20:
            return [("Equation", lines, words, None, None)]

        return [("Text", lines, words, None, None)]

    def _format_block_html(
        self,
        block_type: str,
        lines: list[_LineSegment],
        include_list_item_bboxes: bool = False,
    ) -> str:
        if block_type == "ListGroup":
            items = []
            for l in lines:
                cleaned = _LIST_PREFIX_RE.sub("", l.text).strip()
                attrs = ""
                if include_list_item_bboxes:
                    attrs = f' data-bbox="{l.x0},{l.y0},{l.x1},{l.y1}" data-confidence="1.0"'
                items.append(f"<li{attrs}>{html.escape(cleaned)}</li>")
            return f"<ul>{''.join(items)}</ul>"

        if block_type == "Equation":
            text = " ".join(l.text for l in lines)
            return f"<math>{html.escape(text)}</math>"

        joined = "<br/>".join(_render_line_html(l) for l in lines)
        return f"<p>{joined}</p>"
