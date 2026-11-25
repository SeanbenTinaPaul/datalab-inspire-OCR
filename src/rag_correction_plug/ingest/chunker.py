"""HTML-aware, table-safe chunking with automatic `<thead>` repetition across row splits."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from bs4 import BeautifulSoup, Tag

from rag_correction_plug.ingest.normalizer import ThaiChemTokenizer, build_dual_text_fields
from rag_correction_plug.schemas import DocumentChunk, ParsedDocument

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_HTML_IMAGE_RE = re.compile(r'<img\b[^>]*src=["\']([^"\']+)["\']', re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Conservative token estimator covering mixed Thai Unicode, English, and HTML tables."""
    if not text:
        return 0
    # Thai / dense HTML chars average ~3 chars per token conservatively
    return max(1, (len(text) + 2) // 3)


def _extract_image_paths(text: str) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for match in _MD_IMAGE_RE.finditer(text):
        p = match.group(1).strip()
        if p and not p.startswith("data:") and p not in seen:
            seen.add(p)
            paths.append(p)
    for match in _HTML_IMAGE_RE.finditer(text):
        p = match.group(1).strip()
        if p and not p.startswith("data:") and p not in seen:
            seen.add(p)
            paths.append(p)
    return paths


def _split_blocks_preserving_tables(raw_text: str) -> list[tuple[str, str]]:
    """Return ordered list of ('table'|'text', block_str) segments preserving `<table...>...</table>`."""
    blocks: list[tuple[str, str]] = []
    cursor = 0
    for match in _TABLE_BLOCK_RE.finditer(raw_text):
        if match.start() > cursor:
            before = raw_text[cursor : match.start()]
            if before.strip():
                blocks.append(("text", before))
        blocks.append(("table", match.group(0)))
        cursor = match.end()
    if cursor < len(raw_text):
        tail = raw_text[cursor:]
        if tail.strip():
            blocks.append(("text", tail))
    return blocks


def _group_tbody_rows_by_rowspan(rows: list[Tag]) -> list[list[Tag]]:
    """Group `<tr>` rows so active `rowspan` blocks are never split across chunks."""
    groups: list[list[Tag]] = []
    current_group: list[Tag] = []
    remaining_span = 0

    for tr in rows:
        current_group.append(tr)
        # Track new multi-row spans introduced on this row
        max_cell_span = 1
        for cell in tr.find_all(["td", "th"], recursive=False):
            try:
                rs = int(cell.get("rowspan", 1))
            except (TypeError, ValueError):
                rs = 1
            if rs > max_cell_span:
                max_cell_span = rs
        remaining_span = max(remaining_span - 1, max_cell_span - 1)
        if remaining_span <= 0:
            groups.append(current_group)
            current_group = []
            remaining_span = 0

    if current_group:
        groups.append(current_group)
    return groups


def _split_oversized_html_table(
    table_html: str,
    header_path: str,
    max_tokens: int,
    repeat_thead: bool = True,
) -> list[str]:
    """Split an oversized HTML `<table>` cleanly between `<tr>` row groups, repeating `<thead>`."""
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return [table_html]

    thead = table.find("thead")
    thead_html = str(thead) if thead is not None else ""

    body_rows: list[Tag] = []
    tbody = table.find("tbody")
    if tbody is not None:
        body_rows = tbody.find_all("tr", recursive=False)
    else:
        all_trs = table.find_all("tr")
        if thead is not None:
            thead_trs = set(thead.find_all("tr"))
            body_rows = [tr for tr in all_trs if tr not in thead_trs]
        else:
            # Promote contiguous leading header rows (with <th> and no <td>) into synthetic <thead>
            header_rows: list[Tag] = []
            idx = 0
            while idx < len(all_trs):
                tr = all_trs[idx]
                has_th = bool(tr.find("th", recursive=False))
                has_td = bool(tr.find("td", recursive=False))
                if has_th and not has_td:
                    header_rows.append(tr)
                    idx += 1
                else:
                    break
            if header_rows and idx < len(all_trs):
                thead_html = "<thead>" + "".join(str(r) for r in header_rows) + "</thead>"
                body_rows = all_trs[idx:]
            else:
                body_rows = all_trs

    if not body_rows:
        return [f"{header_path}\n{table_html}".strip() if header_path else table_html]

    row_groups = _group_tbody_rows_by_rowspan(body_rows)
    header_prefix = f"{header_path}\n" if header_path else ""
    effective_thead = thead_html if repeat_thead else ""
    overhead_tokens = estimate_tokens(f"{header_prefix}<table>{effective_thead}<tbody></tbody></table>")
    budget = max(80, max_tokens - overhead_tokens)

    chunks_out: list[str] = []
    current_group_htmls: list[str] = []
    current_tokens = 0

    for grp in row_groups:
        grp_html = "".join(str(r) for r in grp)
        grp_tokens = estimate_tokens(grp_html)
        if current_group_htmls and (current_tokens + grp_tokens) > budget:
            table_str = f"<table>{effective_thead}<tbody>{''.join(current_group_htmls)}</tbody></table>"
            chunks_out.append(f"{header_prefix}{table_str}".strip())
            # Repeat <thead> on subsequent chunks even if leading chunk already had <thead>
            effective_thead = thead_html if repeat_thead else ""
            current_group_htmls = [grp_html]
            current_tokens = grp_tokens
        else:
            current_group_htmls.append(grp_html)
            current_tokens += grp_tokens

    if current_group_htmls:
        table_str = f"<table>{effective_thead}<tbody>{''.join(current_group_htmls)}</tbody></table>"
        chunks_out.append(f"{header_prefix}{table_str}".strip())

    return chunks_out


class TableSafeChunker:
    """Header-aware splitter keeping prose formulas and HTML `<table>` rows structurally intact."""

    def __init__(
        self,
        max_tokens: int = 1500,
        overlap_tokens: int = 120,
        repeat_thead: bool = True,
    ) -> None:
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.repeat_thead = repeat_thead

    def chunk_document(
        self,
        doc: ParsedDocument,
        tokenizer: ThaiChemTokenizer,
    ) -> list[DocumentChunk]:
        """Chunk a `ParsedDocument` into `DocumentChunk` records with dual text fields."""
        raw_segments = self._split_into_raw_segments(doc.raw_markdown_html, default_title=doc.title)
        chunks: list[DocumentChunk] = []

        for idx, (header_path, content_str, contains_table) in enumerate(raw_segments):
            raw_content, bm25_tokens, numeral_style = build_dual_text_fields(content_str, tokenizer)
            if not raw_content:
                continue
            chunk_digest = hashlib.sha256(f"{doc.doc_id}:{doc.file_sha256}:{idx}".encode("utf-8")).hexdigest()[:16]
            chunk_id = f"{doc.doc_id}::chunk_{idx:04d}_{chunk_digest}"
            img_paths = _extract_image_paths(raw_content)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    source_path=doc.source_path,
                    doc_type=doc.doc_type,
                    file_sha256=doc.file_sha256,
                    chunk_index=idx,
                    header_path=header_path,
                    raw_content=raw_content,
                    bm25_tokens=bm25_tokens,
                    numeral_style=numeral_style,
                    contains_table=contains_table,
                    image_paths=img_paths,
                    metadata={
                        "title": doc.title,
                        **doc.metadata,
                    },
                )
            )
        return chunks

    def _split_into_raw_segments(
        self,
        raw_text: str,
        default_title: str = "",
    ) -> list[tuple[str, str, bool]]:
        """Produce ordered `(header_path, content, contains_table)` tuples."""
        heading_stack: dict[int, str] = {1: default_title} if default_title else {}
        blocks = _split_blocks_preserving_tables(raw_text)

        segments: list[tuple[str, str, bool]] = []
        prose_buf: list[str] = []
        prose_tokens = 0

        def current_header_path() -> str:
            if not heading_stack:
                return ""
            return " > ".join(heading_stack[lvl] for lvl in sorted(heading_stack))

        def flush_prose() -> None:
            nonlocal prose_buf, prose_tokens
            if not prose_buf:
                return
            joined = "\n\n".join(prose_buf).strip()
            has_body = any(not _HEADER_RE.match(ln.strip()) for ln in joined.splitlines() if ln.strip())
            if joined and has_body:
                segments.append((current_header_path(), joined, False))
            prose_buf = []
            prose_tokens = 0

        for kind, block_text in blocks:
            if kind == "table":
                table_tokens = estimate_tokens(block_text)
                hdr = current_header_path()
                # Attach small tables to preceding prose if within budget; otherwise keep standalone
                if prose_buf and (prose_tokens + table_tokens) <= self.max_tokens:
                    prose_buf.append(block_text.strip())
                    combined = "\n\n".join(prose_buf).strip()
                    segments.append((hdr, combined, True))
                    prose_buf = []
                    prose_tokens = 0
                else:
                    flush_prose()
                    if table_tokens <= self.max_tokens:
                        with_hdr = f"{hdr}\n{block_text.strip()}".strip() if hdr else block_text.strip()
                        segments.append((hdr, with_hdr, True))
                    else:
                        split_tables = _split_oversized_html_table(
                            block_text,
                            header_path=hdr,
                            max_tokens=self.max_tokens,
                            repeat_thead=self.repeat_thead,
                        )
                        for sub_tbl in split_tables:
                            segments.append((hdr, sub_tbl, True))
                continue

            # Prose + Markdown headings
            paragraphs = re.split(r"\n{2,}", block_text)
            for para in paragraphs:
                stripped = para.strip()
                if not stripped:
                    continue

                lines = stripped.splitlines()
                first_hdr_match = _HEADER_RE.match(lines[0])
                if first_hdr_match and len(lines) == 1:
                    flush_prose()
                    level = len(first_hdr_match.group(1))
                    heading_txt = first_hdr_match.group(2).strip()
                    for k in [lvl for lvl in heading_stack if lvl >= level]:
                        del heading_stack[k]
                    heading_stack[level] = heading_txt
                    prose_buf.append(stripped)
                    prose_tokens = estimate_tokens(stripped)
                    continue

                p_tokens = estimate_tokens(stripped)
                if p_tokens > self.max_tokens:
                    # Split overly long prose paragraph on single newlines or sentences
                    flush_prose()
                    sub_parts = self._split_long_prose(stripped, self.max_tokens)
                    hdr = current_header_path()
                    for part in sub_parts:
                        with_hdr = f"{hdr}\n{part}".strip() if hdr and not part.startswith("#") else part
                        segments.append((hdr, with_hdr, False))
                    continue

                if prose_buf and (prose_tokens + p_tokens) > self.max_tokens:
                    overlap_tail = self._tail_overlap(prose_buf)
                    flush_prose()
                    if overlap_tail:
                        prose_buf.append(overlap_tail)
                        prose_tokens = estimate_tokens(overlap_tail)
                prose_buf.append(stripped)
                prose_tokens += p_tokens

        flush_prose()
        return segments

    def _tail_overlap(self, buf: list[str]) -> str:
        if self.overlap_tokens <= 0 or not buf:
            return ""
        last = buf[-1]
        if last.startswith("#"):
            return ""
        max_chars = self.overlap_tokens * 3
        if len(last) <= max_chars:
            return last
        # Cut on whitespace boundary so chemical words aren't sheared mid-token
        slice_part = last[-max_chars:]
        ws_idx = slice_part.find(" ")
        return slice_part[ws_idx + 1 :].strip() if ws_idx != -1 else slice_part.strip()

    @staticmethod
    def _split_long_prose(text: str, max_tokens: int) -> list[str]:
        max_chars = max(120, max_tokens * 3)
        parts: list[str] = []
        # Split by newline or sentence boundary while keeping formulas unbroken
        units = re.split(r"(?:\r?\n|(?<=[.!?])\s+)", text)
        buf: list[str] = []
        cur_len = 0
        for u in units:
            u = u.strip()
            if not u:
                continue
            if buf and (cur_len + len(u) + 1) > max_chars:
                parts.append(" ".join(buf))
                buf = [u]
                cur_len = len(u)
            else:
                buf.append(u)
                cur_len += len(u) + 1
        if buf:
            parts.append(" ".join(buf))
        return parts or [text]
