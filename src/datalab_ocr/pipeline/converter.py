"""Document conversion pipeline mirroring Datalab /api/v1/convert modes (lite/fast/balanced/accurate)."""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import time
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from datalab_ocr.backends.base import ExtractedPage
from datalab_ocr.backends.layout import HybridLayoutDetector
from datalab_ocr.backends.pdf_text import extract_document_pages
from datalab_ocr.backends.table_recon import reconstruct_table_from_words
from datalab_ocr.backends.vlm_service import VLMService
from datalab_ocr.config import CONVERT_MODE_PROFILES, Settings, get_settings
from datalab_ocr.schema import (
    ConvertOptions,
    MarkerFinalResponse,
    PageGeometry,
    PageStat,
    ParsedBlock,
)


def _strip_html_tags(raw_html: str) -> str:
    return BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)


def _inline_word_bboxes_html(block: ParsedBlock) -> str:
    """Wrap words with `<span data-bbox="..." data-confidence="...">` for word_bboxes add-on."""
    if not block.words:
        return block.html
    spans = [
        f'<span data-bbox="{w.bbox[0]},{w.bbox[1]},{w.bbox[2]},{w.bbox[3]}" '
        f'data-confidence="{w.confidence}">{html_lib.escape(w.text)}</span>'
        for w in block.words
    ]
    joined = " ".join(spans)
    if block.block_type == "SectionHeader":
        tag_match = re.match(r"^<(h\d)>", block.html)
        tag = tag_match.group(1) if tag_match else "h2"
        return f"<{tag}>{joined}</{tag}>"
    return f"<p>{joined}</p>"


def _html_table_to_markdown(table_html: str, compact: bool = False) -> str:
    """Convert an HTML <table> into GitHub-Flavored Markdown table syntax."""
    soup = BeautifulSoup(table_html, "html.parser")
    rows: list[list[str]] = []
    for tr in soup.find_all("tr"):
        row_cells: list[str] = []
        for cell in tr.find_all(["th", "td"]):
            txt = cell.get_text(" ", strip=True).replace("|", "\\|").replace("$", "\\$")
            if cell.find("b") or cell.find("strong"):
                txt = f"**{txt}**" if txt else ""
            colspan = max(1, int(cell.get("colspan", 1)))
            row_cells.append(txt)
            for _ in range(colspan - 1):
                row_cells.append("")
        if row_cells:
            rows.append(row_cells)
    if not rows:
        return ""
    num_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (num_cols - len(r)) for r in rows]
    widths = [
        max(3, max(len(r[c]) for r in norm_rows)) if not compact else 1
        for c in range(num_cols)
    ]

    def fmt_row(r: list[str]) -> str:
        if compact:
            return "| " + " | ".join(r) + " |"
        return "| " + " | ".join(r[c].ljust(widths[c]) for c in range(num_cols)) + " |"

    lines = [fmt_row(norm_rows[0])]
    sep = "|" + "|".join("-" * (w + 2 if not compact else 3) for w in widths) + "|"
    lines.append(sep)
    for r in norm_rows[1:]:
        lines.append(fmt_row(r))
    return "\n".join(lines)


def _block_to_markdown(block: ParsedBlock, token_efficient: bool = False) -> str:
    """Render a single ParsedBlock to clean Markdown."""
    btype = block.block_type
    if btype == "Table":
        return _html_table_to_markdown(block.html, compact=token_efficient)
    if btype == "Equation":
        txt = _strip_html_tags(block.html)
        return f"$$\n{txt}\n$$"
    if btype == "Code":
        txt = _strip_html_tags(block.html)
        return f"```\n{txt}\n```"
    if btype == "ListGroup":
        soup = BeautifulSoup(block.html, "html.parser")
        items = [li.get_text(" ", strip=True) for li in soup.find_all("li")]
        indent = "-" if token_efficient else "- "
        return "\n".join(f"{indent}{it}" if token_efficient else f"- {it}" for it in items)
    if btype == "SectionHeader":
        soup = BeautifulSoup(block.html, "html.parser")
        h_tag = soup.find(["h1", "h2", "h3", "h4", "h5", "h6"])
        level = int(h_tag.name[1]) if h_tag else 2
        return f"{'#' * level} {soup.get_text(' ', strip=True)}"

    # Prose Text block: preserve bold/italic and <br/> line breaks
    soup = BeautifulSoup(block.html, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("  \n")
    for tag in soup.find_all(["b", "strong"]):
        tag.replace_with(f"**{tag.get_text()}**")
    for tag in soup.find_all(["i", "em"]):
        tag.replace_with(f"*{tag.get_text()}*")
    text = soup.get_text()
    return "\n".join(ln.rstrip() for ln in text.splitlines()).strip()


def _merge_cross_page_blocks(pages_blocks: list[list[ParsedBlock]]) -> list[list[ParsedBlock]]:
    """Merge tables, mid-sentence paragraphs, and lists that continue across page breaks."""
    if len(pages_blocks) < 2:
        return pages_blocks

    merged_pages = [list(b_list) for b_list in pages_blocks]
    for p_idx in range(len(merged_pages) - 1):
        curr_list = merged_pages[p_idx]
        next_list = merged_pages[p_idx + 1]
        if not curr_list or not next_list:
            continue

        # Find last substantive block on current page and first substantive block on next page
        last_i = next(
            (i for i in range(len(curr_list) - 1, -1, -1) if curr_list[i].block_type not in ("PageFooter", "PageHeader")),
            None,
        )
        first_j = next(
            (j for j in range(len(next_list)) if next_list[j].block_type not in ("PageHeader", "PageFooter")),
            None,
        )
        if last_i is None or first_j is None:
            continue

        b_prev = curr_list[last_i]
        b_next = next_list[first_j]

        # 1. Merge continuation Table blocks
        if b_prev.block_type == "Table" and b_next.block_type == "Table":
            s1 = BeautifulSoup(b_prev.html, "html.parser")
            s2 = BeautifulSoup(b_next.html, "html.parser")
            t1_rows = s1.find_all("tr")
            t2_rows = s2.find_all("tr")
            if t1_rows and t2_rows:
                h1 = [c.get_text(strip=True) for c in t1_rows[0].find_all(["th", "td"])]
                h2 = [c.get_text(strip=True) for c in t2_rows[0].find_all(["th", "td"])]
                rows_to_add = t2_rows[1:] if h1 == h2 else t2_rows
                table_el = s1.find("table")
                if table_el is not None:
                    merged_pages_nums = sorted(
                        set((b_prev.metadata or {}).get("merged_pages", [b_prev.page])) | {b_next.page}
                    )
                    table_el["data-merged-pages"] = ",".join(str(x) for x in merged_pages_nums)
                    for r in rows_to_add:
                        table_el.append(r)
                    b_prev.html = str(table_el)
                    b_prev.plain_text = f"{b_prev.plain_text} {b_next.plain_text}".strip()
                    b_prev.words = b_prev.words + b_next.words
                    b_prev.metadata = {**(b_prev.metadata or {}), "merged_pages": merged_pages_nums}
                    next_list.pop(first_j)
                    continue

        # 2. Merge mid-sentence paragraphs across pages
        if b_prev.block_type == "Text" and b_next.block_type == "Text":
            prev_txt = b_prev.plain_text.strip()
            next_txt = b_next.plain_text.strip()
            if prev_txt and next_txt and prev_txt[-1] not in ".!?:;\"')]" and next_txt[0].islower():
                merged_pages_nums = sorted(
                    set((b_prev.metadata or {}).get("merged_pages", [b_prev.page])) | {b_next.page}
                )
                b_prev.html = f'<p data-merged-pages="{",".join(map(str, merged_pages_nums))}">{html_lib.escape(prev_txt + " " + next_txt)}</p>'
                b_prev.plain_text = f"{prev_txt} {next_txt}"
                b_prev.words = b_prev.words + b_next.words
                b_prev.metadata = {**(b_prev.metadata or {}), "merged_pages": merged_pages_nums}
                next_list.pop(first_j)
                continue

        # 3. Merge continuation ListGroup blocks
        if b_prev.block_type == "ListGroup" and b_next.block_type == "ListGroup":
            s1 = BeautifulSoup(b_prev.html, "html.parser")
            s2 = BeautifulSoup(b_next.html, "html.parser")
            ul1 = s1.find(["ul", "ol"])
            if ul1 is not None:
                merged_pages_nums = sorted(
                    set((b_prev.metadata or {}).get("merged_pages", [b_prev.page])) | {b_next.page}
                )
                ul1["data-merged-pages"] = ",".join(str(x) for x in merged_pages_nums)
                for li in s2.find_all("li"):
                    ul1.append(li)
                b_prev.html = str(ul1)
                b_prev.plain_text = f"{b_prev.plain_text} {b_next.plain_text}".strip()
                b_prev.words = b_prev.words + b_next.words
                b_prev.metadata = {**(b_prev.metadata or {}), "merged_pages": merged_pages_nums}
                next_list.pop(first_j)

    return merged_pages


class ConvertProcessor:
    """Executes Datalab-compatible document conversion across lite/fast/balanced/accurate modes."""

    def __init__(
        self,
        settings: Settings | None = None,
        vlm_service: VLMService | None = None,
        layout_detector: HybridLayoutDetector | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vlm = vlm_service or VLMService(self.settings)
        self.layout_detector = layout_detector or HybridLayoutDetector()

    def process(
        self,
        file_path: str | Path,
        options: ConvertOptions | None = None,
    ) -> tuple[MarkerFinalResponse, dict[int, ExtractedPage]]:
        """Convert a document file according to ConvertOptions and return (MarkerFinalResponse, page_map)."""
        t0 = time.perf_counter()
        opts = options or ConvertOptions()
        profile = CONVERT_MODE_PROFILES[opts.mode]
        extras = opts.extra_set()

        include_table_cells = "table_cell_bboxes" in extras
        include_list_items = "list_item_bboxes" in extras
        emit_word_bboxes = opts.word_bboxes

        pages, _ = extract_document_pages(
            file_path,
            dpi=profile.render_dpi,
            page_range=opts.page_range,
            max_pages=opts.max_pages,
        )

        page_map: dict[int, ExtractedPage] = {p.page_index: p for p in pages}
        pages_blocks: list[list[ParsedBlock]] = []
        page_stats: list[PageStat] = []
        failed_pages: list[int] = []
        table_fallbacks = 0
        ocr_pages = 0

        for page in pages:
            needs_full_ocr = False
            if profile.allow_vlm_fallback:
                if page.is_scanned or (
                    profile.full_page_vlm_on_low_quality and page.text_quality_score < profile.text_quality_threshold
                ):
                    needs_full_ocr = True
                elif opts.mode == "accurate" and self.vlm.active_provider_name() != "deterministic-local":
                    # Accurate mode leverages full-page VLM when an external VLM is configured
                    needs_full_ocr = True

            blocks: list[ParsedBlock] = []
            method = "pdftext"
            if needs_full_ocr and self.vlm.active_provider_name() != "deterministic-local":
                vlm_blocks = self.vlm.ocr_page(
                    page.image,
                    page.page_index,
                    exact_transcription=opts.exact_transcription,
                )
                if vlm_blocks:
                    blocks = vlm_blocks
                    method = f"vlm:{self.vlm.active_provider_name()}"
                    ocr_pages += 1

            if not blocks:
                blocks = self.layout_detector.detect_blocks(
                    page,
                    include_table_cell_bboxes=include_table_cells,
                    include_list_item_bboxes=include_list_items,
                )

            # TableProcessor confidence check & fallback (min_recon_score per mode)
            for blk in blocks:
                if blk.block_type == "Table":
                    score = blk.recon_score if blk.recon_score is not None else 0.8
                    should_refine = (score < profile.min_recon_score) or (
                        profile.always_vlm_or_llm_refine and self.vlm.active_provider_name() != "deterministic-local"
                    )
                    if should_refine and profile.allow_vlm_fallback:
                        # Crop table image and call VLM rewrite (or deterministic re-recon)
                        crop = page.image.crop((
                            max(0, int(blk.bbox[0])),
                            max(0, int(blk.bbox[1])),
                            min(page.image.width, int(blk.bbox[2])),
                            min(page.image.height, int(blk.bbox[3])),
                        ))
                        if self.vlm.active_provider_name() != "deterministic-local":
                            blk.html = self.vlm.rewrite_table_html(crop, blk.html)
                            table_fallbacks += 1
                        elif blk.words:
                            refined_html, new_score = reconstruct_table_from_words(
                                blk.words,
                                include_cell_bboxes=include_table_cells,
                            )
                            blk.html = refined_html
                            blk.recon_score = new_score
                            table_fallbacks += 1

            pages_blocks.append(blocks)
            page_stats.append(
                PageStat(
                    page_id=page.page_index,
                    num_blocks=len(blocks),
                    text_extraction_method=method,
                    text_quality_score=page.text_quality_score,
                    ocr_routed=needs_full_ocr,
                )
            )

        if opts.merge_cross_page and len(pages_blocks) > 1:
            pages_blocks = _merge_cross_page_blocks(pages_blocks)

        keep_hdr = bool(opts.additional_config.get("keep_pageheader_in_output", False))
        keep_ftr = bool(opts.additional_config.get("keep_pagefooter_in_output", False))

        # Assemble chunks, JSON hierarchy, HTML, and Markdown
        all_chunks: list[dict[str, Any]] = []
        json_pages: list[dict[str, Any]] = []
        page_info: dict[str, PageGeometry] = {}
        md_pages: list[str] = []
        html_pages: list[str] = []

        for page, blocks in zip(pages, pages_blocks):
            p_bbox = [0.0, 0.0, float(page.width), float(page.height)]
            p_poly = [[0.0, 0.0], [float(page.width), 0.0], [float(page.width), float(page.height)], [0.0, float(page.height)]]
            page_info[str(page.page_index)] = PageGeometry(bbox=p_bbox, polygon=p_poly)

            page_md_parts: list[str] = []
            page_html_parts: list[str] = []
            serialized_blocks: list[dict[str, Any]] = []

            for blk in blocks:
                blk_dict = blk.model_dump(exclude={"children"})
                if opts.include_markdown_in_chunks:
                    blk_dict["markdown"] = _block_to_markdown(blk, token_efficient=opts.token_efficient_markdown)
                serialized_blocks.append(blk_dict)
                all_chunks.append(blk_dict)

                if blk.block_type == "PageHeader" and not keep_hdr:
                    continue
                if blk.block_type == "PageFooter" and not keep_ftr:
                    continue

                page_md_parts.append(_block_to_markdown(blk, token_efficient=opts.token_efficient_markdown))

                b_html = _inline_word_bboxes_html(blk) if emit_word_bboxes else blk.html
                if opts.add_block_ids:
                    b_html = self._inject_block_id_attr(b_html, blk.id)
                page_html_parts.append(b_html)

            page_md = "\n\n".join(p for p in page_md_parts if p)
            page_html = ("".join if opts.disable_html_prettify else "\n  ".join)(page_html_parts)
            md_pages.append(page_md)
            html_pages.append(page_html)

            json_pages.append(
                {
                    "id": f"/page/{page.page_index}/Page/0",
                    "block_type": "Page",
                    "html": page_html,
                    "bbox": p_bbox,
                    "polygon": p_poly,
                    "children": serialized_blocks,
                    "section_hierarchy": {},
                }
            )

        if opts.paginate:
            full_md = "\n\n".join(
                f"{pages[i].page_index}\n{'-' * 48}\n\n{part}" if i > 0 else part
                for i, part in enumerate(md_pages)
            )
            full_html_body = "\n".join(
                f'<hr data-page="{pages[i].page_index}"/>\n{part}' if i > 0 else part
                for i, part in enumerate(html_pages)
            )
        else:
            full_md = "\n\n".join(p for p in md_pages if p)
            full_html_body = "\n".join(p for p in html_pages if p)

        full_html = (
            "<!DOCTYPE html><html><head><meta charset=\"utf-8\"/></head><body>"
            + full_html_body
            + "</body></html>"
        )
        if not opts.disable_html_prettify:
            full_html = (
                "<!DOCTYPE html>\n<html>\n <head>\n  <meta charset=\"utf-8\"/>\n </head>\n <body>\n  "
                + full_html_body
                + "\n </body>\n</html>\n"
            )

        requested_formats = {f.strip().lower() for f in opts.output_format.split(",") if f.strip()}
        if not requested_formats:
            requested_formats = {"markdown"}

        meta_dict = {
            "page_stats": [ps.model_dump() for ps in page_stats],
            "failed_pages": failed_pages,
            "mode": opts.mode,
            "backend": self.vlm.active_provider_name(),
            "local_inference_config": self.vlm.configured_backend_info(),
            "table_fallbacks": table_fallbacks,
            "ocr_routed_pages": ocr_pages,
        }
        chunks_payload = {
            "blocks": all_chunks,
            "page_info": {k: v.model_dump() for k, v in page_info.items()},
            "metadata": meta_dict,
        }
        json_payload = {
            "children": json_pages,
            "metadata": meta_dict,
        }

        # Parse quality score (0.0 - 5.0)
        avg_quality = sum(p.text_quality_score for p in pages) / max(1, len(pages))
        parse_quality_score = round(min(5.0, max(0.0, avg_quality * 5.0)), 2)

        checkpoint_id: str | None = None
        if opts.save_checkpoint and profile.supports_checkpoint:
            checkpoint_id = self._save_checkpoint(
                file_path=Path(file_path),
                opts=opts,
                chunks_payload=chunks_payload,
                json_payload=json_payload,
                markdown=full_md,
                html=full_html,
                page_count=len(pages),
                parse_quality_score=parse_quality_score,
                pages_blocks=pages_blocks,
            )

        elapsed = round(time.perf_counter() - t0, 4)
        page_count = len(pages)
        cost_cents = round((profile.rate_per_1k_cents / 1000.0) * max(1, page_count), 4)
        if emit_word_bboxes or include_table_cells or include_list_items:
            cost_cents = round(cost_cents + (200.0 / 1000.0) * max(1, page_count), 4)

        resp = MarkerFinalResponse(
            progress_percent=100,
            status="complete",
            output_format=opts.output_format,
            markdown=full_md if "markdown" in requested_formats else None,
            html=full_html if "html" in requested_formats else None,
            json_data=json_payload if "json" in requested_formats else None,
            chunks=chunks_payload if "chunks" in requested_formats else None,
            images={},
            metadata=meta_dict,
            success=True,
            error="",
            parse_quality_score=parse_quality_score,
            page_count=page_count,
            total_cost=cost_cents,
            cost_breakdown={"final_cost_cents": cost_cents},
            runtime=elapsed,
            checkpoint_id=checkpoint_id,
            versions={"datalab_inspire_ocr": "0.1.0", "mode": opts.mode},
        )
        # Keep full internal blocks attached to runtime helper via checkpoint or return payload
        self._last_blocks_by_page = pages_blocks
        return resp, page_map

    def _inject_block_id_attr(self, block_html: str, block_id: str) -> str:
        return re.sub(r"^<([a-zA-Z0-9]+)", rf'<\1 data-block-id="{html_lib.escape(block_id)}"', block_html, count=1)

    def _save_checkpoint(
        self,
        file_path: Path,
        opts: ConvertOptions,
        chunks_payload: dict[str, Any],
        json_payload: dict[str, Any],
        markdown: str,
        html: str,
        page_count: int,
        parse_quality_score: float,
        pages_blocks: list[list[ParsedBlock]],
    ) -> str:
        digest = hashlib.sha256(
            f"{file_path.resolve()}|{opts.mode}|{opts.page_range}|{time.time_ns()}".encode("utf-8")
        ).hexdigest()[:24]
        checkpoint_id = f"checkpoint_{digest}"
        # Store rich block words inside checkpoint so phrase citations keep word bboxes
        rich_blocks = [
            {
                **blk.model_dump(exclude={"children"}),
                "words": [w.model_dump() for w in blk.words],
                "plain_text": blk.plain_text,
            }
            for blk_list in pages_blocks
            for blk in blk_list
        ]
        payload = {
            "checkpoint_id": checkpoint_id,
            "source_file": str(file_path.resolve()),
            "mode": opts.mode,
            "page_count": page_count,
            "parse_quality_score": parse_quality_score,
            "markdown": markdown,
            "html": html,
            "json": json_payload,
            "chunks": chunks_payload,
            "rich_blocks": rich_blocks,
        }
        (self.settings.checkpoints_dir / f"{checkpoint_id}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        return checkpoint_id

    def load_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        """Load a previously saved conversion checkpoint from disk."""
        path = self.settings.checkpoints_dir / f"{checkpoint_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_id}")
        return json.loads(path.read_text(encoding="utf-8"))
