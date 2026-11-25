"""Format routers for OCR outputs (MD/HTML/JSON), DOCX (Docling + fallback), and XLSX (OpenPyXL)."""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from bs4 import BeautifulSoup

from rag_correction_plug.schemas import IngestedFigure, ParsedDocument


class ScannedPDFNeedsOCRError(RuntimeError):
    """Raised when a PDF has no selectable embedded text layer and requires upstream GPU OCR."""

    def __init__(self, source_path: Path, page_count: int, extracted_chars: int) -> None:
        self.source_path = Path(source_path)
        self.page_count = page_count
        self.extracted_chars = extracted_chars
        super().__init__(
            f"Scanned/image-only PDF '{self.source_path.name}' ({page_count} page(s), "
            f"{extracted_chars} selectable chars). Run upstream datalab-inspire-OCR first to "
            f"produce .md/.html/.json before RAG ingestion (0-VRAM CPU mode never runs OCR)."
        )


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _make_doc_id(file_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", file_path.stem).strip("_") or "doc"
    short_hash = hashlib.sha256(str(file_path.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{stem}_{short_hash}"


def _html_to_mixed_markdown(raw_html: str) -> str:
    """Convert HTML string into Markdown headings/prose while keeping `<table>` and `<img ...>` semantic."""
    soup = BeautifulSoup(raw_html, "lxml")
    body = soup.body or soup
    out_blocks: list[str] = []

    for child in body.children:
        name = getattr(child, "name", None)
        if not name:
            txt = str(child).strip()
            if txt:
                out_blocks.append(txt)
            continue
        if name == "table":
            out_blocks.append(str(child))
        elif name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            lvl = int(name[1])
            out_blocks.append(f"{'#' * lvl} {child.get_text(' ', strip=True)}")
        elif name in ("ul", "ol"):
            items = [f"- {li.get_text(' ', strip=True)}" for li in child.find_all("li")]
            if items:
                out_blocks.append("\n".join(items))
        else:
            # Preserve inline tables or images inside containers
            if child.find("table"):
                out_blocks.append(_html_to_mixed_markdown(str(child)))
            else:
                txt = child.get_text(" ", strip=True)
                imgs = child.find_all("img")
                for img in imgs:
                    src = img.get("src", "")
                    alt = img.get("alt", "Figure")
                    if src:
                        out_blocks.append(f"![{alt}]({src})")
                if txt:
                    out_blocks.append(txt)
    return "\n\n".join(b for b in out_blocks if b.strip())


def parse_ocr_output(file_path: Path, figures_dir: Path | None = None) -> ParsedDocument:
    """Parse upstream OCR output (.md, .html, or datalab-inspire-OCR Marker/Pipeline .json)."""
    path = Path(file_path).resolve()
    sha = compute_file_sha256(path)
    doc_id = _make_doc_id(path)
    suffix = path.suffix.lower()
    raw_text = path.read_text(encoding="utf-8")
    figures: list[IngestedFigure] = []

    if suffix == ".md":
        return ParsedDocument(
            doc_id=doc_id,
            source_path=str(path),
            doc_type="ocr_md",
            file_sha256=sha,
            title=path.stem,
            raw_markdown_html=raw_text,
        )

    if suffix in (".html", ".htm"):
        mixed = _html_to_mixed_markdown(raw_text)
        return ParsedDocument(
            doc_id=doc_id,
            source_path=str(path),
            doc_type="ocr_html",
            file_sha256=sha,
            title=path.stem,
            raw_markdown_html=mixed,
        )

    # JSON output from datalab-inspire-OCR (MarkerFinalResponse / checkpoint / pipeline execution)
    data = json.loads(raw_text)
    payload = data
    if isinstance(data, dict) and "step_results" in data and isinstance(data["step_results"], list) and data["step_results"]:
        # Prefer step 0 (convert) or first step containing chunks/markdown
        payload = next((s for s in data["step_results"] if s.get("chunks") or s.get("markdown")), data["step_results"][0])

    blocks = (payload.get("chunks") or {}).get("blocks") or payload.get("rich_blocks") or []
    parts: list[str] = []
    if blocks:
        for blk in blocks:
            btype = blk.get("block_type", "Text")
            bhtml = blk.get("html") or ""
            bmd = blk.get("markdown")
            if btype == "Table" and "<table" in bhtml.lower():
                parts.append(bhtml.strip())
            elif bmd:
                parts.append(bmd.strip())
            elif bhtml:
                parts.append(_html_to_mixed_markdown(bhtml))
    elif payload.get("markdown"):
        parts.append(str(payload["markdown"]))
    elif payload.get("html"):
        parts.append(_html_to_mixed_markdown(str(payload["html"])))

    return ParsedDocument(
        doc_id=doc_id,
        source_path=str(path),
        doc_type="ocr_json",
        file_sha256=sha,
        title=path.stem,
        raw_markdown_html="\n\n".join(p for p in parts if p),
        figures=figures,
        metadata={"checkpoint_id": payload.get("checkpoint_id")},
    )


def _save_figure_bytes(
    image_bytes: bytes,
    ext: str,
    doc_id: str,
    fig_idx: int,
    figures_dir: Path,
    source_path: Path,
    sheet_or_section: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> IngestedFigure:
    figures_dir.mkdir(parents=True, exist_ok=True)
    clean_ext = ext.lstrip(".").lower() or "png"
    out_file = figures_dir / f"{doc_id}_fig_{fig_idx:03d}.{clean_ext}"
    out_file.write_bytes(image_bytes)
    return IngestedFigure(
        figure_id=f"{doc_id}::fig_{fig_idx:03d}",
        source_path=str(source_path),
        image_path=str(out_file.resolve()),
        sheet_or_section=sheet_or_section,
        metadata=extra_meta or {},
    )


def _docx_table_to_html(table: Any) -> str:
    """Render a python-docx Table to semantic HTML `<table>` preserving `colspan` and `rowspan`."""
    from docx.oxml.ns import qn

    n_rows = len(table.rows)
    if n_rows == 0:
        return ""

    # Track unique XML <w:tc> elements per logical cell to derive colspan/rowspan safely
    grid: list[list[Any]] = []
    for row in table.rows:
        grid.append([cell._tc for cell in row.cells])

    n_cols = max((len(r) for r in grid), default=0)
    visited: set[tuple[int, int]] = set()
    html_rows: list[str] = []

    for r in range(n_rows):
        row_cells_html: list[str] = []
        row_list = grid[r]
        for c in range(len(row_list)):
            if (r, c) in visited:
                continue
            tc = row_list[c]

            # Horizontal colspan via XML gridSpan or repeated identical _tc
            colspan = 1
            tcPr = tc.find(qn("w:tcPr"))
            if tcPr is not None:
                gs = tcPr.find(qn("w:gridSpan"))
                if gs is not None and gs.get(qn("w:val")):
                    try:
                        colspan = max(1, int(gs.get(qn("w:val"))))
                    except ValueError:
                        colspan = 1
            while c + colspan < len(row_list) and row_list[c + colspan] is tc:
                colspan += 1

            # Vertical rowspan via identical _tc in rows below
            rowspan = 1
            while r + rowspan < n_rows and c < len(grid[r + rowspan]) and grid[r + rowspan][c] is tc:
                rowspan += 1

            for rr in range(r, r + rowspan):
                for cc in range(c, min(c + colspan, len(grid[rr]))):
                    visited.add((rr, cc))

            text_val = html_lib.escape(table.rows[r].cells[c].text.strip())
            attrs = ""
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            tag = "th" if r == 0 else "td"
            row_cells_html.append(f"<{tag}{attrs}>{text_val}</{tag}>")

        if row_cells_html:
            html_rows.append("<tr>" + "".join(row_cells_html) + "</tr>")

    if not html_rows:
        return ""
    if len(html_rows) == 1:
        return f"<table><thead>{html_rows[0]}</thead><tbody></tbody></table>"
    return f"<table><thead>{html_rows[0]}</thead><tbody>{''.join(html_rows[1:])}</tbody></table>"


def _parse_docx_with_docling(path: Path, doc_id: str, sha: str, figures_dir: Path) -> ParsedDocument:
    """Convert DOCX via IBM Docling (`DocumentConverter`) preserving HTML tables and PictureItems."""
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import PictureItem, TableItem

    converter = DocumentConverter()
    doc = converter.convert(str(path)).document

    md_parts: list[str] = []
    figures: list[IngestedFigure] = []
    fig_idx = 0

    for item, _level in doc.iterate_items():
        if isinstance(item, TableItem):
            try:
                md_parts.append(item.export_to_html(doc))
            except Exception:
                md_parts.append(item.export_to_markdown(doc))
        elif isinstance(item, PictureItem):
            img = item.get_image(doc)
            if img is not None:
                import io

                buf = io.BytesIO()
                img.save(buf, format="PNG")
                fig = _save_figure_bytes(
                    buf.getvalue(),
                    "png",
                    doc_id,
                    fig_idx,
                    figures_dir,
                    path,
                    sheet_or_section="figure",
                )
                figures.append(fig)
                fig_idx += 1
                md_parts.append(f"![{fig.figure_id}]({fig.image_path})")
        else:
            txt = getattr(item, "text", None)
            if txt and txt.strip():
                md_parts.append(txt.strip())

    raw_md = "\n\n".join(md_parts) if md_parts else doc.export_to_markdown()
    return ParsedDocument(
        doc_id=doc_id,
        source_path=str(path),
        doc_type="docx",
        file_sha256=sha,
        title=path.stem,
        raw_markdown_html=raw_md,
        figures=figures,
        metadata={"parser": "docling"},
    )


def _parse_docx_with_python_docx(path: Path, doc_id: str, sha: str, figures_dir: Path) -> ParsedDocument:
    """Convert DOCX natively on CPU using `python-docx` preserving order, HTML tables, and images."""
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    parts: list[str] = []
    figures: list[IngestedFigure] = []
    fig_idx = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if style_name.startswith("heading"):
                m = re.search(r"(\d+)", style_name)
                lvl = min(6, max(1, int(m.group(1)))) if m else 2
                parts.append(f"{'#' * lvl} {txt}")
            elif style_name == "title":
                parts.append(f"# {txt}")
            else:
                parts.append(txt)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            tbl_html = _docx_table_to_html(tbl)
            if tbl_html:
                parts.append(tbl_html)

    # Extract embedded images from package relations (word/media/*)
    for rel in doc.part.rels.values():
        if "image" in (rel.reltype or ""):
            part = rel.target_part
            ext = Path(str(part.partname)).suffix or ".png"
            fig = _save_figure_bytes(
                part.blob,
                ext,
                doc_id,
                fig_idx,
                figures_dir,
                path,
                sheet_or_section="docx_media",
                extra_meta={"partname": str(part.partname)},
            )
            figures.append(fig)
            fig_idx += 1
            parts.append(f"![{fig.figure_id}]({fig.image_path})")

    return ParsedDocument(
        doc_id=doc_id,
        source_path=str(path),
        doc_type="docx",
        file_sha256=sha,
        title=path.stem,
        raw_markdown_html="\n\n".join(parts),
        figures=figures,
        metadata={"parser": "python-docx"},
    )


def parse_docx(file_path: Path, figures_dir: Path, *, prefer_docling: bool = True) -> ParsedDocument:
    """Parse `.docx` via Docling when available, or native CPU `python-docx` fallback."""
    path = Path(file_path).resolve()
    sha = compute_file_sha256(path)
    doc_id = _make_doc_id(path)

    if prefer_docling:
        try:
            import docling.document_converter  # noqa: F401

            return _parse_docx_with_docling(path, doc_id, sha, figures_dir)
        except ImportError:
            pass
    return _parse_docx_with_python_docx(path, doc_id, sha, figures_dir)


def _sheet_to_banners_and_html_table(ws: Any) -> tuple[list[str], str]:
    """Extract leading title banner rows above an Excel table and render semantic HTML `<table>`.

    Handles Thai government procurement sheets (e.g. DLD ตาราง 1-4) that place full-width merged
    title/announcement rows above multi-row vertically merged `<thead>` column headers.
    """
    max_row = ws.max_row or 0
    max_col = ws.max_column or 0
    if max_row == 0 or max_col == 0:
        return [], ""

    merge_top_left: dict[tuple[int, int], tuple[int, int]] = {}
    covered: set[tuple[int, int]] = set()
    for rng in ws.merged_cells.ranges:
        min_c, min_r, max_c, max_r = rng.bounds
        rowspan = max_r - min_r + 1
        colspan = max_c - min_c + 1
        merge_top_left[(min_r, min_c)] = (rowspan, colspan)
        for rr in range(min_r, max_r + 1):
            for cc in range(min_c, max_c + 1):
                if (rr, cc) != (min_r, min_c):
                    covered.add((rr, cc))

    def _row_nonempty_values(r: int) -> list[str]:
        vals: list[str] = []
        for c in range(1, max_col + 1):
            if (r, c) in covered:
                continue
            v = ws.cell(row=r, column=c).value
            if v is not None and str(v).strip() != "":
                vals.append(str(v).strip())
        return vals

    banners: list[str] = []
    first_populated_row: int | None = None
    first_multicolumn_row: int | None = None
    for r in range(1, max_row + 1):
        vals = _row_nonempty_values(r)
        if not vals:
            continue
        if first_populated_row is None:
            first_populated_row = r
        if len(vals) >= 2:
            first_multicolumn_row = r
            break

    if max_col >= 3 and first_multicolumn_row is not None:
        header_start_row = first_multicolumn_row
        for r in range(1, first_multicolumn_row):
            vals = _row_nonempty_values(r)
            if len(vals) == 1:
                banners.append(vals[0])
    elif first_populated_row is not None:
        header_start_row = first_populated_row
    else:
        return [], ""

    # Detect multi-row column headers spanned via vertical merges starting at header_start_row
    header_end_row = header_start_row
    for rng in ws.merged_cells.ranges:
        _min_c, min_r, _max_c, max_r = rng.bounds
        if min_r == header_start_row and max_r > header_start_row and (max_r - header_start_row) <= 3:
            header_end_row = max(header_end_row, max_r)

    head_rows: list[str] = []
    body_rows: list[str] = []
    for r in range(header_start_row, max_row + 1):
        row_cells: list[str] = []
        row_has_value = False
        is_header_row = r <= header_end_row
        tag = "th" if is_header_row else "td"
        for c in range(1, max_col + 1):
            if (r, c) in covered:
                continue
            val = ws.cell(row=r, column=c).value
            if val is not None and str(val).strip() != "":
                row_has_value = True
            txt = "" if val is None else html_lib.escape(str(val).strip())
            attrs = ""
            if (r, c) in merge_top_left:
                rs, cs = merge_top_left[(r, c)]
                if cs > 1:
                    attrs += f' colspan="{cs}"'
                if rs > 1:
                    attrs += f' rowspan="{rs}"'
            row_cells.append(f"<{tag}{attrs}>{txt}</{tag}>")

        # Keep row if any cell has text or spans merged cells
        if row_cells and (row_has_value or any((r, c) in merge_top_left for c in range(1, max_col + 1))):
            row_html = "<tr>" + "".join(row_cells) + "</tr>"
            if is_header_row:
                head_rows.append(row_html)
            else:
                body_rows.append(row_html)

    if not head_rows and not body_rows:
        return banners, ""
    if not head_rows:
        head_rows = [body_rows[0]]
        body_rows = body_rows[1:]
    return banners, f"<table><thead>{''.join(head_rows)}</thead><tbody>{''.join(body_rows)}</tbody></table>"


def _sheet_to_html_table(ws: Any) -> str:
    """Render an OpenPyXL worksheet to semantic HTML `<table>` preserving merged cells."""
    _banners, tbl_html = _sheet_to_banners_and_html_table(ws)
    return tbl_html


def parse_xlsx(file_path: Path, figures_dir: Path) -> ParsedDocument:
    """Parse multi-sheet `.xlsx` via `openpyxl`, preserving `rowspan`/`colspan` and images."""
    from openpyxl import load_workbook

    path = Path(file_path).resolve()
    sha = compute_file_sha256(path)
    doc_id = _make_doc_id(path)

    # IMPORTANT: Never open read_only=True so merged_cells.ranges and _images remain populated
    wb = load_workbook(str(path), data_only=True)
    parts: list[str] = [f"# {path.stem}"]
    figures: list[IngestedFigure] = []
    fig_idx = 0
    seen_image_digests: set[str] = set()

    for ws in wb.worksheets:
        parts.append(f"## Sheet: {ws.title}")
        banners, tbl_html = _sheet_to_banners_and_html_table(ws)
        for banner in banners:
            parts.append(f"### {banner}")
        if tbl_html:
            parts.append(tbl_html)

        for img in getattr(ws, "_images", []) or []:
            try:
                raw_bytes = img._data()
            except Exception:
                continue
            if not raw_bytes:
                continue
            seen_image_digests.add(hashlib.sha256(raw_bytes).hexdigest())
            ext = getattr(img, "format", "png") or "png"
            anchor = getattr(getattr(img, "anchor", None), "_from", None)
            meta = {
                "sheet": ws.title,
                "anchor_row": getattr(anchor, "row", None),
                "anchor_col": getattr(anchor, "col", None),
            }
            fig = _save_figure_bytes(
                raw_bytes,
                ext,
                doc_id,
                fig_idx,
                figures_dir,
                path,
                sheet_or_section=ws.title,
                extra_meta=meta,
            )
            figures.append(fig)
            fig_idx += 1
            parts.append(f"![{fig.figure_id}]({fig.image_path})")

    # Fallback check for xl/media/* images not attached via ws._images
    with ZipFile(path, "r") as zf:
        for member in sorted(zf.namelist()):
            if member.startswith("xl/media/") and not member.endswith("/"):
                raw_bytes = zf.read(member)
                digest = hashlib.sha256(raw_bytes).hexdigest()
                if digest in seen_image_digests:
                    continue
                seen_image_digests.add(digest)
                ext = Path(member).suffix or ".png"
                fig = _save_figure_bytes(
                    raw_bytes,
                    ext,
                    doc_id,
                    fig_idx,
                    figures_dir,
                    path,
                    sheet_or_section="xl/media",
                    extra_meta={"zip_member": member},
                )
                figures.append(fig)
                fig_idx += 1
                parts.append(f"![{fig.figure_id}]({fig.image_path})")

    return ParsedDocument(
        doc_id=doc_id,
        source_path=str(path),
        doc_type="xlsx",
        file_sha256=sha,
        title=path.stem,
        raw_markdown_html="\n\n".join(parts),
        figures=figures,
        metadata={"sheets": [ws.title for ws in wb.worksheets]},
    )


def _parse_pdf_with_docling(
    path: Path,
    doc_id: str,
    sha: str,
    page_count: int,
    extracted_chars: int,
) -> ParsedDocument:
    """Convert digital text PDF on CPU via IBM Docling with `do_ocr=False` (0 GB VRAM)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import TableItem

    pipe_opts = PdfPipelineOptions(do_ocr=False)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipe_opts)}
    )
    doc = converter.convert(str(path)).document

    md_parts: list[str] = []
    for item, _level in doc.iterate_items():
        if isinstance(item, TableItem):
            try:
                md_parts.append(item.export_to_html(doc))
            except Exception:
                md_parts.append(item.export_to_markdown(doc))
        else:
            txt = getattr(item, "text", None)
            if txt and txt.strip():
                md_parts.append(txt.strip())

    raw_md = "\n\n".join(md_parts) if md_parts else doc.export_to_markdown()
    return ParsedDocument(
        doc_id=doc_id,
        source_path=str(path),
        doc_type="pdf_text",
        file_sha256=sha,
        title=path.stem,
        raw_markdown_html=raw_md,
        metadata={
            "parser": "docling_no_ocr",
            "page_count": page_count,
            "extracted_chars": extracted_chars,
        },
    )


def parse_pdf(
    file_path: Path,
    figures_dir: Path,
    *,
    prefer_docling: bool = True,
    min_text_chars: int = 20,
) -> ParsedDocument:
    """Inspect a PDF on CPU (`0 GB VRAM`): extract text layer or raise `ScannedPDFNeedsOCRError`."""
    import pypdfium2

    del figures_dir
    path = Path(file_path).resolve()
    sha = compute_file_sha256(path)
    doc_id = _make_doc_id(path)

    page_texts: list[str] = []
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        page_count = len(pdf)
        for idx in range(page_count):
            page = pdf[idx]
            textpage = page.get_textpage()
            try:
                txt = (textpage.get_text_range() or "").strip()
            finally:
                textpage.close()
                page.close()
            page_texts.append(txt)
    finally:
        pdf.close()

    total_chars = sum(len(re.sub(r"\s+", "", t)) for t in page_texts)
    if total_chars < min_text_chars:
        raise ScannedPDFNeedsOCRError(path, page_count=page_count, extracted_chars=total_chars)

    if prefer_docling:
        try:
            import docling.document_converter  # noqa: F401

            return _parse_pdf_with_docling(path, doc_id, sha, page_count, total_chars)
        except ImportError:
            pass

    parts: list[str] = [f"# {path.stem}"]
    for idx, txt in enumerate(page_texts, start=1):
        if txt:
            parts.append(f"## Page {idx}\n\n{txt}")

    return ParsedDocument(
        doc_id=doc_id,
        source_path=str(path),
        doc_type="pdf_text",
        file_sha256=sha,
        title=path.stem,
        raw_markdown_html="\n\n".join(parts),
        metadata={
            "parser": "pypdfium2",
            "page_count": page_count,
            "extracted_chars": total_chars,
        },
    )


def parse_document(
    file_path: str | Path,
    figures_dir: Path,
    *,
    prefer_docling: bool = True,
) -> ParsedDocument:
    """Route OCR (.md/.html/.json), .docx, .xlsx, or digital .pdf files to the appropriate parser."""
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    ext = path.suffix.lower()
    if ext in (".md", ".html", ".htm", ".json"):
        return parse_ocr_output(path, figures_dir=figures_dir)
    if ext == ".docx":
        return parse_docx(path, figures_dir=figures_dir, prefer_docling=prefer_docling)
    if ext == ".xlsx":
        return parse_xlsx(path, figures_dir=figures_dir)
    if ext == ".pdf":
        return parse_pdf(path, figures_dir=figures_dir, prefer_docling=prefer_docling)
    raise ValueError(f"Unsupported document extension '{ext}' for '{path.name}'.")
