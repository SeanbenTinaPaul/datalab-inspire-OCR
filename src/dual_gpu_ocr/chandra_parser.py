"""Chandra-OCR-2 prompt, layout HTML parser, canonical 5-artifact formatter, and post-Phase-2 write-back."""

from __future__ import annotations

import hashlib
import html as html_lib
import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag
from PIL import Image
from pydantic import BaseModel, Field

from dual_gpu_ocr.config import OutputFormatConfig
from dual_gpu_ocr.pdf_render import crop_block_image

ALLOWED_TAGS = [
    "math", "br", "i", "b", "u", "del", "sup", "sub", "table", "tr", "td", "p", "th",
    "div", "pre", "h1", "h2", "h3", "h4", "h5", "ul", "ol", "li", "input", "a", "span",
    "img", "hr", "tbody", "small", "caption", "strong", "thead", "big", "code", "chem",
]

ALLOWED_ATTRIBUTES = [
    "class", "colspan", "rowspan", "display", "checked", "type", "border", "value",
    "style", "href", "alt", "align", "data-bbox", "data-label",
]

_PROMPT_ENDING = f"""
Only use these tags {ALLOWED_TAGS}, and these attributes {ALLOWED_ATTRIBUTES}.

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural.
""".strip()

CHANDRA_OCR_LAYOUT_PROMPT = f"""
OCR this image to HTML, arranged as layout blocks.  Each layout block should be a div with the data-bbox attribute representing the bounding box of the block in x0 y0 x1 y1 format.  Bboxes are normalized 0-1000. The data-label attribute is the label for the block.

Use the following labels:
- Caption
- Footnote
- Equation-Block
- List-Group
- Page-Header
- Page-Footer
- Image
- Section-Header
- Table
- Text
- Complex-Block
- Code-Block
- Form
- Table-Of-Contents
- Figure
- Chemical-Block
- Diagram
- Bibliography
- Blank-Page

{_PROMPT_ENDING}
""".strip()

CANONICAL_LABELS: dict[str, str] = {
    lbl.lower(): lbl
    for lbl in (
        "Caption",
        "Footnote",
        "Equation-Block",
        "List-Group",
        "Page-Header",
        "Page-Footer",
        "Image",
        "Section-Header",
        "Table",
        "Text",
        "Complex-Block",
        "Code-Block",
        "Form",
        "Table-Of-Contents",
        "Figure",
        "Chemical-Block",
        "Diagram",
        "Bibliography",
        "Blank-Page",
        "Picture",
        "Chart",
    )
}

VISUAL_LABELS = frozenset({"Image", "Figure", "Chemical-Block", "Diagram", "Picture", "Chart"})
HEADER_FOOTER_LABELS = frozenset({"Page-Header", "Page-Footer"})

_DANGEROUS_CONTAINER_RE = re.compile(
    r"<\s*(script|style|iframe|object|embed|applet)\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>",
    re.IGNORECASE,
)
_DANGEROUS_TAGS_RE = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed|applet|meta|link|base|form|style)\b[^>]*>",
    re.IGNORECASE,
)
_EVENT_ATTR_RE = re.compile(r"""\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE)
_JS_URL_RE = re.compile(
    r"""(href|src)\s*=\s*(['"]?)\s*(?:(?:javascript|vbscript)\s*:|data\s*:\s*text/html\b)[^'">\s]*\2""",
    re.IGNORECASE,
)


class ChandraBlock(BaseModel):
    """Single layout block parsed from Chandra-OCR-2 `ocr_layout` HTML."""

    block_idx: int
    block_id: str
    category: str
    bbox_norm: list[int]
    bbox_px: list[int]
    html: str
    text: str
    min_prob: float | None = None
    mean_prob: float | None = None
    min_logprob: float | None = None
    raw_html: str | None = Field(default=None, exclude=True)
    raw_text: str | None = Field(default=None, exclude=True)


def sanitize_html(text: str) -> str:
    """Strip unsafe tags, event handler attributes, and script/data URLs."""
    if not text:
        return ""
    cleaned = _DANGEROUS_CONTAINER_RE.sub("", text)
    cleaned = _DANGEROUS_TAGS_RE.sub("", cleaned)
    cleaned = _EVENT_ATTR_RE.sub("", cleaned)
    cleaned = _JS_URL_RE.sub(r'\1="#"', cleaned)
    return cleaned


def _parse_bbox_norm(raw_bbox: str | None, bbox_scale: int = 1000) -> list[int]:
    if not raw_bbox or not isinstance(raw_bbox, str):
        return [0, 0, bbox_scale, bbox_scale]
    nums = re.findall(r"-?\d+(?:\.\d+)?", raw_bbox)
    if len(nums) != 4:
        return [0, 0, bbox_scale, bbox_scale]
    vals = [float(n) for n in nums]
    x0 = max(0, min(bbox_scale, int(round(vals[0]))))
    y0 = max(0, min(bbox_scale, int(round(vals[1]))))
    x1 = max(x0, min(bbox_scale, int(round(vals[2]))))
    y1 = max(y0, min(bbox_scale, int(round(vals[3]))))
    return [x0, y0, x1, y1]


def _extract_block_plain_text(inner_html: str) -> str:
    if not inner_html:
        return ""
    if "<" not in inner_html:
        return re.sub(r"\s+", " ", html_lib.unescape(inner_html)).strip()
    soup = BeautifulSoup(inner_html, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for p_tag in soup.find_all(["p", "li", "tr", "h1", "h2", "h3", "h4", "h5"]):
        p_tag.append("\n")
    txt = soup.get_text(" ", strip=False)
    lines = [re.sub(r"[^\S\r\n]+", " ", ln).strip() for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _normalize_category(raw_label: str | None) -> str:
    if not raw_label:
        return "Text"
    key = raw_label.strip().lower()
    return CANONICAL_LABELS.get(key, raw_label.strip())


def parse_chandra_layout_html(
    raw_html: str,
    *,
    page_num: int,
    page_width: int,
    page_height: int,
    bbox_scale: int = 1000,
) -> list[ChandraBlock]:
    """Parse Chandra `ocr_layout` HTML into structured `ChandraBlock` records."""
    cleaned = sanitize_html(raw_html or "").strip()
    if not cleaned:
        return []

    # Strip ```html fences if a VLM accidentally wraps the layout HTML
    fence = re.search(r"```(?:html)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    soup = BeautifulSoup(cleaned, "html.parser")
    container: Tag | BeautifulSoup = soup
    if soup.body is not None:
        container = soup.body

    top_divs = [
        el
        for el in container.find_all("div", recursive=False)
        if isinstance(el, Tag)
    ]

    page_idx = max(0, page_num - 1)
    w_scale = page_width / float(bbox_scale)
    h_scale = page_height / float(bbox_scale)

    blocks: list[ChandraBlock] = []
    if not top_divs:
        # Fallback if model emitted HTML/text without top-level div blocks
        txt = _extract_block_plain_text(cleaned)
        if not txt:
            return []
        blocks.append(
            ChandraBlock(
                block_idx=0,
                block_id=f"/page/{page_idx}/Text/0",
                category="Text",
                bbox_norm=[0, 0, bbox_scale, bbox_scale],
                bbox_px=[0, 0, page_width, page_height],
                html=cleaned,
                text=txt,
                raw_html=cleaned,
                raw_text=txt,
            )
        )
        return blocks

    for idx, div in enumerate(top_divs):
        category = _normalize_category(div.get("data-label"))
        bbox_norm = _parse_bbox_norm(div.get("data-bbox"), bbox_scale=bbox_scale)
        x0_px = max(0, min(page_width, int(round(bbox_norm[0] * w_scale))))
        y0_px = max(0, min(page_height, int(round(bbox_norm[1] * h_scale))))
        x1_px = max(x0_px, min(page_width, int(round(bbox_norm[2] * w_scale))))
        y1_px = max(y0_px, min(page_height, int(round(bbox_norm[3] * h_scale))))

        # Remove nested data-bbox attributes per Chandra output contract
        inner_soup = BeautifulSoup(div.decode_contents(), "html.parser")
        for nested in inner_soup.find_all(attrs={"data-bbox": True}):
            del nested["data-bbox"]

        # Strip hallucinated src-less img tags in non-visual blocks
        if category not in VISUAL_LABELS:
            for img_tag in inner_soup.find_all("img"):
                if not img_tag.get("src"):
                    img_tag.decompose()

        inner_html = str(inner_soup).strip()
        if category in VISUAL_LABELS and not _extract_block_plain_text(inner_html):
            img_tag = inner_soup.find("img")
            alt_text = str(img_tag.get("alt") or "").strip() if img_tag else ""
            plain_text = alt_text
        else:
            plain_text = _extract_block_plain_text(inner_html)

        blocks.append(
            ChandraBlock(
                block_idx=idx,
                block_id=f"/page/{page_idx}/{category}/{idx}",
                category=category,
                bbox_norm=bbox_norm,
                bbox_px=[x0_px, y0_px, x1_px, y1_px],
                html=inner_html,
                text=plain_text,
                raw_html=inner_html,
                raw_text=plain_text,
            )
        )

    return blocks


def _sanitize_mug_prose(text: str) -> str:
    return re.sub(r"\\mug\b", "µg", text)


def _sanitize_mug_equation(text: str) -> str:
    return re.sub(r"\\mug\b", r"\\mu\\text{g}", text)


def _html_fragment_to_markdown(inner_html: str, *, sanitize_mug: bool = True) -> str:
    """Convert non-table Chandra HTML block content cleanly to Markdown."""
    if not inner_html:
        return ""
    soup = BeautifulSoup(inner_html, "html.parser")

    for math_el in soup.find_all("math"):
        expr = math_el.get_text("", strip=True)
        if sanitize_mug:
            expr = _sanitize_mug_equation(expr)
        is_block = str(math_el.get("display", "")).lower() == "block"
        rep = f"\n$$\n{expr}\n$$\n" if is_block else f" ${expr}$ "
        math_el.replace_with(NavigableString(rep))

    for inp in soup.find_all("input"):
        itype = str(inp.get("type") or "").lower()
        if itype in ("checkbox", "radio"):
            checked = inp.has_attr("checked")
            inp.replace_with(NavigableString("[x] " if checked else "[ ] "))

    for br in soup.find_all("br"):
        br.replace_with(NavigableString("\n"))

    # Handle lists nicely
    for list_el in soup.find_all(["ul", "ol"]):
        ordered = list_el.name == "ol"
        lines: list[str] = []
        for i, li in enumerate(list_el.find_all("li", recursive=False), start=1):
            prefix = f"{i}. " if ordered else "- "
            li_txt = re.sub(r"\s+", " ", li.get_text(" ", strip=True)).strip()
            if li_txt:
                lines.append(f"{prefix}{li_txt}")
        list_el.replace_with(NavigableString("\n" + "\n".join(lines) + "\n"))

    for h_tag in soup.find_all(["h1", "h2", "h3", "h4", "h5"]):
        level = int(h_tag.name[1])
        h_txt = re.sub(r"\s+", " ", h_tag.get_text(" ", strip=True)).strip()
        h_tag.replace_with(NavigableString(f"\n{'#' * level} {h_txt}\n"))

    for p_tag in soup.find_all("p"):
        p_txt = p_tag.get_text("", strip=False).strip()
        p_tag.replace_with(NavigableString(f"\n{p_txt}\n"))

    txt = soup.get_text("", strip=False)
    lines = [re.sub(r"[^\S\r\n]+", " ", ln).strip() for ln in txt.splitlines()]
    joined = "\n".join(ln for ln in lines if ln).strip()
    if sanitize_mug:
        joined = _sanitize_mug_prose(joined)
    return joined


def _extract_visual_alt_and_caption(
    block: ChandraBlock,
    adjacent_caption: str = "",
) -> tuple[str, str]:
    soup = BeautifulSoup(block.html or "", "html.parser")
    img_tag = soup.find("img")
    alt = str(img_tag.get("alt") or "").strip() if img_tag else ""
    inner_txt = _extract_block_plain_text(block.html)
    caption = adjacent_caption.strip() or alt or inner_txt or block.category
    alt_out = alt or caption
    return alt_out, caption


def _render_block_markdown(
    block: ChandraBlock,
    *,
    sanitize_mug: bool = True,
) -> str:
    cat = block.category
    if cat == "Blank-Page":
        return ""
    if cat == "Section-Header":
        hdr = _html_fragment_to_markdown(block.html, sanitize_mug=sanitize_mug) or block.text.strip()
        hdr = re.sub(r"^#+\s*", "", hdr).strip()
        return f"## {hdr}" if hdr else ""
    if cat == "Table":
        soup = BeautifulSoup(sanitize_html(block.html), "html.parser")
        tbl = soup.find("table")
        table_html = str(tbl) if tbl else sanitize_html(block.html).strip()
        if sanitize_mug:
            table_html = _sanitize_mug_prose(table_html)
        return table_html
    if cat == "Equation-Block":
        soup = BeautifulSoup(block.html or "", "html.parser")
        expr = soup.get_text(" ", strip=True) or block.text.strip()
        if sanitize_mug:
            expr = _sanitize_mug_equation(expr)
        return f"$$\n{expr}\n$$" if expr else ""
    if cat == "Caption":
        cap = _html_fragment_to_markdown(block.html, sanitize_mug=sanitize_mug) or block.text.strip()
        return f"**{cap}**" if cap else ""
    if cat in VISUAL_LABELS:
        alt_text, _ = _extract_visual_alt_and_caption(block)
        bbox_str = " ".join(str(v) for v in block.bbox_norm)
        alt_esc = html_lib.escape(alt_text, quote=True)
        return f'<div data-bbox="{bbox_str}" data-label="{cat}"><img alt="{alt_esc}"/></div>'
    return _html_fragment_to_markdown(block.html, sanitize_mug=sanitize_mug) or (
        _sanitize_mug_prose(block.text) if sanitize_mug else block.text
    )


def render_page_markdown(
    blocks: list[ChandraBlock],
    *,
    keep_header_footer: bool = False,
    sanitize_mug: bool = True,
) -> str:
    """Render a page's Chandra blocks into canonical `{doc_stem}.md` body text."""
    parts: list[str] = []
    for blk in blocks:
        if blk.category == "Blank-Page":
            continue
        if not keep_header_footer and blk.category in HEADER_FOOTER_LABELS:
            continue
        rendered = _render_block_markdown(blk, sanitize_mug=sanitize_mug).strip()
        if rendered:
            parts.append(rendered)
    return "\n\n".join(parts)


def render_page_html(
    blocks: list[ChandraBlock],
    *,
    keep_header_footer: bool = False,
) -> str:
    """Render a page's Chandra blocks into canonical 0..1000 `<div data-bbox data-label>` HTML."""
    divs: list[str] = []
    for blk in blocks:
        if blk.category == "Blank-Page":
            continue
        if not keep_header_footer and blk.category in HEADER_FOOTER_LABELS:
            continue
        bbox_str = " ".join(str(v) for v in blk.bbox_norm)
        inner = sanitize_html(blk.html).strip()
        divs.append(f'<div data-bbox="{bbox_str}" data-label="{blk.category}">{inner}</div>')
    return "\n".join(divs)


def _slugify_caption(caption: str, max_len: int = 40) -> str:
    ascii_only = re.sub(r"[^a-zA-Z0-9]+", "_", caption).strip("_").lower()
    if len(ascii_only) >= 3:
        return ascii_only[:max_len].strip("_")
    # Thai-only captions get a deterministic short hash slug
    if caption.strip():
        digest = hashlib.sha1(caption.strip().encode("utf-8")).hexdigest()[:8]
        return f"fig_{digest}"
    return ""


def _render_figure_html(crop_rel: str, alt: str, caption: str) -> str:
    alt_esc = html_lib.escape(alt, quote=True)
    cap_esc = html_lib.escape(caption)
    return (
        f'<figure><img src="{crop_rel}" alt="{alt_esc}" style="max-width: 100%;" />'
        f"<figcaption><b>{cap_esc}</b></figcaption></figure>"
    )


def render_page_with_crops_markdown(
    blocks: list[ChandraBlock],
    *,
    page_num: int,
    page_image: Image.Image,
    doc_stem: str,
    crops_dir: Path,
    cfg: OutputFormatConfig,
) -> tuple[str, list[Path]]:
    """Render a page for `{doc_stem}_with_crops.md` and save visual block PNG crops."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    rules = cfg.markdown_html_rules
    vc = cfg.visual_cropping
    saved_crops: list[Path] = []
    used_names: set[str] = set()

    # Pre-filter active blocks
    active = [
        blk
        for blk in blocks
        if blk.category != "Blank-Page"
        and (rules.keep_header_footer or blk.category not in HEADER_FOOTER_LABELS)
    ]

    segments: list[tuple[str, Any]] = []  # ("md", str) | ("figure", (y0_norm, html_str))
    crop_counter = 0

    for idx, blk in enumerate(active):
        if vc.enabled and blk.category in set(vc.visual_labels):
            crop_counter += 1
            adj_cap = ""
            if idx + 1 < len(active) and active[idx + 1].category == "Caption":
                adj_cap = active[idx + 1].text.strip()
            elif idx - 1 >= 0 and active[idx - 1].category == "Caption":
                adj_cap = active[idx - 1].text.strip()

            alt_text, caption_text = _extract_visual_alt_and_caption(blk, adj_cap)
            slug = _slugify_caption(caption_text)
            if slug:
                base_name = f"{doc_stem}_p{page_num:02d}_{slug}.png"
            else:
                lbl_slug = re.sub(r"[^a-zA-Z0-9]+", "_", blk.category).strip("_").lower()
                base_name = f"{doc_stem}_p{page_num:02d}_crop{crop_counter:02d}_{lbl_slug}.png"

            if base_name in used_names:
                stem_part = base_name[:-4]
                base_name = f"{stem_part}_{crop_counter:02d}.png"
            used_names.add(base_name)

            expand_ratio = vc.figure_auto_expand_bottom_ratio if blk.category == "Figure" else 0.0
            cropped = crop_block_image(
                page_image,
                blk.bbox_norm,
                pad_px=vc.visual_pad_px,
                auto_expand_bottom_ratio=expand_ratio,
                bbox_scale=rules.bbox_scale,
            )
            out_path = crops_dir / base_name
            cropped.save(out_path, format="PNG")
            saved_crops.append(out_path)

            fig_html = _render_figure_html(f"crops/{base_name}", alt_text, caption_text)
            segments.append(("figure", (blk.bbox_norm[1], fig_html)))
        else:
            md_piece = _render_block_markdown(blk, sanitize_mug=rules.sanitize_latex_mug).strip()
            if md_piece:
                segments.append(("md", md_piece))

    # Arrange contiguous side-by-side figure pairs into 2-col borderless HTML tables
    rendered_parts: list[str] = []
    i = 0
    while i < len(segments):
        kind, val = segments[i]
        if (
            vc.side_by_side_grid
            and kind == "figure"
            and i + 1 < len(segments)
            and segments[i + 1][0] == "figure"
            and abs(val[0] - segments[i + 1][1][0]) <= vc.side_by_side_y_tolerance_norm
        ):
            fig_a = val[1]
            fig_b = segments[i + 1][1][1]
            grid_html = (
                '<table style="width: 100%; border-collapse: collapse; border: none;">'
                "<tr>"
                f'<td style="width: 50%; vertical-align: top; border: none;">{fig_a}</td>'
                f'<td style="width: 50%; vertical-align: top; border: none;">{fig_b}</td>'
                "</tr></table>"
            )
            rendered_parts.append(grid_html)
            i += 2
        elif kind == "figure":
            rendered_parts.append(val[1])
            i += 1
        else:
            rendered_parts.append(val)
            i += 1

    return "\n\n".join(rendered_parts), saved_crops


def is_blank_page(blocks: list[ChandraBlock]) -> bool:
    """Return True if a page contains no meaningful content or only Blank-Page blocks."""
    non_blank = [b for b in blocks if b.category != "Blank-Page"]
    return len(non_blank) == 0


def assemble_document_markdown(
    page_bodies: list[tuple[int, str, bool]],
    cfg: OutputFormatConfig,
) -> str:
    """Join per-page Markdown strings with `<!-- page N -->` and `---` separators."""
    rules = cfg.markdown_html_rules
    active_pages = [
        (pnum, body)
        for pnum, body, blank in page_bodies
        if not (rules.omit_blank_pages and blank)
    ]
    if not active_pages:
        return ""

    chunks: list[str] = []
    for idx, (pnum, body) in enumerate(active_pages):
        marker = rules.page_marker.format(page_num=pnum)
        block = f"{marker}\n{body}".rstrip()
        if idx == 0:
            chunks.append(block)
        else:
            chunks.append(f"{rules.markdown_page_separator}{block}")
    return "".join(chunks) + "\n"


def assemble_document_html(
    page_bodies: list[tuple[int, str, bool]],
    cfg: OutputFormatConfig,
) -> str:
    """Join per-page Chandra `ocr_layout` HTML strings with `<!-- page N -->` markers."""
    rules = cfg.markdown_html_rules
    active_pages = [
        (pnum, body)
        for pnum, body, blank in page_bodies
        if not (rules.omit_blank_pages and blank)
    ]
    if not active_pages:
        return ""
    parts = [f"{rules.page_marker.format(page_num=pnum)}\n{body}".rstrip() for pnum, body in active_pages]
    return "\n\n".join(parts) + "\n"


def apply_repairs_to_blocks(
    blocks: list[ChandraBlock],
    accepted_repairs: dict[str, str],
) -> int:
    """Patch repaired Phase-2 text/HTML back into `ChandraBlock` objects for final write-back."""
    patched = 0
    for blk in blocks:
        if blk.block_id not in accepted_repairs:
            continue
        repaired = accepted_repairs[blk.block_id].strip()
        if not repaired:
            continue
        if blk.raw_html is None:
            blk.raw_html = blk.html
        if blk.raw_text is None:
            blk.raw_text = blk.text

        if blk.category == "Table":
            if "<table" in repaired.lower():
                blk.html = sanitize_html(repaired)
                blk.text = _extract_block_plain_text(blk.html)
            else:
                blk.text = repaired
        else:
            if "<" in repaired and ">" in repaired:
                blk.html = sanitize_html(repaired)
                blk.text = _extract_block_plain_text(blk.html)
            else:
                escaped = html_lib.escape(repaired).replace("\n", "<br/>")
                blk.html = f"<p>{escaped}</p>"
                blk.text = repaired
        patched += 1
    return patched
