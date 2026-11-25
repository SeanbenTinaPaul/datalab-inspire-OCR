"""PDF and image ingestion, pypdfium2 word-box extraction, and text-layer quality judge."""

from __future__ import annotations

import ctypes
import re
from pathlib import Path
from typing import Sequence

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageStat

from datalab_ocr.backends.base import ExtractedPage
from datalab_ocr.schema import WordBox

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def parse_page_range(page_range: str | None, total_pages: int, max_pages: int | None = None) -> list[int]:
    """Parse 0-indexed page range string (e.g. '0,2-4') into sorted page indices."""
    if not page_range or not page_range.strip():
        indices = list(range(total_pages))
    else:
        selected: set[int] = set()
        for part in page_range.split(","):
            token = part.strip()
            if not token:
                continue
            if "-" in token:
                start_s, end_s = token.split("-", 1)
                start = max(0, int(start_s.strip()))
                end = min(total_pages - 1, int(end_s.strip()))
                if start <= end:
                    selected.update(range(start, end + 1))
            else:
                idx = int(token)
                if 0 <= idx < total_pages:
                    selected.add(idx)
        indices = sorted(selected)
    if max_pages is not None and max_pages > 0:
        indices = indices[:max_pages]
    return indices


def _page_has_ink(image: Image.Image) -> bool:
    """Detect whether a rendered page image contains non-background visual ink."""
    gray = image.convert("L")
    stat = ImageStat.Stat(gray)
    # Standard deviation > 2.5 or dark pixel extrema indicates visible content
    return stat.stddev[0] > 2.5 or stat.extrema[0][0] < 245


def judge_text_layer_quality(words: Sequence[WordBox], page_image: Image.Image, raw_text: str) -> float:
    """Score embedded text-layer integrity in [0.0, 1.0].

    Detects scanned pages (no text but visual ink), replacement/garbled glyphs,
    and severe character-overlap artifacts.
    """
    has_ink = _page_has_ink(page_image)
    if not words or not raw_text.strip():
        return 0.0 if has_ink else 1.0

    total_chars = sum(len(w.text) for w in words)
    if total_chars == 0:
        return 0.0 if has_ink else 1.0

    bad_chars = 0
    for w in words:
        for ch in w.text:
            code = ord(ch)
            if ch == "\ufffd" or code < 9 or (14 <= code < 32):
                bad_chars += 1
            elif 0xE000 <= code <= 0xF8FF:  # Private Use Area / broken glyph mapping
                bad_chars += 1

    bad_ratio = bad_chars / max(1, total_chars)
    # Check degenerate zero-area boxes
    zero_box_count = sum(1 for w in words if (w.bbox[2] - w.bbox[0]) <= 0.2 or (w.bbox[3] - w.bbox[1]) <= 0.2)
    zero_box_ratio = zero_box_count / max(1, len(words))

    # Check excessive ? runs that often indicate missing ToUnicode CMap
    q_runs = len(re.findall(r"\?{3,}", raw_text))
    q_penalty = min(0.4, q_runs * 0.1)

    # Check Thai / complex script vowel displacement or lone combining marks
    lone_combining = len(re.findall(r"(?:^|\s)[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]", raw_text))
    combining_penalty = min(0.3, lone_combining * 0.05)

    score = 1.0 - (bad_ratio * 2.5) - (zero_box_ratio * 0.5) - q_penalty - combining_penalty
    return round(max(0.0, min(1.0, score)), 4)


def _get_char_font_attrs(textpage: pdfium.PdfTextPage, char_idx: int) -> tuple[float, bool, bool]:
    """Read font size and bold/italic attributes from PDFium textpage safely."""
    font_size = 10.0
    is_bold = False
    is_italic = False
    try:
        font_size = float(pdfium_c.FPDFText_GetFontSize(textpage.raw, char_idx)) or 10.0
        flags = ctypes.c_int(0)
        buf_size = pdfium_c.FPDFText_GetFontInfo(textpage.raw, char_idx, None, 0, ctypes.byref(flags))
        if buf_size > 0:
            buf = (ctypes.c_char * buf_size)()
            pdfium_c.FPDFText_GetFontInfo(textpage.raw, char_idx, buf, buf_size, ctypes.byref(flags))
            font_name = bytes(buf).decode("utf-8", errors="ignore").lower()
            is_bold = ("bold" in font_name) or ("black" in font_name) or ("heavy" in font_name) or bool(flags.value & 0x40000)
            is_italic = ("italic" in font_name) or ("oblique" in font_name) or bool(flags.value & 0x40)
    except Exception:
        pass
    return font_size, is_bold, is_italic


def _extract_pdf_page_words(page: pdfium.PdfPage, scale: float) -> tuple[list[WordBox], str]:
    """Extract word-level bounding boxes in top-left pixel coordinates from a PDF page."""
    bx0, by0, bx1, by1 = page.get_bbox()
    textpage = page.get_textpage()
    try:
        n_chars = textpage.count_chars()
        if n_chars <= 0:
            return [], ""

        words: list[WordBox] = []
        current_chars: list[str] = []
        cur_x0 = cur_y0 = float("inf")
        cur_x1 = cur_y1 = float("-inf")
        cur_bold = False
        cur_italic = False
        cur_font_sizes: list[float] = []
        char_cursor = 0

        def flush_word() -> None:
            nonlocal current_chars, cur_x0, cur_y0, cur_x1, cur_y1, cur_bold, cur_italic, cur_font_sizes, char_cursor
            if not current_chars:
                return
            text = "".join(current_chars)
            avg_size = sum(cur_font_sizes) / len(cur_font_sizes) if cur_font_sizes else 10.0
            if cur_x0 == float("inf"):
                cur_x0, cur_y0, cur_x1, cur_y1 = 0.0, 0.0, 0.0, 0.0
            start = char_cursor
            end = start + len(text)
            char_cursor = end + 1  # +1 for separating space in block text
            words.append(
                WordBox(
                    text=text,
                    bbox=[round(cur_x0, 1), round(cur_y0, 1), round(cur_x1, 1), round(cur_y1, 1)],
                    confidence=1.0,
                    char_start=start,
                    char_end=end,
                    is_bold=cur_bold,
                    is_italic=cur_italic,
                    font_size=round(avg_size, 1),
                )
            )
            current_chars = []
            cur_x0 = cur_y0 = float("inf")
            cur_x1 = cur_y1 = float("-inf")
            cur_bold = False
            cur_italic = False
            cur_font_sizes = []

        raw_chars: list[str] = []
        for idx in range(n_chars):
            ch = textpage.get_text_range(idx, 1, errors="replace")
            raw_chars.append(ch)
            if not ch or ch.isspace() or ch in ("\r", "\n"):
                flush_word()
                continue

            c_left, c_bottom, c_right, c_top = textpage.get_charbox(idx, loose=True)
            px0 = max(0.0, (c_left - bx0) * scale)
            py0 = max(0.0, (by1 - c_top) * scale)
            px1 = max(px0 + 0.5, (c_right - bx0) * scale)
            py1 = max(py0 + 0.5, (by1 - c_bottom) * scale)

            # Flush if there is a large horizontal jump or new line jump between characters
            if current_chars:
                prev_height = max(4.0, cur_y1 - cur_y0)
                if px0 - cur_x1 > prev_height * 0.65 or abs(py0 - cur_y0) > prev_height * 0.85:
                    flush_word()

            f_size, f_bold, f_italic = _get_char_font_attrs(textpage, idx)
            current_chars.append(ch)
            cur_x0 = min(cur_x0, px0)
            cur_y0 = min(cur_y0, py0)
            cur_x1 = max(cur_x1, px1)
            cur_y1 = max(cur_y1, py1)
            cur_bold = cur_bold or f_bold
            cur_italic = cur_italic or f_italic
            cur_font_sizes.append(f_size)

        flush_word()
        return words, "".join(raw_chars)
    finally:
        textpage.close()


def extract_document_pages(
    file_path: str | Path,
    dpi: int = 192,
    page_range: str | None = None,
    max_pages: int | None = None,
    strip_existing_ocr: bool = False,
) -> tuple[list[ExtractedPage], int]:
    """Load a PDF or image file and return rendered ExtractedPage objects + total page count."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        img = Image.open(path).convert("RGB")
        pages_idx = parse_page_range(page_range, 1, max_pages=max_pages)
        if not pages_idx:
            return [], 1
        page = ExtractedPage(
            page_index=0,
            width=float(img.width),
            height=float(img.height),
            dpi=dpi,
            image=img,
            words=[],
            raw_text="",
            text_quality_score=0.0 if _page_has_ink(img) else 1.0,
            is_scanned=True,
            is_blank=not _page_has_ink(img),
        )
        return [page], 1

    if suffix == ".pdf":
        pdf = pdfium.PdfDocument(path)
        try:
            total_pages = len(pdf)
            selected = parse_page_range(page_range, total_pages, max_pages=max_pages)
            scale = dpi / 72.0
            extracted: list[ExtractedPage] = []
            for p_idx in selected:
                pdf_page = pdf[p_idx]
                try:
                    bitmap = pdf_page.render(
                        scale=scale,
                        rotation=0,
                        force_bitmap_format=pdfium_c.FPDFBitmap_BGRA,
                        rev_byteorder=True,
                    )
                    pil_img = bitmap.to_pil().convert("RGB")
                    if strip_existing_ocr:
                        words, raw_text = [], ""
                    else:
                        words, raw_text = _extract_pdf_page_words(pdf_page, scale=scale)
                    quality = judge_text_layer_quality(words, pil_img, raw_text)
                    has_ink = _page_has_ink(pil_img)
                    extracted.append(
                        ExtractedPage(
                            page_index=p_idx,
                            width=float(pil_img.width),
                            height=float(pil_img.height),
                            dpi=dpi,
                            image=pil_img,
                            words=words,
                            raw_text=raw_text,
                            text_quality_score=quality,
                            is_scanned=(len(words) == 0 and has_ink),
                            is_blank=(len(words) == 0 and not has_ink),
                        )
                    )
                finally:
                    pdf_page.close()
            return extracted, total_pages
        finally:
            pdf.close()

    # Fallback for HTML/Markdown/Text documents: render onto synthetic white image canvas
    text_content = path.read_text(encoding="utf-8", errors="replace")
    img = Image.new("RGB", (1200, 1600), "white")
    words = _words_from_plain_text(text_content, width=1200.0)
    return [
        ExtractedPage(
            page_index=0,
            width=1200.0,
            height=1600.0,
            dpi=dpi,
            image=img,
            words=words,
            raw_text=text_content,
            text_quality_score=1.0,
            is_scanned=False,
            is_blank=not text_content.strip(),
        )
    ], 1


def _words_from_plain_text(text: str, width: float) -> list[WordBox]:
    """Synthesize deterministic WordBox coordinates from plain-text lines."""
    words: list[WordBox] = []
    y = 40.0
    for line in text.splitlines():
        x = 40.0
        for tok in line.split():
            w = max(12.0, len(tok) * 8.5)
            if x + w > width - 40.0:
                x = 40.0
                y += 22.0
            words.append(
                WordBox(
                    text=tok,
                    bbox=[round(x, 1), round(y, 1), round(x + w, 1), round(y + 16.0, 1)],
                    confidence=1.0,
                )
            )
            x += w + 8.0
        y += 24.0
    return words
