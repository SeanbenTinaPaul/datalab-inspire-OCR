"""0-VRAM CPU PDF rendering (`pypdfium2`), Chandra/Typhoon image scaling, and Thai-safe block cropping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


@dataclass(frozen=True)
class RenderedPage:
    """Single PDF page rendered once on CPU for both Phase-1 OCR models."""

    page_num: int  # 1-based
    image_path: Path
    width: int
    height: int
    dpi: int


def parse_page_range(page_range: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page specification like '1', '1-5', or '1-3,7,9-12'."""
    if total_pages <= 0:
        return []
    if not page_range or not page_range.strip():
        return list(range(1, total_pages + 1))

    pages: set[int] = set()
    for part in page_range.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start_i = int(start_s.strip())
            end_i = int(end_s.strip())
            if start_i > end_i:
                start_i, end_i = end_i, start_i
            for p in range(max(1, start_i), min(total_pages, end_i) + 1):
                pages.add(p)
        else:
            p = int(token)
            if 1 <= p <= total_pages:
                pages.add(p)

    if not pages:
        raise ValueError(f"Page range {page_range!r} matched 0 pages (total_pages={total_pages}).")
    return sorted(pages)


def render_pdf_pages(
    pdf_path: str | Path,
    out_dir: str | Path,
    *,
    dpi: int = 240,
    page_range: str | None = None,
    reuse_existing: bool = False,
) -> list[RenderedPage]:
    """Render selected pages of `pdf_path` to RGB PNGs via CPU `pypdfium2` (0 VRAM)."""
    src = Path(pdf_path)
    if not src.exists():
        raise FileNotFoundError(f"PDF not found: {src}")

    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    scale = float(dpi) / 72.0

    rendered: list[RenderedPage] = []
    doc = pdfium.PdfDocument(str(src))
    try:
        total = len(doc)
        selected_pages = parse_page_range(page_range, total)
        for page_num in selected_pages:
            out_path = dest_dir / f"page_{page_num:04d}.png"
            if reuse_existing and out_path.exists():
                try:
                    with Image.open(out_path) as existing_img:
                        existing_img.verify()
                    with Image.open(out_path) as existing_img:
                        w, h = existing_img.size
                    rendered.append(
                        RenderedPage(
                            page_num=page_num,
                            image_path=out_path,
                            width=w,
                            height=h,
                            dpi=dpi,
                        )
                    )
                    continue
                except Exception:
                    pass
            page = doc[page_num - 1]
            bitmap = None
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil().convert("RGB")
                pil_img.save(out_path, format="PNG")
                rendered.append(
                    RenderedPage(
                        page_num=page_num,
                        image_path=out_path,
                        width=pil_img.width,
                        height=pil_img.height,
                        dpi=dpi,
                    )
                )
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()
    finally:
        doc.close()

    return rendered


def scale_to_fit_chandra(
    img: Image.Image,
    max_size: tuple[int, int] = (3072, 2048),
    min_size: tuple[int, int] = (1792, 28),
    grid_size: int = 28,
) -> Image.Image:
    """Scale image to Chandra-OCR-2's 28px-grid pixel budget while preserving aspect ratio."""
    width, height = img.size
    if width <= 0 or height <= 0:
        return img

    original_ar = width / height
    current_pixels = width * height
    max_pixels = max_size[0] * max_size[1]
    min_pixels = min_size[0] * min_size[1]

    scale = 1.0
    if current_pixels > max_pixels:
        scale = (max_pixels / current_pixels) ** 0.5
    elif current_pixels < min_pixels:
        scale = (min_pixels / current_pixels) ** 0.5

    w_blocks = max(1, round((width * scale) / grid_size))
    h_blocks = max(1, round(w_blocks * (height / width)))

    while (w_blocks * h_blocks * grid_size * grid_size) > max_pixels:
        if w_blocks == 1 and h_blocks == 1:
            break
        if w_blocks == 1:
            h_blocks -= 1
            continue
        if h_blocks == 1:
            w_blocks -= 1
            continue
        ar_w_loss = abs(((w_blocks - 1) / h_blocks) - original_ar)
        ar_h_loss = abs((w_blocks / (h_blocks - 1)) - original_ar)
        if ar_w_loss < ar_h_loss:
            w_blocks -= 1
        else:
            h_blocks -= 1

    new_width = w_blocks * grid_size
    new_height = h_blocks * grid_size
    if (new_width, new_height) == (width, height):
        return img
    return img.resize((new_width, new_height), resample=Image.Resampling.LANCZOS)


def upscale_min_long(
    img: Image.Image,
    min_long: int = 1600,
    max_pixels: int = 16_777_216,
) -> Image.Image:
    """Ensure long side >= `min_long` (Typhoon OCR V2 invariant) and pixels <= `max_pixels`."""
    width, height = img.size
    if width <= 0 or height <= 0:
        return img

    long_side = max(width, height)
    new_w, new_h = width, height
    if long_side < min_long:
        scale = min_long / long_side
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))

    if new_w * new_h > max_pixels:
        down = (max_pixels / (new_w * new_h)) ** 0.5
        new_w = max(1, int(new_w * down))
        new_h = max(1, int(new_h * down))

    if (new_w, new_h) == (width, height):
        return img
    return img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)


def crop_block_image(
    page_img: Image.Image,
    bbox_norm: list[int] | list[float],
    *,
    pad_px: int = 12,
    auto_expand_bottom_ratio: float = 0.0,
    bbox_scale: int = 1000,
) -> Image.Image:
    """Crop a 0..1000 normalized block with Thai-tone-safe padding, clamped to page bounds."""
    w, h = page_img.size
    if len(bbox_norm) != 4:
        return page_img.copy()

    nx0, ny0, nx1, ny1 = (float(v) for v in bbox_norm)
    x0 = int((nx0 / bbox_scale) * w)
    y0 = int((ny0 / bbox_scale) * h)
    x1 = int((nx1 / bbox_scale) * w)
    y1 = int((ny1 / bbox_scale) * h)

    if auto_expand_bottom_ratio > 0.0 and ny1 < 960:
        y1 += round(auto_expand_bottom_ratio * h)

    x0 = max(0, min(w - 1, x0 - pad_px))
    y0 = max(0, min(h - 1, y0 - pad_px))
    x1 = max(x0 + 1, min(w, x1 + pad_px))
    y1 = max(y0 + 1, min(h, y1 + pad_px))
    return page_img.crop((x0, y0, x1, y1))
