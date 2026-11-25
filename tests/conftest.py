"""Shared pytest fixtures generating synthetic digital, multi-page, garbled, and scanned PDFs."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from datalab_ocr.api.server import build_sample_invoice_pdf
from datalab_ocr.config import Settings


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    """Return Settings pointing cache/checkpoints/uploads to a temporary directory."""
    return Settings(cache_dir=tmp_path / ".cache")


@pytest.fixture
def invoice_pdf(tmp_path: Path) -> Path:
    """Create the synthetic Harbor & Pine sample invoice PDF."""
    return build_sample_invoice_pdf(tmp_path / "sample_invoice.pdf")


@pytest.fixture
def multipage_table_pdf(tmp_path: Path) -> Path:
    """Create a 2-page PDF with page headers/footers, two columns, and a table split across pages."""
    pdf_path = tmp_path / "multipage_table.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    w, h = letter

    # Page 0: header, 2-column intro, and top half of a table
    c.setFont("Helvetica", 8)
    c.drawString(50, h - 28, "Quarterly Audit Report")
    c.drawString(w - 90, 24, "Page 1 of 2")

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, h - 70, "Executive Summary")

    # Left column
    c.setFont("Helvetica", 10)
    c.drawString(50, h - 95, "Left column paragraph discusses")
    c.drawString(50, h - 110, "operational metrics for Q3.")

    # Right column
    c.drawString(320, h - 95, "Right column paragraph covers")
    c.drawString(320, h - 110, "regional water compliance.")

    # Table part 1
    y = h - 170
    c.setFont("Helvetica-Bold", 10)
    for cx, label in zip([50, 220, 340, 460], ["Region", "Metric", "Target", "Actual"]):
        c.drawString(cx, y, label)
    c.setFont("Helvetica", 10)
    for idx, row in enumerate([
        ("North Basin", "Turbidity", "1.0 NTU", "0.42 NTU"),
        ("South Basin", "Nitrate", "10.0 mg/L", "3.10 mg/L"),
    ]):
        ry = y - (idx + 1) * 20
        for cx, val in zip([50, 220, 340, 460], row):
            c.drawString(cx, ry, val)
    c.showPage()

    # Page 1: header, continuation table, mid-sentence paragraph test, footer
    c.setFont("Helvetica", 8)
    c.drawString(50, h - 28, "Quarterly Audit Report")
    c.drawString(w - 90, 24, "Page 2 of 2")

    y2 = h - 75
    c.setFont("Helvetica-Bold", 10)
    for cx, label in zip([50, 220, 340, 460], ["Region", "Metric", "Target", "Actual"]):
        c.drawString(cx, y2, label)
    c.setFont("Helvetica", 10)
    for idx, row in enumerate([
        ("East Ridge", "pH Level", "7.5 pH", "7.3 pH"),
        ("West Valley", "Conductivity", "500 uS", "380 uS"),
    ]):
        ry = y2 - (idx + 1) * 20
        for cx, val in zip([50, 220, 340, 460], row):
            c.drawString(cx, ry, val)

    c.drawString(50, h - 170, "All monitoring targets were satisfied across districts.")
    c.showPage()
    c.save()
    return pdf_path


@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    """Create a rasterized image-only PDF (zero embedded text layer)."""
    img = Image.new("RGB", (800, 1000), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 760, 120), outline="black", width=2)
    draw.text((60, 70), "SCANNED DOCUMENT - NO TEXT LAYER", fill="black")
    draw.text((60, 160), "Invoice no.: SCN-9901", fill="black")
    pdf_path = tmp_path / "scanned.pdf"
    img.save(pdf_path, format="PDF", resolution=150.0)
    return pdf_path


@pytest.fixture
def garbled_pdf(tmp_path: Path) -> Path:
    """Create a PDF whose text layer contains replacement characters / broken encoding."""
    pdf_path = tmp_path / "garbled.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(60, 700, "??? ??? ??? \ufffd\ufffd\ufffd broken cmap ???")
    c.showPage()
    c.save()
    return pdf_path
