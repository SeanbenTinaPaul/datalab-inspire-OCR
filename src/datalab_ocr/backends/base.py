"""Abstract interfaces and intermediate structures for OCR/layout/VLM backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from datalab_ocr.schema import ParsedBlock, WordBox


@dataclass
class ExtractedPage:
    """Intermediate per-page representation combining rendered image and text-layer words."""

    page_index: int
    width: float
    height: float
    dpi: int
    image: Image.Image
    words: list[WordBox] = field(default_factory=list)
    raw_text: str = ""
    text_quality_score: float = 1.0
    is_scanned: bool = False
    is_blank: bool = False


class OCRBackend(ABC):
    """Abstract interface for VLM/OCR page or crop recognition."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this backend can execute inference."""

    @abstractmethod
    def ocr_page(self, image: Image.Image, page_index: int, exact_transcription: bool = False) -> list[ParsedBlock]:
        """Run full-page OCR and return canonical layout blocks."""

    @abstractmethod
    def rewrite_table_html(self, crop: Image.Image, current_html: str) -> str:
        """Refine or reconstruct a table crop into clean HTML <table>...</table>."""

    @abstractmethod
    def extract_structured(
        self,
        document_context: str,
        page_schema: dict[str, Any],
        page_images: list[Image.Image] | None = None,
        repair_feedback: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Extract structured JSON fields + citations + reasoning from document blocks."""

    @abstractmethod
    def verify_extraction(
        self,
        document_context: str,
        page_schema: dict[str, Any],
        extracted_payload: dict[str, Any],
        page_images: list[Image.Image] | None = None,
        check_completeness: bool = False,
    ) -> dict[str, Any]:
        """Independently verify extracted field values and citations against source."""
