"""Multi-format document ingestion, normalization, table-safe chunking, and incremental indexing."""

from rag_correction_plug.ingest.chunker import TableSafeChunker, estimate_tokens
from rag_correction_plug.ingest.figure_captioner import FigureCaptioner
from rag_correction_plug.ingest.indexer import IncrementalLanceIndexer
from rag_correction_plug.ingest.normalizer import (
    THAI_TO_ARABIC_TRANS,
    ThaiChemTokenizer,
    build_dual_text_fields,
    detect_numeral_style,
    normalize_chem_thai_text,
)
from rag_correction_plug.ingest.parsers import (
    ScannedPDFNeedsOCRError,
    parse_document,
    parse_docx,
    parse_ocr_output,
    parse_pdf,
    parse_xlsx,
)

__all__ = [
    "FigureCaptioner",
    "IncrementalLanceIndexer",
    "ScannedPDFNeedsOCRError",
    "THAI_TO_ARABIC_TRANS",
    "TableSafeChunker",
    "ThaiChemTokenizer",
    "build_dual_text_fields",
    "detect_numeral_style",
    "estimate_tokens",
    "normalize_chem_thai_text",
    "parse_document",
    "parse_docx",
    "parse_ocr_output",
    "parse_pdf",
    "parse_xlsx",
]
