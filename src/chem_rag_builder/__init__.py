"""Chemical RAG corpus builder: external .env OCR ingestion, chemical mining, and dataset indexing."""

from __future__ import annotations

from chem_rag_builder.ocr_client import (
    AsyncRateLimiter,
    CheckpointRecord,
    GeminiOCRClient,
    OCRCheckpointStore,
    OCREnvConfig,
    OCRQuotaExhaustedError,
    OCRResult,
    OCRTransientError,
    clean_ocr_markdown,
    compute_sha256,
    extract_pdf_digital_text,
    is_valid_cas,
    load_ocr_env_config,
    markdown_to_marker_json,
    redact_secret,
    score_chemical_representation,
)

__all__ = [
    "AsyncRateLimiter",
    "CheckpointRecord",
    "GeminiOCRClient",
    "OCRCheckpointStore",
    "OCREnvConfig",
    "OCRQuotaExhaustedError",
    "OCRResult",
    "OCRTransientError",
    "clean_ocr_markdown",
    "compute_sha256",
    "extract_pdf_digital_text",
    "is_valid_cas",
    "load_ocr_env_config",
    "markdown_to_marker_json",
    "redact_secret",
    "score_chemical_representation",
]
