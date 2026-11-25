"""Pydantic schemas for ingestion, Dual-Engine retrieval, and constrained OCR correction."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_correction_plug.runtime import NumeralStyle


class IngestedFigure(BaseModel):
    """Extracted embedded image asset and optional offline VLM caption."""

    figure_id: str
    source_path: str
    image_path: str
    sheet_or_section: str = ""
    caption_text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    """Unified parsed output across OCR JSON/MD/HTML, DOCX, and XLSX sources."""

    doc_id: str
    source_path: str
    doc_type: Literal["ocr_md", "ocr_html", "ocr_json", "docx", "xlsx", "pdf_text"]
    file_sha256: str
    title: str
    raw_markdown_html: str
    figures: list[IngestedFigure] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """Table-safe chunk prepared for dual-index (Dense + BM25) LanceDB storage."""

    chunk_id: str
    doc_id: str
    source_path: str
    doc_type: str
    file_sha256: str
    chunk_index: int
    header_path: str = ""
    raw_content: str
    bm25_tokens: str
    numeral_style: NumeralStyle = "none"
    contains_table: bool = False
    image_paths: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexFileResult(BaseModel):
    """Incremental indexing status for a single ingested file."""

    source_path: str
    doc_id: str
    file_sha256: str
    status: Literal["inserted", "updated", "unchanged", "needs_ocr", "error"]
    chunks_written: int = 0
    figures_extracted: int = 0
    error: str | None = None


class EntityCandidate(BaseModel):
    """Canonical analytical chemistry / Thai regulatory entity match."""

    chem_id: str
    cas_no: str
    canonical_name: str
    iupac_name: str
    molecular_formula: str
    thai_standard_name: str
    allowed_units: str
    gov_standard_limit: str
    match_score: float = Field(ge=0.0, le=100.0)
    matched_via: str


class RetrievedChunk(BaseModel):
    """Reranked authoritative reference excerpt from LanceDB Hybrid Search."""

    chunk_id: str
    doc_id: str
    source_path: str
    header_path: str = ""
    raw_content: str
    image_paths: list[str] = Field(default_factory=list)
    hybrid_score: float = 0.0
    rerank_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class GroundingPayload(BaseModel):
    """Combined output of Path 1 (Entity Lookup) and Path 2 (Hybrid RAG + Rerank)."""

    raw_query_span: str
    normalized_query_span: str
    bm25_query_tokens: str
    detected_numeral_style: NumeralStyle = "none"
    entities: list[EntityCandidate] = Field(default_factory=list)
    references: list[RetrievedChunk] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class CorrectedBlock(BaseModel):
    """Constrained JSON schema locked output for the downstream OCR Correction LLM/VLM."""

    corrected_text: str = Field(description="Corrected HTML or Markdown text grounded strictly in retrieved evidence.")
    preserved_numeral_style: NumeralStyle = Field(
        description="Numeral convention preserved from the input block ('thai', 'arabic', 'mixed', or 'none')."
    )
    matched_entities: list[str] = Field(
        default_factory=list,
        description="Canonical chemical names, CAS numbers, or ISO codes verified from glossary candidates.",
    )
    citation_doc_ids: list[str] = Field(
        default_factory=list,
        description="Document IDs or chunk IDs from authoritative references backing the correction.",
    )
    confidence_flag: Literal["HIGH", "MEDIUM", "LOW", "NO_EVIDENCE"] = Field(
        description="Grounding confidence level based on entity & reference evidence match."
    )
    requires_human_review: bool = Field(
        description="True when OCR corruption cannot be unambiguously verified from local evidence."
    )


class GroundedCorrectionRequest(BaseModel):
    """Drop-in OpenAI/llama.cpp compatible chat completion payload with schema lock."""

    model: str
    temperature: float = 0.0
    messages: list[dict[str, str]]
    response_format: dict[str, Any]
    pydantic_schema: dict[str, Any]
    ocr_block_id: str | None = None
    preserved_numeral_style: NumeralStyle = "none"
    grounding_payload: GroundingPayload
