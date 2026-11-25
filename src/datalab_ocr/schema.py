"""Pydantic schemas mirroring Datalab OpenAPI 3.1.0 contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ConvertMode = Literal["lite", "fast", "balanced", "accurate"]
ExtractionMode = Literal["turbo", "fast", "balanced", "accurate"]
CitationGranularity = Literal["block", "phrase"]
VerificationStatus = Literal[
    "PASS",
    "PENDING",
    "FAIL_UNRESOLVABLE",
    "FAIL_FIX",
    "FAIL_CITATIONS",
    "ITEMS_MISSING",
]
ExtractionStatus = Literal["EXTRACTED", "NOT_RESOLVABLE"]

BlockTypeName = Literal[
    "Page",
    "SectionHeader",
    "Text",
    "TextInlineMath",
    "Table",
    "TableOfContents",
    "Form",
    "Equation",
    "ListGroup",
    "ListItem",
    "Code",
    "Caption",
    "Footnote",
    "PageHeader",
    "PageFooter",
    "Picture",
    "Figure",
    "ComplexRegion",
    "Diagram",
    "Handwriting",
    "Reference",
    "BlankPage",
]


class WordBox(BaseModel):
    """Word token with page-pixel bounding box and OCR/text-layer confidence."""

    text: str
    bbox: list[float]  # [x0, y0, x1, y1] in rendered page pixel space
    confidence: float = 1.0
    char_start: int = 0
    char_end: int = 0
    is_bold: bool = False
    is_italic: bool = False
    font_size: float = 10.0


class ParsedBlock(BaseModel):
    """Canonical Datalab document block matching Marker JSON/chunks output."""

    id: str
    block_type: str
    html: str
    page: int
    polygon: list[list[float]]
    bbox: list[float]
    section_hierarchy: dict[str, str] = Field(default_factory=dict)
    images: dict[str, str] = Field(default_factory=dict)
    markdown: str | None = None
    inference_failed: bool = False
    metadata: dict[str, Any] | None = None
    children: list["ParsedBlock"] | None = None
    # Internal auxiliary data excluded from default API serialization where appropriate
    words: list[WordBox] = Field(default_factory=list, exclude=True)
    plain_text: str = Field(default="", exclude=True)
    recon_score: float | None = Field(default=None, exclude=True)


class PageGeometry(BaseModel):
    """Page bounding box and polygon in pixel space."""

    bbox: list[float]
    polygon: list[list[float]]


class PageStat(BaseModel):
    """Per-page parsing statistics."""

    page_id: int
    num_blocks: int
    text_extraction_method: str = "pdftext"
    text_quality_score: float = 1.0
    ocr_routed: bool = False


class ChunksPayload(BaseModel):
    """Flat RAG-ready chunk payload returned in MarkerFinalResponse.chunks."""

    blocks: list[ParsedBlock]
    page_info: dict[str, PageGeometry]
    metadata: dict[str, Any]


class JsonDocumentPayload(BaseModel):
    """Hierarchical page tree returned in MarkerFinalResponse.json."""

    children: list[ParsedBlock]
    metadata: dict[str, Any]


class ConvertOptions(BaseModel):
    """Request options matching Datalab /api/v1/convert parameters."""

    model_config = ConfigDict(extra="ignore")

    mode: ConvertMode = "balanced"
    output_format: str = "markdown"
    max_pages: int | None = None
    page_range: str | None = None
    merge_cross_page: bool = False
    paginate: bool = False
    add_block_ids: bool = False
    disable_html_prettify: bool = False
    exact_transcription: bool = False
    include_markdown_in_chunks: bool = False
    disable_image_extraction: bool = False
    disable_image_captions: bool = False
    word_bboxes: bool = False
    fence_synthetic_captions: bool = False
    token_efficient_markdown: bool = False
    skip_cache: bool = False
    save_checkpoint: bool = False
    extras: str = ""
    additional_config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_lite_mode_restrictions(self) -> "ConvertOptions":
        """Enforce Datalab Lite mode restriction: no add-ons, word boxes, or checkpoints."""
        if self.mode == "lite":
            forbidden = []
            if self.extras and self.extras.strip():
                forbidden.append("extras")
            if self.word_bboxes:
                forbidden.append("word_bboxes")
            if self.merge_cross_page:
                forbidden.append("merge_cross_page")
            if self.exact_transcription:
                forbidden.append("exact_transcription")
            if self.save_checkpoint:
                forbidden.append("save_checkpoint")
            if forbidden:
                raise ValueError(
                    f"Lite mode does not support: {', '.join(forbidden)}. "
                    "Use 'fast', 'balanced', or 'accurate' mode instead."
                )
        return self

    def extra_set(self) -> set[str]:
        """Parse comma-separated extras into a normalized set."""
        if not self.extras:
            return set()
        return {item.strip() for item in self.extras.split(",") if item.strip()}


class ExtractOptions(BaseModel):
    """Request options matching Datalab /api/v1/extract parameters."""

    model_config = ConfigDict(extra="ignore")

    page_schema: dict[str, Any] | str
    mode: Literal["fast", "balanced", "accurate"] | None = None
    extraction_mode: ExtractionMode = "balanced"
    citation_granularity: CitationGranularity = "block"
    output_format: str = "markdown"
    max_pages: int | None = None
    page_range: str | None = None
    save_checkpoint: bool = False
    checkpoint_id: str | None = None
    skip_cache: bool = False
    word_bboxes: bool | None = None


class PhraseCitation(BaseModel):
    """Phrase-level citation object returned when citation_granularity='phrase'."""

    block: str
    page: int
    text: str | None = None
    offset: int | None = None
    length: int | None = None
    score: float | None = None
    bbox: list[float] | None = None
    bboxes: list[list[float]] | None = None
    value_index: int | None = None


class FieldVerification(BaseModel):
    """Independent verification outcome for a field in balanced/accurate modes."""

    status: VerificationStatus
    feedback: str


class FieldScore(BaseModel):
    """Numeric confidence score (1-5) produced in fast extraction mode."""

    score: int = Field(ge=1, le=5)
    reasoning: str


class FieldMeta(BaseModel):
    """Audit trail metadata attached as <field>_meta in balanced/accurate modes."""

    extraction_status: ExtractionStatus
    reasoning: str | None = None
    citations: list[str] = Field(default_factory=list)
    verification: FieldVerification | None = None


class InitialResponse(BaseModel):
    """Immediate async submission response matching Datalab OpenAPI InitialResponse."""

    success: bool = True
    error: str | None = None
    request_id: str
    request_check_url: str
    versions: dict[str, Any] | None = None
    checkpoint_reused: bool | None = None


class MarkerFinalResponse(BaseModel):
    """Unified response schema for /convert and /extract matching Datalab OpenAPI."""

    progress_percent: int | None = Field(default=100, ge=0, le=100)
    status: str = "complete"
    result_url: str | None = None
    expires_in: int | None = None
    output_format: str | None = "markdown"
    chunks: dict[str, Any] | None = None
    json_data: dict[str, Any] | None = Field(default=None, serialization_alias="json")
    markdown: str | None = None
    html: str | None = None
    extraction_schema_json: str | None = None
    extraction_score_average: float | None = None
    extraction_scoring_status: Literal["complete", "partial", "failed"] | None = None
    extraction_mode: str | None = None
    segmentation_results: dict[str, Any] | None = None
    segmentation_schema: str | None = None
    images: dict[str, str] | None = None
    metadata: dict[str, Any] | None = None
    success: bool | None = True
    error: str | None = ""
    parse_quality_score: float | None = None
    page_count: int | None = None
    total_cost: float | None = None
    cost_breakdown: dict[str, Any] | None = None
    runtime: float | None = None
    checkpoint_id: str | None = None
    versions: dict[str, Any] | None = None

    model_config = ConfigDict(populate_by_name=True)


class PipelineStep(BaseModel):
    """Single step definition in a Datalab pipeline."""

    type: Literal["convert", "extract", "segment", "custom", "fill", "redact"]
    settings: dict[str, Any] = Field(default_factory=dict)
    custom_processor_id: str | None = None
    pending_check_url: str | None = None
    pending_name: str | None = None


class PipelineDefinition(BaseModel):
    """Pipeline metadata matching Datalab /api/v1/pipelines/{pipeline_id}."""

    id: int = 1
    pipeline_id: str
    name: str | None = None
    steps: list[PipelineStep]
    is_saved: bool = True
    archived: bool = False
    active_version: int = 0
    created: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    reused: bool = False
    draft_differs: bool = False


class PipelineExecutionStepResponse(BaseModel):
    """Per-step execution record matching PipelineExecutionStepResponse."""

    step_index: int
    step_type: str
    status: str
    lookup_key: str | None = None
    result_url: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_message: str | None = None
    checkpoint_id: str | None = None
    checkpoint_reused: bool | None = None


class PipelineExecutionResponse(BaseModel):
    """Pipeline execution status matching PipelineExecutionResponse."""

    progress_percent: int | None = 100
    execution_id: str
    pipeline_id: str
    pipeline_version: int = 0
    status: str
    steps: list[PipelineExecutionStepResponse]
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    config_snapshot: dict[str, Any] | None = None
    input_config: dict[str, Any] | None = None
    rate_breakdown: dict[str, Any] | None = None


class EvalVariant(BaseModel):
    """Mode variant specification for Forge Evals."""

    name: str = Field(min_length=1, max_length=100)
    steps: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvalDifference(BaseModel):
    """Single word, table, format, or extracted-field discrepancy across Eval variants."""

    page: int
    before: str
    after: str
    readings: list[str]
    winners: list[int]
    verdict: str  # "decided" | "none" | "unclear" | "ignored"
    decided_by: str  # "pdf_text_layer" | "vision_judge" | "rule_check"
    weight: float = 1.0
    question: str = ""
    boxes: list[list[float]] = Field(default_factory=list)
    description: str = ""


class EvalField(BaseModel):
    """Field-level comparison across Eval variants for Extract pipelines."""

    path: str
    description: str = ""
    values: list[str]


class EvalVariantResult(BaseModel):
    """Summary metrics for one variant inside EvalResponse."""

    name: str
    steps: dict[str, dict[str, Any]]
    status: str = "completed"
    share: float | None = 1.0
    won: int = 0
    decided: int = 0
    documents_compared: int = 1
    page_breaks_passed: int = 0
    page_breaks_total: int = 0
    documents_total: int = 1
    convert_settings: dict[str, Any] = Field(default_factory=dict)
    extract_settings: dict[str, Any] = Field(default_factory=dict)
    undecided: int | None = 0
    rate_per_1000_pages_cents: float | None = None
    seconds_per_page: float | None = None


class EvalDifferencesResponse(BaseModel):
    """Detailed per-file discrepancies returned by /evals/{id}/files/{file_id}/differences."""

    file_id: int
    variant_names: list[str]
    differences: list[EvalDifference]
    fields: list[EvalField] = Field(default_factory=list)


class EvalResponse(BaseModel):
    """Complete Forge Eval report matching Datalab EvalResponse."""

    eval_id: int
    pipeline_id: str
    pipeline_name: str | None = None
    pipeline_version: int | None = 0
    compared_step: str = "convert"
    collection_id: int | None = None
    file_ids: list[int] | None = None
    status: str = "completed"
    variants: list[EvalVariantResult]
    created: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    differences_by_file: dict[int, EvalDifferencesResponse] = Field(
        default_factory=dict, exclude=True
    )
    recommendation: str = ""
