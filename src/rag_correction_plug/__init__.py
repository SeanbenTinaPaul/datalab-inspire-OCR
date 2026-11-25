"""0-VRAM Offline Hybrid RAG & Chemical Entity Grounding Plugin for OCR Correction."""

from rag_correction_plug.plug_api import (
    GroundedCorrectionPlugin,
    build_grounded_correction_request,
    retrieve_grounding_context,
)
from rag_correction_plug.runtime import (
    RAGSettings,
    assert_loopback_url,
    enforce_offline_env,
    load_settings,
)
from rag_correction_plug.schemas import (
    CorrectedBlock,
    EntityCandidate,
    GroundedCorrectionRequest,
    GroundingPayload,
    RetrievedChunk,
)

__all__ = [
    "CorrectedBlock",
    "EntityCandidate",
    "GroundedCorrectionPlugin",
    "GroundedCorrectionRequest",
    "GroundingPayload",
    "RAGSettings",
    "RetrievedChunk",
    "assert_loopback_url",
    "build_grounded_correction_request",
    "enforce_offline_env",
    "load_settings",
    "retrieve_grounding_context",
]
