"""2-Phase Dual-GPU & Colab A100 OCR -> CPU Triage -> Hybrid-RAG Repair Orchestrator."""

from __future__ import annotations

from dual_gpu_ocr.config import (
    ModelInventory,
    PipelineConfig,
    discover_models,
    load_pipeline_config,
)
from dual_gpu_ocr.orchestrator import DualGPUOrchestrator, PipelineRunResult

__all__ = [
    "DualGPUOrchestrator",
    "ModelInventory",
    "PipelineConfig",
    "PipelineRunResult",
    "discover_models",
    "load_pipeline_config",
]
