"""datalab-inspire-OCR: Local/hybrid document parsing, structured extraction, and verification engine."""

from datalab_ocr.config import Settings, get_settings
from datalab_ocr.pipeline.converter import ConvertProcessor
from datalab_ocr.pipeline.evals import ForgeEvalsEngine
from datalab_ocr.pipeline.extractor import ExtractProcessor
from datalab_ocr.pipeline.orchestrator import PipelineOrchestrator
from datalab_ocr.schema import (
    ConvertOptions,
    ExtractOptions,
    MarkerFinalResponse,
    PipelineDefinition,
)

__all__ = [
    "ConvertOptions",
    "ConvertProcessor",
    "ExtractOptions",
    "ExtractProcessor",
    "ForgeEvalsEngine",
    "MarkerFinalResponse",
    "PipelineDefinition",
    "PipelineOrchestrator",
    "Settings",
    "get_settings",
]
__version__ = "0.1.0"
