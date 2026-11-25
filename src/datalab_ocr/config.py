"""Configuration, mode profiles, and storage settings for datalab-inspire-OCR."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ConvertModeName = Literal["lite", "fast", "balanced", "accurate"]
ExtractionModeName = Literal["turbo", "fast", "balanced", "accurate"]
LocalBackendName = Literal["deterministic-local", "hf-local", "ollama", "llama-cpp"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache"


@dataclass(frozen=True)
class ConvertModeProfile:
    """Behavioral parameters and pricing metadata for a document conversion mode."""

    name: ConvertModeName
    render_dpi: int
    min_recon_score: float
    text_quality_threshold: float
    allow_vlm_fallback: bool
    full_page_vlm_on_low_quality: bool
    always_vlm_or_llm_refine: bool
    supports_addons: bool
    supports_checkpoint: bool
    rate_per_1k_cents: float


@dataclass(frozen=True)
class ExtractionModeProfile:
    """Behavioral parameters and pricing metadata for a structured extraction mode."""

    name: ExtractionModeName
    default_parse_mode: ConvertModeName | None
    rate_per_1k_cents: float
    supports_citations: bool
    supports_confidence_score: bool
    supports_meta_verification: bool
    supports_completeness_audit: bool
    supports_repair_pass: bool


CONVERT_MODE_PROFILES: dict[ConvertModeName, ConvertModeProfile] = {
    "lite": ConvertModeProfile(
        name="lite",
        render_dpi=96,
        min_recon_score=0.50,
        text_quality_threshold=0.0,
        allow_vlm_fallback=False,
        full_page_vlm_on_low_quality=False,
        always_vlm_or_llm_refine=False,
        supports_addons=False,
        supports_checkpoint=False,
        rate_per_1k_cents=50.0,
    ),
    "fast": ConvertModeProfile(
        name="fast",
        render_dpi=144,
        min_recon_score=0.50,
        text_quality_threshold=0.55,
        allow_vlm_fallback=True,
        full_page_vlm_on_low_quality=False,
        always_vlm_or_llm_refine=False,
        supports_addons=True,
        supports_checkpoint=True,
        rate_per_1k_cents=133.0,
    ),
    "balanced": ConvertModeProfile(
        name="balanced",
        render_dpi=192,
        min_recon_score=0.75,
        text_quality_threshold=0.80,
        allow_vlm_fallback=True,
        full_page_vlm_on_low_quality=True,
        always_vlm_or_llm_refine=False,
        supports_addons=True,
        supports_checkpoint=True,
        rate_per_1k_cents=400.0,
    ),
    "accurate": ConvertModeProfile(
        name="accurate",
        render_dpi=240,
        min_recon_score=0.90,
        text_quality_threshold=0.92,
        allow_vlm_fallback=True,
        full_page_vlm_on_low_quality=True,
        always_vlm_or_llm_refine=True,
        supports_addons=True,
        supports_checkpoint=True,
        rate_per_1k_cents=1000.0,
    ),
}

EXTRACTION_MODE_PROFILES: dict[ExtractionModeName, ExtractionModeProfile] = {
    "turbo": ExtractionModeProfile(
        name="turbo",
        default_parse_mode=None,
        rate_per_1k_cents=600.0,
        supports_citations=False,
        supports_confidence_score=False,
        supports_meta_verification=False,
        supports_completeness_audit=False,
        supports_repair_pass=False,
    ),
    "fast": ExtractionModeProfile(
        name="fast",
        default_parse_mode="fast",
        rate_per_1k_cents=600.0,
        supports_citations=True,
        supports_confidence_score=True,
        supports_meta_verification=False,
        supports_completeness_audit=False,
        supports_repair_pass=False,
    ),
    "balanced": ExtractionModeProfile(
        name="balanced",
        default_parse_mode="accurate",
        rate_per_1k_cents=1500.0,
        supports_citations=True,
        supports_confidence_score=False,
        supports_meta_verification=True,
        supports_completeness_audit=False,
        supports_repair_pass=False,
    ),
    "accurate": ExtractionModeProfile(
        name="accurate",
        default_parse_mode="accurate",
        rate_per_1k_cents=2000.0,
        supports_citations=True,
        supports_confidence_score=False,
        supports_meta_verification=True,
        supports_completeness_audit=True,
        supports_repair_pass=True,
    ),
}

MAX_EXTRACTION_SCHEMA_FIELDS = 750


class Settings(BaseSettings):
    """Runtime settings resolved from environment variables."""

    model_config = SettingsConfigDict(env_prefix="DATALAB_OCR_", extra="ignore")

    cache_dir: Path = Field(default=DEFAULT_CACHE_DIR)
    max_pages_limit: int = 7000
    max_file_bytes: int = 200 * 1024 * 1024

    # Local inference backend selection & placeholder configuration (disabled by default on low-power rig)
    local_backend: LocalBackendName = Field(default="deterministic-local")
    enable_live_local_inference: bool = Field(default=False)

    # 1. Hugging Face Local / Datalab open-weight models placeholder (e.g. datalab-to/Chandra-OCR-2, Surya)
    hf_model_id: str = Field(default="datalab-to/Chandra-OCR-2")
    hf_cache_dir: Path = Field(default=Path("E:/Download_hub/hf_cache"))
    hf_device: str = Field(default="cuda")
    hf_dtype: str = Field(default="bfloat16")

    # 2. Ollama local server placeholder (http://127.0.0.1:11434)
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="qwen2.5vl:7b")

    # 3. llama.cpp (llama-server / GGUF + mmproj) local placeholder (http://127.0.0.1:8080/v1)
    llama_cpp_base_url: str = Field(default="http://127.0.0.1:8080/v1")
    llama_cpp_model: str = Field(default="local-gguf-vlm")
    llama_cpp_model_path: Path | None = Field(default=None)
    llama_cpp_mmproj_path: Path | None = Field(default=None)

    @property
    def checkpoints_dir(self) -> Path:
        path = self.cache_dir / "checkpoints"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def uploads_dir(self) -> Path:
        path = self.cache_dir / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
