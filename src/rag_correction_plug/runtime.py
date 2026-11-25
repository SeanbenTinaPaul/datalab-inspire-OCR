"""Offline air-gap enforcement, CPU ONNX threading, and YAML settings loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PACKAGE_ROOT / "config" / "rag_settings.yaml"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

NumeralStyle = Literal["thai", "arabic", "mixed", "none"]


def enforce_offline_env(
    *,
    hf_hub_offline: bool = True,
    transformers_offline: bool = True,
    do_not_track: bool = True,
) -> dict[str, str]:
    """Enforce air-gapped environment variables without disabling host GPU OCR."""
    applied: dict[str, str] = {}
    if hf_hub_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        applied["HF_HUB_OFFLINE"] = "1"
    if transformers_offline:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        applied["TRANSFORMERS_OFFLINE"] = "1"
    if do_not_track:
        os.environ["DO_NOT_TRACK"] = "1"
        applied["DO_NOT_TRACK"] = "1"
    return applied


def assert_loopback_url(
    url: str,
    allowed_hosts: tuple[str, ...] | list[str] = ("127.0.0.1", "localhost", "::1"),
) -> str:
    """Validate that an HTTP endpoint targets local loopback only (air-gap policy)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}' in '{url}'; expected http/https loopback.")
    host = (parsed.hostname or "").lower()
    allowed = {h.lower() for h in allowed_hosts}
    if host not in allowed:
        raise ValueError(
            f"External host '{host}' blocked by air-gap policy; only {sorted(allowed)} are permitted."
        )
    return url


def build_cpu_ort_session_options(
    intra_op_num_threads: int = 12,
    inter_op_num_threads: int = 2,
    execution_mode: Literal["sequential", "parallel"] = "sequential",
):
    """Build onnxruntime.SessionOptions tuned for Intel i7-12700 P-core saturation at 0 GB VRAM."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_num_threads
    opts.inter_op_num_threads = inter_op_num_threads
    opts.execution_mode = (
        ort.ExecutionMode.ORT_PARALLEL
        if execution_mode == "parallel"
        else ort.ExecutionMode.ORT_SEQUENTIAL
    )
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


class RAGSettings(BaseModel):
    """Resolved runtime settings for 0-VRAM offline Hybrid RAG & Chemical Entity Grounding."""

    base_dir: Path = Field(default=PACKAGE_ROOT)

    # Airgap policy
    hf_hub_offline: bool = True
    transformers_offline: bool = True
    do_not_track: bool = True
    allowed_local_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost", "::1"])

    # CPU ONNX Runtime tuning (0 GB VRAM)
    intra_op_num_threads: int = 12
    inter_op_num_threads: int = 2
    execution_mode: Literal["sequential", "parallel"] = "sequential"
    providers: list[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])

    # Storage paths
    lancedb_dir: Path = Field(default=PACKAGE_ROOT / "data" / "lancedb")
    chem_sqlite_path: Path = Field(default=PACKAGE_ROOT / "data" / "chem_glossary.sqlite")
    chem_duckdb_path: Path = Field(default=PACKAGE_ROOT / "data" / "chem_analytics.duckdb")
    manifest_sqlite_path: Path = Field(default=PACKAGE_ROOT / "data" / "ingest_manifest.sqlite")
    figures_dir: Path = Field(default=PACKAGE_ROOT / "data" / "assets" / "figures")
    custom_dict_path: Path = Field(default=PACKAGE_ROOT / "config" / "custom_chem_thai_words.txt")
    onnx_bge_m3_dir: Path = Field(default=Path("D:/Download_hub/hf_cache/hub/BAAI-bge-m3/onnx"))
    onnx_reranker_dir: Path = Field(default=Path("D:/Download_hub/onnx_models/bge-reranker-v2-m3"))

    # Chunking parameters
    max_tokens: int = 1500
    overlap_tokens: int = 120
    repeat_thead: bool = True

    # Retrieval parameters
    embedding_dim: int = 1024
    max_seq_length: int = 8192
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_top_k: int = 30
    rerank_top_k: int = 5
    entity_top_k: int = 5
    entity_score_cutoff: float = 55.0
    rrf_k: int = 60
    prefer_docling: bool = True
    require_onnx_models: bool = False

    # Local loopback llama-server endpoint
    llama_server_base_url: str = "http://127.0.0.1:8080/v1"
    caption_model: str = "local-vlm"
    correction_model: str = "local-llm"
    timeout_seconds: float = 120.0
    temperature: float = 0.0

    def ensure_directories(self) -> None:
        """Create required local storage directories under the workspace data path."""
        self.lancedb_dir.mkdir(parents=True, exist_ok=True)
        self.chem_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.chem_duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_workspace(cls, workspace_dir: Path, **overrides: Any) -> "RAGSettings":
        """Create isolated settings rooted inside a specific workspace directory (handy for tests)."""
        ws = Path(workspace_dir).resolve()
        defaults: dict[str, Any] = {
            "base_dir": ws,
            "lancedb_dir": ws / "data" / "lancedb",
            "chem_sqlite_path": ws / "data" / "chem_glossary.sqlite",
            "chem_duckdb_path": ws / "data" / "chem_analytics.duckdb",
            "manifest_sqlite_path": ws / "data" / "ingest_manifest.sqlite",
            "figures_dir": ws / "data" / "assets" / "figures",
            "custom_dict_path": PACKAGE_ROOT / "config" / "custom_chem_thai_words.txt",
            "onnx_bge_m3_dir": ws / "onnx" / "bge-m3",
            "onnx_reranker_dir": ws / "onnx" / "bge-reranker-v2-m3",
        }
        defaults.update(overrides)
        return cls(**defaults)


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def load_settings(yaml_path: str | Path | None = None, base_dir: Path | None = None) -> RAGSettings:
    """Load RAGSettings from YAML, apply offline env flags, and validate loopback hosts."""
    cfg_path = Path(yaml_path) if yaml_path else DEFAULT_SETTINGS_PATH
    root = (base_dir or (cfg_path.parent.parent if cfg_path.parent.name == "config" else PACKAGE_ROOT)).resolve()

    raw_yaml: dict[str, Any] = {}
    if cfg_path.exists():
        raw_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    airgap = raw_yaml.get("airgap", {})
    cpu = raw_yaml.get("cpu_runtime", {})
    paths = raw_yaml.get("paths", {})
    chunking = raw_yaml.get("chunking", {})
    retrieval = raw_yaml.get("retrieval", {})
    llm = raw_yaml.get("local_llm", {})

    merged: dict[str, Any] = {"base_dir": root}
    merged.update(airgap)
    merged.update(cpu)
    for k, v in paths.items():
        merged[k] = _resolve_path(v, root)
    if env_bge := os.environ.get("RAG_ONNX_BGE_M3_DIR", "").strip():
        merged["onnx_bge_m3_dir"] = _resolve_path(env_bge, root)
    if env_rerank := os.environ.get("RAG_ONNX_RERANKER_DIR", "").strip():
        merged["onnx_reranker_dir"] = _resolve_path(env_rerank, root)
    merged.update(chunking)
    merged.update(retrieval)
    merged.update(llm)

    settings = RAGSettings(**merged)
    enforce_offline_env(
        hf_hub_offline=settings.hf_hub_offline,
        transformers_offline=settings.transformers_offline,
        do_not_track=settings.do_not_track,
    )
    assert_loopback_url(settings.llama_server_base_url, settings.allowed_local_hosts)
    return settings
