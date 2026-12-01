"""Declarative pipeline configuration loader & model inventory discovery (Rig 2 + Colab Drive)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PIPELINE_CONFIG_PATH = PACKAGE_ROOT / "config" / "dual_gpu_pipeline.yaml"

ProfileName = Literal["colab-a100", "colab-l4", "rig2"]


class PDFRenderConfig(BaseModel):
    engine: str = "pypdfium2"
    default_dpi: int = 240
    typhoon_v2_min_long_side_px: int = 1600
    typhoon_v2_max_pixels: int = 16_777_216


class Model1Config(BaseModel):
    model_id: str = "datalab-to/chandra-ocr-2"
    gpu: str = "gpu0"
    runtime: str = "hf-local-cuda"
    local_path: str = "D:/AI/model_from_hf/5-11-69/datalab-to-chandra-ocr-2-safetensors"
    architecture: str = "Qwen3_5ForConditionalGeneration"
    owns_layout_bboxes: bool = True
    process_isolation: bool = True


class Model2PrimaryConfig(BaseModel):
    model_id: str = "typhoon-ai/typhoon-ocr2-2b"
    gguf_repo_id: str = "typhoon-ai/typhoon-ocr2-2b-GGUF"
    gpu: str = "gpu1"
    base_url: str = "http://127.0.0.1:8082/v1"
    local_safetensors_staging_e: str = "E:/Download_hub/hf_cache/hub/typhoon-ai-typhoon-ocr2-2b-safetensors"
    local_gguf_staging_e: str = ""
    local_mmproj_staging_e: str = ""
    rig2_target_dir: str = "D:/AI/model_from_hf/typhoon-ai-typhoon-ocr2-2b-GGUF"
    image_min_long_side_px: int = 1600
    image_max_tokens: int = 16384
    ctx_size: int = 40960
    max_tokens: int = 16384
    reasoning: str = "off"
    loop_guard_enabled: bool = True
    prompt: str = ""


class Model2SecondaryConfig(BaseModel):
    model_id: str = "PorsukR/P220-ThaiOCR-9B-GGUF"
    local_model_path: str = ""
    local_mmproj_path: str = ""
    image_min_tokens: int = 64
    chat_template_kwargs: dict[str, Any] = Field(default_factory=lambda: {"enable_thinking": False})
    prompt_th: str = (
        "อ่านข้อความทั้งหมดในภาพนี้แบบครบถ้วนและตรงตามต้นฉบับ รวมถึงตัวเลข ตาราง หัวข้อ และเนื้อหาทุกส่วน "
        "ห้ามสรุป ห้ามข้ามส่วนใด ห้ามเพิ่มคำอธิบาย"
    )


class Model2FallbackConfig(BaseModel):
    model_id: str = "typhoon-ai/typhoon-ocr1.5-2b"
    local_path: str = "D:/AI/model_from_hf/typhoon-ai-typhoon-ocr1.5-2b-safetensors"
    max_image_dim_px: int = 1800


class Model2Config(BaseModel):
    active_slot: str = "primary"
    input_mode: str = "rendered_page_image_only"
    primary: Model2PrimaryConfig = Field(default_factory=Model2PrimaryConfig)
    secondary: Model2SecondaryConfig = Field(default_factory=Model2SecondaryConfig)
    fallback_handwriting_heavy: Model2FallbackConfig = Field(default_factory=Model2FallbackConfig)


class CPUTriageConfig(BaseModel):
    alignment_mode: str = "plain_text_substring_diff"
    ignore_model2_bboxes: bool = True
    flag_items_missing: bool = True
    enable_cas_mod10_check: bool = True
    enable_table_arithmetic_check: bool = True
    enable_rag_fuzzy_anomaly_check: bool = True
    rag_anomaly_score_band: list[float] = Field(default_factory=lambda: [55.0, 98.0])
    optional_ocr_error_detector_path: str = "D:/AI/model_from_hf/5-11-69/datalab-to-ocr_error_detection"
    audit_ledger_path: str = "data/phase1_audit_ledger.jsonl"


class Phase1Config(BaseModel):
    description: str = ""
    pdf_render: PDFRenderConfig = Field(default_factory=PDFRenderConfig)
    model1_primary_ocr: Model1Config = Field(default_factory=Model1Config)
    model2_blind_verifier: Model2Config = Field(default_factory=Model2Config)
    cpu_triage: CPUTriageConfig = Field(default_factory=CPUTriageConfig)


class CandidateRepairConfig(BaseModel):
    role: str = ""
    local_model_path: str = ""
    local_mmproj_path: str = ""
    total_weights_gib: float = 0.0
    cpu_offload: bool = False
    enable_mtp: bool = False


class GPU0RepairServerConfig(BaseModel):
    gpu: str = "gpu0"
    runtime: str = "llama-server-cuda"
    base_url: str = "http://127.0.0.1:8080/v1"
    ab_test_enabled: bool = True
    multimodal_crop_enabled: bool = True
    kv_cache_type: str = "q8_0"
    candidates: dict[str, CandidateRepairConfig] = Field(default_factory=dict)


class ClosedLoopReverifyConfig(BaseModel):
    enabled: bool = True
    gpu: str = "gpu1"
    base_url: str = "http://127.0.0.1:8082/v1"
    preferred_verifier: str = "primary_typhoon_v2_vqa_or_secondary_p220_vqa"
    escalate_flag: str = "requires_human_review"


class Phase2Config(BaseModel):
    description: str = ""
    rag_config_path: str = "config/rag_settings.yaml"
    gpu0_repair_server: GPU0RepairServerConfig = Field(default_factory=GPU0RepairServerConfig)
    gpu1_closed_loop_reverify: ClosedLoopReverifyConfig = Field(default_factory=ClosedLoopReverifyConfig)


class MarkdownHtmlRulesConfig(BaseModel):
    page_marker: str = "<!-- page {page_num} -->"
    markdown_page_separator: str = "\n\n---\n\n"
    bbox_scale: int = 1000
    keep_tables_as_html_in_markdown: bool = True
    keep_header_footer: bool = False
    omit_blank_pages: bool = True
    sanitize_latex_mug: bool = True
    incremental_phase1_write: bool = True
    apply_phase2_repairs_to_final_outputs: bool = True


class VisualCroppingConfig(BaseModel):
    enabled: bool = True
    embed_format: str = "html"
    side_by_side_grid: bool = True
    side_by_side_y_tolerance_norm: int = 65
    visual_pad_px: int = 6
    figure_auto_expand_bottom_ratio: float = 0.032
    flagged_crop_pad_px: int = 12
    visual_labels: list[str] = Field(
        default_factory=lambda: ["Image", "Figure", "Chemical-Block", "Diagram", "Picture", "Chart"]
    )


class ArtifactsConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    markdown: str = "{doc_stem}.md"
    html: str = "{doc_stem}.html"
    with_crops_markdown: str = "{doc_stem}_with_crops.md"
    json_artifact: str = Field(default="{doc_stem}.json", alias="json")
    visual_crop_pattern: str = "crops/{doc_stem}_p{page:02d}_{caption_slug}.png"
    visual_crop_fallback_pattern: str = "crops/{doc_stem}_p{page:02d}_crop{idx:02d}_{label}.png"
    flagged_crop_pattern: str = "crops/{doc_stem}_p{page:02d}_flag{idx:02d}_{preprocess_mode}.png"


class OutputFormatConfig(BaseModel):
    output_dir: str = "data/output"
    crops_dir: str = "data/output/crops"
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)
    markdown_html_rules: MarkdownHtmlRulesConfig = Field(default_factory=MarkdownHtmlRulesConfig)
    visual_cropping: VisualCroppingConfig = Field(default_factory=VisualCroppingConfig)
    chandra_layout_labels: list[str] = Field(
        default_factory=lambda: [
            "Caption",
            "Footnote",
            "Equation-Block",
            "List-Group",
            "Page-Header",
            "Page-Footer",
            "Image",
            "Section-Header",
            "Table",
            "Text",
            "Complex-Block",
            "Code-Block",
            "Form",
            "Table-Of-Contents",
            "Figure",
            "Chemical-Block",
            "Diagram",
            "Bibliography",
            "Blank-Page",
        ]
    )


class PoliciesConfig(BaseModel):
    false_negative_priority: bool = True
    sole_layout_authority: str = "phase1.model1_primary_ocr"
    model2_blind_image_only: bool = True
    process_level_gpu0_swap: bool = True
    block_crop_padding_px: int = 12
    airgap_loopback_only: bool = True


class PipelineConfig(BaseModel):
    version: str = "2026-11-29"
    policies: PoliciesConfig = Field(default_factory=PoliciesConfig)
    phase1: Phase1Config = Field(default_factory=Phase1Config)
    phase2: Phase2Config = Field(default_factory=Phase2Config)
    output_format: OutputFormatConfig = Field(default_factory=OutputFormatConfig)


class ModelInventory(BaseModel):
    """Resolved on-disk model locations for Phase 1, Phase 2, and CPU helpers."""

    profile: ProfileName = "colab-a100"
    models_root: Path | None = None
    chandra_ocr_2: Path | None = None
    typhoon_ocr2_gguf: Path | None = None
    typhoon_ocr2_mmproj: Path | None = None
    typhoon_ocr2_safetensors: Path | None = None
    p220_gguf: Path | None = None
    p220_mmproj: Path | None = None
    typhoon_ocr15_safetensors: Path | None = None
    gemma4_gguf: Path | None = None
    gemma4_mmproj: Path | None = None
    qwen36_gguf: Path | None = None
    qwen36_mmproj: Path | None = None
    ocr_error_detector: Path | None = None
    onnx_bge_m3_dir: Path | None = None
    onnx_reranker_dir: Path | None = None

    def summary_dict(self) -> dict[str, str | None]:
        return {
            "profile": self.profile,
            "models_root": str(self.models_root) if self.models_root else None,
            "chandra_ocr_2": str(self.chandra_ocr_2) if self.chandra_ocr_2 else None,
            "typhoon_ocr2_gguf": str(self.typhoon_ocr2_gguf) if self.typhoon_ocr2_gguf else None,
            "typhoon_ocr2_mmproj": str(self.typhoon_ocr2_mmproj) if self.typhoon_ocr2_mmproj else None,
            "typhoon_ocr2_safetensors": str(self.typhoon_ocr2_safetensors) if self.typhoon_ocr2_safetensors else None,
            "p220_gguf": str(self.p220_gguf) if self.p220_gguf else None,
            "p220_mmproj": str(self.p220_mmproj) if self.p220_mmproj else None,
            "typhoon_ocr15_safetensors": str(self.typhoon_ocr15_safetensors) if self.typhoon_ocr15_safetensors else None,
            "gemma4_gguf": str(self.gemma4_gguf) if self.gemma4_gguf else None,
            "gemma4_mmproj": str(self.gemma4_mmproj) if self.gemma4_mmproj else None,
            "qwen36_gguf": str(self.qwen36_gguf) if self.qwen36_gguf else None,
            "qwen36_mmproj": str(self.qwen36_mmproj) if self.qwen36_mmproj else None,
            "ocr_error_detector": str(self.ocr_error_detector) if self.ocr_error_detector else None,
            "onnx_bge_m3_dir": str(self.onnx_bge_m3_dir) if self.onnx_bge_m3_dir else None,
            "onnx_reranker_dir": str(self.onnx_reranker_dir) if self.onnx_reranker_dir else None,
        }


def load_pipeline_config(yaml_path: str | Path | None = None) -> PipelineConfig:
    """Load and validate `config/dual_gpu_pipeline.yaml`."""
    cfg_path = Path(yaml_path) if yaml_path else DEFAULT_PIPELINE_CONFIG_PATH
    if not cfg_path.exists():
        return PipelineConfig()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return PipelineConfig.model_validate(raw)


def _first_existing(paths: list[str | Path | None]) -> Path | None:
    for item in paths:
        if not item:
            continue
        p = Path(item)
        if p.exists():
            return p
    return None


def _resolve_snapshot_dir(path: Path) -> Path:
    """If `path` is an HF cache root containing `snapshots/<hash>/`, pick the newest valid snapshot."""
    if (path / "config.json").exists():
        return path
    snaps = path / "snapshots"
    if snaps.is_dir():
        for child in sorted(snaps.iterdir(), reverse=True):
            if child.is_dir() and (child / "config.json").exists():
                return child
    return path


def _score_gguf_variant(path: Path, preferred_tokens: tuple[str, ...]) -> tuple[int, str]:
    """Lower tuple sorts first (preferred precision / primary split shard)."""
    name = path.name.lower()
    # Skip non-first shards in split GGUF sets
    m_shard = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", name)
    shard_penalty = 0 if (not m_shard or m_shard.group(1) == "00001") else 1000

    prec_rank = len(preferred_tokens)
    for idx, tok in enumerate(preferred_tokens):
        if tok in name:
            prec_rank = idx
            break
    return (shard_penalty + prec_rank, name)


def _pick_companion_mmproj(
    gguf_path: Path | None,
    all_ggufs: list[Path],
    keyword_tokens: tuple[str, ...],
    *,
    prefer_f16: bool = True,
) -> Path | None:
    """Locate the matching mmproj GGUF in the same folder tree or by keyword."""
    candidates: list[Path] = []
    if gguf_path is not None:
        same_dir = [p for p in all_ggufs if p.parent == gguf_path.parent and "mmproj" in p.name.lower()]
        if not same_dir:
            # Check sibling folders ONLY inside Hugging Face `snapshots/<rev>` cache layouts
            base_parent = gguf_path.parent.parent
            if base_parent.name.lower() == "snapshots":
                same_dir = [
                    p
                    for p in all_ggufs
                    if "mmproj" in p.name.lower() and base_parent in p.parents
                ]
        candidates.extend(same_dir)

    if not candidates:
        for p in all_ggufs:
            low = str(p).lower()
            if "mmproj" in p.name.lower() and any(k in low for k in keyword_tokens):
                candidates.append(p)

    if not candidates:
        return None

    def _mmproj_rank(p: Path) -> tuple[int, str]:
        name = p.name.lower()
        if prefer_f16:
            if "f16" in name and "bf16" not in name:
                return (0, name)
            if "bf16" in name:
                return (1, name)
        else:
            if "bf16" in name:
                return (0, name)
            if "f16" in name:
                return (1, name)
        return (2, name)

    return min(candidates, key=_mmproj_rank)


def discover_models(
    models_root: str | Path | None,
    config: PipelineConfig | None = None,
    *,
    profile: ProfileName = "colab-a100",
) -> ModelInventory:
    """Discover local/Drive models matching the Rig 2 & Colab A100 pipeline contract."""
    cfg = config or load_pipeline_config()
    prefer_f16_mmproj = profile == "rig2"

    if models_root is None:
        # Resolve directly from config YAML paths (checking actual disk presence)
        m1 = cfg.phase1.model1_primary_ocr
        m2p = cfg.phase1.model2_blind_verifier.primary
        m2s = cfg.phase1.model2_blind_verifier.secondary
        m2f = cfg.phase1.model2_blind_verifier.fallback_handwriting_heavy
        cands = cfg.phase2.gpu0_repair_server.candidates
        cand_a = cands.get("gemma4_26b_a4b_qat")
        cand_b = cands.get("qwen36_35b_a3b")

        typhoon_dir = _first_existing([m2p.rig2_target_dir])
        typhoon_ggufs = list(typhoon_dir.rglob("*.gguf")) if typhoon_dir else []
        t_model = _first_existing(
            [
                m2p.local_gguf_staging_e,
                *(p for p in typhoon_ggufs if "mmproj" not in p.name.lower()),
            ]
        )
        t_mmproj = _first_existing(
            [
                m2p.local_mmproj_staging_e,
                *(p for p in typhoon_ggufs if "mmproj" in p.name.lower()),
            ]
        )
        chandra_dir = _first_existing([m1.local_path])
        if chandra_dir:
            chandra_dir = _resolve_snapshot_dir(chandra_dir)

        t_safe = _first_existing([m2p.local_safetensors_staging_e])
        if t_safe:
            t_safe = _resolve_snapshot_dir(t_safe)

        t15_safe = _first_existing([m2f.local_path])
        if t15_safe:
            t15_safe = _resolve_snapshot_dir(t15_safe)

        return ModelInventory(
            profile=profile,
            models_root=None,
            chandra_ocr_2=chandra_dir,
            typhoon_ocr2_gguf=t_model,
            typhoon_ocr2_mmproj=t_mmproj,
            typhoon_ocr2_safetensors=t_safe,
            p220_gguf=_first_existing([m2s.local_model_path]),
            p220_mmproj=_first_existing([m2s.local_mmproj_path]),
            typhoon_ocr15_safetensors=t15_safe,
            gemma4_gguf=_first_existing([cand_a.local_model_path if cand_a else None]),
            gemma4_mmproj=_first_existing([cand_a.local_mmproj_path if cand_a else None]),
            qwen36_gguf=_first_existing([cand_b.local_model_path if cand_b else None]),
            qwen36_mmproj=_first_existing([cand_b.local_mmproj_path if cand_b else None]),
            ocr_error_detector=_first_existing([cfg.phase1.cpu_triage.optional_ocr_error_detector_path]),
        )

    root = Path(models_root)
    if not root.exists():
        return ModelInventory(profile=profile, models_root=root)

    config_dirs: list[Path] = []
    gguf_files: list[Path] = []
    onnx_dirs: list[Path] = []

    for cur_root, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in sorted(dirnames)
            if not d.startswith(".") and d not in ("__pycache__", "lost+found")
        ]
        cur_path = Path(cur_root)
        fset = set(filenames)
        if "config.json" in fset:
            config_dirs.append(cur_path)
        if "model.onnx" in fset or "model_quantized.onnx" in fset:
            onnx_dirs.append(cur_path)
        for fname in filenames:
            if fname.lower().endswith(".gguf"):
                gguf_files.append(cur_path / fname)

    def _find_hf_dir(include_patterns: tuple[str, ...], exclude_patterns: tuple[str, ...] = ()) -> Path | None:
        matches: list[Path] = []
        for d in config_dirs:
            low = str(d).replace("\\", "/").lower()
            if any(inc in low for inc in include_patterns) and not any(exc in low for exc in exclude_patterns):
                matches.append(d)
        if not matches:
            return None
        # Prefer directories that actually have safetensors/model shards over tokenizer-only stubs
        def _rank(d: Path) -> tuple[int, str]:
            has_weights = any(
                f.name.endswith((".safetensors", ".bin"))
                for f in d.iterdir()
                if f.is_file()
            )
            return (0 if has_weights else 1, str(d).lower())

        return min(matches, key=_rank)

    def _find_gguf(
        include_patterns: tuple[str, ...],
        exclude_patterns: tuple[str, ...],
        preferred_tokens: tuple[str, ...],
    ) -> Path | None:
        matches: list[Path] = []
        for p in gguf_files:
            low = str(p).replace("\\", "/").lower()
            fname = p.name.lower()
            if "mmproj" in fname:
                continue
            if any(inc in low for inc in include_patterns) and not any(exc in low for exc in exclude_patterns):
                matches.append(p)
        if not matches:
            return None
        return min(matches, key=lambda p: _score_gguf_variant(p, preferred_tokens))

    chandra_dir = _find_hf_dir(("chandra-ocr-2", "chandra_ocr_2", "chandra"))
    typhoon_v2_safe = _find_hf_dir(
        ("typhoon-ocr2", "typhoon_ocr2", "typhoon-ocr-2"),
        exclude_patterns=("gguf", "eagle"),
    )
    typhoon_v15_safe = _find_hf_dir(
        ("typhoon-ocr1.5", "typhoon_ocr1.5", "typhoon-ocr-1.5"),
        exclude_patterns=("gguf",),
    )
    err_det_dir = _find_hf_dir(("ocr_error_detection", "ocr-error-detection"))

    typhoon_gguf = _find_gguf(
        ("typhoon-ocr2", "typhoon_ocr2", "typhoon-ocr-2"),
        exclude_patterns=("eagle", "1.5"),
        preferred_tokens=("f16", "bf16", "q8_0", "q4_k_m"),
    )
    typhoon_mmproj = _pick_companion_mmproj(
        typhoon_gguf, gguf_files, ("typhoon-ocr2", "typhoon_ocr2"), prefer_f16=True
    )

    p220_gguf = _find_gguf(
        ("p220-thaiocr", "p220_thaiocr", "p220"),
        exclude_patterns=(),
        preferred_tokens=("q8_0", "q6_k", "q4_k_m"),
    )
    p220_mmproj = _pick_companion_mmproj(
        p220_gguf, gguf_files, ("p220",), prefer_f16=True
    )

    gemma4_gguf = _find_gguf(
        ("gemma-4-26b-a4b", "gemma_4_26b_a4b", "gemma-4-26b"),
        exclude_patterns=("mtp-", "mtp_"),
        preferred_tokens=("ud-q4_k_xl", "q4_k_m", "q8_0", "iq4_xs"),
    )
    gemma4_mmproj = _pick_companion_mmproj(
        gemma4_gguf,
        gguf_files,
        ("gemma-4-26b", "gemma_4_26b"),
        prefer_f16=prefer_f16_mmproj,
    )

    qwen36_gguf = _find_gguf(
        ("qwen3.6-35b-a3b", "qwen3_6_35b_a3b", "qwen3.6-35b"),
        exclude_patterns=(),
        preferred_tokens=("ud-iq4_xs", "ud-q4_k_xl", "q4_k_m", "q5_k_xl", "q8_0"),
    )
    qwen36_mmproj = _pick_companion_mmproj(
        qwen36_gguf,
        gguf_files,
        ("qwen3.6-35b", "qwen3_6_35b"),
        prefer_f16=prefer_f16_mmproj,
    )

    onnx_bge_dir = next((d for d in onnx_dirs if "bge-m3" in str(d).lower()), None)
    onnx_rerank_dir = next((d for d in onnx_dirs if "rerank" in str(d).lower()), None)

    return ModelInventory(
        profile=profile,
        models_root=root,
        chandra_ocr_2=chandra_dir,
        typhoon_ocr2_gguf=typhoon_gguf,
        typhoon_ocr2_mmproj=typhoon_mmproj,
        typhoon_ocr2_safetensors=typhoon_v2_safe,
        p220_gguf=p220_gguf,
        p220_mmproj=p220_mmproj,
        typhoon_ocr15_safetensors=typhoon_v15_safe,
        gemma4_gguf=gemma4_gguf,
        gemma4_mmproj=gemma4_mmproj,
        qwen36_gguf=qwen36_gguf,
        qwen36_mmproj=qwen36_mmproj,
        ocr_error_detector=err_det_dir,
        onnx_bge_m3_dir=onnx_bge_dir,
        onnx_reranker_dir=onnx_rerank_dir,
    )
