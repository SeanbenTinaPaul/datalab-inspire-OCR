"""CLI entrypoint for the 2-Phase Dual-GPU & Colab A100 OCR Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dual_gpu_ocr.backends import resolve_llama_server_bin  # noqa: E402
from dual_gpu_ocr.config import discover_models, load_pipeline_config  # noqa: E402
from dual_gpu_ocr.orchestrator import DualGPUOrchestrator  # noqa: E402
from rag_correction_plug.runtime import load_settings  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_dual_gpu_ocr.py",
        description="Run the 2-Phase OCR -> CPU Triage -> Hybrid-RAG Repair -> Closed-Loop Re-Verify pipeline.",
    )
    parser.add_argument("pdf_path", type=Path, help="Input PDF document path")
    parser.add_argument(
        "--profile",
        choices=["colab-a100", "colab-l4", "rig2"],
        default="colab-a100",
        help="Execution hardware profile",
    )
    parser.add_argument(
        "--models-root",
        type=Path,
        default=None,
        help="Root directory containing Drive/local models (auto-discovered recursively)",
    )
    parser.add_argument(
        "--llama-server-bin",
        type=Path,
        default=None,
        help="Path to llama-server binary (CUDA or ROCm)",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for 5-artifact bundle")
    parser.add_argument("--page-range", default=None, help="1-based page selection, e.g. '1' or '1-5,7'")
    parser.add_argument("--dpi", type=int, default=None, help="PDF rasterization DPI (default from YAML: 240)")
    parser.add_argument(
        "--ab-test",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable Phase-2 Candidate A vs Candidate B benchmark",
    )
    parser.add_argument(
        "--skip-phase2",
        action="store_true",
        help="Run Phase 1 + CPU Triage only without Phase-2 VLM repair",
    )
    parser.add_argument(
        "--dry-run-discovery",
        action="store_true",
        help="Inspect discovered models, llama-server binary, and PDF existence without running OCR",
    )
    parser.add_argument("--pipeline-config", type=Path, default=None, help="Path to dual_gpu_pipeline.yaml")
    parser.add_argument("--rag-config", type=Path, default=None, help="Path to rag_settings.yaml")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from per-page/per-block JSONL checkpoints without rerunning completed work",
    )
    parser.add_argument(
        "--checkpoint-sync-dir",
        type=Path,
        default=None,
        help="Optional persistent sync root (e.g. Google Drive) mirrored atomically during execution",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = _build_parser().parse_args(argv)
    pipe_cfg = load_pipeline_config(args.pipeline_config)
    inventory = discover_models(args.models_root, pipe_cfg, profile=args.profile)
    llama_bin = resolve_llama_server_bin(args.llama_server_bin)

    if args.dry_run_discovery:
        payload = {
            "pdf_path": str(args.pdf_path),
            "pdf_exists": args.pdf_path.exists(),
            "llama_server_bin": str(llama_bin) if llama_bin else None,
            "inventory": inventory.summary_dict(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    rag_cfg = load_settings(args.rag_config)
    orch = DualGPUOrchestrator(
        pipeline_config=pipe_cfg,
        rag_settings=rag_cfg,
        inventory=inventory,
        llama_server_bin=llama_bin,
        profile=args.profile,
    )
    res = orch.run(
        args.pdf_path,
        output_dir=args.output_dir,
        dpi=args.dpi,
        page_range=args.page_range,
        ab_test=args.ab_test,
        skip_phase2=args.skip_phase2,
        resume=args.resume,
        checkpoint_sync_dir=args.checkpoint_sync_dir,
    )
    print(
        json.dumps(
            {
                "source_file": res.source_file,
                "output_dir": str(res.output_dir),
                "total_pages_processed": res.total_pages_processed,
                "flagged_blocks_count": res.flagged_blocks_count,
                "auto_verified_count": res.auto_verified_count,
                "require_human_review_count": res.require_human_review_count,
                "elapsed_seconds": res.elapsed_seconds,
                "perf_summary": res.perf_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
