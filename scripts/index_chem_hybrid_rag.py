"""CLI script to index the mined chemical spec corpus into LanceDB and export portable JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from chem_rag_builder.rag_dataset import (
    DEFAULT_CHEMICAL_SECTIONS_DIR,
    DEFAULT_EXTRACTED_CHEMICALS_PATH,
    DEFAULT_OCR_SPEC_C1_DIR,
    DEFAULT_PORTABLE_JSONL_PATH,
    build_hybrid_rag_index,
    reembed_jsonl_to_lancedb,
)
from rag_correction_plug.runtime import load_settings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build LanceDB Hybrid RAG (Dense + FTS) index and export portable hybrid_rag_chunks.jsonl."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to rag_settings.yaml.")
    parser.add_argument("--spec-c1-dir", type=Path, default=DEFAULT_OCR_SPEC_C1_DIR)
    parser.add_argument("--sections-dir", type=Path, default=DEFAULT_CHEMICAL_SECTIONS_DIR)
    parser.add_argument("--extracted-jsonl", type=Path, default=DEFAULT_EXTRACTED_CHEMICALS_PATH)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_PORTABLE_JSONL_PATH)
    parser.add_argument("--force", action="store_true", help="Re-chunk and re-embed all documents.")
    parser.add_argument("--rebuild", action="store_true", help="Drop & recreate rag_chunks table from scratch.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--reembed-jsonl",
        type=Path,
        default=None,
        help="Optional portable hybrid_rag_chunks.jsonl to re-embed directly into LanceDB (Rig 2 ONNX step).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = _build_parser().parse_args(argv)
    settings = load_settings(args.config) if args.config else None

    if args.reembed_jsonl is not None:
        summary = reembed_jsonl_to_lancedb(
            args.reembed_jsonl,
            settings=settings,
            batch_size=args.batch_size,
        )
    else:
        summary = build_hybrid_rag_index(
            settings=settings,
            ocr_spec_c1_dir=args.spec_c1_dir,
            chemical_sections_dir=args.sections_dir,
            extracted_chemicals_path=args.extracted_jsonl,
            output_jsonl_path=args.output_jsonl,
            force=args.force,
            rebuild=args.rebuild,
            batch_size=args.batch_size,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
