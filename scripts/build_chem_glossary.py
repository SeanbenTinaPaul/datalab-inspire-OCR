"""CLI script to mine OCR chemical specs, validate CAS mod-10, and build the DLD glossary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chem_rag_builder.chem_miner import mine_ocr_corpus


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mine converted DLD chemical & equipment OCR outputs into glossary SQLite/DuckDB and curated Markdown."
    )
    parser.add_argument(
        "--ocr-outputs",
        type=Path,
        default=PROJECT_ROOT / "data" / "chem_corpus" / "ocr_outputs",
        help="Root directory of OCR .md/.json outputs.",
    )
    parser.add_argument(
        "--extracted-jsonl",
        type=Path,
        default=PROJECT_ROOT / "data" / "chem_corpus" / "extracted_chemicals.jsonl",
        help="Output JSONL path for deduplicated extracted chemical entities.",
    )
    parser.add_argument(
        "--chemical-sections-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "chem_corpus" / "chemical_sections_md",
        help="Output directory for chemical-part filtered Markdown from equipment/kit specs.",
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "chem_glossary.sqlite",
        help="Path to SQLite FTS5 chemical glossary.",
    )
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "chem_analytics.duckdb",
        help="Path to DuckDB analytical glossary mirror.",
    )
    parser.add_argument(
        "--custom-dict",
        type=Path,
        default=PROJECT_ROOT / "config" / "custom_chem_thai_words.txt",
        help="Path to ThaiChemTokenizer custom chemical dictionary.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "chem_corpus" / "corpus_manifest.jsonl",
        help="Optional corpus manifest JSONL from corpus-scout.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional JSON file path to save the mining summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    summary = mine_ocr_corpus(
        ocr_outputs_dir=args.ocr_outputs.resolve(),
        extracted_jsonl_path=args.extracted_jsonl.resolve(),
        chemical_sections_dir=args.chemical_sections_dir.resolve(),
        sqlite_path=args.sqlite_path.resolve(),
        duckdb_path=args.duckdb_path.resolve(),
        custom_dict_path=args.custom_dict.resolve(),
        manifest_path=args.manifest.resolve() if args.manifest else None,
    )
    if args.summary_out:
        out_p = args.summary_out.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
