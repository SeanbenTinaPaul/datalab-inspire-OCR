"""CLI entrypoint for `rag-correction-plug` (0-VRAM offline Hybrid RAG & Chemical Grounding)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_correction_plug.plug_api import GroundedCorrectionPlugin
from rag_correction_plug.runtime import load_settings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-correction-plug",
        description="0-VRAM Offline Hybrid RAG & Chemical Entity Grounding CLI",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to rag_settings.yaml (defaults to config/rag_settings.yaml).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="Initialize local SQLite FTS5 trigram + DuckDB glossary.")
    p_init.add_argument("--seed", action="store_true", default=True, help="Seed default chemistry/QA records.")

    p_ingest = sub.add_parser("ingest", help="Incrementally ingest a file or folder into LanceDB.")
    p_ingest.add_argument("target", type=Path, help="File or directory path (.md/.html/.json/.docx/.xlsx).")
    p_ingest.add_argument("--force", action="store_true", help="Force re-indexing even if SHA-256 matches.")

    p_query = sub.add_parser("query", help="Run Dual-Engine retrieval (Entity Lookup + Hybrid RAG + Rerank).")
    p_query.add_argument("span", type=str, help="Garbled or raw OCR span to ground.")
    p_query.add_argument("--context", type=str, default="", help="Optional surrounding document context.")

    p_prompt = sub.add_parser("build-prompt", help="Build schema-locked OCR correction prompt JSON for a block.")
    p_prompt.add_argument("block_json", type=str, help="Inline JSON string or path to OCR block .json file.")

    sub.add_parser("status", help="Inspect offline env flags, glossary stats, and indexed chunk counts.")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = _build_parser().parse_args(argv)
    settings = load_settings(args.config)
    plugin = GroundedCorrectionPlugin(settings=settings)

    if args.command == "init-db":
        count = plugin.chem_store.seed_default_analytical_chemistry_glossary()
        stats = plugin.chem_store.query_duckdb_stats()
        print(json.dumps({"seeded": count, "duckdb_stats": stats}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ingest":
        target = args.target.resolve()
        if target.is_dir():
            results = plugin.ingest_directory(target, force=args.force)
            print(json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=2))
        else:
            res = plugin.ingest_file(target, force=args.force)
            print(res.model_dump_json(indent=2))
        return 0

    if args.command == "query":
        payload = plugin.retrieve_grounding_context(args.span, surrounding_context=args.context)
        print(payload.model_dump_json(indent=2))
        return 0

    if args.command == "build-prompt":
        p = Path(args.block_json)
        block_dict = json.loads(p.read_text(encoding="utf-8")) if p.exists() else json.loads(args.block_json)
        req = plugin.build_grounded_correction_request(block_dict)
        print(json.dumps(req, ensure_ascii=False, indent=2))
        return 0

    if args.command == "status":
        print(
            json.dumps(
                {
                    "embedder_backend": plugin.embedder.backend_name,
                    "reranker_backend": plugin.reranker.backend_name,
                    "glossary_entities": plugin.chem_store.count_entities(),
                    "duckdb_stats": plugin.chem_store.query_duckdb_stats(),
                    "indexed_chunks": plugin.indexer.count_chunks(),
                    "lancedb_dir": str(settings.lancedb_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
