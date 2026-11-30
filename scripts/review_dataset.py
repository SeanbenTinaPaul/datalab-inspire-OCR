"""Launch DuckDB local web UI over the chem Hybrid RAG dataset (review tool)."""
import sys
import time
from pathlib import Path

import duckdb


def main() -> int:
    root = Path(__file__).resolve().parents[1] / "data"
    analytics_db = root / "chem_analytics.duckdb"
    chunks_jsonl = root / "chem_corpus" / "hybrid_rag_chunks.jsonl"
    extracted_jsonl = root / "chem_corpus" / "extracted_chemicals.jsonl"
    manifest_jsonl = root / "chem_corpus" / "corpus_manifest.jsonl"

    missing = [p for p in (analytics_db, chunks_jsonl, extracted_jsonl) if not p.is_file()]
    if missing:
        for path in missing:
            print(f"[ERROR] Missing required dataset file: {path}", file=sys.stderr)
        return 1

    # In-memory connection: never modifies or keeps file locks on dataset files.
    con = duckdb.connect()
    con.execute(f"ATTACH '{analytics_db.as_posix()}' AS _src (READ_ONLY)")
    con.execute("CREATE SCHEMA glossary")
    con.execute(
        "CREATE TABLE glossary.chem_glossary_analytics AS SELECT * FROM _src.chem_glossary_analytics"
    )
    con.execute("DETACH _src")

    con.execute(
        f"CREATE OR REPLACE VIEW chunks AS SELECT * FROM read_json_auto('{chunks_jsonl.as_posix()}')"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW extracted_chemicals AS SELECT * FROM read_json_auto('{extracted_jsonl.as_posix()}')"
    )
    has_manifest = manifest_jsonl.is_file()
    if has_manifest:
        con.execute(
            f"CREATE OR REPLACE VIEW manifest AS SELECT * FROM read_json_auto('{manifest_jsonl.as_posix()}')"
        )

    chunks_count = con.sql("SELECT count(*) FROM chunks").fetchall()[0][0]
    by_collection = con.sql(
        "SELECT collection, count(*) FROM chunks GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall()
    extracted_count = con.sql("SELECT count(*) FROM extracted_chemicals").fetchall()[0][0]
    glossary_count = con.sql(
        "SELECT count(*) FROM glossary.chem_glossary_analytics"
    ).fetchall()[0][0]

    print(f"duckdb: {duckdb.__version__}")
    print(f"chunks: {chunks_count}")
    print(f"by collection: {by_collection}")
    print(f"extracted_chemicals: {extracted_count}")
    print(f"glossary: {glossary_count}")
    if has_manifest:
        manifest_count = con.sql("SELECT count(*) FROM manifest").fetchall()[0][0]
        print(f"manifest: {manifest_count}")

    if "--ui" in sys.argv:
        con.execute("CALL start_ui()")
        print("UI running (default http://localhost:4213); Ctrl+C to stop", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
