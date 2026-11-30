"""Operational audit, recovery, sample-rendering, and verification tool for OCR -> Hybrid RAG."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import io
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any

import duckdb
import lancedb
import pypdfium2 as pdfium

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chem_rag_builder.ocr_client import (  # noqa: E402
    CheckpointRecord,
    GeminiOCRClient,
    OCRCheckpointStore,
    _extract_response_text,
    atomic_write_text,
    clean_ocr_markdown,
    compute_sha256,
    is_valid_cas,
    load_ocr_env_config,
    markdown_to_marker_json,
    score_chemical_representation,
)
from rag_correction_plug.ingest.parsers import parse_ocr_output  # noqa: E402

_PUA_RE = re.compile(r"[\uf700-\uf7ff]")
_C_DRIVE_RE = re.compile(r"(?<![A-Za-z])C:[\\/]")


def _load_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _connect_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.resolve().as_posix()
    try:
        conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=15.0)
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError:
        return sqlite3.connect(f"file:{resolved}?immutable=1", uri=True)


def _known_env_secrets(project_root: Path, extra_env_path: Path | None = None) -> list[str]:
    secrets: list[str] = []
    candidates = [project_root / ".env"]
    if extra_env_path is not None and extra_env_path not in candidates:
        candidates.append(extra_env_path)
    for ep in candidates:
        if ep.exists():
            try:
                key = load_ocr_env_config(ep).api_key.get_secret_value()
                if key and key not in secrets:
                    secrets.append(key)
            except Exception:
                pass
    return secrets


def collect_status(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Return a compact JSON resume snapshot across manifest, OCR checkpoint, glossary, and LanceDB."""
    root = Path(project_root).resolve()
    data_dir = root / "data"
    corpus_dir = data_dir / "chem_corpus"
    manifest_rows = _load_manifest_rows(corpus_dir / "corpus_manifest.jsonl")

    manifest_by_tier = Counter(str(r.get("chem_tier") or "unknown") for r in manifest_rows)
    manifest_by_col = Counter(str(r.get("collection") or "unknown") for r in manifest_rows)

    ckpt_path = corpus_dir / "ocr_checkpoint.sqlite"
    ckpt_status: Counter[str] = Counter()
    ckpt_models: Counter[str] = Counter()
    ckpt_cols: Counter[str] = Counter()
    done_paths: set[str] = set()
    failed_items: list[dict[str, Any]] = []

    if ckpt_path.exists():
        conn = _connect_sqlite_ro(ckpt_path)
        try:
            for st, cnt in conn.execute("SELECT status, COUNT(*) FROM ocr_checkpoints GROUP BY status").fetchall():
                ckpt_status[str(st)] = int(cnt)
            for mod, cnt in conn.execute(
                "SELECT model_used, COUNT(*) FROM ocr_checkpoints WHERE status='completed' GROUP BY model_used"
            ).fetchall():
                ckpt_models[str(mod or "")] = int(cnt)
            for col, cnt in conn.execute(
                "SELECT collection, COUNT(*) FROM ocr_checkpoints WHERE status='completed' GROUP BY collection"
            ).fetchall():
                ckpt_cols[str(col)] = int(cnt)
            for (sp,) in conn.execute("SELECT source_path FROM ocr_checkpoints WHERE status='completed'").fetchall():
                done_paths.add(str(Path(sp).resolve()))
            for sp, col, stem, tier, err in conn.execute(
                "SELECT source_path, collection, stem, chem_tier, error FROM ocr_checkpoints WHERE status!='completed'"
            ).fetchall():
                failed_items.append(
                    {"source_path": sp, "collection": col, "stem": stem, "chem_tier": tier, "error": err}
                )
        finally:
            conn.close()

    remaining_by_tier: Counter[str] = Counter()
    for rec in manifest_rows:
        raw_p = rec.get("source_path") or rec.get("file_path") or rec.get("path")
        if not raw_p:
            continue
        if str(Path(str(raw_p)).resolve()) not in done_paths:
            remaining_by_tier[str(rec.get("chem_tier") or "unknown")] += 1

    sqlite_entities = 0
    glossary_sqlite = data_dir / "chem_glossary.sqlite"
    if glossary_sqlite.exists():
        sconn = _connect_sqlite_ro(glossary_sqlite)
        try:
            row = sconn.execute("SELECT COUNT(*) FROM chemical_glossary").fetchone()
            sqlite_entities = int(row[0]) if row else 0
        except sqlite3.OperationalError:
            sqlite_entities = 0
        finally:
            sconn.close()

    duck_entities = 0
    duck_with_cas = 0
    glossary_duck = data_dir / "chem_analytics.duckdb"
    if glossary_duck.exists():
        dcon = duckdb.connect(str(glossary_duck), read_only=True)
        try:
            drow = dcon.execute(
                "SELECT COUNT(*), SUM(CASE WHEN cas_no != 'N/A' THEN 1 ELSE 0 END) FROM chem_glossary_analytics"
            ).fetchone()
            if drow:
                duck_entities = int(drow[0] or 0)
                duck_with_cas = int(drow[1] or 0)
        except Exception:
            pass
        finally:
            dcon.close()

    lancedb_chunks = 0
    lancedb_dir = data_dir / "lancedb"
    if lancedb_dir.exists():
        try:
            db = lancedb.connect(str(lancedb_dir))
            names = db.list_tables().tables if hasattr(db, "list_tables") else db.table_names()
            if "rag_chunks" in names:
                lancedb_chunks = int(db.open_table("rag_chunks").count_rows())
        except Exception:
            lancedb_chunks = 0

    jsonl_path = corpus_dir / "hybrid_rag_chunks.jsonl"
    jsonl_chunks = (
        sum(1 for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        if jsonl_path.exists()
        else 0
    )

    sections_dir = corpus_dir / "chemical_sections_md"
    curated_md_count = sum(1 for p in sections_dir.rglob("*.md") if p.is_file()) if sections_dir.exists() else 0

    return {
        "project_root": str(root),
        "manifest": {
            "total_pdfs": len(manifest_rows),
            "by_tier": dict(manifest_by_tier),
            "by_collection": dict(manifest_by_col),
        },
        "ocr_checkpoint": {
            "by_status": dict(ckpt_status),
            "completed_by_collection": dict(ckpt_cols),
            "completed_models": dict(ckpt_models),
            "remaining_by_tier": dict(remaining_by_tier),
            "non_completed_items": failed_items[:25],
        },
        "glossary": {
            "sqlite_entities": sqlite_entities,
            "duckdb_entities": duck_entities,
            "duckdb_with_cas": duck_with_cas,
            "curated_markdown_count": curated_md_count,
        },
        "hybrid_rag": {
            "lancedb_chunks": lancedb_chunks,
            "portable_jsonl_chunks": jsonl_chunks,
            "parity_ok": lancedb_chunks == jsonl_chunks and lancedb_chunks > 0,
        },
    }


def run_audit(project_root: Path = PROJECT_ROOT, *, extra_env_path: Path | None = None) -> dict[str, Any]:
    """Audit all completed OCR outputs for empty parses, Thai PUA glyphs, secret leaks, and short text."""
    root = Path(project_root).resolve()
    ckpt_path = root / "data" / "chem_corpus" / "ocr_checkpoint.sqlite"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"OCR checkpoint not found: {ckpt_path}")

    secrets = _known_env_secrets(root, extra_env_path=extra_env_path)
    conn = _connect_sqlite_ro(ckpt_path)
    try:
        rows = conn.execute(
            "SELECT collection, stem, chem_tier, page_count, md_path, json_path, model_used "
            "FROM ocr_checkpoints WHERE status='completed'"
        ).fetchall()
    finally:
        conn.close()

    parse_empty: list[tuple[str, str, str]] = []
    pua_hits: list[tuple[str, str]] = []
    secret_hits: list[tuple[str, str]] = []
    short_docs: list[dict[str, Any]] = []
    non_stop: list[dict[str, Any]] = []
    table_docs = 0
    thai_digit_docs = 0

    for col, stem, tier, pages, md_s, js_s, model_used in rows:
        md_p = Path(md_s)
        js_p = Path(js_s)
        if not md_p.exists() or not js_p.exists():
            parse_empty.append((col, stem, "missing_file"))
            continue

        md_txt = md_p.read_text(encoding="utf-8", errors="replace")
        js_txt = js_p.read_text(encoding="utf-8", errors="replace")
        if any(sec in md_txt or sec in js_txt for sec in secrets):
            secret_hits.append((col, stem))
        if _PUA_RE.search(md_txt):
            pua_hits.append((col, stem))

        p_md = parse_ocr_output(md_p)
        p_js = parse_ocr_output(js_p)
        if not p_md.raw_markdown_html.strip() or not p_js.raw_markdown_html.strip():
            parse_empty.append((col, stem, "empty_parsed"))

        non_ws = len(re.sub(r"\s+", "", md_txt))
        if non_ws < 100 or (int(pages or 1) >= 2 and non_ws < 120 * int(pages or 1)):
            short_docs.append(
                {
                    "collection": col,
                    "stem": stem,
                    "chem_tier": tier,
                    "pages": pages,
                    "non_ws_chars": non_ws,
                    "model_used": model_used,
                }
            )
        if "<table" in md_txt.lower():
            table_docs += 1
        if re.search(r"[๐-๙]", md_txt):
            thai_digit_docs += 1

        try:
            js_obj = json.loads(js_txt)
            fr = ((js_obj.get("metadata") or {}).get("usage") or {}).get("finish_reasons") or []
            if any(x != "STOP" for x in fr):
                non_stop.append({"collection": col, "stem": stem, "finish_reasons": fr, "model_used": model_used})
        except Exception:
            pass

    return {
        "completed_checked": len(rows),
        "parse_empty_count": len(parse_empty),
        "parse_empty": parse_empty[:20],
        "pua_hit_count": len(pua_hits),
        "pua_hits": pua_hits[:20],
        "secret_hit_count": len(secret_hits),
        "secret_hits": secret_hits[:20],
        "table_docs": table_docs,
        "thai_digit_docs": thai_digit_docs,
        "non_stop_count": len(non_stop),
        "non_stop": non_stop[:20],
        "short_doc_count": len(short_docs),
        "short_docs": short_docs[:25],
    }


def recover_dedup(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Recover failed/missing manifest PDFs whose SHA-256 matches an already-completed checkpoint entry."""
    root = Path(project_root).resolve()
    corpus_dir = root / "data" / "chem_corpus"
    out_dir = corpus_dir / "ocr_outputs"
    ckpt_db = corpus_dir / "ocr_checkpoint.sqlite"
    store = OCRCheckpointStore(ckpt_db)
    manifest_rows = _load_manifest_rows(corpus_dir / "corpus_manifest.jsonl")

    conn = sqlite3.connect(ckpt_db)
    try:
        completed_by_sha: dict[str, tuple[str, str, int, str]] = {}
        done_paths: set[str] = set()
        for sp, sha, md_p, pages, mod in conn.execute(
            "SELECT source_path, source_sha256, md_path, page_count, model_used FROM ocr_checkpoints WHERE status='completed'"
        ).fetchall():
            done_paths.add(str(Path(sp).resolve()))
            if sha and md_p and Path(md_p).exists() and sha not in completed_by_sha:
                completed_by_sha[sha] = (sp, md_p, int(pages or 1), str(mod or ""))
    finally:
        conn.close()

    recovered: list[str] = []
    for rec in manifest_rows:
        raw_p = rec.get("source_path") or rec.get("file_path") or rec.get("path")
        if not raw_p:
            continue
        pdf_path = Path(str(raw_p)).resolve()
        if str(pdf_path) in done_paths or not pdf_path.exists():
            continue
        sha = str(rec.get("sha256") or "") or compute_sha256(pdf_path)
        match = completed_by_sha.get(sha)
        if not match:
            continue

        donor_sp, donor_md_p, donor_pages, donor_model = match
        col = str(rec.get("collection") or pdf_path.parent.name)
        stem = str(rec.get("stem") or pdf_path.stem)
        tier = str(rec.get("chem_tier") or "")
        source_root = str(rec.get("source_root") or "downloads")

        md_txt = Path(donor_md_p).read_text(encoding="utf-8")
        metrics = score_chemical_representation(md_txt)
        mjson = markdown_to_marker_json(
            md_txt,
            source_path=pdf_path,
            source_sha256=sha,
            collection=col,
            extraction_method="gemini_ocr_sha256_dedup",
            page_count=donor_pages,
            model_used=donor_model,
            usage={"dedup_from": donor_sp},
            quality_metrics=metrics,
        )
        mjson.setdefault("metadata", {})["source_root"] = source_root

        md_out = out_dir / col / f"{stem}.md"
        js_out = out_dir / col / f"{stem}.json"
        atomic_write_text(md_out, md_txt)
        atomic_write_text(js_out, json.dumps(mjson, ensure_ascii=False, indent=2))
        if not parse_ocr_output(md_out).raw_markdown_html.strip() or not parse_ocr_output(js_out).raw_markdown_html.strip():
            raise ValueError(f"parse_ocr_output empty after dedup recovery for {col}/{stem}")

        store.upsert(
            CheckpointRecord(
                source_path=str(pdf_path),
                collection=col,
                stem=stem,
                source_sha256=sha,
                chem_tier=tier,
                triage_ocr_status=str(rec.get("ocr_status") or "needs_ocr"),
                extraction_method="gemini_ocr_sha256_dedup",
                status="completed",
                page_count=donor_pages,
                md_path=str(md_out),
                json_path=str(js_out),
                model_used=donor_model,
                quality_metrics=metrics,
            )
        )
        done_paths.add(str(pdf_path))
        recovered.append(f"{col}/{stem}")

    if recovered:
        with sqlite3.connect(ckpt_db, timeout=30.0) as wconn:
            wconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    return {"recovered_count": len(recovered), "recovered": recovered}


async def _recover_png_async(
    project_root: Path,
    *,
    env_path: Path,
    stems: list[str] | None = None,
    force: bool = False,
    dpi: int = 192,
    models: list[str] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    corpus_dir = root / "data" / "chem_corpus"
    out_dir = corpus_dir / "ocr_outputs"
    ckpt_db = corpus_dir / "ocr_checkpoint.sqlite"
    store = OCRCheckpointStore(ckpt_db)
    cfg = load_ocr_env_config(env_path)
    models_to_try = models or ["gemini-3-flash-preview", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

    conn = sqlite3.connect(ckpt_db)
    try:
        if stems:
            placeholders = ",".join("?" for _ in stems)
            query = (
                f"SELECT source_path, collection, stem, chem_tier, triage_ocr_status, status "
                f"FROM ocr_checkpoints WHERE stem IN ({placeholders})"
            )
            rows = conn.execute(query, stems).fetchall()
        else:
            rows = conn.execute(
                "SELECT source_path, collection, stem, chem_tier, triage_ocr_status, status "
                "FROM ocr_checkpoints WHERE status!='completed'"
            ).fetchall()
    finally:
        conn.close()

    targets = [r for r in rows if force or r[5] != "completed"]
    if not targets:
        return {"recovered_count": 0, "recovered": []}

    recovered: list[str] = []
    async with GeminiOCRClient(
        cfg, max_rpm=12, concurrency=1, max_retries=2, timeout_seconds=60.0, thinking_level="low"
    ) as client:
        http_client, _ = client._build_client_if_needed()
        for sp, col, stem, tier, triage_status, _st in targets:
            pdf_path = Path(sp).resolve()
            if not pdf_path.exists():
                continue
            sha = compute_sha256(pdf_path)
            doc = pdfium.PdfDocument(str(pdf_path))
            page_pngs: list[bytes] = []
            scale = dpi / 72.0
            try:
                page_count = len(doc)
                for idx in range(page_count):
                    page = doc[idx]
                    try:
                        buf = io.BytesIO()
                        page.render(scale=scale).to_pil().convert("RGB").save(buf, format="PNG")
                        page_pngs.append(buf.getvalue())
                    finally:
                        page.close()
            finally:
                doc.close()

            t0 = time.monotonic()
            pt = ot = tt = 0
            model_used = cfg.model
            page_parts: list[str] = []
            finish_reasons: list[str] = []

            for page_idx, png_bytes in enumerate(page_pngs, start=1):
                prompt = (
                    f"Convert this scanned Thai government specification page image (page {page_idx}) into ONE clean "
                    "Markdown/HTML transcription. Use HTML <table> with <thead>/<tbody> and colspan/rowspan ONLY for "
                    "genuine multi-column tables; do NOT duplicate numbered prose in both a pipe table and an HTML table. "
                    "Preserve Thai digits (๐-๙) vs Arabic digits (0-9), CAS numbers, formulas, units, and all items. "
                    f"Prefix with `<!-- page: {page_idx} -->`. Output Markdown/HTML only."
                )
                page_txt = None
                for m_name in models_to_try:
                    ep = cfg.endpoint_for_model(m_name)
                    payload = client._build_generate_payload(
                        prompt=prompt,
                        png_pages=[png_bytes],
                        include_media_resolution=True,
                        include_thinking_config=True,
                    )
                    try:
                        resp = await client._request_with_retry(
                            http_client, "POST", ep, headers={"Content-Type": "application/json"}, json_body=payload
                        )
                        data = resp.json()
                        txt, finish = _extract_response_text(data)
                        usage = data.get("usageMetadata") or {}
                        pt += int(usage.get("promptTokenCount") or 0)
                        ot += int(usage.get("candidatesTokenCount") or 0)
                        tt += int(usage.get("totalTokenCount") or 0)
                        model_used = str(data.get("modelVersion") or m_name)
                        finish_reasons.append(finish)
                        page_txt = txt
                        break
                    except Exception:
                        continue
                if not page_txt:
                    raise RuntimeError(f"Failed PNG recovery on {col}/{stem} page {page_idx}")
                if f"<!-- page: {page_idx} -->" not in page_txt:
                    page_txt = f"<!-- page: {page_idx} -->\n\n{page_txt}"
                page_parts.append(page_txt)

            combined_md = clean_ocr_markdown("\n\n".join(page_parts))
            elapsed = round(time.monotonic() - t0, 3)
            metrics = score_chemical_representation(combined_md)
            mjson = markdown_to_marker_json(
                combined_md,
                source_path=pdf_path,
                source_sha256=sha,
                collection=col,
                extraction_method="gemini_ocr_png_per_page",
                page_count=page_count,
                model_used=model_used,
                usage={"prompt_tokens": pt, "output_tokens": ot, "total_tokens": tt, "finish_reasons": finish_reasons},
                quality_metrics=metrics,
            )
            md_out = out_dir / col / f"{stem}.md"
            js_out = out_dir / col / f"{stem}.json"
            atomic_write_text(md_out, combined_md)
            atomic_write_text(js_out, json.dumps(mjson, ensure_ascii=False, indent=2))
            if not parse_ocr_output(md_out).raw_markdown_html.strip():
                raise ValueError(f"Empty parse after PNG recovery for {col}/{stem}")

            store.upsert(
                CheckpointRecord(
                    source_path=str(pdf_path),
                    collection=col,
                    stem=stem,
                    source_sha256=sha,
                    chem_tier=tier or "",
                    triage_ocr_status=triage_status or "needs_ocr",
                    extraction_method="gemini_ocr_png_per_page",
                    status="completed",
                    page_count=page_count,
                    md_path=str(md_out),
                    json_path=str(js_out),
                    model_used=model_used,
                    prompt_tokens=pt,
                    output_tokens=ot,
                    total_tokens=tt,
                    elapsed_seconds=elapsed,
                    quality_metrics=metrics,
                )
            )
            recovered.append(f"{col}/{stem}")

    if recovered:
        with sqlite3.connect(ckpt_db, timeout=30.0) as wconn:
            wconn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    return {"recovered_count": len(recovered), "recovered": recovered}


def render_samples(
    project_root: Path = PROJECT_ROOT,
    *,
    count: int = 8,
    seed: int = 42,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Render stratified page-1 PNGs across tiers/tables/Thai digits for visual read_file inspection."""
    root = Path(project_root).resolve()
    ckpt_path = root / "data" / "chem_corpus" / "ocr_checkpoint.sqlite"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"OCR checkpoint not found: {ckpt_path}")

    target_dir = (out_dir or (root / "data" / "chem_corpus" / "_audit_pngs")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    conn = _connect_sqlite_ro(ckpt_path)
    try:
        rows = conn.execute(
            "SELECT source_path, collection, stem, chem_tier, md_path, quality_metrics_json "
            "FROM ocr_checkpoints WHERE status='completed'"
        ).fetchall()
    finally:
        conn.close()

    rng = random.Random(seed)
    pools: dict[str, list[Any]] = {
        "chem_core": [],
        "chem_secondary": [],
        "non_chemical": [],
        "table": [],
        "thai_digits": [],
    }
    for r in rows:
        tier = str(r[3] or "unknown")
        if tier in pools:
            pools[tier].append(r)
        qm = json.loads(r[5] or "{}")
        if qm.get("html_table_count", 0) > 0:
            pools["table"].append(r)
        if qm.get("thai_digit_count", 0) >= 5:
            pools["thai_digits"].append(r)

    chosen: list[tuple[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for tag in ("chem_core", "chem_secondary", "non_chemical", "table", "thai_digits"):
        pool = list(pools[tag])
        rng.shuffle(pool)
        for r in pool:
            key = (r[1], r[2])
            if key not in seen and Path(r[0]).exists():
                seen.add(key)
                chosen.append((tag, r))
                break

    flat = [r for r in rows if (r[1], r[2]) not in seen and Path(r[0]).exists()]
    rng.shuffle(flat)
    for r in flat:
        if len(chosen) >= count:
            break
        chosen.append((str(r[3] or "sample"), r))

    rendered: list[dict[str, str]] = []
    for tag, (sp, col, stem, tier, md_p, _qm) in chosen[:count]:
        doc = pdfium.PdfDocument(sp)
        try:
            page = doc[0]
            try:
                out_png = target_dir / f"{tag}__{col}__{stem}_p1.png"
                page.render(scale=160.0 / 72.0).to_pil().convert("RGB").save(out_png, format="PNG")
                rendered.append(
                    {"label": tag, "png": str(out_png), "md": str(md_p), "collection": col, "stem": stem, "tier": tier}
                )
            finally:
                page.close()
        finally:
            doc.close()

    return {"out_dir": str(target_dir), "rendered": rendered}


def verify_dataset(project_root: Path = PROJECT_ROOT, *, extra_env_path: Path | None = None) -> dict[str, Any]:
    """Verify secret hygiene, zero C: writes, CAS mod-10 integrity, 1:1 LanceDB parity, and zero non_chemical leaks."""
    root = Path(project_root).resolve()
    secrets = _known_env_secrets(root, extra_env_path=extra_env_path)

    secret_hits: list[str] = []
    c_drive_hits: list[str] = []
    scan_targets = [
        root / "src" / "chem_rag_builder",
        root / "scripts",
        root / "config",
        root / "docs" / "VIEW_DATASET.md",
        root / "docs" / "HYBRID_RAG_WORKFLOW.md",
        root / "view_dataset.bat",
        root / "tests" / "test_chem_rag_builder.py",
    ]
    for target in scan_targets:
        if not target.exists():
            continue
        files = [target] if target.is_file() else [
            f for f in target.rglob("*") if f.is_file() and f.suffix.lower() in (".py", ".txt", ".yaml", ".md", ".bat", ".json")
        ]
        for f in files:
            txt = f.read_text(encoding="utf-8", errors="replace")
            if any(sec in txt for sec in secrets):
                secret_hits.append(str(f))
            if f.parent.name != "tests" and _C_DRIVE_RE.search(txt):
                c_drive_hits.append(str(f))

    data_dir = root / "data"
    if data_dir.exists():
        for f in data_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in (".md", ".json", ".jsonl"):
                txt = f.read_text(encoding="utf-8", errors="replace")
                if any(sec in txt for sec in secrets):
                    secret_hits.append(str(f))

    status_info = collect_status(root)
    bad_sql_cas: list[tuple[str, str]] = []
    sql_path = data_dir / "chem_glossary.sqlite"
    if sql_path.exists():
        sconn = _connect_sqlite_ro(sql_path)
        try:
            for cid, cas in sconn.execute("SELECT chem_id, cas_no FROM chemical_glossary").fetchall():
                if cas != "N/A" and not is_valid_cas(cas):
                    bad_sql_cas.append((cid, cas))
        finally:
            sconn.close()

    bad_duck_cas: list[tuple[str, str]] = []
    duck_path = data_dir / "chem_analytics.duckdb"
    if duck_path.exists():
        dcon = duckdb.connect(str(duck_path), read_only=True)
        try:
            for cid, cas in dcon.execute("SELECT chem_id, cas_no FROM chem_glossary_analytics").fetchall():
                if cas != "N/A" and not is_valid_cas(cas):
                    bad_duck_cas.append((cid, cas))
        finally:
            dcon.close()

    jsonl_path = data_dir / "chem_corpus" / "hybrid_rag_chunks.jsonl"
    jsonl_rows = (
        [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if jsonl_path.exists()
        else []
    )
    jsonl_ids = {str(r["chunk_id"]) for r in jsonl_rows}

    lance_ids: set[str] = set()
    lancedb_dir = data_dir / "lancedb"
    if lancedb_dir.exists():
        db = lancedb.connect(str(lancedb_dir))
        names = db.list_tables().tables if hasattr(db, "list_tables") else db.table_names()
        if "rag_chunks" in names:
            tbl = db.open_table("rag_chunks")
            col_vals = tbl.to_arrow().select(["chunk_id"]).to_pylist()
            lance_ids = {str(r["chunk_id"]) for r in col_vals}

    manifest_rows = _load_manifest_rows(data_dir / "chem_corpus" / "corpus_manifest.jsonl")
    non_chem_stems = {
        str(r.get("stem") or "")
        for r in manifest_rows
        if str(r.get("chem_tier") or "") == "non_chemical"
    }
    non_chem_leaks = [
        str(r.get("spec_code") or "")
        for r in jsonl_rows
        if str(r.get("spec_code") or "") in non_chem_stems
        or str(r.get("spec_code") or "").startswith("dd69-")
    ]

    parity_diff = len(lance_ids ^ jsonl_ids)
    manifest_total = status_info["manifest"]["total_pdfs"]
    ckpt_completed = status_info["ocr_checkpoint"]["by_status"].get("completed", 0)
    all_ocr_done = (manifest_total == 0) or (ckpt_completed >= manifest_total and not status_info["ocr_checkpoint"]["non_completed_items"])

    ok = (
        not secret_hits
        and not c_drive_hits
        and not bad_sql_cas
        and not bad_duck_cas
        and parity_diff == 0
        and len(lance_ids) > 0
        and not non_chem_leaks
        and all_ocr_done
    )
    return {
        "ok": ok,
        "secret_hits": secret_hits,
        "c_drive_hits": c_drive_hits,
        "bad_sql_cas": bad_sql_cas,
        "bad_duck_cas": bad_duck_cas,
        "lancedb_chunks": len(lance_ids),
        "jsonl_chunks": len(jsonl_ids),
        "parity_diff_count": parity_diff,
        "non_chem_leaks_in_rag": non_chem_leaks,
        "manifest_total_pdfs": manifest_total,
        "ocr_completed": ckpt_completed,
        "all_ocr_done": all_ocr_done,
        "glossary_sqlite_entities": status_info["glossary"]["sqlite_entities"],
        "glossary_duckdb_entities": status_info["glossary"]["duckdb_entities"],
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit, recover, render spot-check samples, and verify OCR -> Hybrid RAG.")
    p.add_argument("--mode", required=True, choices=["status", "audit", "recover-dedup", "recover-png", "render-samples", "verify"])
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--env-path", type=Path, default=None)
    p.add_argument("--extra-env", type=Path, default=Path(r"E:\side_projects\spec_downloader\.env"))
    p.add_argument("--stems", default="", help="Comma-separated stems for recover-png.")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dpi", type=int, default=192)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = _build_parser().parse_args(argv)
    root = args.project_root.resolve()
    env_p = args.env_path or (root / ".env")
    extra_env = args.extra_env if args.extra_env and args.extra_env.exists() else None

    if args.mode == "status":
        res = collect_status(root)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.mode == "audit":
        res = run_audit(root, extra_env_path=extra_env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 1 if (res["parse_empty_count"] or res["secret_hit_count"]) else 0
    if args.mode == "recover-dedup":
        res = recover_dedup(root)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.mode == "recover-png":
        stems = [s.strip() for s in args.stems.split(",") if s.strip()] or None
        res = asyncio.run(_recover_png_async(root, env_path=env_p, stems=stems, force=args.force, dpi=args.dpi))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.mode == "render-samples":
        res = render_samples(root, count=args.count, seed=args.seed, out_dir=args.out_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.mode == "verify":
        res = verify_dataset(root, extra_env_path=extra_env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
