"""Batch & benchmark CLI for .env OCR ingestion into Marker-compatible .md/.json outputs.

Prioritizes `chem_core` PDFs across both `downloads` (spec-c1, spec-t, spec-g) and
`downloads_science` (spec-khruphanth-withyasastr-pi-2569), compares `.env` Gemini OCR
against clean digital extraction on sample files, checkpoints SHA-256 state in SQLite,
and gracefully halts with exit code 2 if an API rate/quota wall is encountered.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chem_rag_builder.ocr_client import (  # noqa: E402
    DEFAULT_ENV_PATH,
    CheckpointRecord,
    GeminiOCRClient,
    OCRCheckpointStore,
    OCRQuotaExhaustedError,
    atomic_write_text,
    compute_sha256,
    extract_pdf_digital_text,
    load_ocr_env_config,
    markdown_to_marker_json,
    redact_secret,
    score_chemical_representation,
)

DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "chem_corpus" / "corpus_manifest.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "chem_corpus" / "ocr_outputs"
DEFAULT_CHECKPOINT_DB = PROJECT_ROOT / "data" / "chem_corpus" / "ocr_checkpoint.sqlite"
DEFAULT_BENCHMARK_REPORT = PROJECT_ROOT / "data" / "chem_corpus" / "ocr_vs_digital_benchmark.json"

_MULTI_COL_SPACE_RE = re.compile(r"\S\s{3,}\S")


@dataclass
class ManifestItem:
    """Normalized manifest entry across potential scout field naming conventions."""

    source_path: Path
    collection: str
    source_root: str
    stem: str
    ocr_status: str
    chem_tier: str
    page_count: int
    has_tables: bool
    manifest_sha256: str
    catalog_code: str = ""
    catalog_title: str = ""


def _infer_collection_and_root(path: Path, raw: dict[str, Any]) -> tuple[str, str]:
    col = str(raw.get("collection") or raw.get("subdomain") or raw.get("subdir") or "").strip()
    root_label = str(raw.get("source_root") or raw.get("source") or raw.get("dataset") or "").strip()
    parts_low = [p.lower() for p in path.parts]
    if not root_label:
        if "downloads_science" in parts_low:
            root_label = "downloads_science"
        elif "downloads" in parts_low:
            root_label = "downloads"
        else:
            root_label = path.parent.parent.name if path.parent.parent else "unknown"
    if not col:
        col = path.parent.name or "unknown"
    return col, root_label


def load_manifest(manifest_path: Path) -> list[ManifestItem]:
    """Load and normalize `corpus_manifest.jsonl` records."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Corpus manifest not found: {manifest_path}")

    items: list[ManifestItem] = []
    for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        raw = json.loads(line)
        path_val = raw.get("source_path") or raw.get("file_path") or raw.get("path")
        if not path_val:
            raise ValueError(f"Manifest line {line_no} missing source_path/file_path/path.")
        path = Path(str(path_val))
        col, root_label = _infer_collection_and_root(path, raw)
        ocr_status = str(raw.get("ocr_status") or raw.get("status") or "needs_ocr").strip()
        chem_tier = str(raw.get("chem_tier") or raw.get("tier") or "non_chemical").strip()
        page_count = int(raw.get("page_count") or raw.get("pages") or 0)
        has_tables = bool(
            raw.get("has_table_indicators")
            or raw.get("has_tables")
            or raw.get("table_indicators")
            or (int(raw.get("table_indicator_count") or 0) > 0)
        )
        manifest_sha = str(raw.get("sha256") or raw.get("file_sha256") or "").strip()
        items.append(
            ManifestItem(
                source_path=path,
                collection=col,
                source_root=root_label,
                stem=str(raw.get("stem") or path.stem),
                ocr_status=ocr_status,
                chem_tier=chem_tier,
                page_count=page_count,
                has_tables=has_tables,
                manifest_sha256=manifest_sha,
                catalog_code=str(raw.get("catalog_code") or "").strip(),
                catalog_title=str(raw.get("catalog_title") or "").strip(),
            )
        )
    return items


def _priority_key(item: ManifestItem) -> tuple[int, int, int, str]:
    tier_rank = {"chem_core": 0, "chem_secondary": 1, "non_chemical": 2}.get(item.chem_tier, 3)
    ocr_rank = 0 if item.ocr_status == "needs_ocr" else (1 if item.ocr_status == "clean_digital_text" else 2)
    if item.collection == "spec-c1":
        col_rank = 0
    elif "downloads_science" in item.source_root or "khruphanth" in item.collection:
        col_rank = 1
    elif item.collection in ("spec-t", "spec-g"):
        col_rank = 2
    else:
        col_rank = 3
    return (tier_rank, ocr_rank, col_rank, item.stem)


def _digital_looks_tabular_or_degraded(md_text: str, metrics: dict[str, Any], manifest_has_tables: bool) -> bool:
    if metrics.get("pua_count", 0) > 0 or metrics.get("replacement_char_count", 0) > 0:
        return True
    if metrics.get("q_run_count", 0) > 0 or metrics.get("lone_thai_combining_count", 0) > 3:
        return True
    if metrics.get("non_ws_chars", 0) < 80:
        return True
    if manifest_has_tables:
        return True
    multi_col_lines = sum(1 for ln in md_text.splitlines() if _MULTI_COL_SPACE_RE.search(ln))
    return multi_col_lines >= 4


def _write_outputs(
    *,
    output_dir: Path,
    collection: str,
    stem: str,
    markdown_text: str,
    marker_json: dict[str, Any],
    verify_parser: bool = False,
) -> tuple[Path, Path]:
    if not (markdown_text or "").strip():
        raise ValueError(f"Refusing to write empty OCR markdown for {collection}/{stem}")
    col_dir = output_dir / collection
    md_path = col_dir / f"{stem}.md"
    json_path = col_dir / f"{stem}.json"
    atomic_write_text(md_path, markdown_text)
    atomic_write_text(json_path, json.dumps(marker_json, ensure_ascii=False, indent=2))

    if verify_parser:
        from rag_correction_plug.ingest.parsers import parse_ocr_output

        parsed_md = parse_ocr_output(md_path)
        parsed_json = parse_ocr_output(json_path)
        if not parsed_md.raw_markdown_html.strip() or not parsed_json.raw_markdown_html.strip():
            raise ValueError(f"parse_ocr_output produced empty text for {collection}/{stem}")
    return md_path, json_path


def _pick_benchmark_samples(items: list[ManifestItem], per_source: int) -> list[ManifestItem]:
    """Pick representative `clean_digital_text` (+ `needs_ocr`) samples from spec-c1 and downloads_science."""
    core_items = [it for it in items if it.chem_tier == "chem_core" and it.ocr_status != "error"]
    chosen: list[ManifestItem] = []

    def pick_group(predicate, count: int) -> None:
        pool = sorted((it for it in core_items if predicate(it) and it not in chosen), key=_priority_key)
        for it in pool[:count]:
            chosen.append(it)

    # Prefer clean_digital_text samples from both sources to benchmark OCR vs digital extraction,
    # plus 1 needs_ocr sample from each if available.
    pick_group(lambda it: it.collection == "spec-c1" and it.ocr_status == "clean_digital_text", per_source)
    pick_group(lambda it: "downloads_science" in it.source_root and it.ocr_status == "clean_digital_text", per_source)
    if len(chosen) < per_source * 2:
        pick_group(lambda it: it.collection == "spec-c1", max(1, per_source - sum(1 for c in chosen if c.collection == "spec-c1")))
        pick_group(lambda it: "downloads_science" in it.source_root, max(1, per_source - sum(1 for c in chosen if "downloads_science" in c.source_root)))
    return chosen


def _attach_catalog_metadata(marker_json: dict[str, Any], item: ManifestItem) -> dict[str, Any]:
    meta = marker_json.setdefault("metadata", {})
    if item.catalog_code:
        meta["catalog_code"] = item.catalog_code
    if item.catalog_title:
        meta["catalog_title"] = item.catalog_title
    if item.source_root:
        meta["source_root"] = item.source_root
    return marker_json


def _build_ocr_client(cfg: Any, args: argparse.Namespace, *, concurrency_override: int | None = None) -> GeminiOCRClient:
    fallbacks = [m.strip() for m in str(args.fallback_models or "").split(",") if m.strip()]
    return GeminiOCRClient(
        cfg,
        max_rpm=args.max_rpm,
        concurrency=concurrency_override if concurrency_override is not None else args.concurrency,
        max_retries=args.max_retries,
        base_backoff_sec=args.base_backoff,
        timeout_seconds=args.timeout_seconds,
        max_pages_per_request=args.max_pages_per_request,
        thinking_level=args.thinking_level or None,
        model_override=args.model or None,
        fallback_models=fallbacks,
    )


async def run_benchmark(
    args: argparse.Namespace,
    items: list[ManifestItem],
) -> int:
    """Benchmark `.env` Gemini OCR vs CPU `pypdfium2` digital extraction on sample files."""
    cfg = load_ocr_env_config(args.env_path)
    samples = _pick_benchmark_samples(items, args.sample_per_source)
    if not samples:
        print(json.dumps({"error": "No chem_core samples available for benchmark."}))
        return 1

    report_rows: list[dict[str, Any]] = []
    checkpoint_store = OCRCheckpointStore(args.checkpoint_db) if args.save_winners else None
    quota_error: str | None = None

    async with _build_ocr_client(cfg, args, concurrency_override=1) as client:
        for item in samples:
            dig_md, page_count, dig_metrics = extract_pdf_digital_text(item.source_path)
            try:
                ocr_res = await client.ocr_pdf_file(item.source_path, collection=item.collection)
            except OCRQuotaExhaustedError as exc:
                quota_error = redact_secret(str(exc))
                break

            ocr_metrics = ocr_res.quality_metrics
            winner = (
                "gemini_ocr"
                if ocr_metrics["fidelity_score"] >= dig_metrics["fidelity_score"]
                else "digital_text"
            )
            row = {
                "source_path": str(item.source_path),
                "collection": item.collection,
                "source_root": item.source_root,
                "stem": item.stem,
                "triage_ocr_status": item.ocr_status,
                "page_count": page_count,
                "winner": winner,
                "digital": dig_metrics,
                "gemini_ocr": {
                    **ocr_metrics,
                    "model_used": ocr_res.model_used,
                    "prompt_tokens": ocr_res.prompt_tokens,
                    "output_tokens": ocr_res.output_tokens,
                    "elapsed_seconds": ocr_res.elapsed_seconds,
                },
            }
            report_rows.append(row)

            if args.save_winners and checkpoint_store is not None:
                sha = item.manifest_sha256 or compute_sha256(item.source_path)
                if winner == "gemini_ocr":
                    win_md = ocr_res.markdown
                    win_json = ocr_res.marker_json
                    method = "gemini_ocr_benchmark_winner"
                    win_metrics = ocr_metrics
                else:
                    win_md = dig_md
                    method = "digital_text_benchmark_winner"
                    win_metrics = dig_metrics
                    win_json = markdown_to_marker_json(
                        win_md,
                        source_path=item.source_path,
                        source_sha256=sha,
                        collection=item.collection,
                        extraction_method=method,
                        page_count=page_count,
                        model_used="pypdfium2",
                        quality_metrics=win_metrics,
                    )
                md_path, json_path = _write_outputs(
                    output_dir=args.output_dir,
                    collection=item.collection,
                    stem=item.stem,
                    markdown_text=win_md,
                    marker_json=_attach_catalog_metadata(win_json, item),
                    verify_parser=args.verify_parser,
                )
                checkpoint_store.upsert(
                    CheckpointRecord(
                        source_path=str(item.source_path),
                        collection=item.collection,
                        stem=item.stem,
                        source_sha256=sha,
                        chem_tier=item.chem_tier,
                        triage_ocr_status=item.ocr_status,
                        extraction_method=method,
                        status="completed",
                        page_count=page_count,
                        md_path=str(md_path),
                        json_path=str(json_path),
                        model_used=ocr_res.model_used if winner == "gemini_ocr" else "pypdfium2",
                        prompt_tokens=ocr_res.prompt_tokens if winner == "gemini_ocr" else 0,
                        output_tokens=ocr_res.output_tokens if winner == "gemini_ocr" else 0,
                        total_tokens=ocr_res.total_tokens if winner == "gemini_ocr" else 0,
                        elapsed_seconds=ocr_res.elapsed_seconds,
                        quality_metrics=win_metrics,
                    )
                )

    summary = {
        "env_config": cfg.redacted_info(),
        "samples_benchmarked": len(report_rows),
        "wins": dict(Counter(r["winner"] for r in report_rows)),
        "quota_error": quota_error,
        "results": report_rows,
    }
    atomic_write_text(args.benchmark_report, json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if quota_error else 0


async def run_batch_ingestion(
    args: argparse.Namespace,
    items: list[ManifestItem],
) -> int:
    """Run prioritized SHA-256 checkpointed OCR / digital extraction across targets."""
    allowed_tiers = {t.strip() for t in args.tiers.split(",") if t.strip()}
    allowed_cols = {c.strip() for c in args.collections.split(",") if c.strip()} if args.collections else None

    targets = [
        it
        for it in items
        if it.chem_tier in allowed_tiers
        and it.ocr_status != "error"
        and (allowed_cols is None or it.collection in allowed_cols)
    ]
    targets.sort(key=_priority_key)
    if args.limit is not None and args.limit > 0:
        targets = targets[: args.limit]

    store = OCRCheckpointStore(args.checkpoint_db)
    cfg = load_ocr_env_config(args.env_path)

    stats: dict[str, Any] = {
        "total_targets": len(targets),
        "completed_new": 0,
        "skipped_checkpoint": 0,
        "failed": 0,
        "quota_blocked": 0,
        "by_method": Counter(),
        "by_collection": Counter(),
        "quota_error": None,
    }

    todo: list[tuple[ManifestItem, str]] = []
    for it in targets:
        if not it.source_path.exists():
            stats["failed"] += 1
            continue
        sha = it.manifest_sha256 or compute_sha256(it.source_path)
        if not args.force and store.is_completed(it.source_path, sha):
            stats["skipped_checkpoint"] += 1
            continue
        todo.append((it, sha))

    if not todo:
        out = {
            **{k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()},
            "checkpoint_summary": store.summary(),
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    stop_event = asyncio.Event()
    checkpoint_lock = asyncio.Lock()
    t0 = time.monotonic()

    async with _build_ocr_client(cfg, args) as client:
        queue: asyncio.Queue[tuple[ManifestItem, str]] = asyncio.Queue()
        for pair in todo:
            await queue.put(pair)

        async def process_one(item: ManifestItem, sha: str) -> None:
            if stop_event.is_set():
                return

            use_ocr = item.ocr_status == "needs_ocr" or args.digital_strategy == "ocr_all"
            dig_md = ""
            dig_pages = 0
            dig_metrics: dict[str, Any] = {}

            if not use_ocr:
                dig_md, dig_pages, dig_metrics = extract_pdf_digital_text(item.source_path)
                if args.digital_strategy == "ocr_if_tabular_or_degraded":
                    use_ocr = _digital_looks_tabular_or_degraded(dig_md, dig_metrics, item.has_tables)

            final_md = ""
            final_json: dict[str, Any] = {}
            page_count = dig_pages
            method = "digital_text"
            model_used = "pypdfium2"
            prompt_tokens = output_tokens = total_tokens = 0
            elapsed = 0.0
            final_metrics = dig_metrics

            if use_ocr:
                try:
                    ocr_res = await client.ocr_pdf_file(item.source_path, collection=item.collection)
                    ocr_metrics = ocr_res.quality_metrics
                    # If we also extracted clean digital text, pick whichever preserves more chemical fidelity
                    if (
                        dig_md
                        and dig_metrics.get("pua_count", 0) == 0
                        and dig_metrics.get("replacement_char_count", 0) == 0
                        and dig_metrics.get("fidelity_score", 0.0) > ocr_metrics.get("fidelity_score", 0.0)
                    ):
                        final_md = dig_md
                        method = "hybrid_digital_preferred"
                        model_used = "pypdfium2"
                        final_metrics = dig_metrics
                        final_json = markdown_to_marker_json(
                            final_md,
                            source_path=item.source_path,
                            source_sha256=sha,
                            collection=item.collection,
                            extraction_method=method,
                            page_count=dig_pages or ocr_res.page_count,
                            model_used=model_used,
                            quality_metrics=final_metrics,
                        )
                    else:
                        final_md = ocr_res.markdown
                        final_json = ocr_res.marker_json
                        page_count = ocr_res.page_count
                        method = "hybrid_ocr_preferred" if dig_md else "gemini_ocr"
                        if method != final_json["metadata"].get("extraction_method"):
                            final_json["metadata"]["extraction_method"] = method
                            final_json["chunks"]["metadata"]["extraction_method"] = method
                        model_used = ocr_res.model_used
                        prompt_tokens = ocr_res.prompt_tokens
                        output_tokens = ocr_res.output_tokens
                        total_tokens = ocr_res.total_tokens
                        elapsed = ocr_res.elapsed_seconds
                        final_metrics = ocr_metrics
                except OCRQuotaExhaustedError as exc:
                    err_msg = redact_secret(str(exc))
                    async with checkpoint_lock:
                        stop_event.set()
                        stats["quota_blocked"] += 1
                        if not stats["quota_error"]:
                            stats["quota_error"] = err_msg
                        store.upsert(
                            CheckpointRecord(
                                source_path=str(item.source_path),
                                collection=item.collection,
                                stem=item.stem,
                                source_sha256=sha,
                                chem_tier=item.chem_tier,
                                triage_ocr_status=item.ocr_status,
                                extraction_method="quota_blocked",
                                status="quota_blocked",
                                page_count=item.page_count,
                                error=err_msg,
                            )
                        )
                    return
                except Exception as exc:
                    err_msg = redact_secret(str(exc))
                    # Fallback to clean digital text only if it had zero garble and meaningful text;
                    # otherwise record failure cleanly for retry.
                    if dig_md and dig_metrics.get("pua_count", 0) == 0 and dig_metrics.get("non_ws_chars", 0) >= 80:
                        final_md = dig_md
                        method = "digital_text_fallback"
                        model_used = "pypdfium2"
                        final_metrics = dig_metrics
                        final_json = markdown_to_marker_json(
                            final_md,
                            source_path=item.source_path,
                            source_sha256=sha,
                            collection=item.collection,
                            extraction_method=method,
                            page_count=dig_pages,
                            model_used=model_used,
                            quality_metrics=final_metrics,
                        )
                    else:
                        async with checkpoint_lock:
                            stats["failed"] += 1
                            store.upsert(
                                CheckpointRecord(
                                    source_path=str(item.source_path),
                                    collection=item.collection,
                                    stem=item.stem,
                                    source_sha256=sha,
                                    chem_tier=item.chem_tier,
                                    triage_ocr_status=item.ocr_status,
                                    extraction_method="failed",
                                    status="failed",
                                    page_count=item.page_count,
                                    error=err_msg,
                                )
                            )
                        return
            else:
                final_md = dig_md
                method = "digital_text"
                model_used = "pypdfium2"
                final_metrics = dig_metrics
                final_json = markdown_to_marker_json(
                    final_md,
                    source_path=item.source_path,
                    source_sha256=sha,
                    collection=item.collection,
                    extraction_method=method,
                    page_count=dig_pages,
                    model_used=model_used,
                    quality_metrics=final_metrics,
                )

            try:
                md_path, json_path = _write_outputs(
                    output_dir=args.output_dir,
                    collection=item.collection,
                    stem=item.stem,
                    markdown_text=final_md,
                    marker_json=_attach_catalog_metadata(final_json, item),
                    verify_parser=args.verify_parser,
                )
            except Exception as exc:
                err_msg = redact_secret(str(exc))
                async with checkpoint_lock:
                    stats["failed"] += 1
                    store.upsert(
                        CheckpointRecord(
                            source_path=str(item.source_path),
                            collection=item.collection,
                            stem=item.stem,
                            source_sha256=sha,
                            chem_tier=item.chem_tier,
                            triage_ocr_status=item.ocr_status,
                            extraction_method="failed",
                            status="failed",
                            page_count=item.page_count,
                            error=err_msg,
                        )
                    )
                return

            async with checkpoint_lock:
                store.upsert(
                    CheckpointRecord(
                        source_path=str(item.source_path),
                        collection=item.collection,
                        stem=item.stem,
                        source_sha256=sha,
                        chem_tier=item.chem_tier,
                        triage_ocr_status=item.ocr_status,
                        extraction_method=method,
                        status="completed",
                        page_count=page_count,
                        md_path=str(md_path),
                        json_path=str(json_path),
                        model_used=model_used,
                        prompt_tokens=prompt_tokens,
                        output_tokens=output_tokens,
                        total_tokens=total_tokens,
                        elapsed_seconds=elapsed,
                        quality_metrics=final_metrics,
                    )
                )
                stats["completed_new"] += 1
                stats["by_method"][method] += 1
                stats["by_collection"][item.collection] += 1
                done_now = stats["completed_new"]
                if args.progress_every > 0 and done_now % args.progress_every == 0:
                    print(
                        f"[progress] completed_new={done_now}/{len(todo)} "
                        f"skipped={stats['skipped_checkpoint']} failed={stats['failed']} "
                        f"elapsed={time.monotonic() - t0:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )

        async def worker() -> None:
            while not stop_event.is_set():
                try:
                    item, sha = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await process_one(item, sha)
                finally:
                    queue.task_done()

        worker_count = max(1, min(args.concurrency, len(todo)))
        await asyncio.gather(*(worker() for _ in range(worker_count)))

    summary_out = {
        "env_config": cfg.redacted_info(),
        "total_targets": stats["total_targets"],
        "completed_new": stats["completed_new"],
        "skipped_checkpoint": stats["skipped_checkpoint"],
        "failed": stats["failed"],
        "quota_blocked": stats["quota_blocked"],
        "remaining_unprocessed": max(
            0,
            len(todo) - stats["completed_new"] - stats["failed"] - stats["quota_blocked"],
        ),
        "by_method": dict(stats["by_method"]),
        "by_collection": dict(stats["by_collection"]),
        "quota_error": stats["quota_error"],
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "checkpoint_summary": store.summary(),
    }
    print(json.dumps(summary_out, ensure_ascii=False, indent=2))
    return 2 if stats["quota_blocked"] > 0 else (1 if stats["failed"] > 0 and stats["completed_new"] == 0 else 0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run .env Gemini OCR & digital fidelity ingestion.")
    parser.add_argument("--mode", choices=["run", "benchmark"], default="run")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint-db", type=Path, default=DEFAULT_CHECKPOINT_DB)
    parser.add_argument("--benchmark-report", type=Path, default=DEFAULT_BENCHMARK_REPORT)
    parser.add_argument("--env-path", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--tiers", default="chem_core", help="Comma-separated chem_tier values to process.")
    parser.add_argument("--collections", default="", help="Optional comma-separated collection names.")
    parser.add_argument(
        "--digital-strategy",
        choices=["ocr_if_tabular_or_degraded", "ocr_all", "digital_only"],
        default="ocr_if_tabular_or_degraded",
    )
    parser.add_argument("--max-rpm", type=float, default=20.0)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--base-backoff", type=float, default=1.5)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--max-pages-per-request", type=int, default=5)
    parser.add_argument("--model", default="", help="Optional model override on the .env Gemini base URL.")
    parser.add_argument(
        "--fallback-models",
        default="gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3-flash-preview,gemini-flash-lite-latest",
        help="Comma-separated fallback models on 503/timeout/404/RPD.",
    )
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-per-source", type=int, default=2)
    parser.add_argument("--save-winners", action="store_true")
    parser.add_argument("--verify-parser", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    items = load_manifest(args.manifest)
    if args.mode == "benchmark":
        return asyncio.run(run_benchmark(args, items))
    return asyncio.run(run_batch_ingestion(args, items))


if __name__ == "__main__":
    raise SystemExit(main())
