"""Crash- and network-loss-resilient JSONL checkpoint store for dual_gpu_ocr."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

PHASE1_M1_FILE = "phase1_model1.jsonl"
PHASE1_M2_FILE = "phase1_model2.jsonl"
PHASE2_REVERIFY_FILE = "phase2_reverify.jsonl"
RUN_META_FILE = "run_meta.json"


def phase2_candidate_filename(candidate_name: str) -> str:
    """Return the safe JSONL checkpoint filename for a Phase-2 repair candidate."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate_name).strip("_") or "candidate"
    return f"phase2_{safe}.jsonl"


def repair_task_key(page_num: int, block_id: str) -> str:
    """Stable key identifying one flagged block repair task."""
    return f"{int(page_num)}|{block_id}"


def reverify_task_key(
    page_num: int,
    block_id: str,
    candidate_name: str,
    repaired_text: str,
) -> str:
    """Content-addressed key identifying one closed-loop re-verification task."""
    digest = hashlib.sha256(repaired_text.encode("utf-8")).hexdigest()[:12]
    return f"{int(page_num)}|{block_id}|{candidate_name}|{digest}"


def read_jsonl_tolerant(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records, ignoring malformed or truncated trailing lines from crashes."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def atomic_copy_file(src: Path, dst: Path) -> bool:
    """Atomically copy ``src`` to ``dst`` via temp file + replace; never raises OSError."""
    if not src.exists():
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
        data = src.read_bytes()
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
        return True
    except OSError:
        return False


class CheckpointStore:
    """Manages per-page/per-block JSONL checkpoints with optional Google Drive mirror sync."""

    def __init__(
        self,
        output_dir: Path,
        *,
        enabled: bool = False,
        sync_dir: Path | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.enabled = bool(enabled)
        self.ckpt_dir = self.output_dir / "_checkpoints"
        self.sync_dir = (Path(sync_dir) / "_checkpoints") if sync_dir else None
        if self.enabled:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def local_path_for(self, filename: str) -> Path:
        return self.ckpt_dir / filename

    def sync_path_for(self, filename: str) -> Path | None:
        return (self.sync_dir / filename) if self.sync_dir is not None else None

    def pull_from_sync(self, *, legacy_chandra_paths: list[Path] | None = None) -> dict[str, int]:
        """Pull newer checkpoints from ``sync_dir`` and import legacy Chandra JSONL if needed."""
        summary: dict[str, int] = {}
        if not self.enabled:
            return summary

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        if self.sync_dir is not None and self.sync_dir.exists():
            try:
                sync_files = sorted(
                    p for p in self.sync_dir.iterdir() if p.is_file() and p.suffix in (".json", ".jsonl")
                )
            except OSError:
                sync_files = []

            for remote in sync_files:
                local = self.local_path_for(remote.name)
                if remote.suffix == ".json":
                    if not local.exists() and atomic_copy_file(remote, local):
                        summary[remote.name] = 1
                else:
                    remote_rows = read_jsonl_tolerant(remote)
                    local_rows = read_jsonl_tolerant(local)
                    if remote_rows and len(remote_rows) > len(local_rows):
                        if atomic_copy_file(remote, local):
                            summary[remote.name] = len(remote_rows)

        local_m1 = self.local_path_for(PHASE1_M1_FILE)
        if not read_jsonl_tolerant(local_m1):
            candidates: list[Path] = [Path(p) for p in (legacy_chandra_paths or [])]
            if self.sync_dir is not None:
                candidates.append(self.sync_dir.parent / "chandra_results.jsonl")
                candidates.append(self.sync_dir.parent / "ebidcontest_live_backup" / "chandra_results.jsonl")

            imported_by_page: dict[int, dict[str, Any]] = {}
            for cand in candidates:
                for row in read_jsonl_tolerant(cand):
                    if "page_num" in row and "raw_html" in row:
                        imported_by_page[int(row["page_num"])] = row
                if imported_by_page:
                    break

            if imported_by_page:
                lines = [
                    json.dumps(imported_by_page[p], ensure_ascii=False)
                    for p in sorted(imported_by_page)
                ]
                local_m1.write_text("\n".join(lines) + "\n", encoding="utf-8")
                if self.sync_dir is not None:
                    atomic_copy_file(local_m1, self.sync_dir / PHASE1_M1_FILE)
                summary["legacy_chandra_imported"] = len(imported_by_page)

        return summary

    def validate_or_write_meta(
        self,
        *,
        pdf_name: str,
        pdf_size: int,
        dpi: int,
        page_range: str | None,
    ) -> None:
        """Verify existing ``run_meta.json`` compatibility or write initial metadata."""
        if not self.enabled:
            return
        meta_path = self.local_path_for(RUN_META_FILE)
        if meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Corrupt checkpoint metadata at {meta_path}: {exc}") from exc
            mismatches: list[str] = []
            if existing.get("pdf_name") != pdf_name:
                mismatches.append(f"pdf_name {existing.get('pdf_name')!r} != {pdf_name!r}")
            if int(existing.get("pdf_size", -1)) != int(pdf_size):
                mismatches.append(f"pdf_size {existing.get('pdf_size')!r} != {pdf_size!r}")
            if int(existing.get("dpi", -1)) != int(dpi):
                mismatches.append(f"dpi {existing.get('dpi')!r} != {dpi!r}")
            if mismatches:
                raise ValueError(
                    f"Checkpoint metadata mismatch in {meta_path}: {'; '.join(mismatches)}. "
                    "Use a fresh --output-dir for a different document or DPI."
                )
            return

        payload = {
            "pdf_name": pdf_name,
            "pdf_size": int(pdf_size),
            "dpi": int(dpi),
            "page_range": page_range,
        }
        tmp = meta_path.with_name(f".{meta_path.name}.tmp.{os.getpid()}")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, meta_path)
        sync_meta = self.sync_path_for(RUN_META_FILE)
        if sync_meta is not None:
            atomic_copy_file(meta_path, sync_meta)

    def load_keyed(self, filename: str, key_field: str) -> dict[str, dict[str, Any]]:
        """Load JSONL checkpoint records keyed by ``str(rec[key_field])``."""
        if not self.enabled:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for rec in read_jsonl_tolerant(self.local_path_for(filename)):
            if key_field in rec:
                out[str(rec[key_field])] = rec
        return out

    def append_record(self, filename: str, record: dict[str, Any]) -> None:
        """Append one JSONL record durably (`flush` + `fsync`) and mirror to ``sync_dir``."""
        if not self.enabled:
            return
        path = self.local_path_for(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        sync_dst = self.sync_path_for(filename)
        if sync_dst is not None:
            atomic_copy_file(path, sync_dst)
