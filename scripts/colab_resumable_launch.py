"""Network-loss-, VM-reset-, and credit-safe launcher for `run_dual_gpu_ocr.py` on Colab/Linux."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dual_gpu_ocr.checkpoint import (  # noqa: E402
    PHASE1_M1_FILE,
    PHASE1_M2_FILE,
    PHASE2_REVERIFY_FILE,
    read_jsonl_tolerant,
)

DEFAULT_ACTIVE_MODEL_SUBDIRS = (
    "phase1_ocr/chandra-ocr-2",
    "phase1_ocr/typhoon-ocr2-2b-gguf",
    "phase1_ocr/ocr_error_detection",
    "phase2_repair/gemma-4-26b-a4b-it-qat-gguf",
    "phase2_repair/qwen3.6-35b-a3b-gguf",
)


def request_colab_unassign(runtime_addr: str | None = None, *, timeout_s: float = 15.0) -> bool:
    """POST to Colab's in-VM ``TBE_RUNTIME_ADDR/unassign`` endpoint; works even when Wi-Fi is down."""
    addr = (runtime_addr if runtime_addr is not None else os.environ.get("TBE_RUNTIME_ADDR", "")).strip()
    if not addr:
        return False
    if not addr.startswith(("http://", "https://")):
        addr = f"http://{addr}"
    url = f"{addr.rstrip('/')}/unassign"
    req = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(getattr(resp, "status", 0)) < 300
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _read_pid_file(pid_file: Path) -> int | None:
    if not pid_file.exists():
        return None
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _dir_has_weights(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any(path.rglob("*.safetensors")) or any(path.rglob("*.gguf")) or any(path.rglob("*.bin"))


def _ensure_local_models(drive_root: Path, local_root: Path) -> list[str]:
    """Copy only missing active model directories from Drive FUSE into fast local SSD."""
    staged_now: list[str] = []
    for rel in DEFAULT_ACTIVE_MODEL_SUBDIRS:
        dst = local_root / rel
        if _dir_has_weights(dst):
            continue
        src = drive_root / rel
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[stage] Copying missing model {rel} -> {dst}", flush=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        staged_now.append(rel)
    return staged_now


def _find_llama_server(explicit_bin: Path | None) -> Path | None:
    if explicit_bin and explicit_bin.exists():
        return explicit_bin
    for search_root in (Path("/content/tools/llama-cuda"), Path("D:/tools")):
        if search_root.exists():
            found = next(search_root.rglob("llama-server"), None)
            if found is not None:
                return found
    which_bin = shutil.which("llama-server")
    return Path(which_bin) if which_bin else None


def _checkpoint_counts(ckpt_dir: Path) -> dict[str, int]:
    if not ckpt_dir.exists():
        return {}
    names = [PHASE1_M1_FILE, PHASE1_M2_FILE, PHASE2_REVERIFY_FILE]
    for p in sorted(ckpt_dir.glob("phase2_*.jsonl")):
        if p.name not in names:
            names.append(p.name)
    counts: dict[str, int] = {}
    for name in names:
        fp = ckpt_dir / name
        if fp.exists():
            counts[name] = len(read_jsonl_tolerant(fp))
    return counts


def _print_status(
    *,
    output_dir: Path,
    sync_dir: Path,
    pid_file: Path,
    log_file: Path,
    rc_file: Path,
) -> bool:
    pid = _read_pid_file(pid_file)
    running = pid is not None and _is_pid_running(pid)
    print(f"Running PID: {pid} (alive={running})")
    print("Exit code:", rc_file.read_text(encoding="utf-8").strip() if rc_file.exists() else "(none)")
    print("Local checkpoints:", _checkpoint_counts(output_dir / "_checkpoints"))
    print("Drive sync checkpoints:", _checkpoint_counts(sync_dir / "_checkpoints"))
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"--- Log tail ({log_file}, {len(lines)} lines) ---")
        for ln in lines[-15:]:
            print(ln)
    return running


def _build_runner_script(
    *,
    ocr_cmd_quoted: str,
    unassign_cmd_quoted: str,
    pid_file: Path,
    rc_file: Path,
    output_dir: Path,
    sync_dir: Path,
    log_file: Path,
    final_mirror: Path,
    auto_unassign: bool,
    grace_seconds: int,
    max_stall_minutes: int,
    cancel_unassign_file: Path,
) -> str:
    stall_secs = max(0, int(max_stall_minutes)) * 60
    grace_secs = max(0, int(grace_seconds))
    sync_ckpt = sync_dir / "_checkpoints"
    local_ckpt = output_dir / "_checkpoints"

    lines = [
        "#!/usr/bin/env bash",
        "set -u",
        f'echo $$ > "{pid_file}"',
        f'trap \'rm -f "{pid_file}"\' EXIT',
        f'SYNC_CKPT="{sync_ckpt}"',
        f'LOCAL_CKPT="{local_ckpt}"',
        'sync_ckpts() {',
        '  if [ -d "$LOCAL_CKPT" ]; then',
        '    mkdir -p "$SYNC_CKPT" 2>/dev/null || true',
        '    cp -ru "$LOCAL_CKPT/." "$SYNC_CKPT/" 2>/dev/null || true',
        '  fi',
        '}',
        f"{ocr_cmd_quoted} &",
        "OCR_PID=$!",
        "STALLED=0",
    ]
    if stall_secs > 0:
        lines.extend(
            [
                f"MAX_STALL={stall_secs}",
                'while kill -0 "$OCR_PID" 2>/dev/null; do',
                "  sleep 60",
                '  kill -0 "$OCR_PID" 2>/dev/null || break',
                f'  NEWEST=$("{sys.executable}" -c "import os, pathlib, time; '
                "ps=[p for d in (pathlib.Path(r'" + str(output_dir) + "'), pathlib.Path(r'" + str(log_file) + "')) "
                "if d.exists() for p in ([d] if d.is_file() else list(d.rglob('*'))) if p.is_file()]; "
                'print(int(time.time() - max((p.stat().st_mtime for p in ps), default=time.time())))" 2>/dev/null || echo 0)',
                '  if [ "$NEWEST" -gt "$MAX_STALL" ]; then',
                '    echo "[watchdog] Stalled for ${NEWEST}s (> ${MAX_STALL}s); syncing checkpoints and stopping PID $OCR_PID"',
                "    sync_ckpts",
                "    STALLED=1",
                '    kill -TERM "$OCR_PID" 2>/dev/null || true',
                "    sleep 5",
                '    kill -KILL "$OCR_PID" 2>/dev/null || true',
                "    break",
                "  fi",
                "done",
            ]
        )
    lines.extend(
        [
            'wait "$OCR_PID"',
            "rc=$?",
            f'echo "$rc" > "{rc_file}"',
            "sync_ckpts",
            'if [ "$rc" -eq 0 ]; then',
            f'  mkdir -p "{final_mirror}"',
            f'  cp -ru "{output_dir}/." "{final_mirror}/" 2>/dev/null || true',
            "fi",
        ]
    )
    if auto_unassign:
        lines.extend(
            [
                f'CANCEL_FILE="{cancel_unassign_file}"',
                'if [ "$STALLED" -eq 0 ] && [ "' + str(grace_secs) + '" -gt 0 ]; then',
                f'  echo "[watchdog] Waiting {grace_secs}s before Colab runtime.unassign() (touch $CANCEL_FILE to cancel)"',
                f"  sleep {grace_secs}",
                "fi",
                'if [ ! -e "$CANCEL_FILE" ]; then',
                '  echo "[watchdog] Requesting Colab runtime unassign to stop credit billing..."',
                f"  {unassign_cmd_quoted} || true",
                "else",
                '  echo "[watchdog] Auto-unassign cancelled ($CANCEL_FILE exists)."',
                "fi",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotent crash-, network-loss-, and credit-safe launcher for dual_gpu_ocr."
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        type=Path,
        default=Path("/content/samples/ebidcontest.pdf"),
        help="Input PDF path",
    )
    parser.add_argument("--profile", choices=["colab-a100", "colab-l4", "rig2"], default="colab-l4")
    parser.add_argument(
        "--drive-models-root",
        type=Path,
        default=Path("/content/drive/MyDrive/AI/model from HF/models"),
    )
    parser.add_argument("--local-models-root", type=Path, default=Path("/content/models_local"))
    parser.add_argument("--llama-server-bin", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("/content/output_ebidcontest"))
    parser.add_argument(
        "--drive-sync-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/datalab_ocr_eval_outputs"),
    )
    parser.add_argument("--page-range", default=None)
    parser.add_argument("--ab-test", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-file", type=Path, default=Path("/content/logs/ebidcontest_resumable.log"))
    parser.add_argument("--rc-file", type=Path, default=Path("/content/logs/ebidcontest_resumable.rc"))
    parser.add_argument("--pid-file", type=Path, default=Path("/content/logs/ebidcontest_resumable.pid"))
    parser.add_argument("--status", action="store_true", help="Inspect running PID & checkpoints only")
    parser.add_argument(
        "--auto-unassign",
        action="store_true",
        help="Call Colab TBE_RUNTIME_ADDR/unassign after finish/stall grace window to stop credit billing",
    )
    parser.add_argument("--unassign-grace-seconds", type=int, default=180)
    parser.add_argument("--max-stall-minutes", type=int, default=25)
    parser.add_argument(
        "--cancel-unassign-file",
        type=Path,
        default=Path("/content/cancel_auto_unassign"),
    )
    parser.add_argument(
        "--unassign-now",
        action="store_true",
        help="Immediately call TBE_RUNTIME_ADDR/unassign and exit 0 on success or 1 on failure",
    )
    args = parser.parse_args(argv)

    if args.unassign_now:
        ok = request_colab_unassign()
        print("colab_unassign:", ok)
        return 0 if ok else 1

    running = _print_status(
        output_dir=args.output_dir,
        sync_dir=args.drive_sync_dir,
        pid_file=args.pid_file,
        log_file=args.log_file,
        rc_file=args.rc_file,
    )
    if args.status:
        return 0
    if running:
        print("Existing job is still running; refusing duplicate launch.")
        return 0

    if args.local_models_root.exists() or args.drive_models_root.exists():
        _ensure_local_models(args.drive_models_root, args.local_models_root)

    models_root = (
        args.local_models_root if args.local_models_root.exists() else args.drive_models_root
    )
    llama_bin = _find_llama_server(args.llama_server_bin)
    runner_script = args.output_dir / "_work" / "resumable_runner.sh"
    runner_script.parent.mkdir(parents=True, exist_ok=True)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    if args.rc_file.exists():
        args.rc_file.unlink()

    ab_flag = "--ab-test" if args.ab_test else "--no-ab-test"
    extra_args = [
        f'"{sys.executable}"',
        "-u",
        f'"{PROJECT_ROOT / "scripts" / "run_dual_gpu_ocr.py"}"',
        f'"{args.pdf_path}"',
        "--profile",
        args.profile,
        "--models-root",
        f'"{models_root}"',
        "--output-dir",
        f'"{args.output_dir}"',
        "--resume",
        "--checkpoint-sync-dir",
        f'"{args.drive_sync_dir}"',
        ab_flag,
    ]
    if llama_bin is not None:
        extra_args.extend(["--llama-server-bin", f'"{llama_bin}"'])
    if args.page_range:
        extra_args.extend(["--page-range", f'"{args.page_range}"'])

    final_mirror = args.drive_sync_dir / f"{args.pdf_path.stem}_final"
    unassign_cmd = f'"{sys.executable}" "{Path(__file__).resolve()}" --unassign-now'
    runner_script.write_text(
        _build_runner_script(
            ocr_cmd_quoted=" ".join(extra_args),
            unassign_cmd_quoted=unassign_cmd,
            pid_file=args.pid_file,
            rc_file=args.rc_file,
            output_dir=args.output_dir,
            sync_dir=args.drive_sync_dir,
            log_file=args.log_file,
            final_mirror=final_mirror,
            auto_unassign=args.auto_unassign,
            grace_seconds=args.unassign_grace_seconds,
            max_stall_minutes=args.max_stall_minutes,
            cancel_unassign_file=args.cancel_unassign_file,
        ),
        encoding="utf-8",
    )
    runner_script.chmod(0o755)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with args.log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            ["bash", str(runner_script)],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    print(f"Started detached resumable run PID: {proc.pid} (log: {args.log_file})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
