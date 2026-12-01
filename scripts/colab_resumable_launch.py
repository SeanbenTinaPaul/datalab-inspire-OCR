"""Network-loss- and VM-reset-resilient launcher for `run_dual_gpu_ocr.py` on Colab/Linux."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotent crash- and network-loss-resilient launcher for dual_gpu_ocr."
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
    args = parser.parse_args(argv)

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
    runner_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -u\n"
        f'echo $$ > "{args.pid_file}"\n'
        f'trap \'rm -f "{args.pid_file}"\' EXIT\n'
        f'{" ".join(extra_args)}\n'
        "rc=$?\n"
        f'echo "$rc" > "{args.rc_file}"\n'
        'if [ "$rc" -eq 0 ]; then\n'
        f'  mkdir -p "{final_mirror}"\n'
        f'  cp -ru "{args.output_dir}/." "{final_mirror}/" 2>/dev/null || true\n'
        "fi\n",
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
