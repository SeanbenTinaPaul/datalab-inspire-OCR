"""Inference backends for Phase 1 (Chandra HF subprocess, Typhoon llama-server/HF) & Phase 2 A/B + VQA."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Protocol

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from dual_gpu_ocr.checkpoint import (
    PHASE1_M1_FILE,
    PHASE1_M2_FILE,
    PHASE2_REVERIFY_FILE,
    CheckpointStore,
    phase2_candidate_filename,
    read_jsonl_tolerant,
    repair_task_key,
)
from dual_gpu_ocr.config import ModelInventory, PipelineConfig, ProfileName


def _pick_free_loopback_port(preferred_port: int, host: str = "127.0.0.1") -> int:
    """Return ``preferred_port`` if currently bindable on ``host``, else an OS-assigned free port."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    candidates = (preferred_port, 0) if preferred_port > 0 else (0,)
    for candidate in candidates:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return preferred_port
from dual_gpu_ocr.pdf_render import RenderedPage, upscale_min_long
from dual_gpu_ocr.typhoon_parser import (
    TYPHOON_V2_PROMPT,
    detect_repeat_token,
    parse_typhoon_elements,
    strip_thinking_blocks,
    typhoon_elements_to_plain_text,
)
from rag_correction_plug.schemas import CorrectedBlock

SRC_ROOT = Path(__file__).resolve().parents[1]


class Model1PageResult(BaseModel):
    page_num: int
    raw_html: str
    token_count: int = 0
    elapsed_s: float = 0.0
    load_s: float = 0.0
    peak_vram_gib: float = 0.0


class Model2PageResult(BaseModel):
    page_num: int
    raw_text: str
    plain_text: str
    elements: list[dict[str, Any]] = Field(default_factory=list)
    recovered_truncated: bool = False
    repetition_loop_detected: bool = False
    elapsed_s: float = 0.0
    peak_vram_gib: float = 0.0


class RepairCandidateOutcome(BaseModel):
    candidate_name: str
    model_file: str = ""
    raw_response: str = ""
    corrected_text: str = ""
    preserved_numeral_style: str = "none"
    matched_entities: list[str] = Field(default_factory=list)
    citation_doc_ids: list[str] = Field(default_factory=list)
    confidence_flag: str = "NO_EVIDENCE"
    requires_human_review: bool = True
    parse_ok: bool = False
    peak_vram_gib: float = 0.0
    elapsed_s: float = 0.0
    error: str | None = None


class ReverifyOutcome(BaseModel):
    verifier_name: str
    verdict: str = "FAIL"  # "PASS" | "FAIL"
    reason: str = ""
    raw_response: str = ""
    elapsed_s: float = 0.0


class OCRBackendRunner(Protocol):
    """Pluggable backend interface enabling real GPU runs and fast mock tests."""

    def run_phase1_model1(
        self,
        pages: list[RenderedPage],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[Model1PageResult]: ...

    def run_phase1_model2(
        self,
        pages: list[RenderedPage],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[Model2PageResult]: ...

    def run_phase2_candidate(
        self,
        candidate_name: str,
        model_path: Path,
        mmproj_path: Path,
        tasks: list[dict[str, Any]],
        config: PipelineConfig,
        log_dir: Path,
    ) -> list[RepairCandidateOutcome]: ...

    def run_closed_loop_reverify(
        self,
        tasks: list[dict[str, Any]],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[ReverifyOutcome]: ...


def pil_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def query_nvidia_smi_vram() -> tuple[float, float]:
    """Return `(used_gib, total_gib)` via `nvidia-smi`, or `(0.0, 0.0)` if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        first = out.strip().splitlines()[0]
        used_mb, total_mb = (float(x.strip()) for x in first.split(",")[:2])
        return round(used_mb / 1024.0, 3), round(total_mb / 1024.0, 3)
    except Exception:
        return 0.0, 0.0


def resolve_llama_server_bin(explicit_bin: str | Path | None = None) -> Path | None:
    """Locate `llama-server` executable from explicit path, env, or PATH."""
    candidates: list[Path] = []
    if explicit_bin:
        candidates.append(Path(explicit_bin))
    if env_bin := os.environ.get("LLAMA_SERVER_BIN", "").strip():
        candidates.append(Path(env_bin))
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    found = shutil.which("llama-server")
    return Path(found) if found else None


def _extract_json_object_text(raw: str) -> str:
    cleaned = strip_thinking_blocks(raw)
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class LlamaServerHandle:
    """Managed loopback `llama-server` subprocess with health polling and guaranteed teardown."""

    def __init__(
        self,
        *,
        server_bin: Path,
        model_path: Path,
        mmproj_path: Path | None,
        port: int,
        log_path: Path,
        extra_args: list[str] | None = None,
        host: str = "127.0.0.1",
        startup_timeout: float = 240.0,
    ) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"Refusing non-loopback host {host!r} for llama-server.")
        self.server_bin = Path(server_bin)
        self.model_path = Path(model_path)
        self.mmproj_path = Path(mmproj_path) if mmproj_path else None
        self.port = port
        self.host = host
        self.log_path = Path(log_path)
        self.extra_args = list(extra_args or [])
        self.startup_timeout = startup_timeout
        self.proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def health_url(self) -> str:
        return f"http://{self.host}:{self.port}/health"

    def _tail_log(self, max_lines: int = 40) -> str:
        if not self.log_path.exists():
            return "(no log output)"
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])

    def __enter__(self) -> "LlamaServerHandle":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.port = _pick_free_loopback_port(self.port, self.host)
        cmd = [
            str(self.server_bin),
            "-m",
            str(self.model_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        if self.mmproj_path is not None:
            cmd.extend(["--mmproj", str(self.mmproj_path)])
        cmd.extend(self.extra_args)

        env = os.environ.copy()
        bin_dir = str(self.server_bin.parent)
        if os.name == "nt":
            env["PATH"] = f"{bin_dir};{env.get('PATH', '')}"
        else:
            ld_path = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{ld_path}" if ld_path else bin_dir

        self._log_fh = self.log_path.open("w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )

        deadline = time.monotonic() + self.startup_timeout
        with httpx.Client(timeout=3.0) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited early (code={self.proc.returncode}). Tail:\n{self._tail_log()}"
                    )
                try:
                    resp = client.get(self.health_url)
                    if resp.status_code == 200:
                        return self
                except Exception:
                    pass
                time.sleep(0.5)

        self.__exit__(None, None, None)
        raise TimeoutError(
            f"llama-server failed health check after {self.startup_timeout}s on {self.health_url}. Tail:\n{self._tail_log()}"
        )

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


def _run_hf_subprocess(
    *,
    task: str,
    model_path: Path,
    manifest: list[dict[str, Any]],
    work_dir: Path,
    log_path: Path,
    dtype: str = "auto",
    max_new_tokens: int = 8192,
    output_jsonl: Path | None = None,
    append: bool = False,
    sync_copy: Path | None = None,
) -> list[dict[str, Any]]:
    """Run an isolated HF CUDA worker subprocess and stream its output to `log_path`."""
    if not manifest:
        return []
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / f"{task}_manifest.json"
    output_jsonl_path = output_jsonl or (work_dir / f"{task}_results.jsonl")
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "dual_gpu_ocr._worker_hf",
        "--task",
        task,
        "--model-path",
        str(model_path),
        "--input-manifest",
        str(manifest_path),
        "--output-jsonl",
        str(output_jsonl_path),
        "--dtype",
        dtype,
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if append:
        cmd.append("--append")
    if sync_copy is not None:
        cmd.extend(["--sync-copy", str(sync_copy)])

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(SRC_ROOT)
    if src_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str

    with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True, env=env)
        ret = proc.wait()

    if ret != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
        raise RuntimeError(f"HF worker task={task} failed (code={ret}). Log tail:\n{tail}")

    records = read_jsonl_tolerant(output_jsonl_path)
    if append:
        if "page_num" in manifest[0]:
            wanted_pages = {int(m["page_num"]) for m in manifest}
            by_page = {
                int(r["page_num"]): r
                for r in records
                if "page_num" in r and int(r["page_num"]) in wanted_pages
            }
            return [by_page[int(m["page_num"])] for m in manifest if int(m["page_num"]) in by_page]
        if "item_id" in manifest[0]:
            wanted_ids = {m["item_id"] for m in manifest}
            by_id = {r["item_id"]: r for r in records if "item_id" in r and r["item_id"] in wanted_ids}
            return [by_id[m["item_id"]] for m in manifest if m["item_id"] in by_id]
    return records


class RealGPUOCRBackendRunner:
    """Production backend runner supporting Colab A100/L4 single-GPU swap & Rig 2 Dual-GPU."""

    def __init__(
        self,
        llama_server_bin: Path | None = None,
        profile: ProfileName = "colab-a100",
    ) -> None:
        self.llama_server_bin = llama_server_bin or resolve_llama_server_bin()
        self.profile = profile
        self._checkpoint_store: CheckpointStore | None = None

    def set_checkpoint_store(self, store: CheckpointStore | None) -> None:
        self._checkpoint_store = store

    def run_phase1_model1(
        self,
        pages: list[RenderedPage],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[Model1PageResult]:
        if not pages:
            return []
        if inventory.chandra_ocr_2 is None or not inventory.chandra_ocr_2.exists():
            raise FileNotFoundError(
                "Chandra-OCR-2 model directory not found. Check --models-root or dual_gpu_pipeline.yaml."
            )
        dtype = "float16" if inventory.profile == "rig2" else "bfloat16"
        manifest = [{"page_num": p.page_num, "image_path": str(p.image_path)} for p in pages]
        ckpt = self._checkpoint_store if (self._checkpoint_store and self._checkpoint_store.enabled) else None
        rows = _run_hf_subprocess(
            task="chandra",
            model_path=inventory.chandra_ocr_2,
            manifest=manifest,
            work_dir=work_dir,
            log_path=log_dir / "phase1_chandra.log",
            dtype=dtype,
            max_new_tokens=8192,
            output_jsonl=ckpt.local_path_for(PHASE1_M1_FILE) if ckpt else None,
            append=bool(ckpt),
            sync_copy=ckpt.sync_path_for(PHASE1_M1_FILE) if ckpt else None,
        )
        return [Model1PageResult.model_validate(r) for r in rows]

    def run_phase1_model2(
        self,
        pages: list[RenderedPage],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[Model2PageResult]:
        if not pages:
            return []
        m2_cfg = config.phase1.model2_blind_verifier.primary
        keep_hf = config.output_format.markdown_html_rules.keep_header_footer
        min_long = m2_cfg.image_min_long_side_px
        max_px = config.phase1.pdf_render.typhoon_v2_max_pixels
        prompt = m2_cfg.prompt.strip() or TYPHOON_V2_PROMPT

        if (
            self.llama_server_bin is not None
            and inventory.typhoon_ocr2_gguf is not None
            and inventory.typhoon_ocr2_mmproj is not None
        ):
            extra_args = [
                "--jinja",
                "--reasoning",
                m2_cfg.reasoning,
                "-c",
                str(m2_cfg.ctx_size),
                "--image-max-tokens",
                str(m2_cfg.image_max_tokens),
                "-ngl",
                "999",
                "-fa",
                "on",
            ]
            results: list[Model2PageResult] = []
            with LlamaServerHandle(
                server_bin=self.llama_server_bin,
                model_path=inventory.typhoon_ocr2_gguf,
                mmproj_path=inventory.typhoon_ocr2_mmproj,
                port=8082,
                log_path=log_dir / "phase1_typhoon_llama_server.log",
                extra_args=extra_args,
            ) as srv:
                with httpx.Client(timeout=300.0) as client:
                    for page in pages:
                        img = upscale_min_long(
                            Image.open(page.image_path).convert("RGB"),
                            min_long=min_long,
                            max_pixels=max_px,
                        )
                        data_url = pil_to_data_url(img)
                        payload = {
                            "model": "typhoon-ocr2",
                            "temperature": 0.0,
                            "max_tokens": m2_cfg.max_tokens,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image_url", "image_url": {"url": data_url}},
                                        {"type": "text", "text": prompt},
                                    ],
                                }
                            ],
                        }
                        t0 = time.perf_counter()
                        resp = client.post(f"{srv.base_url}/chat/completions", json=payload)
                        resp.raise_for_status()
                        raw_text = str(resp.json()["choices"][0]["message"]["content"])
                        elapsed = round(time.perf_counter() - t0, 3)
                        used_gib, _ = query_nvidia_smi_vram()

                        elements, truncated = parse_typhoon_elements(raw_text)
                        loop_hit = detect_repeat_token(raw_text) if m2_cfg.loop_guard_enabled else False
                        plain = typhoon_elements_to_plain_text(
                            elements, raw_fallback=raw_text, keep_header_footer=keep_hf
                        )
                        page_res = Model2PageResult(
                            page_num=page.page_num,
                            raw_text=raw_text,
                            plain_text=plain,
                            elements=elements,
                            recovered_truncated=truncated,
                            repetition_loop_detected=loop_hit,
                            elapsed_s=elapsed,
                            peak_vram_gib=used_gib,
                        )
                        results.append(page_res)
                        if self._checkpoint_store and self._checkpoint_store.enabled:
                            self._checkpoint_store.append_record(PHASE1_M2_FILE, page_res.model_dump())
            return results

        if inventory.typhoon_ocr2_safetensors is not None:
            dtype = "float16" if inventory.profile == "rig2" else "bfloat16"
            manifest = [{"page_num": p.page_num, "image_path": str(p.image_path)} for p in pages]
            ckpt = self._checkpoint_store if (self._checkpoint_store and self._checkpoint_store.enabled) else None
            rows = _run_hf_subprocess(
                task="typhoon_ocr2",
                model_path=inventory.typhoon_ocr2_safetensors,
                manifest=manifest,
                work_dir=work_dir,
                log_path=log_dir / "phase1_typhoon_hf.log",
                dtype=dtype,
                max_new_tokens=m2_cfg.max_tokens,
                output_jsonl=ckpt.local_path_for(PHASE1_M2_FILE) if ckpt else None,
                append=bool(ckpt),
                sync_copy=ckpt.sync_path_for(PHASE1_M2_FILE) if ckpt else None,
            )
            results = []
            for r in rows:
                raw_text = str(r.get("raw_text") or "")
                elements, truncated = parse_typhoon_elements(raw_text)
                loop_hit = detect_repeat_token(raw_text) if m2_cfg.loop_guard_enabled else False
                plain = typhoon_elements_to_plain_text(
                    elements, raw_fallback=raw_text, keep_header_footer=keep_hf
                )
                results.append(
                    Model2PageResult(
                        page_num=int(r["page_num"]),
                        raw_text=raw_text,
                        plain_text=plain,
                        elements=elements,
                        recovered_truncated=truncated,
                        repetition_loop_detected=loop_hit,
                        elapsed_s=float(r.get("elapsed_s") or 0.0),
                        peak_vram_gib=float(r.get("peak_vram_gib") or 0.0),
                    )
                )
            return results

        raise FileNotFoundError(
            "No runnable Typhoon OCR V2 2B weights found (need GGUF+mmproj+llama-server OR safetensors)."
        )

    def run_phase2_candidate(
        self,
        candidate_name: str,
        model_path: Path,
        mmproj_path: Path,
        tasks: list[dict[str, Any]],
        config: PipelineConfig,
        log_dir: Path,
    ) -> list[RepairCandidateOutcome]:
        if not tasks:
            return []
        if self.llama_server_bin is None:
            raise FileNotFoundError("llama-server binary is required for Phase-2 GGUF repair.")

        kv_type = config.phase2.gpu0_repair_server.kv_cache_type
        ctx_size = "8192" if self.profile in ("colab-l4", "rig2") else "16384"
        extra_args = [
            "--jinja",
            "-ngl",
            "999",
            "-c",
            ctx_size,
            "-fa",
            "on",
            "-ctk",
            kv_type,
            "-ctv",
            kv_type,
            "--reasoning",
            "off",
        ]
        outcomes: list[RepairCandidateOutcome] = []
        with LlamaServerHandle(
            server_bin=self.llama_server_bin,
            model_path=model_path,
            mmproj_path=mmproj_path,
            port=8080,
            log_path=log_dir / f"phase2_{candidate_name}_llama_server.log",
            extra_args=extra_args,
        ) as srv:
            peak_vram = query_nvidia_smi_vram()[0]
            with httpx.Client(timeout=180.0) as client:
                for task in tasks:
                    t0 = time.perf_counter()
                    crop_img = Image.open(task["crop_path"]).convert("RGB")
                    data_url = pil_to_data_url(crop_img)
                    req_dict = task["grounded_request"]
                    sys_msg = req_dict["messages"][0]["content"]
                    user_text = (
                        f"{req_dict['messages'][1]['content']}\n\n"
                        f"=== Blind Model 2 OCR Reading (Typhoon OCR V2) ===\n"
                        f"{task.get('model2_aligned_text') or '(None)'}\n\n"
                        f"=== Phase-1 CPU Triage Flags ===\n"
                        f"Issues: {', '.join(task.get('issues', []))}\n"
                        f"Details: {json.dumps(task.get('details', {}), ensure_ascii=False)}\n\n"
                        "Inspect the attached cropped block image carefully together with Model 1, Model 2, "
                        "and the Hybrid RAG context. Output STRICT JSON matching the CorrectedBlock schema."
                    )

                    base_payload = {
                        "model": candidate_name,
                        "temperature": 0.0,
                        "max_tokens": 4096,
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": data_url}},
                                    {"type": "text", "text": user_text},
                                ],
                            },
                        ],
                    }

                    raw_content = ""
                    err_msg: str | None = None
                    try:
                        payload_schema = {**base_payload, "response_format": req_dict["response_format"]}
                        resp = client.post(f"{srv.base_url}/chat/completions", json=payload_schema)
                        if resp.status_code >= 400:
                            # Fallback to plain json_object if strict grammar fails on a template
                            payload_obj = {**base_payload, "response_format": {"type": "json_object"}}
                            resp = client.post(f"{srv.base_url}/chat/completions", json=payload_obj)
                        resp.raise_for_status()
                        peak_vram = max(peak_vram, query_nvidia_smi_vram()[0])
                        raw_content = str(resp.json()["choices"][0]["message"]["content"])
                        json_text = _extract_json_object_text(raw_content)
                        parsed = CorrectedBlock.model_validate_json(json_text)
                        outcome = RepairCandidateOutcome(
                            candidate_name=candidate_name,
                            model_file=model_path.name,
                            raw_response=raw_content,
                            corrected_text=parsed.corrected_text,
                            preserved_numeral_style=parsed.preserved_numeral_style,
                            matched_entities=parsed.matched_entities,
                            citation_doc_ids=parsed.citation_doc_ids,
                            confidence_flag=parsed.confidence_flag,
                            requires_human_review=parsed.requires_human_review,
                            parse_ok=True,
                            peak_vram_gib=peak_vram,
                            elapsed_s=round(time.perf_counter() - t0, 3),
                        )
                        outcomes.append(outcome)
                        if self._checkpoint_store and self._checkpoint_store.enabled:
                            self._checkpoint_store.append_record(
                                phase2_candidate_filename(candidate_name),
                                {
                                    "task_key": repair_task_key(int(task["page_num"]), str(task["block_id"])),
                                    **outcome.model_dump(),
                                },
                            )
                        continue
                    except Exception as exc:
                        peak_vram = max(peak_vram, query_nvidia_smi_vram()[0])
                        err_msg = str(exc)

                    outcomes.append(
                        RepairCandidateOutcome(
                            candidate_name=candidate_name,
                            model_file=model_path.name,
                            raw_response=raw_content,
                            corrected_text=task.get("raw_text", ""),
                            confidence_flag="LOW",
                            requires_human_review=True,
                            parse_ok=False,
                            peak_vram_gib=peak_vram,
                            elapsed_s=round(time.perf_counter() - t0, 3),
                            error=err_msg,
                        )
                    )
        return outcomes

    def run_closed_loop_reverify(
        self,
        tasks: list[dict[str, Any]],
        inventory: ModelInventory,
        config: PipelineConfig,
        work_dir: Path,
        log_dir: Path,
    ) -> list[ReverifyOutcome]:
        if not tasks:
            return []

        def _build_vqa_prompt(task: dict[str, Any]) -> str:
            return (
                "You are an independent Thai/English OCR accuracy verifier.\n"
                "Compare the attached cropped document image carefully against the Proposed Repaired Text below.\n"
                "Check every Arabic digit (0-9), Thai digit (๐-๙), decimal point, Thai consonant, vowel, tone mark, "
                "and table row/cell.\n"
                f"Triage issues previously detected: {', '.join(task.get('issues', []))}\n\n"
                f"Proposed Repaired Text:\n{task['repaired_text']}\n\n"
                'Return ONLY a single JSON object: {"verdict": "PASS" or "FAIL", "reason": "<short reason>"}.'
            )

        def _parse_verdict(raw_txt: str, verifier_name: str, elapsed_s: float) -> ReverifyOutcome:
            try:
                obj = json.loads(_extract_json_object_text(raw_txt))
                v = str(obj.get("verdict", "FAIL")).strip().upper()
                verdict = "PASS" if v == "PASS" else "FAIL"
                reason = str(obj.get("reason", ""))
            except Exception:
                verdict = "PASS" if re.search(r'\bPASS\b', raw_txt) and "FAIL" not in raw_txt.upper() else "FAIL"
                reason = "fallback_parse"
            return ReverifyOutcome(
                verifier_name=verifier_name,
                verdict=verdict,
                reason=reason,
                raw_response=raw_txt,
                elapsed_s=elapsed_s,
            )

        # Prefer Typhoon OCR V2 2B GGUF (or P220 if Typhoon GGUF absent), then HF safetensors fallback
        gguf_path: Path | None = None
        mmproj_path: Path | None = None
        verifier_name = "typhoon-ocr2-2b"
        extra_args = ["--jinja", "--reasoning", "off", "-c", "16384", "--image-max-tokens", "4096", "-ngl", "999", "-fa", "on"]

        if inventory.typhoon_ocr2_gguf and inventory.typhoon_ocr2_mmproj:
            gguf_path = inventory.typhoon_ocr2_gguf
            mmproj_path = inventory.typhoon_ocr2_mmproj
        elif inventory.p220_gguf and inventory.p220_mmproj:
            gguf_path = inventory.p220_gguf
            mmproj_path = inventory.p220_mmproj
            verifier_name = "P220-ThaiOCR-9B"
            extra_args = [
                "--jinja",
                "-c",
                "16384",
                "--image-min-tokens",
                "64",
                "--reasoning",
                "off",
                "-ngl",
                "999",
                "-fa",
                "on",
            ]

        if self.llama_server_bin is not None and gguf_path is not None and mmproj_path is not None:
            outcomes: list[ReverifyOutcome] = []
            with LlamaServerHandle(
                server_bin=self.llama_server_bin,
                model_path=gguf_path,
                mmproj_path=mmproj_path,
                port=8082,
                log_path=log_dir / "phase2_reverify_llama_server.log",
                extra_args=extra_args,
            ) as srv:
                with httpx.Client(timeout=120.0) as client:
                    for task in tasks:
                        t0 = time.perf_counter()
                        img = upscale_min_long(Image.open(task["crop_path"]).convert("RGB"), min_long=800)
                        payload = {
                            "model": verifier_name,
                            "temperature": 0.0,
                            "max_tokens": 512,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "image_url", "image_url": {"url": pil_to_data_url(img)}},
                                        {"type": "text", "text": _build_vqa_prompt(task)},
                                    ],
                                }
                            ],
                        }
                        try:
                            resp = client.post(f"{srv.base_url}/chat/completions", json=payload)
                            resp.raise_for_status()
                            raw_txt = str(resp.json()["choices"][0]["message"]["content"])
                            rev_out = _parse_verdict(raw_txt, verifier_name, round(time.perf_counter() - t0, 3))
                            outcomes.append(rev_out)
                            if (
                                self._checkpoint_store
                                and self._checkpoint_store.enabled
                                and "reverify_key" in task
                            ):
                                self._checkpoint_store.append_record(
                                    PHASE2_REVERIFY_FILE,
                                    {"task_key": str(task["reverify_key"]), **rev_out.model_dump()},
                                )
                        except Exception as exc:
                            outcomes.append(
                                ReverifyOutcome(
                                    verifier_name=verifier_name,
                                    verdict="FAIL",
                                    reason=f"reverify_error: {exc}",
                                    elapsed_s=round(time.perf_counter() - t0, 3),
                                )
                            )
            return outcomes

        if inventory.typhoon_ocr2_safetensors is not None:
            dtype = "float16" if inventory.profile == "rig2" else "bfloat16"
            manifest = [
                {
                    "item_id": idx,
                    "crop_path": str(task["crop_path"]),
                    "prompt": _build_vqa_prompt(task),
                }
                for idx, task in enumerate(tasks)
            ]
            rows = _run_hf_subprocess(
                task="typhoon_vqa",
                model_path=inventory.typhoon_ocr2_safetensors,
                manifest=manifest,
                work_dir=work_dir,
                log_path=log_dir / "phase2_reverify_hf.log",
                dtype=dtype,
                max_new_tokens=512,
            )
            return [
                _parse_verdict(str(r.get("raw_text") or ""), "typhoon-ocr2-2b-hf", float(r.get("elapsed_s") or 0.0))
                for r in rows
            ]

        return [
            ReverifyOutcome(
                verifier_name="none",
                verdict="FAIL",
                reason="No closed-loop verifier available.",
            )
            for _ in tasks
        ]
