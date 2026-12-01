"""Isolated OS subprocess worker for HF CUDA models (100% VRAM reclamation on process exit)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from dual_gpu_ocr.chandra_parser import CHANDRA_OCR_LAYOUT_PROMPT
from dual_gpu_ocr.checkpoint import atomic_copy_file
from dual_gpu_ocr.pdf_render import scale_to_fit_chandra, upscale_min_long
from dual_gpu_ocr.typhoon_parser import TYPHOON_V2_PROMPT


def _write_jsonl_record(fh: Any, rec: dict[str, Any], out_path: Path, sync_copy: str) -> None:
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fh.flush()
    os.fsync(fh.fileno())
    if sync_copy and not atomic_copy_file(out_path, Path(sync_copy)):
        print(f"[worker-hf] warning: failed atomic sync to {sync_copy}", file=sys.stderr, flush=True)


def _pick_cuda_dtype(torch_mod: Any, requested: str = "auto") -> Any:
    if requested == "float16":
        return torch_mod.float16
    if requested == "bfloat16":
        return torch_mod.bfloat16
    if torch_mod.cuda.is_available():
        major, _ = torch_mod.cuda.get_device_capability(0)
        # Ampere+ (sm_80, A100) has native BF16 tensor cores; Turing (sm_75, 2080 Ti) uses FP16
        return torch_mod.bfloat16 if major >= 8 else torch_mod.float16
    return torch_mod.float32


def _load_vlm_hf(model_path: str, dtype_name: str = "auto") -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = _pick_cuda_dtype(torch, dtype_name)
    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
        "local_files_only": True,
    }
    if torch.cuda.is_available():
        kwargs["attn_implementation"] = "sdpa"

    try:
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    except TypeError:
        # Backward compatibility if older transformers expects torch_dtype
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)

    model = model.eval()
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    if hasattr(processor, "tokenizer") and hasattr(processor.tokenizer, "padding_side"):
        processor.tokenizer.padding_side = "left"
    return torch, model, processor


def _build_eos_ids(model: Any, processor: Any) -> list[int] | int | None:
    eos = getattr(model.generation_config, "eos_token_id", None)
    eos_list = [eos] if isinstance(eos, int) else list(eos or [])
    if hasattr(processor, "tokenizer"):
        im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_list:
            eos_list.append(im_end)
    return eos_list if eos_list else None


def _run_chandra_task(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.input_manifest).read_text(encoding="utf-8"))
    if not manifest:
        return
    t_load0 = time.perf_counter()
    torch, model, processor = _load_vlm_hf(args.model_path, args.dtype)
    eos_ids = _build_eos_ids(model, processor)
    load_s = round(time.perf_counter() - t_load0, 3)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if getattr(args, "append", False) else "w"
    sync_copy = str(getattr(args, "sync_copy", "") or "").strip()

    with out_path.open(mode, encoding="utf-8") as fh:
        for item in manifest:
            pnum = int(item["page_num"])
            img = scale_to_fit_chandra(Image.open(item["image_path"]).convert("RGB"))
            conv = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": CHANDRA_OCR_LAYOUT_PROMPT},
                    ],
                }
            ]
            inputs = processor.apply_chat_template(
                conv,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)

            t0 = time.perf_counter()
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=eos_ids,
                    do_sample=False,
                )
            trimmed = gen_ids[0][inputs["input_ids"].shape[-1] :]
            raw_html = processor.decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            elapsed = round(time.perf_counter() - t0, 3)
            peak_gib = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else 0.0
            )
            rec = {
                "page_num": pnum,
                "raw_html": raw_html,
                "token_count": int(trimmed.shape[0]),
                "elapsed_s": elapsed,
                "load_s": load_s,
                "peak_vram_gib": peak_gib,
            }
            _write_jsonl_record(fh, rec, out_path, sync_copy)
            print(f"[chandra-hf] page {pnum}: {rec['token_count']} toks in {elapsed}s (peak {peak_gib} GiB)", flush=True)


def _apply_template_no_thinking(processor: Any, conv: list[dict[str, Any]]) -> Any:
    try:
        return processor.apply_chat_template(
            conv,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            conv,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )


def _run_typhoon_ocr2_task(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.input_manifest).read_text(encoding="utf-8"))
    if not manifest:
        return
    t_load0 = time.perf_counter()
    torch, model, processor = _load_vlm_hf(args.model_path, args.dtype)
    eos_ids = _build_eos_ids(model, processor)
    load_s = round(time.perf_counter() - t_load0, 3)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if getattr(args, "append", False) else "w"
    sync_copy = str(getattr(args, "sync_copy", "") or "").strip()

    with out_path.open(mode, encoding="utf-8") as fh:
        for item in manifest:
            pnum = int(item["page_num"])
            img = upscale_min_long(Image.open(item["image_path"]).convert("RGB"), min_long=1600)
            conv = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": TYPHOON_V2_PROMPT},
                    ],
                }
            ]
            inputs = _apply_template_no_thinking(processor, conv).to(model.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=eos_ids,
                    do_sample=False,
                )
            trimmed = gen_ids[0][inputs["input_ids"].shape[-1] :]
            raw_text = processor.decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            elapsed = round(time.perf_counter() - t0, 3)
            peak_gib = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else 0.0
            )
            rec = {
                "page_num": pnum,
                "raw_text": raw_text,
                "token_count": int(trimmed.shape[0]),
                "elapsed_s": elapsed,
                "load_s": load_s,
                "peak_vram_gib": peak_gib,
            }
            _write_jsonl_record(fh, rec, out_path, sync_copy)
            print(f"[typhoon2-hf] page {pnum}: {rec['token_count']} toks in {elapsed}s (peak {peak_gib} GiB)", flush=True)


def _run_typhoon_vqa_task(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.input_manifest).read_text(encoding="utf-8"))
    if not manifest:
        return
    torch, model, processor = _load_vlm_hf(args.model_path, args.dtype)
    eos_ids = _build_eos_ids(model, processor)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if getattr(args, "append", False) else "w"
    sync_copy = str(getattr(args, "sync_copy", "") or "").strip()

    with out_path.open(mode, encoding="utf-8") as fh:
        for item in manifest:
            img = upscale_min_long(Image.open(item["crop_path"]).convert("RGB"), min_long=800)
            conv = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": item["prompt"]},
                    ],
                }
            ]
            inputs = _apply_template_no_thinking(processor, conv).to(model.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=eos_ids,
                    do_sample=False,
                )
            trimmed = gen_ids[0][inputs["input_ids"].shape[-1] :]
            raw_text = processor.decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            elapsed = round(time.perf_counter() - t0, 3)
            peak_gib = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                if torch.cuda.is_available()
                else 0.0
            )
            rec = {
                "item_id": item["item_id"],
                "raw_text": raw_text,
                "elapsed_s": elapsed,
                "peak_vram_gib": peak_gib,
            }
            _write_jsonl_record(fh, rec, out_path, sync_copy)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated HF CUDA worker for dual_gpu_ocr")
    parser.add_argument("--task", choices=["chandra", "typhoon_ocr2", "typhoon_vqa"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--append", action="store_true", help="Append records instead of truncating output JSONL")
    parser.add_argument("--sync-copy", default="", help="Optional atomic mirror target path updated after each item")
    args = parser.parse_args(argv)

    if args.task == "chandra":
        _run_chandra_task(args)
    elif args.task == "typhoon_ocr2":
        _run_typhoon_ocr2_task(args)
    else:
        _run_typhoon_vqa_task(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
