"""One-time ONNX export & INT8 quantization utility for BAAI/bge-m3 and BAAI/bge-reranker-v2-m3.

Designed for Desktop Workstation Rig 2 (Drive D:). Reads locally pulled weights under
D:\\Download_hub\\hf_cache\\hub\\ when present so runtime RAG execution runs 100% offline on CPU (0 GB VRAM).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

QuantArch = Literal["avx2", "avx512", "arm64"]

DEFAULT_LOCAL_EMBED_DIR = Path("D:/Download_hub/hf_cache/hub/BAAI-bge-m3")
DEFAULT_LOCAL_RERANK_DIR = Path("D:/Download_hub/hf_cache/hub/BAAI-bge-reranker-v2-m3-safetensors")
DEFAULT_EMBED_MODEL = str(DEFAULT_LOCAL_EMBED_DIR) if DEFAULT_LOCAL_EMBED_DIR.exists() else "BAAI/bge-m3"
DEFAULT_RERANK_MODEL = (
    str(DEFAULT_LOCAL_RERANK_DIR) if DEFAULT_LOCAL_RERANK_DIR.exists() else "BAAI/bge-reranker-v2-m3"
)
DEFAULT_OUTPUT_ROOT = Path("D:/Download_hub/onnx_models")


def _select_quant_config(arch: QuantArch):
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    if arch == "avx512":
        return AutoQuantizationConfig.avx512(is_static=False, per_channel=False)
    if arch == "arm64":
        return AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
    return AutoQuantizationConfig.avx2(is_static=False, per_channel=False)


def export_feature_extraction_model(
    model_id: str,
    output_dir: Path,
    *,
    quantize_int8: bool = False,
    quantize_arch: QuantArch = "avx2",
    local_files_only: bool = False,
) -> Path:
    """Export or quantize an embedding model (e.g. BAAI/bge-m3) to local ONNX on CPU."""
    from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTQuantizer
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(model_id)
    prebuilt_onnx = src_path / "onnx" / "model.onnx"
    if src_path.exists() and prebuilt_onnx.exists():
        # Reuse already-pulled ONNX graph instead of re-exporting from PyTorch weights
        tok_src = src_path / "onnx" if (src_path / "onnx" / "tokenizer.json").exists() else src_path
        tokenizer = AutoTokenizer.from_pretrained(str(tok_src), local_files_only=True)
        ort_model = ORTModelForFeatureExtraction.from_pretrained(
            str(src_path / "onnx"),
            export=False,
            provider="CPUExecutionProvider",
            local_files_only=True,
        )
        ort_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        ort_model = ORTModelForFeatureExtraction.from_pretrained(
            model_id,
            export=True,
            provider="CPUExecutionProvider",
            local_files_only=local_files_only,
        )
        ort_model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

    if quantize_int8:
        quantizer = ORTQuantizer.from_pretrained(ort_model)
        qconfig = _select_quant_config(quantize_arch)
        quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)

    return output_dir


def export_sequence_classification_model(
    model_id: str,
    output_dir: Path,
    *,
    quantize_int8: bool = False,
    quantize_arch: QuantArch = "avx2",
    local_files_only: bool = False,
) -> Path:
    """Export a cross-encoder reranker (e.g. BAAI/bge-reranker-v2-m3) to local ONNX on CPU."""
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    ort_model = ORTModelForSequenceClassification.from_pretrained(
        model_id,
        export=True,
        provider="CPUExecutionProvider",
        local_files_only=local_files_only,
    )
    ort_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    if quantize_int8:
        quantizer = ORTQuantizer.from_pretrained(ort_model)
        qconfig = _select_quant_config(quantize_arch)
        quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)

    return output_dir


def verify_exported_models(
    embed_dir: Path | None,
    rerank_dir: Path | None,
    intra_op_num_threads: int = 12,
    inter_op_num_threads: int = 2,
) -> None:
    """Run a CPU-only ONNX Runtime smoke check on Thai/English analytical chemistry text."""
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_num_threads
    opts.inter_op_num_threads = inter_op_num_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def _pick_onnx(model_dir: Path) -> Path:
        quant = model_dir / "model_quantized.onnx"
        if quant.exists():
            return quant
        root = model_dir / "model.onnx"
        if root.exists():
            return root
        return model_dir / "onnx" / "model.onnx"

    if embed_dir is not None:
        embed_onnx = _pick_onnx(embed_dir)
        if not embed_onnx.exists():
            raise FileNotFoundError(f"Expected embedder ONNX file under {embed_dir}")
        emb_tok = AutoTokenizer.from_pretrained(str(embed_onnx.parent), local_files_only=True)
        emb_sess = ort.InferenceSession(str(embed_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        emb_in = emb_tok("ตะกั่ว Lead 7439-92-1 ISO/IEC 17025", return_tensors="np", truncation=True, max_length=512)
        valid_names = {inp.name for inp in emb_sess.get_inputs()}
        emb_out = emb_sess.run(None, {k: v for k, v in emb_in.items() if k in valid_names})[0]
        cls_vec = emb_out[:, 0, :]
        norm = float(np.linalg.norm(cls_vec))
        print(f"[verify] embedder={embed_onnx.name} dim={cls_vec.shape[-1]} l2_norm={norm:.4f}")

    if rerank_dir is not None:
        rerank_onnx = _pick_onnx(rerank_dir)
        if not rerank_onnx.exists():
            raise FileNotFoundError(f"Expected reranker ONNX file under {rerank_dir}")
        rr_tok = AutoTokenizer.from_pretrained(str(rerank_onnx.parent), local_files_only=True)
        rr_sess = ort.InferenceSession(str(rerank_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        rr_in = rr_tok(
            [["ขีดจำกัดตะกั่วในน้ำดื่ม", "มาตรฐานน้ำบริโภคกำหนดตะกั่ว (Pb) ไม่เกิน 0.01 mg/L ตาม MOPH 414"]],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        )
        rr_names = {inp.name for inp in rr_sess.get_inputs()}
        logits = rr_sess.run(None, {k: v for k, v in rr_in.items() if k in rr_names})[0]
        score = 1.0 / (1.0 + float(np.exp(-float(logits[0][0]))))
        print(f"[verify] reranker={rerank_onnx.name} score={score:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 to offline CPU ONNX models."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument(
        "--only",
        choices=["both", "embed", "rerank"],
        default="both",
        help="Select whether to export/verify both models or only embed/rerank.",
    )
    parser.add_argument("--quantize-int8", action="store_true", help="Apply dynamic INT8 quantization.")
    parser.add_argument(
        "--quantize-arch",
        choices=["avx2", "avx512", "arm64"],
        default="avx2",
        help="Target CPU ISA for INT8 quantization (default avx2 for i7-12700).",
    )
    parser.add_argument("--local-files-only", action="store_true", help="Read only from local Hugging Face cache.")
    parser.add_argument("--skip-export", action="store_true", help="Skip export (use with --verify).")
    parser.add_argument("--verify", action="store_true", help="Run offline CPU ONNX verification after export.")
    parser.add_argument("--intra-threads", type=int, default=12)
    parser.add_argument("--inter-threads", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    embed_dir = args.output_root / "bge-m3"
    rerank_dir = args.output_root / "bge-reranker-v2-m3"

    if not args.skip_export:
        if args.only in ("both", "embed"):
            print(
                f"Exporting embedder {args.embed_model} -> {embed_dir} "
                f"(int8={args.quantize_int8}, arch={args.quantize_arch})"
            )
            export_feature_extraction_model(
                args.embed_model,
                embed_dir,
                quantize_int8=args.quantize_int8,
                quantize_arch=args.quantize_arch,
                local_files_only=args.local_files_only,
            )
        if args.only in ("both", "rerank"):
            print(
                f"Exporting reranker {args.rerank_model} -> {rerank_dir} "
                f"(int8={args.quantize_int8}, arch={args.quantize_arch})"
            )
            export_sequence_classification_model(
                args.rerank_model,
                rerank_dir,
                quantize_int8=args.quantize_int8,
                quantize_arch=args.quantize_arch,
                local_files_only=args.local_files_only,
            )

    if args.verify:
        verify_exported_models(
            embed_dir if args.only in ("both", "embed") else None,
            rerank_dir if args.only in ("both", "rerank") else None,
            intra_op_num_threads=args.intra_threads,
            inter_op_num_threads=args.inter_threads,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
