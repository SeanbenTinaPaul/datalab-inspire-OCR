"""CPU-only ONNX Runtime (`0 GB VRAM`) embedding & reranking backends plus deterministic fallbacks."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from rag_correction_plug.ingest.normalizer import normalize_chem_thai_text
from rag_correction_plug.runtime import (
    RAGSettings,
    build_cpu_ort_session_options,
    enforce_offline_env,
)


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Protocol for dense text embedders running strictly on CPU."""

    dim: int
    backend_name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return `(len(texts), dim)` float32 L2-normalized embeddings."""


@runtime_checkable
class RerankerBackend(Protocol):
    """Protocol for cross-encoder rerankers running strictly on CPU."""

    backend_name: str

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Return relevance scores in [0.0, 1.0] aligned with `passages`."""


def _pick_onnx_file(model_dir: Path) -> tuple[Path, Path]:
    """Locate `(onnx_file, tokenizer_dir)` checking root and nested `onnx/` layouts."""
    candidates = [
        (model_dir / "model_quantized.onnx", model_dir),
        (model_dir / "model.onnx", model_dir),
        (
            model_dir / "onnx" / "model_quantized.onnx",
            model_dir / "onnx" if (model_dir / "onnx" / "tokenizer.json").exists() else model_dir,
        ),
        (
            model_dir / "onnx" / "model.onnx",
            model_dir / "onnx" if (model_dir / "onnx" / "tokenizer.json").exists() else model_dir,
        ),
    ]
    for onnx_path, tok_dir in candidates:
        if onnx_path.exists():
            return onnx_path, tok_dir
    return model_dir / "model.onnx", model_dir


class _TokenizersFallback:
    """Lightweight offline wrapper around `tokenizers.Tokenizer` when `transformers` is absent."""

    def __init__(self, tokenizer_json: Path) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_json))

    def __call__(
        self,
        inputs: list[str] | list[list[str]],
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 8192,
        return_tensors: str = "np",
    ) -> dict[str, np.ndarray]:
        _ = (padding, return_tensors)
        if truncation:
            self._tok.enable_truncation(max_length=max_length)
        self._tok.enable_padding(pad_id=1, pad_token="<pad>")
        encoded = self._tok.encode_batch(
            [tuple(x) if isinstance(x, list) else x for x in inputs]
        )
        input_ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _load_offline_tokenizer(tok_dir: Path) -> Any:
    """Load tokenizer strictly from local disk (`AutoTokenizer` first, `tokenizers.json` fallback)."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    except ImportError:
        tok_json = tok_dir / "tokenizer.json"
        if not tok_json.exists():
            raise FileNotFoundError(
                f"Neither `transformers` nor `{tok_json}` is available for offline tokenization."
            )
        return _TokenizersFallback(tok_json)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class OnnxBgeM3Embedder:
    """Offline `BAAI/bge-m3` ONNX Runtime CPU embedder (0 GB VRAM, i7-12700 thread tuned)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        intra_op_num_threads: int = 12,
        inter_op_num_threads: int = 2,
        max_length: int = 8192,
        dim: int = 1024,
    ) -> None:
        enforce_offline_env()
        import onnxruntime as ort

        onnx_path, tok_dir = _pick_onnx_file(model_dir)
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX bge-m3 model not found at {onnx_path}. Run scripts/export_onnx_models.py first."
            )
        self.dim = dim
        self.max_length = max_length
        self.backend_name = f"onnx-bge-m3:{onnx_path.name}"
        self._tokenizer = _load_offline_tokenizer(tok_dir)
        sess_opts = build_cpu_ort_session_options(
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._valid_inputs = {inp.name for inp in self._session.get_inputs()}

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        feed = {k: v for k, v in encoded.items() if k in self._valid_inputs}
        outputs = self._session.run(None, feed)
        token_embeddings = outputs[0]
        # BGE-M3 dense vector uses CLS pooling (index 0) + L2 normalization
        cls_vecs = token_embeddings[:, 0, :] if token_embeddings.ndim == 3 else token_embeddings
        return _l2_normalize(cls_vecs.astype(np.float32))


class OnnxBgeRerankerV2M3:
    """Offline `BAAI/bge-reranker-v2-m3` ONNX Runtime CPU cross-encoder (0 GB VRAM)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        intra_op_num_threads: int = 12,
        inter_op_num_threads: int = 2,
        max_length: int = 8192,
    ) -> None:
        enforce_offline_env()
        import onnxruntime as ort

        onnx_path, tok_dir = _pick_onnx_file(model_dir)
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX bge-reranker-v2-m3 model not found at {onnx_path}. Run scripts/export_onnx_models.py first."
            )
        self.max_length = max_length
        self.backend_name = f"onnx-bge-reranker-v2-m3:{onnx_path.name}"
        self._tokenizer = _load_offline_tokenizer(tok_dir)
        sess_opts = build_cpu_ort_session_options(
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._valid_inputs = {inp.name for inp in self._session.get_inputs()}

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [[query, p] for p in passages]
        encoded = self._tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        feed = {k: v for k, v in encoded.items() if k in self._valid_inputs}
        logits = self._session.run(None, feed)[0]
        flat = np.asarray(logits).reshape(-1)
        scores = [1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(x))))) for x in flat]
        return scores


class DeterministicHashEmbedder:
    """Zero-weight CPU fallback embedder using hashed word + Thai/Latin char-trigram features."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.backend_name = "deterministic-cpu-hash"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, raw in enumerate(texts):
            norm = normalize_chem_thai_text(raw).lower()
            features: list[tuple[str, float]] = []
            words = re.findall(r"[^\s<>\"'=]+", norm)
            for w in words:
                features.append((f"w:{w}", 2.0))
                if len(w) >= 3:
                    for i in range(len(w) - 2):
                        features.append((f"g:{w[i : i + 3]}", 1.0))
            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign * weight
        return _l2_normalize(mat)


class LexicalOverlapReranker:
    """Zero-weight CPU fallback reranker combining token overlap and character-trigram similarity."""

    backend_name = "deterministic-lexical-reranker"

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        q_norm = normalize_chem_thai_text(query).lower()
        q_words = set(re.findall(r"[a-z0-9ก-๛._/-]{2,}", q_norm))
        q_trigrams = {q_norm[i : i + 3] for i in range(max(0, len(q_norm) - 2))}
        scores: list[float] = []
        for p in passages:
            p_norm = normalize_chem_thai_text(p).lower()
            p_words = set(re.findall(r"[a-z0-9ก-๛._/-]{2,}", p_norm))
            p_trigrams = {p_norm[i : i + 3] for i in range(max(0, len(p_norm) - 2))}
            word_recall = (len(q_words & p_words) / len(q_words)) if q_words else 0.0
            tri_recall = (len(q_trigrams & p_trigrams) / len(q_trigrams)) if q_trigrams else 0.0
            scores.append(round(0.65 * word_recall + 0.35 * tri_recall, 4))
        return scores


def create_embedder(settings: RAGSettings) -> EmbeddingBackend:
    """Instantiate offline CPU ONNX BGE-M3 embedder when present, or CPU deterministic fallback."""
    onnx_file, _ = _pick_onnx_file(settings.onnx_bge_m3_dir)
    if onnx_file.exists():
        try:
            return OnnxBgeM3Embedder(
                settings.onnx_bge_m3_dir,
                intra_op_num_threads=settings.intra_op_num_threads,
                inter_op_num_threads=settings.inter_op_num_threads,
                max_length=settings.max_seq_length,
                dim=settings.embedding_dim,
            )
        except Exception:
            if settings.require_onnx_models:
                raise
    elif settings.require_onnx_models:
        raise FileNotFoundError(
            f"require_onnx_models=True but BAAI/bge-m3 ONNX file not found at {onnx_file}."
        )
    return DeterministicHashEmbedder(dim=settings.embedding_dim)


def create_reranker(settings: RAGSettings) -> RerankerBackend:
    """Instantiate offline CPU ONNX BGE-Reranker-v2-M3 when present, or CPU lexical fallback."""
    onnx_file, _ = _pick_onnx_file(settings.onnx_reranker_dir)
    if onnx_file.exists():
        try:
            return OnnxBgeRerankerV2M3(
                settings.onnx_reranker_dir,
                intra_op_num_threads=settings.intra_op_num_threads,
                inter_op_num_threads=settings.inter_op_num_threads,
                max_length=settings.max_seq_length,
            )
        except Exception:
            if settings.require_onnx_models:
                raise
    elif settings.require_onnx_models:
        raise FileNotFoundError(
            f"require_onnx_models=True but BAAI/bge-reranker-v2-m3 ONNX file not found at {onnx_file}."
        )
    return LexicalOverlapReranker()
