"""Dual-Engine retrieval components: CPU ONNX models, SQLite FTS5+DuckDB+RapidFuzz glossary, Hybrid RAG."""

from rag_correction_plug.retriever.chem_lookup import ChemicalEntityStore
from rag_correction_plug.retriever.hybrid_rag import HybridRAGRetriever
from rag_correction_plug.retriever.models import (
    DeterministicHashEmbedder,
    EmbeddingBackend,
    LexicalOverlapReranker,
    OnnxBgeM3Embedder,
    OnnxBgeRerankerV2M3,
    RerankerBackend,
    create_embedder,
    create_reranker,
)

__all__ = [
    "ChemicalEntityStore",
    "DeterministicHashEmbedder",
    "EmbeddingBackend",
    "HybridRAGRetriever",
    "LexicalOverlapReranker",
    "OnnxBgeM3Embedder",
    "OnnxBgeRerankerV2M3",
    "RerankerBackend",
    "create_embedder",
    "create_reranker",
]
