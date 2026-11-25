"""CPU-resident Hybrid RAG retriever combining LanceDB Dense+FTS RRF fusion & Cross-Encoder reranking."""

from __future__ import annotations

import json
from typing import Any

from lancedb.rerankers import RRFReranker

from rag_correction_plug.ingest.indexer import IncrementalLanceIndexer
from rag_correction_plug.ingest.normalizer import ThaiChemTokenizer, normalize_chem_thai_text
from rag_correction_plug.retriever.models import EmbeddingBackend, RerankerBackend
from rag_correction_plug.runtime import RAGSettings
from rag_correction_plug.schemas import RetrievedChunk


class HybridRAGRetriever:
    """Runs Dense + BM25 Hybrid Search (RRF) on LanceDB and CPU Cross-Encoder reranking."""

    def __init__(
        self,
        settings: RAGSettings,
        indexer: IncrementalLanceIndexer,
        embedder: EmbeddingBackend,
        reranker: RerankerBackend,
        tokenizer: ThaiChemTokenizer,
    ) -> None:
        self.settings = settings
        self.indexer = indexer
        self.embedder = embedder
        self.reranker = reranker
        self.tokenizer = tokenizer

    def search(
        self,
        query_span: str,
        surrounding_context: str = "",
        *,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Retrieve Top-K reranked reference chunks from LanceDB using 0 GB VRAM."""
        table = self.indexer.get_table()
        limit_final = top_k or self.settings.rerank_top_k
        combined_raw = f"{query_span} {surrounding_context}".strip()
        normalized_query = normalize_chem_thai_text(combined_raw, preserve_thai_digits=False)
        bm25_query = self.tokenizer.to_bm25_string(normalized_query)

        diag: dict[str, Any] = {
            "embedder_backend": self.embedder.backend_name,
            "reranker_backend": self.reranker.backend_name,
            "hybrid_candidates": 0,
            "mode": "empty",
        }

        if table is None or not normalized_query:
            return [], diag

        q_vec = self.embedder.embed_texts([normalized_query])[0].tolist()
        candidate_rows: list[dict[str, Any]] = []

        if bm25_query.strip():
            try:
                reranker = RRFReranker(K=self.settings.rrf_k)
                candidate_rows = (
                    table.search(
                        query_type="hybrid",
                        vector_column_name="vector",
                        fts_columns="bm25_tokens",
                    )
                    .vector(q_vec)
                    .text(bm25_query)
                    .rerank(reranker)
                    .limit(self.settings.rrf_top_k)
                    .to_list()
                )
                diag["mode"] = "hybrid_rrf"
            except Exception:
                candidate_rows = []

        if not candidate_rows:
            # Fallback to dense vector search if FTS query contains no indexable terms
            candidate_rows = table.search(q_vec, vector_column_name="vector").limit(self.settings.dense_top_k).to_list()
            diag["mode"] = "dense_fallback"

        diag["hybrid_candidates"] = len(candidate_rows)
        if not candidate_rows:
            return [], diag

        passages = [str(r.get("raw_content", "")) for r in candidate_rows]
        rerank_scores = self.reranker.score_pairs(normalized_query, passages)

        hits: list[RetrievedChunk] = []
        for row, rr_score in zip(candidate_rows, rerank_scores):
            raw_img_json = row.get("image_paths_json") or "[]"
            raw_meta_json = row.get("metadata_json") or "{}"
            try:
                image_paths = json.loads(raw_img_json) if isinstance(raw_img_json, str) else list(raw_img_json)
            except Exception:
                image_paths = []
            try:
                meta = json.loads(raw_meta_json) if isinstance(raw_meta_json, str) else dict(raw_meta_json)
            except Exception:
                meta = {}

            hybrid_score = float(row.get("_relevance_score") or row.get("_score") or 0.0)
            hits.append(
                RetrievedChunk(
                    chunk_id=str(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    source_path=str(row["source_path"]),
                    header_path=str(row.get("header_path") or ""),
                    raw_content=str(row["raw_content"]),
                    image_paths=image_paths,
                    hybrid_score=round(hybrid_score, 6),
                    rerank_score=round(float(rr_score), 6),
                    metadata=meta,
                )
            )

        hits.sort(key=lambda item: (item.rerank_score, item.hybrid_score), reverse=True)
        return hits[:limit_final], diag
