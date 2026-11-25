"""Incremental SHA-256 document indexer storing chunks in embedded LanceDB with native FTS."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lancedb
import pyarrow as pa
from lancedb.index import FTS

from rag_correction_plug.ingest.chunker import TableSafeChunker
from rag_correction_plug.ingest.normalizer import ThaiChemTokenizer, build_dual_text_fields
from rag_correction_plug.ingest.parsers import (
    ScannedPDFNeedsOCRError,
    _make_doc_id,
    compute_file_sha256,
    parse_document,
)
from rag_correction_plug.runtime import RAGSettings
from rag_correction_plug.schemas import DocumentChunk, IndexFileResult, IngestedFigure, ParsedDocument

if TYPE_CHECKING:
    from rag_correction_plug.retriever.models import EmbeddingBackend

TABLE_NAME = "rag_chunks"


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


class IncrementalLanceIndexer:
    """Manages incremental SHA-256 ingestion, deletion of stale chunks, and native Lance FTS indexing."""

    def __init__(
        self,
        settings: RAGSettings,
        embedder: "EmbeddingBackend",
        tokenizer: ThaiChemTokenizer,
    ) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.embedder = embedder
        self.tokenizer = tokenizer
        self.chunker = TableSafeChunker(
            max_tokens=settings.max_tokens,
            overlap_tokens=settings.overlap_tokens,
            repeat_thead=settings.repeat_thead,
        )
        self._db = lancedb.connect(str(self.settings.lancedb_dir))
        self._init_manifest_db()

    def _arrow_schema(self) -> pa.Schema:
        return pa.schema(
            [
                pa.field("chunk_id", pa.string()),
                pa.field("doc_id", pa.string()),
                pa.field("source_path", pa.string()),
                pa.field("doc_type", pa.string()),
                pa.field("file_sha256", pa.string()),
                pa.field("chunk_index", pa.int32()),
                pa.field("header_path", pa.string()),
                pa.field("raw_content", pa.string()),
                pa.field("bm25_tokens", pa.string()),
                pa.field("numeral_style", pa.string()),
                pa.field("contains_table", pa.bool_()),
                pa.field("image_paths_json", pa.string()),
                pa.field("metadata_json", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self.embedder.dim)),
            ]
        )

    def _init_manifest_db(self) -> None:
        with sqlite3.connect(self.settings.manifest_sqlite_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingest_manifest (
                    source_path TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    figure_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _get_manifest_entry(self, source_path: str) -> tuple[str, str, int] | None:
        with sqlite3.connect(self.settings.manifest_sqlite_path) as conn:
            row = conn.execute(
                "SELECT doc_id, file_sha256, chunk_count FROM ingest_manifest WHERE source_path = ?",
                (source_path,),
            ).fetchone()
            return (row[0], row[1], int(row[2])) if row else None

    def _upsert_manifest(
        self,
        source_path: str,
        doc_id: str,
        file_sha256: str,
        chunk_count: int,
        figure_count: int,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.settings.manifest_sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO ingest_manifest (source_path, doc_id, file_sha256, chunk_count, figure_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_path) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    file_sha256 = excluded.file_sha256,
                    chunk_count = excluded.chunk_count,
                    figure_count = excluded.figure_count,
                    updated_at = excluded.updated_at
                """,
                (source_path, doc_id, file_sha256, chunk_count, figure_count, now),
            )
            conn.commit()

    def get_table(self):
        """Return existing LanceDB table or None if not created yet."""
        names = (
            self._db.list_tables().tables
            if hasattr(self._db, "list_tables")
            else self._db.table_names()
        )
        if TABLE_NAME in names:
            return self._db.open_table(TABLE_NAME)
        return None

    def _ensure_fts_index(self, table: Any) -> None:
        """Create/replace native LanceDB whitespace FTS index over pre-tokenized `bm25_tokens`."""
        table.create_index(
            "bm25_tokens",
            config=FTS(
                base_tokenizer="whitespace",
                lower_case=True,
                stem=False,
                remove_stop_words=False,
                ascii_folding=False,
            ),
            replace=True,
        )

    def _chunks_to_records(self, chunks: list[DocumentChunk]) -> list[dict[str, Any]]:
        if not chunks:
            return []
        vectors = self.embedder.embed_texts([c.raw_content for c in chunks])
        records: list[dict[str, Any]] = []
        for chunk, vec in zip(chunks, vectors):
            records.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "source_path": chunk.source_path,
                    "doc_type": chunk.doc_type,
                    "file_sha256": chunk.file_sha256,
                    "chunk_index": chunk.chunk_index,
                    "header_path": chunk.header_path,
                    "raw_content": chunk.raw_content,
                    "bm25_tokens": chunk.bm25_tokens,
                    "numeral_style": chunk.numeral_style,
                    "contains_table": chunk.contains_table,
                    "image_paths_json": json.dumps(chunk.image_paths, ensure_ascii=False),
                    "metadata_json": json.dumps(chunk.metadata, ensure_ascii=False),
                    "vector": vec.astype("float32").tolist(),
                }
            )
        return records

    def index_parsed_document(
        self,
        doc: ParsedDocument,
        *,
        captioned_figures: list[IngestedFigure] | None = None,
        force: bool = False,
    ) -> IndexFileResult:
        """Chunk, embed on CPU, and incrementally upsert `ParsedDocument` (+ captioned figures)."""
        existing = self._get_manifest_entry(doc.source_path)
        table = self.get_table()

        if existing and existing[1] == doc.file_sha256 and not force and table is not None:
            return IndexFileResult(
                source_path=doc.source_path,
                doc_id=doc.doc_id,
                file_sha256=doc.file_sha256,
                status="unchanged",
                chunks_written=0,
                figures_extracted=len(doc.figures),
            )

        chunks = self.chunker.chunk_document(doc, self.tokenizer)
        next_idx = len(chunks)
        for fig in captioned_figures or []:
            if not fig.caption_text.strip():
                continue
            caption_md = (
                f"## Figure: {fig.figure_id} ({fig.sheet_or_section or 'embedded'})\n"
                f"Image path: {fig.image_path}\n\n{fig.caption_text.strip()}"
            )
            raw_content, bm25_tokens, style = build_dual_text_fields(caption_md, self.tokenizer)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}::fig_{next_idx:04d}",
                    doc_id=doc.doc_id,
                    source_path=doc.source_path,
                    doc_type=doc.doc_type,
                    file_sha256=doc.file_sha256,
                    chunk_index=next_idx,
                    header_path=f"{doc.title} > Figure: {fig.figure_id}",
                    raw_content=raw_content,
                    bm25_tokens=bm25_tokens,
                    numeral_style=style,
                    contains_table=False,
                    image_paths=[fig.image_path],
                    metadata={"kind": "figure_caption", **fig.metadata},
                )
            )
            next_idx += 1

        records = self._chunks_to_records(chunks)
        status: str = "updated" if existing else "inserted"

        if table is None:
            pa_tbl = pa.Table.from_pylist(records, schema=self._arrow_schema())
            table = self._db.create_table(TABLE_NAME, data=pa_tbl)
        else:
            escaped_doc_id = _escape_sql_literal(doc.doc_id)
            table.delete(f"doc_id = '{escaped_doc_id}'")
            if records:
                pa_tbl = pa.Table.from_pylist(records, schema=self._arrow_schema())
                table.add(pa_tbl)

        if records:
            self._ensure_fts_index(table)

        self._upsert_manifest(
            source_path=doc.source_path,
            doc_id=doc.doc_id,
            file_sha256=doc.file_sha256,
            chunk_count=len(records),
            figure_count=len(doc.figures),
        )

        return IndexFileResult(
            source_path=doc.source_path,
            doc_id=doc.doc_id,
            file_sha256=doc.file_sha256,
            status=status,  # type: ignore[arg-type]
            chunks_written=len(records),
            figures_extracted=len(doc.figures),
        )

    def ingest_file(self, file_path: str | Path, *, force: bool = False) -> IndexFileResult:
        """Check file hash first; only parse & re-embed if new or modified."""
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        file_sha = compute_file_sha256(path)
        existing = self._get_manifest_entry(str(path))
        table = self.get_table()
        if existing and existing[1] == file_sha and not force and table is not None:
            return IndexFileResult(
                source_path=str(path),
                doc_id=existing[0],
                file_sha256=file_sha,
                status="unchanged",
                chunks_written=0,
                figures_extracted=0,
            )

        try:
            parsed = parse_document(
                path,
                figures_dir=self.settings.figures_dir,
                prefer_docling=self.settings.prefer_docling,
            )
        except ScannedPDFNeedsOCRError as exc:
            return IndexFileResult(
                source_path=str(path),
                doc_id=_make_doc_id(path),
                file_sha256=file_sha,
                status="needs_ocr",
                chunks_written=0,
                figures_extracted=0,
                error=str(exc),
            )
        return self.index_parsed_document(parsed, force=force)

    def ingest_directory(self, directory: str | Path, *, force: bool = False) -> list[IndexFileResult]:
        """Recursively ingest supported documents (.md, .html, .json, .docx, .xlsx, .pdf)."""
        root = Path(directory).resolve()
        supported = {".md", ".html", ".htm", ".json", ".docx", ".xlsx", ".pdf"}
        results: list[IndexFileResult] = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in supported:
                try:
                    results.append(self.ingest_file(path, force=force))
                except Exception as exc:
                    results.append(
                        IndexFileResult(
                            source_path=str(path),
                            doc_id=path.stem,
                            file_sha256="",
                            status="error",
                            error=str(exc),
                        )
                    )
        return results

    def count_chunks(self) -> int:
        """Return total indexed chunks in LanceDB."""
        table = self.get_table()
        return int(table.count_rows()) if table is not None else 0
