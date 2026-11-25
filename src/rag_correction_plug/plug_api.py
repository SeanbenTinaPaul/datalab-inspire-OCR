"""Drop-in Python API adapter integrating Dual-Engine Hybrid RAG into OCR correction workflows."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from rag_correction_plug.ingest.figure_captioner import FigureCaptioner
from rag_correction_plug.ingest.indexer import IncrementalLanceIndexer
from rag_correction_plug.ingest.normalizer import (
    ThaiChemTokenizer,
    detect_numeral_style,
    normalize_chem_thai_text,
)
from rag_correction_plug.retriever.chem_lookup import ChemicalEntityStore
from rag_correction_plug.retriever.hybrid_rag import HybridRAGRetriever
from rag_correction_plug.retriever.models import create_embedder, create_reranker
from rag_correction_plug.runtime import (
    RAGSettings,
    assert_loopback_url,
    enforce_offline_env,
    load_settings,
)
from rag_correction_plug.schemas import (
    CorrectedBlock,
    GroundedCorrectionRequest,
    GroundingPayload,
    IndexFileResult,
    IngestedFigure,
)


def _extract_plain_text_from_ocr_block(ocr_block: dict[str, Any]) -> str:
    """Extract clean readable text from a `datalab_ocr` ParsedBlock or generic OCR dict."""
    if ocr_block.get("markdown"):
        return str(ocr_block["markdown"]).strip()
    if ocr_block.get("text"):
        return str(ocr_block["text"]).strip()
    if ocr_block.get("raw_text"):
        return str(ocr_block["raw_text"]).strip()
    html_str = str(ocr_block.get("html") or "").strip()
    if html_str:
        return BeautifulSoup(html_str, "lxml").get_text(" ", strip=True)
    return ""


class GroundedCorrectionPlugin:
    """100% offline, 0-VRAM CPU Hybrid RAG & Chemical Entity Grounding Plugin."""

    def __init__(
        self,
        settings: RAGSettings | None = None,
        *,
        seed_glossary_if_empty: bool = True,
    ) -> None:
        self.settings = settings or load_settings()
        enforce_offline_env(
            hf_hub_offline=self.settings.hf_hub_offline,
            transformers_offline=self.settings.transformers_offline,
            do_not_track=self.settings.do_not_track,
        )
        self.settings.ensure_directories()

        self.tokenizer = ThaiChemTokenizer(self.settings.custom_dict_path)
        self.embedder = create_embedder(self.settings)
        self.reranker = create_reranker(self.settings)
        self.chem_store = ChemicalEntityStore(
            self.settings.chem_sqlite_path,
            duckdb_path=self.settings.chem_duckdb_path,
        )
        if seed_glossary_if_empty and self.chem_store.count_entities() == 0:
            self.chem_store.seed_default_analytical_chemistry_glossary()

        self.indexer = IncrementalLanceIndexer(
            settings=self.settings,
            embedder=self.embedder,
            tokenizer=self.tokenizer,
        )
        self.retriever = HybridRAGRetriever(
            settings=self.settings,
            indexer=self.indexer,
            embedder=self.embedder,
            reranker=self.reranker,
            tokenizer=self.tokenizer,
        )
        self.captioner = FigureCaptioner(
            base_url=self.settings.llama_server_base_url,
            model=self.settings.caption_model,
            timeout_seconds=self.settings.timeout_seconds,
            allowed_hosts=self.settings.allowed_local_hosts,
        )

    def ingest_file(self, path: str | Path, *, force: bool = False) -> IndexFileResult:
        """Incrementally ingest a single document (`.md`, `.html`, `.json`, `.docx`, `.xlsx`)."""
        return self.indexer.ingest_file(path, force=force)

    def ingest_directory(self, directory: str | Path, *, force: bool = False) -> list[IndexFileResult]:
        """Incrementally ingest all supported documents in a folder."""
        return self.indexer.ingest_directory(directory, force=force)

    async def caption_and_index_figures(
        self,
        figures: list[IngestedFigure],
        doc_path: str | Path,
        *,
        context_hint: str = "",
    ) -> list[IngestedFigure]:
        """Caption extracted figures sequentially on local GPU llama-server and index into LanceDB."""
        captioned = await self.captioner.caption_figures_batch(figures, context_hint=context_hint)
        parsed = self.indexer.chunker  # ensure attributes loaded
        _ = parsed
        from rag_correction_plug.ingest.parsers import parse_document

        doc = parse_document(doc_path, self.settings.figures_dir, prefer_docling=self.settings.prefer_docling)
        self.indexer.index_parsed_document(doc, captioned_figures=captioned, force=True)
        return captioned

    def retrieve_grounding_context(
        self,
        garbled_ocr_span: str,
        surrounding_context: str = "",
    ) -> GroundingPayload:
        """Run Dual-Engine retrieval: SQLite FTS5 trigram + RapidFuzz + LanceDB Hybrid RRF + Rerank."""
        detected_style = detect_numeral_style(garbled_ocr_span)
        normalized_span = normalize_chem_thai_text(garbled_ocr_span, preserve_thai_digits=False)
        bm25_tokens = self.tokenizer.to_bm25_string(f"{normalized_span} {surrounding_context}".strip())

        entities = self.chem_store.lookup(
            garbled_ocr_span,
            surrounding_context=surrounding_context,
            top_k=self.settings.entity_top_k,
            score_cutoff=self.settings.entity_score_cutoff,
        )
        references, rag_diag = self.retriever.search(
            garbled_ocr_span,
            surrounding_context=surrounding_context,
            top_k=self.settings.rerank_top_k,
        )
        return GroundingPayload(
            raw_query_span=garbled_ocr_span,
            normalized_query_span=normalized_span,
            bm25_query_tokens=bm25_tokens,
            detected_numeral_style=detected_style,
            entities=entities,
            references=references,
            diagnostics={
                **rag_diag,
                "entity_count": len(entities),
                "reference_count": len(references),
                "glossary_total": self.chem_store.count_entities(),
                "indexed_chunks_total": self.indexer.count_chunks(),
            },
        )

    def build_grounded_correction_request(self, ocr_block: dict[str, Any]) -> dict[str, Any]:
        """Build a schema-locked OpenAI/llama.cpp correction payload for an upstream OCR block."""
        raw_content = str(
            ocr_block.get("html")
            or ocr_block.get("markdown")
            or ocr_block.get("text")
            or ""
        ).strip()
        plain_span = _extract_plain_text_from_ocr_block(ocr_block) or raw_content
        surrounding = str(ocr_block.get("surrounding_context") or "").strip()
        if not surrounding and isinstance(ocr_block.get("section_hierarchy"), dict):
            surrounding = " ".join(str(v) for v in ocr_block["section_hierarchy"].values())

        grounding = self.retrieve_grounding_context(plain_span, surrounding_context=surrounding)
        style = grounding.detected_numeral_style

        numeral_rule = {
            "thai": "CRITICAL: The input uses Thai numerals (๐-๙). Preserve Thai numerals (๐-๙) in corrected_text and set preserved_numeral_style='thai'.",
            "arabic": "Preserve Arabic numerals (0-9) in corrected_text and set preserved_numeral_style='arabic'.",
            "mixed": "The input mixes Thai and Arabic numerals. Preserve each span's original numeral system and set preserved_numeral_style='mixed'.",
            "none": "No numerals present; set preserved_numeral_style='none'.",
        }[style]

        if grounding.entities:
            ent_lines = [
                f"- [{e.chem_id}] {e.canonical_name} | CAS: {e.cas_no} | Formula: {e.molecular_formula} | "
                f"Thai: {e.thai_standard_name} | Units: {e.allowed_units} | Limit: {e.gov_standard_limit} "
                f"(score={e.match_score}, via={e.matched_via})"
                for e in grounding.entities
            ]
        else:
            ent_lines = ["- (None matched above threshold)"]

        if grounding.references:
            ref_lines = [
                f"- [{r.doc_id} | {r.chunk_id}] ({r.header_path or r.source_path}, rerank={r.rerank_score}):\n"
                f"  {r.raw_content[:1200]}"
                for r in grounding.references
            ]
        else:
            ref_lines = ["- (No local reference excerpts matched)"]

        system_prompt = (
            "You are a precision QA/QC OCR Correction Assistant for Thai/English analytical chemistry documents "
            "(ISO/IEC 17025 SOP, WI, COA, TOR).\n"
            "STRICT GROUNDING RULES:\n"
            "1. Fix OCR character corruptions ONLY when supported by Verified Entity Dictionary Matches or "
            "Authoritative Reference Excerpts below. NEVER invent limits, CAS numbers, or ungrounded facts.\n"
            f"2. {numeral_rule}\n"
            "3. Preserve HTML <table>/<br> or Markdown structure of the OCR block.\n"
            "4. If no retrieved entity/reference verifies an ambiguous token, leave it conservative and set "
            "requires_human_review=true and confidence_flag='LOW' or 'NO_EVIDENCE'.\n"
            "5. Output STRICT JSON matching the CorrectedBlock schema."
        )

        user_prompt = (
            f"=== Raw OCR Block ({ocr_block.get('id', 'block')}, type={ocr_block.get('block_type', 'Text')}) ===\n"
            f"{raw_content}\n\n"
            f"=== Verified Entity Dictionary Matches ===\n"
            + "\n".join(ent_lines)
            + "\n\n=== Authoritative Reference Excerpts (LanceDB Hybrid RAG) ===\n"
            + "\n".join(ref_lines)
        )

        schema = CorrectedBlock.model_json_schema()
        req = GroundedCorrectionRequest(
            model=self.settings.correction_model,
            temperature=self.settings.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "CorrectedBlock",
                    "strict": True,
                    "schema": schema,
                },
            },
            pydantic_schema=schema,
            ocr_block_id=ocr_block.get("id"),
            preserved_numeral_style=style,
            grounding_payload=grounding,
        )
        return req.model_dump()

    def correct_block_local(
        self,
        ocr_block: dict[str, Any],
        *,
        base_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> CorrectedBlock:
        """Execute the schema-locked correction request against local `llama-server` on loopback."""
        req_dict = self.build_grounded_correction_request(ocr_block)
        target_base = assert_loopback_url(
            base_url or self.settings.llama_server_base_url,
            allowed_hosts=self.settings.allowed_local_hosts,
        ).rstrip("/")

        # Try instructor when installed and no custom test transport is injected
        if transport is None:
            try:
                import instructor
                from openai import OpenAI

                openai_client = OpenAI(base_url=target_base, api_key="local-offline")
                patched = instructor.from_openai(openai_client, mode=instructor.Mode.JSON)
                return patched.chat.completions.create(
                    model=req_dict["model"],
                    temperature=req_dict["temperature"],
                    messages=req_dict["messages"],
                    response_model=CorrectedBlock,
                )
            except ImportError:
                pass

        payload = {
            "model": req_dict["model"],
            "temperature": req_dict["temperature"],
            "messages": req_dict["messages"],
            "response_format": req_dict["response_format"],
        }
        client_kwargs: dict[str, Any] = {"timeout": self.settings.timeout_seconds}
        if transport is not None:
            client_kwargs["transport"] = transport

        with httpx.Client(**client_kwargs) as client:
            resp = client.post(f"{target_base}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()

        raw_msg = str(data["choices"][0]["message"]["content"]).strip()
        fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw_msg, re.DOTALL)
        json_text = fence.group(1) if fence else raw_msg
        return CorrectedBlock.model_validate_json(json_text)


_DEFAULT_PLUGIN: GroundedCorrectionPlugin | None = None


def _get_default_plugin(settings: RAGSettings | None = None) -> GroundedCorrectionPlugin:
    global _DEFAULT_PLUGIN
    if settings is not None:
        return GroundedCorrectionPlugin(settings=settings)
    if _DEFAULT_PLUGIN is None:
        _DEFAULT_PLUGIN = GroundedCorrectionPlugin()
    return _DEFAULT_PLUGIN


def retrieve_grounding_context(
    garbled_ocr_span: str,
    surrounding_context: str = "",
    *,
    settings: RAGSettings | None = None,
) -> GroundingPayload:
    """Module-level Dual-Engine grounding entrypoint."""
    return _get_default_plugin(settings).retrieve_grounding_context(
        garbled_ocr_span=garbled_ocr_span,
        surrounding_context=surrounding_context,
    )


def build_grounded_correction_request(
    ocr_block: dict[str, Any],
    *,
    settings: RAGSettings | None = None,
) -> dict[str, Any]:
    """Module-level drop-in adapter returning a schema-locked OCR correction request dict."""
    return _get_default_plugin(settings).build_grounded_correction_request(ocr_block)
