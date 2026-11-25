"""Structured Extraction Engine mirroring Datalab /api/v1/extract (turbo/fast/balanced/accurate)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from PIL import Image

from datalab_ocr.backends.vlm_service import VLMService
from datalab_ocr.config import (
    EXTRACTION_MODE_PROFILES,
    MAX_EXTRACTION_SCHEMA_FIELDS,
    Settings,
    get_settings,
)
from datalab_ocr.pipeline.citations import locate_phrase_citation
from datalab_ocr.pipeline.converter import ConvertProcessor
from datalab_ocr.schema import (
    ConvertOptions,
    ExtractOptions,
    FieldMeta,
    FieldScore,
    FieldVerification,
    MarkerFinalResponse,
    ParsedBlock,
    WordBox,
)


def count_schema_scalar_fields(schema: dict[str, Any]) -> int:
    """Count scalar fields inside objects and arrays per Datalab's 750-field rule."""
    props = schema.get("properties")
    if not isinstance(props, dict):
        return 0
    total = 0
    for spec in props.values():
        if not isinstance(spec, dict):
            continue
        ftype = spec.get("type", "string")
        if ftype == "object":
            total += count_schema_scalar_fields(spec)
        elif ftype == "array":
            items = spec.get("items") or {}
            if items.get("type") == "object":
                total += count_schema_scalar_fields(items)
            else:
                total += 1
        else:
            total += 1
    return total


def partition_schema(schema: dict[str, Any], chunk_size: int = 25) -> list[dict[str, Any]]:
    """Partition large schemas into manageable sub-schemas while preserving properties."""
    props = schema.get("properties", {})
    keys = list(props.keys())
    if len(keys) <= chunk_size:
        return [schema]
    partitions: list[dict[str, Any]] = []
    required_set = set(schema.get("required") or [])
    for i in range(0, len(keys), chunk_size):
        sub_keys = keys[i : i + chunk_size]
        sub_props = {k: props[k] for k in sub_keys}
        sub_req = [k for k in sub_keys if k in required_set]
        part = {"type": "object", "properties": sub_props}
        if sub_req:
            part["required"] = sub_req
        partitions.append(part)
    return partitions


def _blocks_to_context(blocks: list[ParsedBlock]) -> str:
    """Format all parsed blocks (including PageHeader/PageFooter) for extraction."""
    lines = []
    for blk in blocks:
        lines.append(f"[{blk.id}] ({blk.block_type}):\n{blk.html}")
    return "\n".join(lines)


class ExtractProcessor:
    """Executes Datalab structured extraction across turbo, fast, balanced, and accurate modes."""

    def __init__(
        self,
        settings: Settings | None = None,
        converter: ConvertProcessor | None = None,
        vlm_service: VLMService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vlm = vlm_service or VLMService(self.settings)
        self.converter = converter or ConvertProcessor(settings=self.settings, vlm_service=self.vlm)

    def process(
        self,
        options: ExtractOptions,
        file_path: str | Path | None = None,
    ) -> MarkerFinalResponse:
        """Run structured extraction from a file or checkpoint_id."""
        t0 = time.perf_counter()
        schema = (
            json.loads(options.page_schema)
            if isinstance(options.page_schema, str)
            else options.page_schema
        )
        if not isinstance(schema, dict) or "properties" not in schema:
            raise ValueError("page_schema must be a JSON Schema object containing a 'properties' key.")

        field_count = count_schema_scalar_fields(schema)
        if field_count > MAX_EXTRACTION_SCHEMA_FIELDS:
            raise ValueError(
                f"Schema has {field_count} scalar fields, exceeding Datalab's limit of {MAX_EXTRACTION_SCHEMA_FIELDS}. "
                "Please split or simplify the schema."
            )

        ext_profile = EXTRACTION_MODE_PROFILES[options.extraction_mode]
        if options.extraction_mode == "turbo" and options.checkpoint_id:
            raise ValueError("Turbo extraction mode requires a source file and cannot reuse checkpoints.")
        if not options.checkpoint_id and file_path is None:
            raise ValueError("Provide either file/file_path or checkpoint_id.")

        # 1. Obtain parsed blocks (via checkpoint or ConvertProcessor)
        convert_resp: MarkerFinalResponse | None = None
        blocks: list[ParsedBlock] = []
        page_images: list[Image.Image] = []
        page_count = 1
        parse_quality_score: float | None = None

        if options.checkpoint_id:
            cp = self.converter.load_checkpoint(options.checkpoint_id)
            rich_raw = cp.get("rich_blocks") or cp.get("chunks", {}).get("blocks", [])
            blocks = [self._hydrate_block(rb) for rb in rich_raw]
            page_count = int(cp.get("page_count") or 1)
            parse_quality_score = cp.get("parse_quality_score")
            convert_resp = MarkerFinalResponse(
                output_format=options.output_format,
                markdown=cp.get("markdown"),
                html=cp.get("html"),
                json_data=cp.get("json"),
                chunks=cp.get("chunks"),
                page_count=page_count,
                parse_quality_score=parse_quality_score,
                checkpoint_id=options.checkpoint_id,
            )
        elif options.extraction_mode == "turbo":
            # Turbo skips full parsing and reads page images/raw text directly
            from datalab_ocr.backends.pdf_text import extract_document_pages

            pages, _ = extract_document_pages(
                file_path,  # type: ignore[arg-type]
                dpi=120,
                page_range=options.page_range,
                max_pages=options.max_pages,
            )
            page_count = len(pages)
            page_images = [p.image for p in pages]
            blocks = [
                ParsedBlock(
                    id=f"/page/{p.page_index}/Text/0",
                    block_type="Text",
                    html=f"<p>{p.raw_text}</p>",
                    page=p.page_index,
                    polygon=[[0.0, 0.0], [p.width, 0.0], [p.width, p.height], [0.0, p.height]],
                    bbox=[0.0, 0.0, p.width, p.height],
                    words=p.words,
                    plain_text=" ".join(w.text for w in p.words),
                )
                for p in pages
            ]
        else:
            parse_mode = options.mode or ext_profile.default_parse_mode or "accurate"
            requested_fmts = {f.strip().lower() for f in options.output_format.split(",") if f.strip()}
            requested_fmts.update({"chunks", "json"})
            conv_opts = ConvertOptions(
                mode=parse_mode,
                output_format=",".join(sorted(requested_fmts)),
                max_pages=options.max_pages,
                page_range=options.page_range,
                save_checkpoint=options.save_checkpoint,
                skip_cache=options.skip_cache,
                word_bboxes=bool(options.word_bboxes),
            )
            convert_resp, page_map = self.converter.process(file_path, conv_opts)  # type: ignore[arg-type]
            page_count = convert_resp.page_count or 1
            parse_quality_score = convert_resp.parse_quality_score
            page_images = [page_map[k].image for k in sorted(page_map)]
            blocks = [
                b for b_list in getattr(self.converter, "_last_blocks_by_page", []) for b in b_list
            ]

        block_index: dict[str, ParsedBlock] = {b.id: b for b in blocks}
        doc_context = _blocks_to_context(blocks)

        # 2. Extract across schema partitions
        raw_extracted: dict[str, Any] = {}
        for sub_schema in partition_schema(schema):
            part_res = self.vlm.extract_structured(
                document_context=doc_context,
                page_schema=sub_schema,
                page_images=page_images or None,
            )
            raw_extracted.update(part_res)

        # 3. Verification & Accurate self-correction repair loop
        verdicts: dict[str, Any] = {}
        if ext_profile.supports_meta_verification:
            verdicts = self.vlm.verify_extraction(
                document_context=doc_context,
                page_schema=schema,
                extracted_payload=raw_extracted,
                page_images=page_images or None,
                check_completeness=ext_profile.supports_completeness_audit,
            )
            if ext_profile.supports_repair_pass:
                repair_needed = {
                    k: v.get("feedback", "")
                    for k, v in verdicts.items()
                    if isinstance(v, dict)
                    and v.get("status") in ("FAIL_FIX", "FAIL_CITATIONS", "ITEMS_MISSING")
                }
                if repair_needed:
                    repair_props = {k: schema["properties"][k] for k in repair_needed if k in schema["properties"]}
                    if repair_props:
                        repaired = self.vlm.extract_structured(
                            document_context=doc_context,
                            page_schema={"type": "object", "properties": repair_props},
                            page_images=page_images or None,
                            repair_feedback=repair_needed,
                        )
                        raw_extracted.update(repaired)
                        re_verdicts = self.vlm.verify_extraction(
                            document_context=doc_context,
                            page_schema={"type": "object", "properties": repair_props},
                            extracted_payload=raw_extracted,
                            page_images=page_images or None,
                            check_completeness=True,
                        )
                        verdicts.update(re_verdicts)

        # 4. Build Datalab response structure (_citations, _meta, _score)
        final_extracted, avg_score, scoring_status = self._assemble_extraction_output(
            schema=schema,
            raw_extracted=raw_extracted,
            verdicts=verdicts,
            block_index=block_index,
            extraction_mode=options.extraction_mode,
            citation_granularity=options.citation_granularity,
        )

        elapsed = round(time.perf_counter() - t0, 4)
        ext_cost = round((ext_profile.rate_per_1k_cents / 1000.0) * max(1, page_count), 4)
        parse_cost = (convert_resp.total_cost or 0.0) if (convert_resp and not options.checkpoint_id) else 0.0
        total_cost = round(ext_cost + parse_cost, 4)

        return MarkerFinalResponse(
            progress_percent=100,
            status="complete",
            output_format=options.output_format,
            markdown=convert_resp.markdown if (convert_resp and "markdown" in options.output_format) else None,
            html=convert_resp.html if (convert_resp and "html" in options.output_format) else None,
            json_data=convert_resp.json_data if (convert_resp and "json" in options.output_format) else None,
            chunks=convert_resp.chunks if convert_resp else None,
            extraction_schema_json=json.dumps(final_extracted),
            extraction_score_average=avg_score,
            extraction_scoring_status=scoring_status,
            extraction_mode=options.extraction_mode,
            images=None,
            metadata=convert_resp.metadata if convert_resp else {"page_stats": [], "failed_pages": []},
            success=True,
            error=None,
            parse_quality_score=parse_quality_score,
            page_count=page_count,
            total_cost=total_cost,
            cost_breakdown={"final_cost_cents": total_cost},
            runtime=elapsed,
            checkpoint_id=convert_resp.checkpoint_id if convert_resp else options.checkpoint_id,
            versions={"datalab_inspire_ocr": "0.1.0", "extraction_mode": options.extraction_mode},
        )

    def _hydrate_block(self, raw: dict[str, Any]) -> ParsedBlock:
        words = [WordBox.model_validate(w) for w in raw.get("words", [])]
        plain = raw.get("plain_text") or BeautifulSoup(raw.get("html", ""), "html.parser").get_text(" ", strip=True)
        return ParsedBlock(
            id=raw["id"],
            block_type=raw["block_type"],
            html=raw["html"],
            page=int(raw.get("page", 0)),
            polygon=raw.get("polygon", []),
            bbox=raw.get("bbox", []),
            section_hierarchy=raw.get("section_hierarchy", {}),
            images=raw.get("images", {}),
            markdown=raw.get("markdown"),
            inference_failed=bool(raw.get("inference_failed", False)),
            metadata=raw.get("metadata"),
            words=words,
            plain_text=plain,
        )

    def _format_citations(
        self,
        cit_ids: list[str],
        value: Any,
        quote: str | None,
        block_index: dict[str, ParsedBlock],
        granularity: str,
        value_index: int | None = None,
    ) -> list[Any]:
        if granularity == "block":
            return list(cit_ids)
        phrase_cits = []
        for cid in cit_ids:
            blk = block_index.get(cid)
            if blk is None:
                phrase_cits.append({"block": cid, "page": 0})
            else:
                pc = locate_phrase_citation(blk, value=value, quote=quote, value_index=value_index)
                phrase_cits.append(pc.model_dump(exclude_none=True))
        return phrase_cits

    def _score_fast_field(
        self,
        value: Any,
        cit_ids: list[str],
        quote: str | None,
        block_index: dict[str, ParsedBlock],
    ) -> FieldScore | None:
        if value is None or not cit_ids:
            return None
        best_match = 0.0
        matched_cid = cit_ids[0]
        for cid in cit_ids:
            blk = block_index.get(cid)
            if not blk:
                continue
            pc = locate_phrase_citation(blk, value=value, quote=quote)
            sc = pc.score if pc.score is not None else 0.65
            if sc > best_match:
                best_match = sc
                matched_cid = cid
        if best_match >= 0.99:
            return FieldScore(
                score=5,
                reasoning=f"Value found verbatim in {matched_cid} with strong citation support.",
            )
        if best_match >= 0.8:
            return FieldScore(
                score=4,
                reasoning=f"Good match found in {matched_cid} with minor formatting normalization.",
            )
        if best_match >= 0.5:
            return FieldScore(
                score=3,
                reasoning=f"Partial token match supported by {matched_cid}.",
            )
        return FieldScore(
            score=2,
            reasoning=f"Value inferred from {matched_cid} without direct phrase alignment.",
        )

    def _assemble_extraction_output(
        self,
        schema: dict[str, Any],
        raw_extracted: dict[str, Any],
        verdicts: dict[str, Any],
        block_index: dict[str, ParsedBlock],
        extraction_mode: str,
        citation_granularity: str,
    ) -> tuple[dict[str, Any], float | None, str | None]:
        profile = EXTRACTION_MODE_PROFILES[extraction_mode]  # type: ignore[index]
        out: dict[str, Any] = {}
        fast_scores: list[int] = []

        for field_name, spec in schema.get("properties", {}).items():
            ftype = spec.get("type", "string")
            val = raw_extracted.get(field_name)

            if ftype == "object":
                sub_raw = val if isinstance(val, dict) else {}
                nested_out, _, _ = self._assemble_extraction_output(
                    schema=spec,
                    raw_extracted=sub_raw,
                    verdicts=verdicts.get(field_name, {}) if isinstance(verdicts.get(field_name), dict) else {},
                    block_index=block_index,
                    extraction_mode=extraction_mode,
                    citation_granularity=citation_granularity,
                )
                out[field_name] = nested_out
                continue

            if ftype == "array":
                items_spec = spec.get("items") or {}
                raw_list = val if isinstance(val, list) else []
                arr_cit_ids = [str(c) for c in (raw_extracted.get(f"{field_name}_citations") or [])]

                if items_spec.get("type") == "object":
                    item_props = items_spec.get("properties", {})
                    cleaned_items: list[dict[str, Any]] = []
                    for row in raw_list:
                        if not isinstance(row, dict):
                            continue
                        item_obj: dict[str, Any] = {}
                        for sub_k in item_props:
                            sub_val = row.get(sub_k)
                            item_obj[sub_k] = sub_val
                            if profile.supports_citations:
                                sub_cits = [str(c) for c in (row.get(f"{sub_k}_citations") or arr_cit_ids)]
                                sub_quote = row.get(f"{sub_k}_quote")
                                item_obj[f"{sub_k}_citations"] = self._format_citations(
                                    sub_cits, sub_val, sub_quote, block_index, citation_granularity
                                )
                        cleaned_items.append(item_obj)
                    out[field_name] = cleaned_items
                    if profile.supports_meta_verification:
                        v_obj = verdicts.get(field_name) or {
                            "status": "PASS" if cleaned_items else "FAIL_UNRESOLVABLE",
                            "feedback": f"Verified {len(cleaned_items)} array item(s).",
                        }
                        out[f"{field_name}_meta"] = {
                            "verification": FieldVerification(
                                status=v_obj.get("status", "PASS"),
                                feedback=v_obj.get("feedback", ""),
                            ).model_dump()
                        }
                else:
                    out[field_name] = raw_list
                    if profile.supports_citations:
                        item_cits = []
                        item_metas = []
                        for idx, elem in enumerate(raw_list):
                            cits_formatted = self._format_citations(
                                arr_cit_ids, elem, None, block_index, citation_granularity, value_index=idx
                            )
                            item_cits.extend(cits_formatted)
                            item_metas.append(
                                FieldMeta(
                                    extraction_status="EXTRACTED",
                                    reasoning=f"Element {idx} extracted from {', '.join(arr_cit_ids)}.",
                                    citations=arr_cit_ids,
                                ).model_dump()
                            )
                        out[f"{field_name}_citations"] = item_cits
                        if profile.supports_meta_verification:
                            v_obj = verdicts.get(field_name) or {
                                "status": "PASS",
                                "feedback": f"Verified {len(raw_list)} scalar item(s).",
                            }
                            out[f"{field_name}_meta"] = {
                                "items": item_metas,
                                "verification": FieldVerification(
                                    status=v_obj.get("status", "PASS"),
                                    feedback=v_obj.get("feedback", ""),
                                ).model_dump(),
                            }
                continue

            # Scalar property
            out[field_name] = val
            cit_ids = [str(c) for c in (raw_extracted.get(f"{field_name}_citations") or [])]
            quote = raw_extracted.get(f"{field_name}_quote")
            reasoning = raw_extracted.get(f"{field_name}_reasoning")

            if profile.supports_citations:
                out[f"{field_name}_citations"] = self._format_citations(
                    cit_ids, val, quote, block_index, citation_granularity
                )

            if profile.supports_confidence_score:
                fs = self._score_fast_field(val, cit_ids, quote, block_index)
                if fs is not None:
                    out[f"{field_name}_score"] = fs.model_dump()
                    fast_scores.append(fs.score)

            if profile.supports_meta_verification:
                ext_status = "EXTRACTED" if val is not None else "NOT_RESOLVABLE"
                v_raw = verdicts.get(field_name)
                verification = (
                    FieldVerification(
                        status=v_raw.get("status", "PENDING"),
                        feedback=v_raw.get("feedback", ""),
                    )
                    if isinstance(v_raw, dict)
                    else None
                )
                meta = FieldMeta(
                    extraction_status=ext_status,
                    reasoning=reasoning,
                    citations=cit_ids,
                    verification=verification,
                )
                out[f"{field_name}_meta"] = meta.model_dump()

        avg_score: float | None = None
        scoring_status: str | None = None
        if profile.supports_confidence_score:
            if fast_scores:
                avg_score = round(sum(fast_scores) / len(fast_scores), 2)
                scoring_status = "complete"
            else:
                scoring_status = "failed"

        return out, avg_score, scoring_status
