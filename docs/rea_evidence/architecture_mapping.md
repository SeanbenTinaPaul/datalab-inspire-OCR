# Datalab.to Reverse-Engineered Architecture Mapping

Evidence captured via `browser-harness` (isolated Chrome CDP session) and `rea` analysis patterns against `https://www.datalab.to/app/playground/pipeline/pl_YiNs8T5rQaJ-/extract` and `/openapi.json` (retrieved 2026-11-17).

## 1. Observed Pipeline Definition (`pl_YiNs8T5rQaJ-`)

From [`pipeline_pl_YiNs8T5rQaJ-.json`](./pipeline_pl_YiNs8T5rQaJ-.json):
- **Pipeline ID:** `pl_YiNs8T5rQaJ-` (`"tin's first pipeline"`)
- **Step 0 (`convert`):** `settings: {}` (defaults to `balanced`/`accurate` mode depending on downstream extract step, `output_format="markdown,html,json,chunks"`, `save_checkpoint=True`)
- **Step 1 (`extract`):** `settings: {"extraction_mode": "accurate", "citation_granularity": "phrase"}`

## 2. Document Parsing (`convert`) Architecture

1. **Multi-Mode Routing (`lite` | `fast` | `balanced` | `accurate`):**
   - `lite`: Pure CPU text-layer + layout + table reconstruction (`min_recon_score=0.5`), strictly rejects `extras`, `word_bboxes`, `merge_cross_page`, `exact_transcription`, `save_checkpoint`, and pipeline chaining.
   - `fast`: CPU text-layer (`pdftext` / `pypdfium2`) + lightweight layout + CPU table reconstruction (`min_recon_score=0.5`); surgical OCR only on empty/scanned/garbled blocks.
   - `balanced`: Hybrid routing — keeps clean digital blocks from the PDF text layer, enforces `min_recon_score=0.75` for tables, and routes low-confidence tables, equations, forms, non-Latin/Thai scripts, and scanned/garbled pages to OCR/VLM.
   - `accurate`: High-resolution full-page OCR/VLM + multi-pass LLM refinement (`LLMTableProcessor`, `LLMFormProcessor`, `LLMPageCorrectionProcessor`), supporting `exact_transcription` (verbatim character fidelity) and `word_bboxes`.
2. **Block Hierarchy & Coordinate Contract:**
   - Canonical block IDs: `"/page/{page_idx}/{BlockType}/{block_idx}"`.
   - Page tree under `json.children[]` (`block_type: "Page"`, `bbox: [0.0, 0.0, W, H]`, `polygon: [[0,0],[W,0],[W,H],[0,H]]`) and flat RAG list under `chunks.blocks[]`.
   - Each child block carries `id`, `block_type`, `html`, `page`, `polygon` (4-corner clockwise), `bbox` (`[x0, y0, x1, y1]`), `section_hierarchy`, `images`, `markdown`, `inference_failed`, `metadata`.
   - `PageHeader` / `PageFooter` blocks are preserved in `json` and `chunks` (and read by `extract`), while omitted from `markdown` and `html` unless `keep_pageheader_in_output` / `keep_pagefooter_in_output` is set in `additional_config`.
3. **Add-ons:**
   - `word_bboxes=True`: wraps every word in HTML output as `<span data-bbox="x0,y0,x1,y1" data-confidence="...">word</span>` (stripped in markdown).
   - `extras`: `table_cell_bboxes`, `list_item_bboxes`, `chart_understanding`, `track_changes`, `extract_links`, `extract_bookmarks`, `infographic`, `new_block_types`.
   - `merge_cross_page=True`: merges multi-page tables, broken paragraphs, and continuation lists with `data-merged-pages` attributes.

## 3. Structured Extraction (`extract`) Architecture

1. **Extraction Modes (`turbo` | `fast` | `balanced` | `accurate`):**
   - `turbo`: Image/text-only fast JSON without OCR, citations, confidence scores, or verification.
   - `fast`: Extracts fields with per-field `_citations` and numeric 1–5 `_score` (`{"score": int, "reasoning": str}`) + `extraction_score_average` and `extraction_scoring_status`.
   - `balanced`: Extracts fields with `_citations` and `_meta` (`extraction_status`: `EXTRACTED` | `NOT_RESOLVABLE`, `reasoning`, `citations`, and independent `verification`: `{"status": "PASS" | "PENDING" | "FAIL_UNRESOLVABLE" | "FAIL_FIX" | "FAIL_CITATIONS" | "ITEMS_MISSING", "feedback": "..."}`).
   - `accurate`: Runs `balanced` pipeline plus deeper completeness auditing (checking array/table rows for `ITEMS_MISSING`) and an automated self-correction/repair pass when verification flags `FAIL_FIX`, `FAIL_CITATIONS`, or `ITEMS_MISSING`.
2. **Citation Granularity (`block` | `phrase`):**
   - `block`: `<field>_citations: ["/page/0/Text/3"]`.
   - `phrase`: `<field>_citations: [{"block": "/page/0/Text/3", "page": 0, "text": "...", "offset": int, "length": int, "score": float, "bbox": [x0, y0, x1, y1]}]`, with `bboxes` when spanning lines and `value_index` for scalar arrays. Computed/boolean fields fall back to `{"block": ..., "page": ...}`.

## 4. Forge Evals (`compare` / `evals`)

- Runs 2–4 pipeline mode variants (`fast`, `balanced`, `accurate`, `merge_cross_page`) on the same document(s).
- Aligns words, table cells, and extracted schema fields; decides winners via PDF text layer when available or VLM judge on page images.
- Exposes `POST /api/v1/pipelines/{pipeline_id}/evals`, `GET /api/v1/evals/{eval_id}`, and `GET /api/v1/evals/{eval_id}/files/{file_id}/differences`.

## 5. Rig 2 Local Execution & Ground-Truth Handoff

Sections 1–4 above document the reverse-engineered Datalab.to reference pipeline contract (`pl_YiNs8T5rQaJ-`). For the finalized local Rig 2 dual-GPU execution topology (`Chandra-OCR-2`, blind `Typhoon OCR 1.5 2B` / `P220-ThaiOCR-9B`, `rag_correction_plug`, and Phase-2 A/B repair + closed-loop re-verification), see:

- [GROUND_TRUTH_ARCHITECTURE.md](../GROUND_TRUTH_ARCHITECTURE.md)
- [dual_gpu_pipeline.yaml](../../config/dual_gpu_pipeline.yaml)
- [AGENTS.md](../../AGENTS.md)
