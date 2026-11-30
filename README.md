# datalab-inspire-OCR

Open-source local/hybrid document parsing, structured extraction, phrase-level citation grounding, and verification engine mirroring Datalab.to's **Balanced** and **Accurate** OCR/extraction modes (`https://www.datalab.to/app/playground/pipeline/pl_YiNs8T5rQaJ-/extract`).

## Features

- **Document Conversion (`ConvertProcessor` / `/api/v1/convert`):**
  - **4 Processing Modes:** `lite` (CPU text-layer only, strict add-on guard), `fast` (CPU + surgical fallback, `min_recon_score=0.50`), `balanced` (hybrid smart routing, `min_recon_score=0.75`), and `accurate` (high-DPI + multi-pass refinement, `min_recon_score=0.90`).
  - **PDF Text-Layer & Quality Judge:** Extracts word-level pixel coordinates (`[x0, y0, x1, y1]`) and font weights via `pypdfium2`, scoring embedded text-layer integrity `[0.0, 1.0]` to detect scanned pages and broken CMap/Unicode runs.
  - **Layout & Table Reconstruction:** Column-aware reading order, `SectionHeader` hierarchy, `PageHeader`/`PageFooter` filtering (`chunks`/`json` preserved, `markdown`/`html` configurable), deterministic HTML `<table>` reconstruction with `colspan` and `table_cell_bboxes`.
  - **Cross-Page Merging (`merge_cross_page`), Word BBoxes (`word_bboxes`), & Checkpoints (`save_checkpoint`).**
- **Structured Extraction (`ExtractProcessor` / `/api/v1/extract`):**
  - **4 Extraction Modes:** `turbo`, `fast` (1–5 `_score` + `extraction_score_average`), `balanced` (`_meta` reasoning + independent `verification`: `PASS` / `FAIL_*`), and `accurate` (`balanced` + completeness auditing `ITEMS_MISSING` + automated repair pass).
  - **Phrase & Block Citations (`citation_granularity="phrase" | "block"`):** Locates verbatim and format-normalized values (`$6,823.41` ↔ `6823.41`, score `1.0`) inside cited blocks with exact `offset`, `length`, and pixel `bbox`.
- **Pipeline Orchestrator (`pl_YiNs8T5rQaJ-`), Forge Evals (`compare`), FastAPI REST API, CLI (`datalab-ocr`), and Forge Playground Web UI.**

## Local Inference Backends (Zero Cloud API Calls)

Cloud API keys (`gemini` / `openai`) are intentionally omitted. The engine runs purely via CPU deterministic layout/table/key-value reconstruction by default (`deterministic-local`), and exposes three local-inference placeholders for deployment on a GPU workstation:

| `DATALAB_OCR_LOCAL_BACKEND` | Purpose | Key Settings (`DATALAB_OCR_*`) |
|---|---|---|
| `deterministic-local` *(default)* | CPU-only `pypdfium2` text-layer + layout + table + deterministic extraction/verification | Safe default on low-power machines (`enable_live_local_inference=false`) |
| `hf-local` *(placeholder)* | Local Hugging Face / Datalab open-weight OCR/VLM (e.g. `datalab-to/Chandra-OCR-2`, Surya) | `HF_MODEL_ID`, `HF_CACHE_DIR` (`E:/Download_hub/hf_cache`), `HF_DEVICE`, `HF_DTYPE` |
| `ollama` | Local Ollama server (`/api/chat` with `format="json"`) | `OLLAMA_BASE_URL` (`http://127.0.0.1:11434`), `OLLAMA_MODEL` |
| `llama-cpp` | Local `llama.cpp` (`llama-server`) OpenAI-compatible GGUF + `mmproj` endpoint | `LLAMA_CPP_BASE_URL` (`http://127.0.0.1:8080/v1`), `LLAMA_CPP_MODEL`, `LLAMA_CPP_MODEL_PATH`, `LLAMA_CPP_MMPROJ_PATH` |

To enable live local model inference on a GPU workstation:

```powershell
$env:DATALAB_OCR_LOCAL_BACKEND = "ollama" # or "hf-local" | "llama-cpp"
$env:DATALAB_OCR_ENABLE_LIVE_LOCAL_INFERENCE = "true"
```

## Quick Start

```powershell
# Run tests
E:\side_projects\datalab-inspire-OCR\.venv\Scripts\pytest.exe E:\side_projects\datalab-inspire-OCR\tests -v

# Run seeded pipeline pl_YiNs8T5rQaJ- on built-in sample invoice
E:\side_projects\datalab-inspire-OCR\.venv\Scripts\python.exe -m datalab_ocr.cli pipeline-run --pipeline-id pl_YiNs8T5rQaJ- --sample invoice

# Launch FastAPI server + Forge Playground UI
E:\side_projects\datalab-inspire-OCR\.venv\Scripts\python.exe -m datalab_ocr.cli serve --port 8080
```

## Rig 2 Dual-GPU 2-Phase Pipeline & Offline Hybrid RAG (Ground Truth)

Locked production target for Desktop Workstation Rig 2 (`D:` drive, prioritizing low false-negative rate on DLD Thai/English analytical chemistry & procurement documents):

- **Phase 1 (100-Page Streaming Overlap):**
  - **GPU 0 (`RTX 2080 Ti 22 GB`, CUDA, HF-Local):** `datalab-to/chandra-ocr-2` (sole layout/bbox authority).
  - **GPU 1 (`RX 9060 XT 16 GB`, ROCm):** Blind image-only Model 2 — **Primary:** `typhoon-ai/typhoon-ocr2-2b` (`upscale < 1,600 px`, `--reasoning off`, official `f16`/`Q8_0` GGUF or BF16 vLLM) | **Secondary:** `PorsukR/P220-ThaiOCR-9B-GGUF` (`Q8_0` + `mmproj-F16`, `enable_thinking: false`).
  - **CPU (`i7-12700`, 0 VRAM):** Plain-text substring diff (`ITEMS_MISSING` + disagreements), CAS `mod 10` check-digit validation, table arithmetic check, and `rag_correction_plug` fuzzy anomaly flagging → `data/phase1_audit_ledger.jsonl`.
- **Phase 2 (Selective Multimodal + Hybrid-RAG Repair & Closed-Loop Re-Verification):**
  - Terminate Phase-1 `Chandra-OCR-2` process to reclaim 100% of GPU 0 VRAM.
  - **GPU 0 (`127.0.0.1:8080/v1`):** A/B repair test on cropped blocks + `rag_correction_plug` grounding (`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL` + `mmproj-F16` vs `Qwen3.6-35B-A3B-UD-IQ4_XS` + `mmproj-F16`).
  - **GPU 1 (`127.0.0.1:8082/v1`):** Closed-loop re-verification (`PASS` vs `requires_human_review=True`).
- **Canonical Output Bundle (`data/output/`):** Per-document `{doc_stem}.md` (`<!-- page N -->` + HTML `<table>`), `{doc_stem}.html` (0–1000 `<div data-bbox data-label>`), `{doc_stem}_with_crops.md`, `{doc_stem}.json`, and `crops/*.png` (format adopted from `unnoise-procureflow/OCR_node`, populated strictly by the Rig 2 dual-GPU model stack with post-Phase-2 write-back).

See [AGENTS.md](AGENTS.md), [docs/GROUND_TRUTH_ARCHITECTURE.md](docs/GROUND_TRUTH_ARCHITECTURE.md), [config/dual_gpu_pipeline.yaml](config/dual_gpu_pipeline.yaml), and [config/rag_settings.yaml](config/rag_settings.yaml).
