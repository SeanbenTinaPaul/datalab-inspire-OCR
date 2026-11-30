# Agent Ground-Truth Handoff (`datalab-inspire-OCR`)

Read these canonical files before making architectural changes or proposing models:
- Master Architecture & Inventory: [docs/GROUND_TRUTH_ARCHITECTURE.md](docs/GROUND_TRUTH_ARCHITECTURE.md)
- Dual-GPU Pipeline Config: [config/dual_gpu_pipeline.yaml](config/dual_gpu_pipeline.yaml)
- 0-VRAM CPU Hybrid RAG Config: [config/rag_settings.yaml](config/rag_settings.yaml)
- Upstream Datalab.to RE Evidence: [docs/rea_evidence/architecture_mapping.md](docs/rea_evidence/architecture_mapping.md)
- Dataset viewing handoff (double-click `view_dataset.bat`): [docs/VIEW_DATASET.md](docs/VIEW_DATASET.md)
- Reusable Hybrid OCR-to-RAG Workflow & Cross-Chat Handoff: [docs/HYBRID_RAG_WORKFLOW.md](docs/HYBRID_RAG_WORKFLOW.md)

## Locked Rig 2 Role Assignment (`D:` Drive Production)

| Stage / Slot | Compute Target | Finalized Choice | Key Constraint / Note |
| :--- | :--- | :--- | :--- |
| **Phase 1 — Model 1** | GPU 0 (RTX 2080 Ti 22 GB, CUDA) | `datalab-to/chandra-ocr-2` | Sole layout/bbox authority; terminate OS process before Phase 2 |
| **Phase 1 — Model 2 Primary** | GPU 1 (RX 9060 XT 16 GB, ROCm) | `typhoon-ai/typhoon-ocr2-2b` (`f16`/`Q8_0` GGUF or BF16 vLLM) | Blind image-only; upscale long side `<1,600px`, `--reasoning off --image-max-tokens 16384 -c 40960`, loop guard (`typhoon-ocr1.5-2b` kept as pure-handwriting fallback) |
| **Phase 1 — Model 2 Secondary** | GPU 1 (RX 9060 XT 16 GB, ROCm) | `PorsukR/P220-ThaiOCR-9B-GGUF` (`Q8_0`) | Printed table 2nd opinion / Phase-2 VQA verify (`--image-min-tokens 64`, `enable_thinking: false`; **pull missing `mmproj-F16`**) |
| **CPU Triage + Hybrid RAG** | i7-12700 + 32 GB RAM (**0 VRAM**) | `rag_correction_plug` (`bge-m3` + `bge-reranker-v2-m3` ONNX) + validators | Plain-text diff (`ignore_model2_bboxes`), `ITEMS_MISSING`, CAS `mod 10`, table math, RAG fuzzy band `[55, 98]` |
| **Phase 2 — A/B Repair** | GPU 0 (RTX 2080 Ti 22 GB, CUDA `llama-server`) | **A:** `gemma-4-26B-A4B-it-qat` (`14.38 GiB`) vs **B:** `Qwen3.6-35B-A3B-UD-IQ4_XS` (`17.35 GiB`) | Both 100% GPU-resident + `mmproj-F16` + crop (+12 px pad) + Hybrid RAG |
| **Phase 2 — Closed-Loop Re-Verify** | GPU 1 (RX 9060 XT 16 GB, ROCm) | `Typhoon OCR V2 2B` VQA / `P220-ThaiOCR-9B` VQA | Returns `PASS` or escalates `requires_human_review=True` |

## Non-Negotiable Rules & Pitfalls
1. **Priority:** False negatives hurt more than extra runtime/complexity; Thai handwriting accuracy is mandatory for Phase-1 Model 2.
2. **Do not modify** anything under `src/datalab_ocr/` unless explicitly instructed.
3. **Never bloat `C:`:** Store all models, caches, venvs, and ROCm/CUDA tools on `D:` (Rig 2) or `E:` (Rig 1).
4. **Hardware silicon rules:**
   - RTX 2080 Ti (`sm_75`): FP16 tensor cores only — use `mmproj-F16` and `-ctk q8_0 -ctv q8_0` (never `bf16` KV cache or `mmproj-BF16`).
   - RX 9060 XT (`gfx1200`, ~15.4 GiB usable): monitor must stay on iGPU or RTX 2080 Ti; isolate ROCm from CUDA.
5. **Do not re-propose rejected candidates** unless new benchmarks invalidate these findings:
   - `pplx-decider-flash-v1.3` (no Thai eval), `JEV-9B` (text-only upstream / non-Thai S1), `PepperOCR-VL` (weak handwriting), `dots.mocr` (Thai handwriting `39.4`), `surya-ocr-2.5` (Datalab/Qwen3.5 correlated errors + Thai regressed `66.5% -> 60.4%` + weak handwriting).
6. **Canonical OCR output format only (`unnoise-procureflow/OCR_node` template):** Emit `data/output/{doc_stem}.md` (`<!-- page N -->` + HTML `<table>`), `{doc_stem}.html` (0–1000 `<div data-bbox data-label>`), `{doc_stem}_with_crops.md`, `{doc_stem}.json`, and `crops/*.png`, plus post-Phase-2 write-back into final outputs. **Do NOT copy `OCR_node`'s older single-GPU models (`surya-ocr-2`, `Qwen3-VL-8B`, `Qwen3-VL-4B-Thinking`, or `lift`).**

## Verification Command & Next Build Tasks
- **Test suite:** `E:\side_projects\datalab-inspire-OCR\.venv\Scripts\pytest.exe E:\side_projects\datalab-inspire-OCR\tests -v` *(30/30 passing across `datalab_ocr`, `rag_correction_plug`, and `chem_rag_builder`; if LanceDB hits `%TEMP%` `os error 5` in a Windows sandbox, run unsandboxed)*.
- **Immediate Next Steps:**
  1. Mirror `typhoon-ocr2-2b` (`safetensors` / `f16` GGUF + `mmproj-f16`) from `E:\Download_hub\hf_cache\hub\` to Rig 2 `D:` & Colab Google Drive, and pull missing `mmproj-P220-ThaiOCR-9B-F16.gguf` into `P220-ThaiOCR-9B-GGUF` snapshot folder.
  2. Export `BAAI/bge-m3` & `BAAI/bge-reranker-v2-m3` ONNX models on Rig 2 via `scripts/export_onnx_models.py` and set `require_onnx_models: true`.
  3. Build the 2-phase dual-GPU orchestrator driven by `config/dual_gpu_pipeline.yaml` (`phase1_audit_ledger.jsonl` + clean GPU-0 swap + Phase-2 A/B repair + closed-loop re-verification), emitting the 5-artifact `output_format` bundle (`{doc_stem}.md`, `{doc_stem}.html`, `{doc_stem}_with_crops.md`, `{doc_stem}.json`, `crops/*.png`) with post-Phase-2 write-back.
  4. Validate end-to-end on real DLD scanned PDFs (`E:\side_projects\OCR_DLD\1-ตนเรอง\งบจดสรรและราคากลาง_TOR\a07-1.pdf`, `C010.pdf`) — including `typhoon-ocr2-2b` vs `typhoon-ocr1.5-2b` handwriting check.
