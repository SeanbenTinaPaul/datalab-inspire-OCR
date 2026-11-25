# Ground-Truth Architecture & Agent Handoff Specification (Rig 2)

> **Status:** Locked Architecture Specification (2026-11-25)
> **Scope:** Planning and declarative configuration ground truth for resuming implementation without context loss. Do **not** modify `src/datalab_ocr/` or `src/rag_correction_plug/` unless a future task explicitly targets those packages.

---

## 1. Purpose & Scope

- **Production Target:** **Desktop Workstation Rig 2 only** (secondary drive `D:`). Lenovo Laptop Rig 1 (`E:`) is for authoring and CPU tests only.
- **Core Domain:** Thai and English Department of Livestock Development (DLD) analytical chemistry and government procurement documents (ISO/IEC 17025 SOP, WI, COA, TOR `แบบ บก.๐๖`, mixed printed text, handwritten annotations, stamps, and complex merged HTML/Excel tables).
- **Reference Corpus:** `E:\side_projects\OCR_DLD\1-ตนเรอง\งบจดสรรและราคากลาง_TOR` (verified samples: `a07-1.pdf`, `C010.pdf`, `ตาราง1-4.xlsx`, `รายงานสรุปผลการพิจารณาจัดซื้อ.docx`).
- **Non-Negotiable Priority:** **False negatives hurt more than extra runtime or pipeline complexity.** Silently passing a wrong digit (`0.0005%` vs `0.005%`, `171.20` vs `177.20`) or wrong Thai diacritic/tone mark is unacceptable. Weak Thai handwriting accuracy is a hard disqualifier for Phase-1 Model 2.

---

## 2. Hardware Topology & Silicon Rules (Desktop Workstation Rig 2)

| Component | Exact Hardware | Role in Pipeline | Critical Silicon / Runtime Constraints |
| :--- | :--- | :--- | :--- |
| **CPU & RAM** | Intel Core i7-12700 (8 P-cores + 4 E-cores / 20 threads), 32 GB RAM | **0-VRAM** `rag_correction_plug` (`BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` ONNX, `intra_op_num_threads=12`, LanceDB, SQLite FTS5 trigram + DuckDB + RapidFuzz), `pypdfium2` page rendering, plain-text alignment diff, deterministic validators | Keep CPU ONNX workloads free of CPU MoE offload contention during active retrieval. |
| **GPU 0** | NVIDIA RTX 2080 Ti 22 GB Mod (Turing `sm_75`, CUDA 12.6, 616 GB/s) | **Phase 1:** `Chandra-OCR-2` (HF Local, sole layout authority)<br>**Phase 2:** Multimodal + Hybrid-RAG System-2 repair A/B test (`127.0.0.1:8080/v1`) | **Turing `sm_75` rule:** FP16 tensor cores only (no native BF16 tensor cores). Always use `mmproj-F16.gguf` (never `BF16` `mmproj` or `-ctk bf16`). Benchmark `float16`+`sdpa` vs `bfloat16` when serving HF `Chandra-OCR-2`. |
| **GPU 1** | AMD Radeon RX 9060 XT 16 GB (RDNA 4 `gfx1200`, ~15.4 GiB usable VRAM, native BF16, 320 GB/s) | **Phase 1:** Blind Model 2 (`Typhoon OCR 1.5 2B` primary / `P220-ThaiOCR-9B` secondary)<br>**Phase 2:** Closed-loop re-verification (`127.0.0.1:8082/v1`) | **Display rule:** Monitor MUST stay plugged into i7-12700 iGPU (UHD 770) or RTX 2080 Ti — **never** RX 9060 XT (avoids ~0.6–1.0 GiB VRAM loss and ~50% throughput drop).<br>**Isolation:** Keep AMD ROCm cleanly isolated from NVIDIA CUDA on Windows 11 (`D:\tools\llama-rocm-gfx1200\` from `lemonade-sdk/llamacpp-rocm` for GGUF; isolated Python venv with official Windows PyTorch ROCm wheels for BF16 safetensors). |

- **Storage Discipline:** Never install heavy models, Python venvs, or caches on `C:`. Use `D:` on Rig 2 (`D:\AI\model_from_hf\`, `D:\Download_hub\`, `D:\tools\`).

---

## 3. Locked 2-Phase Dual-GPU Architecture

```text
PHASE 1 (100-Page Streaming Overlap — Blind Dual-OCR + Deterministic Triage)
┌─────────────────────────────────────────────┐     ┌───────────────────────────────────────────────┐
│ CPU (i7-12700): pypdfium2 renders PDF once  │────►│ GPU 0: RTX 2080 Ti 22 GB (CUDA, HF Local)     │
│ -> high-res PNG per page                    │     │ Model 1: Chandra-OCR-2 (Sole Layout Authority)│
└──────────────────────┬──────────────────────┘     └──────────────────────┬────────────────────────┘
                       │ (blind image-only;                                │ blocks + bboxes + HTML
                       │  resize long side=1800px                          │
                       ▼  for Typhoon 1.5)                                 ▼
┌─────────────────────────────────────────────┐     ┌───────────────────────────────────────────────┐
│ GPU 1: RX 9060 XT 16 GB (ROCm, Isolated)    │────►│ CPU Alignment & Deterministic Triage (0 VRAM) │
│ Model 2 Primary: Typhoon OCR 1.5 2B (BF16)  │     │ - Ignore Model 2 bboxes (zero bbox conflict)  │
│ Model 2 Secondary: P220-ThaiOCR-9B (Q8+F16) │     │ - Strip formatting & substring-align to M1    │
└─────────────────────────────────────────────┘     │ - Flag ITEMS_MISSING + diff disagreements     │
                                                    │ - CAS mod-10 + Table math + RAG anomaly (55-98)│
                                                    │ - Write data/phase1_audit_ledger.jsonl        │
                                                    └──────────────────────┬────────────────────────┘
                                                                           ▼
     ═══► CLEAN GPU-0 SWAP: terminate() + wait() Phase-1 Chandra-OCR-2 OS process (frees 100% of 22 GB) ═══►

PHASE 2 (Selective Hybrid-RAG Correction [N=3 Tie-Breaker] + A/B Benchmark + Closed-Loop Re-Verification)
┌─────────────────────────────────────────────┐     ┌───────────────────────────────────────────────┐
│ CPU (0 VRAM): rag_correction_plug           │────►│ GPU 0: RTX 2080 Ti 22 GB (CUDA llama-server)  │
│ Ground only flagged blocks from ledger:     │     │ Port: 127.0.0.1:8080/v1 (A/B Test, 0 offload) │
│ - SQLite FTS5 trigram + RapidFuzz + DuckDB  │     │ Input: Cropped block (+10-15px pad) + M1 + M2 │
│ - LanceDB Hybrid RRF + BGE-M3 + Reranker    │     │        + RAG grounding payload                │
│ - Preserves Thai (๐-๙) vs Arabic (0-9)      │     │ - Candidate A: gemma-4-26B-A4B-it-qat + F16   │
└─────────────────────────────────────────────┘     │ - Candidate B: Qwen3.6-35B-A3B-UD-IQ4_XS + F16│
                                                    └──────────────────────┬────────────────────────┘
                                                                           ▼
┌───────────────────────────────────────────────────────────────────────────────────────────────────┐
│ GPU 1: RX 9060 XT 16 GB (ROCm, 127.0.0.1:8082/v1) — Closed-Loop Re-Verification                   │
│ Re-verify repaired block vs image crop + RAG/deterministic rules -> PASS or requires_human_review │
└───────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Phase 1 — Primary & Secondary Model Specifications

1. **GPU 0 — Model 1 (Sole Layout & Bbox Authority): `datalab-to/chandra-ocr-2`**
   - **Local Path:** `D:\AI\model_from_hf\5-11-69\datalab-to-chandra-ocr-2-safetensors` (9.88 GiB, `Qwen3_5ForConditionalGeneration`, 5.30B BF16).
   - **Responsibility:** Owns 100% of block IDs (`/page/{idx}/{BlockType}/{b_idx}`), polygons, bboxes, reading order, and HTML table structure.
   - **Reason Model 2 Does Not Emit Competing Bboxes:** Reconciling two independent bbox trees causes segmentation noise (e.g., splitting one `colspan` table differently). Keeping Chandra as sole layout authority eliminates bbox conflicts completely.

2. **GPU 1 — Model 2 Primary (Blind Image-Only): `typhoon-ai/typhoon-ocr1.5-2b`**
   - **Local Path:** `D:\AI\model_from_hf\typhoon-ai-typhoon-ocr1.5-2b-safetensors` (2.13B, `Qwen3VLForConditionalGeneration` / `Qwen/Qwen3-VL-2B-Instruct`, Apache-2.0, ~4.27 GB BF16).
   - **Selection Rationale:**
     - **Architecture diversity vs Model 1:** Built on `Qwen3-VL-2B-Instruct` (`qwen3_vl`), different from Chandra-OCR-2's `Qwen3.5` base, reducing correlated false negatives.
     - **Top Thai handwriting accuracy:** **94.5** character accuracy (`100 × (1 − CER)`) on OpenThai handwriting benchmark; **87.5** 12-set printed Thai average; **97.2** on Thai Budget documents.
     - **Hardware fit:** ~4.27 GB BF16 fits effortlessly inside RX 9060 XT's ~15.4 GiB usable VRAM with huge KV-cache headroom.
   - **Mandatory Serving Invariants (Official Model Card):**
     1. **Fixed Image Sizing:** Resize with `Image.Resampling.LANCZOS` so long side = **`1800 px`** when width or height > 300 px (trained at fixed 1800 px dimension).
     2. **Native BF16 Preferred Over Generic GGUF:** Vendor explicitly warns generic `llama.cpp` / LM Studio GGUFs may suffer accuracy degradation. Serve the native BF16 safetensors in an isolated Windows PyTorch ROCm venv (`AutoModelForImageTextToText`, `bfloat16` native on `gfx1200`) or use the official Ollama `scb10x` build on AMD ROCm.
     3. **Exact Single Prompt Only** (vendor warns other prompts fail):
        ```text
        Extract all text from the image.
        Instructions:
        - Only return the clean Markdown.
        - Do not include any explanation or extra text.
        - You must include all information on the page.

        Formatting Rules:
        - Tables: Render tables using <table>...</table> in clean HTML format.
        - Equations: Render equations using LaTeX syntax with inline ($...$) and block ($$...$$).
        - Images/Charts/Diagrams: Wrap any clearly defined visual areas (e.g. charts, diagrams, pictures) in:

        <figure>
        Describe the image's main elements (people, objects, text), note any contextual clues (place, event, culture), mention visible text and its meaning, provide deeper analysis when relevant (especially for financial charts, graphs, or documents), comment on style or architecture if relevant, then give a concise overall summary. Describe in Thai.
        </figure>

        - Page Numbers: Wrap page numbers in <page_number>...</page_number> (e.g., <page_number>14</page_number>).
        - Checkboxes: Use ☐ for unchecked and ☑ for checked boxes.
        ```

3. **GPU 1 — Model 2 Secondary (Dense Printed Table Second-Opinion & Phase-2 VQA Verifier): `PorsukR/P220-ThaiOCR-9B-GGUF`**
   - **Local Path:** `D:\AI\model_from_hf\5-11-69\models--PorsukR--P220-ThaiOCR-9B-GGUF\snapshots\42f352420ff4aee11761436eb17d7470f71f0671\P220-ThaiOCR-9B-Q8_0.gguf` (9.11 GiB, `Qwen3.5-9B` base, Apache-2.0).
   - **Selection Rationale & Secondary Placement:**
     - **#1 open model on `ThaiOCRBench` (`0.674` across all 13 tasks)**; printed Thai CER **1.34%** (`Q8_0`) / **1.29%** (`Q4_K_M`), handwriting CER **25.14%** (`Q8_0`) / **24.81%** (`Q4_K_M`).
     - Ranked **secondary** (not primary) in Phase 1 because it shares Chandra-OCR-2's `Qwen3.5` lineage (higher correlated-error risk), is heavier/slower (~10.5 GiB w/ `mmproj-F16`), and has ~25% CER on handwriting vs Typhoon 1.5's 94.5 char accuracy. Ideal as secondary printed-table cross-check and Phase-2 closed-loop VQA verifier (`llama-server` on `127.0.0.1:8082`).
   - **Action Required Before Live Multimodal Use:** Pull missing **`mmproj-P220-ThaiOCR-9B-F16.gguf`** (~0.86 GiB) from `PorsukR/P220-ThaiOCR-9B-GGUF` into the snapshot folder above.
   - **Mandatory Serving Flags (`llama-server` ROCm `gfx1200`):**
     - Pass `--image-min-tokens 64`
     - Pass `--chat-template-kwargs '{"enable_thinking": false}'` (critical — trained/evaluated with thinking OFF; `llama.cpp` and Ollama default thinking ON).
   - **Official Thai Transcription Prompt:**
     ```text
     อ่านข้อความทั้งหมดในภาพนี้แบบครบถ้วนและตรงตามต้นฉบับ รวมถึงตัวเลข ตาราง หัวข้อ และเนื้อหาทุกส่วน ห้ามสรุป ห้ามข้ามส่วนใด ห้ามเพิ่มคำอธิบาย
     ```

### 3.2 CPU Alignment & Deterministic Triage (0 GB VRAM)

Because $N=2$ neural OCRs alone cannot vote (a disagreement is a 1–1 tie, and agreement can still be a correlated error), Phase-1 CPU triage combines:
1. **Plain-Text Alignment Diff (Bbox-Conflict-Free):** Strip Markdown/HTML formatting from Model 2 output, align Model 2 plain text onto Model 1 (`Chandra-OCR-2`) blocks via local substring/sequence matching (`rapidfuzz` / token diff), flag any character/digit disagreement, and flag long spans present in Model 2 but absent in Model 1 as `ITEMS_MISSING`.
2. **CAS Registry Number Check-Digit Validation (`mod 10`):** Validates every CAS pattern mathematically; catches single-digit neural misreads even when Model 1 and Model 2 agree.
3. **Table Arithmetic Reconciliation:** Checks `quantity × unit_price == subtotal` and column totals on TOR/budget tables (e.g., `แบบ บก.๐๖`).
4. **`rag_correction_plug` Fuzzy Glossary Anomaly Band (`55%–98%`):** Forces flagging whenever a chemical/ISO term fuzzy-matches in `ChemicalEntityStore` without a 100% exact hit.
5. **Optional Garbled-Line Detector:** `datalab-to/ocr_error_detection` (`D:\AI\model_from_hf\5-11-69\datalab-to-ocr_error_detection`, 0.26 GiB DistilBERT) on CPU.
6. **Persistent Checkpoint:** Write all per-page/block triage signals and candidate texts to `data/phase1_audit_ledger.jsonl` (or SQLite checkpoint).

### 3.3 Phase 2 — Clean Process Swap, Multimodal+RAG A/B Repair, & Closed-Loop Re-Verification

1. **Clean GPU-0 Process Swap:** Terminate the Phase-1 `Chandra-OCR-2` OS worker process completely (`terminate()` + `wait()`) so all 22 GB VRAM on the RTX 2080 Ti is reclaimed before launching Phase-2 `llama-server`.
2. **CPU Hybrid RAG Grounding (`rag_correction_plug`, 0 VRAM):** Retrieve verified entities + reranked LanceDB excerpts only for flagged blocks in `phase1_audit_ledger.jsonl`.
3. **GPU 0 (`RTX 2080 Ti 22 GB`, CUDA `llama-server`, `127.0.0.1:8080/v1`) — A/B Test Candidates ($N=3$ Tie-Breaker):**
   - Both receive cropped block image (**+10–15 px padding** so Thai top tone marks/vowels are never clipped) + Model 1 text + Model 2 text + Hybrid RAG context, outputting schema-locked `CorrectedBlock` JSON (`corrected_text`, `preserved_numeral_style`, `matched_entities`, `citation_doc_ids`, `confidence_flag`, `requires_human_review`).
   - **Candidate A (Primary / Uncorrelated Google Family):** `D:\AI\model_from_hf\16-11-69\models--unsloth--gemma-4-26B-A4B-it-qat-GGUF\snapshots\7b92b5b28818151e8669af2e45e88d6086f490dd\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (**13.27 GiB**) + `mmproj-F16.gguf` (**1.11 GiB**) = **14.38 GiB** (GPQA Diamond 82.3%, MMMLU 86.3%, IFBench 77.25; 100% GPU-resident with zero CPU offload).
   - **Candidate B (Challenger):** `D:\AI\model_from_hf\16-11-69\models--unsloth--Qwen3.6-35B-A3B-GGUF\snapshots\a483e9e6cbd595906af30beda3187c2663a1118c\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (**16.51 GiB**) + `mmproj-F16.gguf` (**0.84 GiB**) = **17.35 GiB** (201 languages, strong HTML table parsing; 100% GPU-resident on 22 GB card).
   - *(KV Cache Rule on RTX 2080 Ti `sm_75`: use `F16` `mmproj` and `-ctk q8_0 -ctv q8_0`, never `bf16`.)*
4. **GPU 1 (`RX 9060 XT 16 GB`, ROCm, `127.0.0.1:8082/v1`) — Closed-Loop Re-Verification:**
   - Every repaired block is sent back with its cropped image + RAG rules for independent confirmation: commit `PASS` if verified, otherwise force `requires_human_review=True`.

---

## 4. Rejected Candidates Ledger (Do Not Re-Propose Without New Evidence)

| Candidate Reviewed | Original Slot Considered | Disqualifying Evidence (Verified 2026) |
| :--- | :--- | :--- |
| `perplexity-ai/pplx-decider-flash-v1.3` | Phase-1 System-1 Eval | Excludes Thai from 8-language evaluation (`en, es, fr, de, pt, ja, ko, zh`); System-1 VLM confirmation bias misses single-digit/tone-mark errors. |
| `VrKnight/JEV-9B-GGUF` | Phase-1 System-1 / Correction | Upstream `autotrust/JEV-9B` drops vision tower (`mmproj` is ad-hoc/mismatched); Distil-based System-1 unsuitable for Thai character-level OCR auditing. |
| `sionic-ai/PepperOCR-VL` | Phase-1 Model 2 | Weak on handwriting (hard disqualifier under false-negative priority). |
| `dots-studio/dots.mocr` | Phase-1 Model 2 | Scores **39.4** (~60.6% CER) on OpenThai Thai handwriting benchmark (98% handwriting score is English IAM only); admits weak complex tables/formulas at 3B; HF weights pin `transformers==4.51.0` + `flash_attention_2`. |
| `datalab-to/surya-ocr-2.5` | Phase-1 Model 2 | Same Datalab vendor & `Qwen3.5` lineage as `chandra-ocr-2` (high correlated-error risk); Thai (`th`) regressed **66.5% → 60.4%** in Datalab's 91-lang benchmark; garbles handwriting & fine print. |

---

## 5. Verified Local Model Inventory (`D:\AI\model_from_hf` & `D:\Download_hub`)

| Model / Component | Exact Local Path on Rig 2 (`D:`) | Size | Pipeline Assignment & Status |
| :--- | :--- | :---: | :--- |
| **Chandra OCR 2** | `D:\AI\model_from_hf\5-11-69\datalab-to-chandra-ocr-2-safetensors` | 9.88 GiB | **Phase-1 Model 1** (GPU 0, CUDA HF-Local) — **READY** |
| **Typhoon OCR 1.5 2B** | `D:\AI\model_from_hf\typhoon-ai-typhoon-ocr1.5-2b-safetensors` | ~4.27 GB | **Phase-1 Model 2 Primary** (GPU 1, ROCm BF16) — **READY** |
| **P220-ThaiOCR-9B (Q8_0)** | `D:\AI\model_from_hf\5-11-69\models--PorsukR--P220-ThaiOCR-9B-GGUF\snapshots\42f352420ff4aee11761436eb17d7470f71f0671\P220-ThaiOCR-9B-Q8_0.gguf` | 9.11 GiB | **Phase-1 Model 2 Secondary / Phase-2 Re-Verify** (GPU 1) — **MISSING `mmproj-P220-ThaiOCR-9B-F16.gguf` (~0.86 GiB)** |
| **Gemma 4 26B-A4B QAT** | `D:\AI\model_from_hf\16-11-69\models--unsloth--gemma-4-26B-A4B-it-qat-GGUF\snapshots\7b92b5b28818151e8669af2e45e88d6086f490dd\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + `mmproj-F16.gguf` | 13.27 + 1.11 GiB | **Phase-2 A/B Candidate A** (GPU 0, 14.38 GiB) — **READY** *(do not enable MTP weights on QAT 16 GB setups)* |
| **Qwen3.6 35B-A3B IQ4_XS** | `D:\AI\model_from_hf\16-11-69\models--unsloth--Qwen3.6-35B-A3B-GGUF\snapshots\a483e9e6cbd595906af30beda3187c2663a1118c\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` + `mmproj-F16.gguf` | 16.51 + 0.84 GiB | **Phase-2 A/B Candidate B** (GPU 0, 17.35 GiB) — **READY** |
| **OCR Error Detection** | `D:\AI\model_from_hf\5-11-69\datalab-to-ocr_error_detection` | 0.26 GiB | **Optional Phase-1 CPU Signal** (DistilBERT) — **READY** |
| **BAAI/bge-m3 ONNX** | `D:\Download_hub\hf_cache\hub\BAAI-bge-m3\onnx` | CPU ONNX | **CPU Hybrid RAG Dense Embedder** — **EXPORT ON RIG 2** |
| **BAAI/bge-reranker-v2-m3 ONNX** | `D:\Download_hub\onnx_models\bge-reranker-v2-m3` | CPU ONNX | **CPU Hybrid RAG Reranker** — **EXPORT ON RIG 2** (`scripts/export_onnx_models.py --only rerank --local-files-only`) |
| **Fallback Thai Text LLMs** | `D:\AI\model_from_hf\typhoon2.1-gemma3-12b.Q8_0.gguf` (11.65 GiB), `D:\AI\model_from_hf\16-11-69\models--typhoon-ai--typhoon2.5-qwen3-30b-a3b-gguf\...\typhoon2.5-qwen3-30b-a3b-q4_k_m.gguf` (17.28 GiB) | Text-only | Reserved fallbacks if text-only Thai prose tuning is needed |
| **Structured Extract Option** | `D:\AI\model_from_hf\5-11-69\models--prithivMLmods--lift-GGUF\...\lift.Q8_0.gguf` | 9.11 GiB | Reserved for `ExtractProcessor` schema extraction (**missing `mmproj`**) |

---

## 6. Implementation Status & Next-Agent Handoff Checklist

### Verified Working Today
- **`src/datalab_ocr/`**: Untouched reference/base engine (**13/13** tests pass).
- **`src/rag_correction_plug/`**: Complete 0-VRAM offline Hybrid RAG & Chemical Entity Grounding plugin (**10/10** dedicated tests pass; **23/23** total suite passes), with `pypdfium2` `ScannedPDFNeedsOCRError` detection, multi-row Excel `<thead>` + banner hoisting, Unicode subscript normalization, DLD Thai chemistry dictionary (`config/custom_chem_thai_words.txt`), and 40 web-verified chemical glossary records (`retriever/chem_lookup.py`).
- **Declarative Configs Created:** [config/dual_gpu_pipeline.yaml](../config/dual_gpu_pipeline.yaml) and [config/rag_settings.yaml](../config/rag_settings.yaml).

### Numbered Next Steps for Future Agent / Session
1. **Pull Missing Asset:** Download `mmproj-P220-ThaiOCR-9B-F16.gguf` from `PorsukR/P220-ThaiOCR-9B-GGUF` into `D:\AI\model_from_hf\5-11-69\models--PorsukR--P220-ThaiOCR-9B-GGUF\snapshots\42f352420ff4aee11761436eb17d7470f71f0671\`.
2. **Export CPU ONNX Models on Rig 2:** Run `scripts/export_onnx_models.py` for `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3`, then set `require_onnx_models: true` in `config/rag_settings.yaml`.
3. **Implement Dual-GPU 2-Phase Orchestrator** *(in a new package/module; do NOT modify `src/datalab_ocr/` unless instructed)*:
   - Reads `config/dual_gpu_pipeline.yaml` and `config/rag_settings.yaml`.
   - Phase-1 async queue: GPU 0 `Chandra-OCR-2` + GPU 1 blind `Typhoon OCR 1.5 2B` (1800 px LANCZOS resize + fixed prompt) with toggle to Secondary `P220-ThaiOCR-9B`.
   - CPU triage: plain-text alignment diff + `ITEMS_MISSING` + CAS `mod 10` check + table arithmetic check + `rag_correction_plug` fuzzy anomaly (`55%–98%`) → writes `data/phase1_audit_ledger.jsonl`.
   - Clean GPU-0 OS process termination (`terminate()` + `wait()`).
   - Phase-2 selective repair runner on flagged blocks: block image crop (+12 px pad) + `rag_correction_plug.build_grounded_correction_request()` → RTX 2080 Ti `llama-server` (`127.0.0.1:8080/v1`, A/B between Gemma 4 26B-A4B QAT & Qwen3.6 35B-A3B IQ4_XS) → GPU 1 closed-loop re-verification (`127.0.0.1:8082/v1`) → commit `PASS` or `requires_human_review=True`.
4. **Empirical Validation Gate:** Run an A/B benchmark on real DLD scanned PDFs (`a07-1.pdf`, `C010.pdf`) and inspect false-negative rate before running 100-page unattended batches.

### Repo Pitfalls
- **Never edit `src/datalab_ocr/`** unless explicitly requested.
- **Windows Sandbox Note:** Running `pytest` inside a restricted Windows sandbox may fail LanceDB tests with `os error 5` (Access Denied copying temp manifests in `%TEMP%`); run pytest unsandboxed if that occurs.
