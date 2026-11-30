# Ground-Truth Architecture & Agent Handoff Specification (Rig 2)

> **Status:** Locked Architecture Specification (2026-11-29)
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
| **GPU 1** | AMD Radeon RX 9060 XT 16 GB (RDNA 4 `gfx1200`, ~15.4 GiB usable VRAM, native BF16, 320 GB/s) | **Phase 1:** Blind Model 2 (`Typhoon OCR V2 2B` primary via official lossless `f16`/`Q8_0` GGUF or BF16 vLLM / `P220-ThaiOCR-9B` secondary)<br>**Phase 2:** Closed-loop re-verification (`127.0.0.1:8082/v1`) | **Display rule:** Monitor MUST stay plugged into i7-12700 iGPU (UHD 770) or RTX 2080 Ti — **never** RX 9060 XT (avoids ~0.6–1.0 GiB VRAM loss and ~50% throughput drop).<br>**Isolation:** Keep AMD ROCm cleanly isolated from NVIDIA CUDA on Windows 11 (`D:\tools\llama-rocm-gfx1200\` from `lemonade-sdk/llamacpp-rocm` for GGUF; isolated Python venv with official Windows PyTorch ROCm wheels for BF16 safetensors). |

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
                       │  upscale <1600px, up to 16.7MP                    │
                       ▼  for Typhoon V2 2B)                               ▼
┌─────────────────────────────────────────────┐     ┌───────────────────────────────────────────────┐
│ GPU 1: RX 9060 XT 16 GB (ROCm, Isolated)    │────►│ CPU Alignment & Deterministic Triage (0 VRAM) │
│ Model 2 Primary: Typhoon OCR V2 2B (f16/Q8) │     │ - Ignore Model 2 bboxes (zero bbox conflict)  │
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

2. **GPU 1 — Model 2 Primary (Blind Image-Only): `typhoon-ai/typhoon-ocr2-2b`**
   - **Paths:**
     - Local Rig 1 Staging (already downloaded):
       - Safetensors (BF16, 4.22 GB): `E:\Download_hub\hf_cache\hub\typhoon-ai-typhoon-ocr2-2b-safetensors`
       - Official GGUF (`f16` 3.60 GB + `mmproj-typhoon-ocr2-2b-f16.gguf` 637 MB): `E:\Download_hub\hf_cache\hub\models--typhoon-ai--typhoon-ocr2-2b-GGUF\snapshots\4429494b1b49fb60a9a7cbb6a5042d2e92193b44\`
     - Target Rig 2 (`D:`) Mirror / Colab Drive: `D:\AI\model_from_hf\typhoon-ai-typhoon-ocr2-2b-safetensors` and `D:\AI\model_from_hf\models--typhoon-ai--typhoon-ocr2-2b-GGUF\snapshots\4429494b1b49fb60a9a7cbb6a5042d2e92193b44\`
   - **Architecture & Benchmarks (verified 2026, `arXiv:2611.27494v2`, `openthai.ai`, `typhoon-ocr2-2b-GGUF`):**
     - `Qwen3_5ForConditionalGeneration` (`qwen3_5`, 2B, fine-tune of `infly/Infinity-Parser2-Flash` via SFT + GRPO, Apache-2.0).
     - **Gains over 1.5:** Printed Thai 12-set avg **89.6** (`97.3` Budget, `96.2` Court, `94.6` Royal Gazette), `MDPBench` **79.8** overall / **81.3** Thai / **79.7** photo, `olmOCR-bench` **84.7**, `OmniDocBench v1.6` **90.97**, `SEA-DocBench NED` **0.1153** (Thai NED **0.1059**), `ThaiOCRBench` **59.9** (**62.9** w/ 1,600 px upscale), and lossless official `llama.cpp` GGUF (`f16` & `Q8_0` = **79.5** vs **79.8** BF16).
     - **Recorded Trade-offs:** Shares `Qwen3.5` architecture family with `Chandra-OCR-2` (so CPU deterministic validators — CAS `mod 10`, table math, RAG fuzzy anomaly — remain mandatory to catch correlated errors) and scores **76.7** on OpenThai pure Thai handwriting (vs `1.5`'s `94.5`). Retain `typhoon-ocr1.5-2b` as reserved fallback for handwriting-heavy pages.
   - **Mandatory Serving Invariants:**
     1. **Image Sizing:** Enlarge images whose long side < `1,600 px` to `1,600 px`; allow up to `16.7 MP` (`--image-max-tokens 16384` on `llama-server`, `max_pixels: 16777216` on `vLLM >= 0.30.0`).
     2. **`llama-server` Flags:** `--jinja --reasoning off -c 40960 --image-max-tokens 16384 -ngl 999` (on `vLLM`: `--default-chat-template-kwargs '{"enable_thinking": false}'`).
     3. **Fixed Full-Page Parsing Prompt (verbatim from official card):**
        ```text
        - Extract layout information from the provided PDF image.
        - For each layout element, output its bbox, category, and the text content within the bbox.
        - Bbox format: [x1, y1, x2, y2].
        - Allowed layout categories: ['header', 'title', 'text', 'figure', 'table', 'formula', 'figure_caption', 'table_caption', 'formula_caption', 'figure_footnote', 'table_footnote', 'page_footnote', 'footer'].
        - Text extraction and formatting:
          1) For 'figure', the text field must be an empty string.
          2) For 'formula', format text as LaTeX.
          3) For 'table', format text as HTML.
          4) For all other categories (e.g., text, title), format text as Markdown.
        - The output text must be exactly the original text from the image, with no translation or rewriting.
        - Sort all layout elements in human reading order.
        - Final output must be a single JSON object.
        ```
        *(Note: Even though V2 outputs JSON layout boxes, CPU triage ignores V2 bboxes and strips output to plain text for alignment diff against Chandra-OCR-2 so Chandra remains sole layout authority.)*
     4. **Loop Guard:** Real-world testing still shows repetition loops on ~5.8% of dense Thai receipts (`productize.life`, Nov 2026); enforce `max_tokens=16384`, request timeout, and partial JSON recovery (`parse_elements`).
     5. **Optional vLLM Speedup (Colab/CUDA only):** `typhoon-ai/typhoon-ocr2-2b-eagle3` draft head (`vLLM >= 0.33.0`, 1.9–2.6× speedup; not supported in `llama.cpp`/Transformers).

3. **GPU 1 — Model 2 Secondary (Dense Printed Table Second-Opinion & Phase-2 VQA Verifier): `PorsukR/P220-ThaiOCR-9B-GGUF`**
   - **Local Path:** `D:\AI\model_from_hf\5-11-69\models--PorsukR--P220-ThaiOCR-9B-GGUF\snapshots\42f352420ff4aee11761436eb17d7470f71f0671\P220-ThaiOCR-9B-Q8_0.gguf` (9.11 GiB, `Qwen3.5-9B` base, Apache-2.0).
   - **Selection Rationale & Secondary Placement:**
     - **#1 open model on `ThaiOCRBench` (`0.674` across all 13 tasks)**; printed Thai CER **1.34%** (`Q8_0`) / **1.29%** (`Q4_K_M`), handwriting CER **25.14%** (`Q8_0`) / **24.81%** (`Q4_K_M`).
     - Ranked **secondary** (not primary) in Phase 1 because it shares Chandra-OCR-2's `Qwen3.5` lineage and is heavier/slower (~10.5 GiB w/ `mmproj-F16`) than Typhoon OCR V2 2B. Ideal as secondary printed-table cross-check and Phase-2 closed-loop VQA verifier (`llama-server` on `127.0.0.1:8082`).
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
   - Every repaired block is sent back with its cropped image + RAG rules for independent confirmation (`Typhoon OCR V2 2B` natively supports Thai VQA at `ThaiOCRBench` **59.9–62.9** alongside `P220-ThaiOCR-9B` at **0.674**): commit `PASS` if verified, otherwise force `requires_human_review=True`.

---

## 4. Canonical OCR Output Format & Artifact Structure *(Format Only)*

> **Strict Scope Boundary:** This repository adopts **only the OCR output format and artifact layout** from `E:\side_projects\unnoise-procureflow\OCR_node`. All model roles, dual-GPU execution, blind verification, and Phase-2 Hybrid-RAG A/B repair remain strictly locked to Section 3 (`Chandra-OCR-2`, blind `Typhoon OCR V2 2B` / `P220-ThaiOCR-9B`, `rag_correction_plug`, `gemma-4-26B-A4B-it-qat` vs `Qwen3.6-35B-A3B`) — do **not** import `OCR_node`'s older single-GPU models (`surya-ocr-2`, `Qwen3-VL-8B-Instruct`, `Qwen3-VL-4B-Thinking`, or `datalab-to/lift`).

### 4.1 Per-Document 5-Artifact Bundle (`data/output/`)

```text
data/output/
├── {doc_stem}.md                  # Page-delimited Markdown (tables kept as HTML <table>, math as $$...$$, visual placeholders as <div data-bbox data-label>)
├── {doc_stem}.html                # Page-delimited Chandra ocr_layout HTML (<div data-bbox="x0 y0 x1 y1" data-label="...">, 0..1000 normalized)
├── {doc_stem}_with_crops.md       # Visual blocks replaced by <figure><img src="crops/..." /><figcaption><b>...</b></figcaption></figure> (or 2-col HTML grid for side-by-side pairs)
├── {doc_stem}.json                # Structured document audit, provenance & review envelope
└── crops/
    ├── {doc_stem}_p{NN}_{caption_slug}.png            # Visual/figure crops (fallback: {doc_stem}_p{NN}_crop{II}_{label}.png)
    └── {doc_stem}_p{NN}_flag{II}_{preprocess_mode}.png # Flagged Phase-2 repair crops (+12 px padding)
```

### 4.2 Exact Formatting Rules (`OCR_node` Template)

1. **Page Markers:** First page begins with `<!-- page 1 -->\n`; subsequent pages are separated by `\n\n---\n\n<!-- page {N} -->\n` in `{doc_stem}.md` and `<!-- page {N} -->\n` in `{doc_stem}.html`.
2. **Chandra `ocr_layout` HTML Contract:** Emit top-level `<div data-bbox="x0 y0 x1 y1" data-label="{Label}">` elements on a `0..1000` normalized integer grid across the 19 allowed labels (`Caption`, `Footnote`, `Equation-Block`, `List-Group`, `Page-Header`, `Page-Footer`, `Image`, `Section-Header`, `Table`, `Text`, `Complex-Block`, `Code-Block`, `Form`, `Table-Of-Contents`, `Figure`, `Chemical-Block`, `Diagram`, `Bibliography`, `Blank-Page`), permitting `<math>`, `<chem>`, `<sup>`, `<sub>`, `<input>`, and HTML `<table>` with `colspan`/`rowspan`.
3. **Markdown Block Mapping (`{doc_stem}.md`):**
   - `Section-Header` → `## {text}`
   - `Table` → sanitized raw HTML `<table>...</table>` (never lossy Markdown pipe tables)
   - `Equation-Block` → `$$\n...\n$$` (`\mug` → `\mu\text{g}`)
   - `Caption` → `**{text}**`; prose `\mug` → `µg`
   - Visual labels (`Image`, `Figure`, `Chemical-Block`, `Diagram`, `Picture`, `Chart`) → `<div data-bbox="..." data-label="..."><img alt="..."/></div>` placeholder
   - `Page-Header` / `Page-Footer` omitted by default (`keep_header_footer: false`); `Blank-Page` always omitted.
4. **Visual Crop Embedding (`{doc_stem}_with_crops.md`):**
   - Crop visual blocks (`+6 px` pad; `auto_expand_bottom_ratio=0.032` for `Figure` when `y1 < 960`) to `crops/`, embed relative `<figure><img src="crops/..." alt="..." style="max-width: 100%;" /><figcaption><b>{caption}</b></figcaption></figure>`, and arrange contiguous side-by-side pairs (`|y0_a - y0_b| <= 65` on `0..1000` grid) into a 2-column borderless HTML `<table>`.
5. **Structured Document JSON (`{doc_stem}.json`):**
   - Preserve the downstream-compatible envelope (`source_file`, `doc_name`, `pipeline_profile`, `dpi`, `total_pages_processed`, `phase2_vlm_active`, `elapsed_seconds`, `outputs`, `pages[]`, `repair_results[]`, `grounded_blocks[]`, `review_summary` with `AUTO_VERIFIED` vs `REQUIRE_HUMAN_REVIEW`), populated exclusively by the Rig 2 dual-GPU stack (`Chandra-OCR-2`, blind `Typhoon OCR V2 2B` / `P220-ThaiOCR-9B`, `rag_correction_plug`, Phase-2 A/B `gemma-4-26B-A4B-it-qat` vs `Qwen3.6-35B-A3B`).
   - Per-page entries retain `blocks[]` (`block_idx`, `category`, `bbox_norm`, `bbox_px`, `html`, `text`, `min_prob`, `mean_prob`, `min_logprob`) and `flagged_regions[]` (`page_num`, `block_idx`, `category`, `bbox_norm`, `raw_text`, `raw_html`, `min_prob`, `issues`, `details`, `preprocess_mode`).
6. **Post-Phase-2 Write-Back Improvement Over `OCR_node`:**
   - Keep incremental per-page Phase-1 append to `{doc_stem}.md` / `{doc_stem}.html` for crash recovery during 100-page runs, **AND** patch verified Phase-2 repairs back into final `{doc_stem}.md`, `{doc_stem}.html`, and `{doc_stem}_with_crops.md` (preserving raw Phase-1 snapshots in `data/phase1_audit_ledger.jsonl` and `{doc_stem}.json`) so downstream `.md` readers never consume unpatched Phase-1 errors.

---

## 5. Rejected Candidates Ledger (Do Not Re-Propose Without New Evidence)

| Candidate Reviewed | Original Slot Considered | Disqualifying Evidence (Verified 2026) |
| :--- | :--- | :--- |
| `perplexity-ai/pplx-decider-flash-v1.3` | Phase-1 System-1 Eval | Excludes Thai from 8-language evaluation (`en, es, fr, de, pt, ja, ko, zh`); System-1 VLM confirmation bias misses single-digit/tone-mark errors. |
| `VrKnight/JEV-9B-GGUF` | Phase-1 System-1 / Correction | Upstream `autotrust/JEV-9B` drops vision tower (`mmproj` is ad-hoc/mismatched); Distil-based System-1 unsuitable for Thai character-level OCR auditing. |
| `sionic-ai/PepperOCR-VL` | Phase-1 Model 2 | Weak on handwriting (hard disqualifier under false-negative priority). |
| `dots-studio/dots.mocr` | Phase-1 Model 2 | Scores **39.4** (~60.6% CER) on OpenThai Thai handwriting benchmark (98% handwriting score is English IAM only); admits weak complex tables/formulas at 3B; HF weights pin `transformers==4.51.0` + `flash_attention_2`. |
| `datalab-to/surya-ocr-2.5` | Phase-1 Model 2 | Same Datalab vendor & `Qwen3.5` lineage as `chandra-ocr-2` (high correlated-error risk); Thai (`th`) regressed **66.5% → 60.4%** in Datalab's 91-lang benchmark; garbles handwriting & fine print. |

---

## 6. Verified Local Model Inventory (`D:\AI\model_from_hf` & `D:\Download_hub` / `E:` Staging)

| Model / Component | Exact Local Path | Size | Pipeline Assignment & Status |
| :--- | :--- | :---: | :--- |
| **Chandra OCR 2** | `D:\AI\model_from_hf\5-11-69\datalab-to-chandra-ocr-2-safetensors` | 9.88 GiB | **Phase-1 Model 1** (GPU 0, CUDA HF-Local) — **READY** |
| **Typhoon OCR V2 2B** | Staging `E:\`: `E:\Download_hub\hf_cache\hub\typhoon-ai-typhoon-ocr2-2b-safetensors` (4.22 GB) & `E:\Download_hub\hf_cache\hub\models--typhoon-ai--typhoon-ocr2-2b-GGUF\snapshots\4429494b1b49fb60a9a7cbb6a5042d2e92193b44\` (`f16` 3.60 GB + `mmproj-f16` 637 MB) | ~4.24 GB | **Phase-1 Model 2 Primary / Phase-2 Re-Verify** (GPU 1, ROCm `llama-server` or Colab vLLM) — **STAGED ON `E:` (MIRROR TO `D:` / COLAB DRIVE)** |
| **P220-ThaiOCR-9B (Q8_0)** | `D:\AI\model_from_hf\5-11-69\models--PorsukR--P220-ThaiOCR-9B-GGUF\snapshots\42f352420ff4aee11761436eb17d7470f71f0671\P220-ThaiOCR-9B-Q8_0.gguf` | 9.11 GiB | **Phase-1 Model 2 Secondary / Phase-2 Re-Verify** (GPU 1) — **MISSING `mmproj-P220-ThaiOCR-9B-F16.gguf` (~0.86 GiB)** |
| **Typhoon OCR 1.5 2B** | `D:\AI\model_from_hf\typhoon-ai-typhoon-ocr1.5-2b-safetensors` | ~4.27 GB | **Reserved Pure-Handwriting Fallback** (`94.5` OpenThai handwriting, `Qwen3-VL` non-Qwen3.5 base; fixed `1800 px` & fixed prompt) — **READY** |
| **Gemma 4 26B-A4B QAT** | `D:\AI\model_from_hf\16-11-69\models--unsloth--gemma-4-26B-A4B-it-qat-GGUF\snapshots\7b92b5b28818151e8669af2e45e88d6086f490dd\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + `mmproj-F16.gguf` | 13.27 + 1.11 GiB | **Phase-2 A/B Candidate A** (GPU 0, 14.38 GiB) — **READY** *(do not enable MTP weights on QAT 16 GB setups)* |
| **Qwen3.6 35B-A3B IQ4_XS** | `D:\AI\model_from_hf\16-11-69\models--unsloth--Qwen3.6-35B-A3B-GGUF\snapshots\a483e9e6cbd595906af30beda3187c2663a1118c\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` + `mmproj-F16.gguf` | 16.51 + 0.84 GiB | **Phase-2 A/B Candidate B** (GPU 0, 17.35 GiB) — **READY** |
| **OCR Error Detection** | `D:\AI\model_from_hf\5-11-69\datalab-to-ocr_error_detection` | 0.26 GiB | **Optional Phase-1 CPU Signal** (DistilBERT) — **READY** |
| **BAAI/bge-m3 ONNX** | `D:\Download_hub\hf_cache\hub\BAAI-bge-m3\onnx` | CPU ONNX | **CPU Hybrid RAG Dense Embedder** — **EXPORT ON RIG 2** |
| **BAAI/bge-reranker-v2-m3 ONNX** | `D:\Download_hub\onnx_models\bge-reranker-v2-m3` | CPU ONNX | **CPU Hybrid RAG Reranker** — **EXPORT ON RIG 2** (`scripts/export_onnx_models.py --only rerank --local-files-only`) |
| **Fallback Thai Text LLMs** | `D:\AI\model_from_hf\typhoon2.1-gemma3-12b.Q8_0.gguf` (11.65 GiB), `D:\AI\model_from_hf\16-11-69\models--typhoon-ai--typhoon2.5-qwen3-30b-a3b-gguf\...\typhoon2.5-qwen3-30b-a3b-q4_k_m.gguf` (17.28 GiB) | Text-only | Reserved fallbacks if text-only Thai prose tuning is needed |
| **Structured Extract Option** | `D:\AI\model_from_hf\5-11-69\models--prithivMLmods--lift-GGUF\...\lift.Q8_0.gguf` | 9.11 GiB | Reserved for `ExtractProcessor` schema extraction (**missing `mmproj`**) |

---

## 7. Implementation Status & Next-Agent Handoff Checklist

### Verified Working Today
- **`src/datalab_ocr/`**: Untouched reference/base engine (**13/13** tests pass).
- **`src/rag_correction_plug/`**: Complete 0-VRAM offline Hybrid RAG & Chemical Entity Grounding plugin (**10/10** dedicated tests pass; **30/30** full suite passes including `chem_rag_builder`), with `pypdfium2` `ScannedPDFNeedsOCRError` detection, multi-row Excel `<thead>` + banner hoisting, Unicode subscript normalization, DLD Thai chemistry dictionary (`config/custom_chem_thai_words.txt`), and 40 web-verified chemical glossary records (`retriever/chem_lookup.py`).
- **Declarative Configs Created:** [config/dual_gpu_pipeline.yaml](../config/dual_gpu_pipeline.yaml) and [config/rag_settings.yaml](../config/rag_settings.yaml).

### Numbered Next Steps for Future Agent / Session
1. **Mirror & Pull Assets:** Mirror `typhoon-ocr2-2b` (`safetensors` / `GGUF` + `mmproj-typhoon-ocr2-2b-f16.gguf`) from `E:\Download_hub\hf_cache\hub\` to Rig 2 `D:\AI\model_from_hf\` and Colab Google Drive; download missing `mmproj-P220-ThaiOCR-9B-F16.gguf` from `PorsukR/P220-ThaiOCR-9B-GGUF` into `D:\AI\model_from_hf\5-11-69\models--PorsukR--P220-ThaiOCR-9B-GGUF\snapshots\42f352420ff4aee11761436eb17d7470f71f0671\`.
2. **Export CPU ONNX Models on Rig 2:** Run `scripts/export_onnx_models.py` for `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3`, then set `require_onnx_models: true` in `config/rag_settings.yaml`.
3. **Implement Dual-GPU 2-Phase Orchestrator** *(in a new package/module; do NOT modify `src/datalab_ocr/` unless instructed)*:
   - Reads `config/dual_gpu_pipeline.yaml` and `config/rag_settings.yaml`.
   - Phase-1 async queue: GPU 0 `Chandra-OCR-2` + GPU 1 blind `Typhoon OCR V2 2B` (upscale `< 1,600 px`, `--reasoning off --image-max-tokens 16384 -c 40960`, loop guard) with toggle to Secondary `P220-ThaiOCR-9B` and reserved pure-handwriting fallback `Typhoon OCR 1.5 2B`.
   - CPU triage: plain-text alignment diff + `ITEMS_MISSING` + CAS `mod 10` check + table arithmetic check + `rag_correction_plug` fuzzy anomaly (`55%–98%`) → writes `data/phase1_audit_ledger.jsonl` and streams Phase-1 `.md`/`.html`.
   - Clean GPU-0 OS process termination (`terminate()` + `wait()`).
   - Phase-2 selective repair runner on flagged blocks: block image crop (+12 px pad) + `rag_correction_plug.build_grounded_correction_request()` → RTX 2080 Ti `llama-server` (`127.0.0.1:8080/v1`, A/B between Gemma 4 26B-A4B QAT & Qwen3.6 35B-A3B IQ4_XS) → GPU 1 closed-loop re-verification (`127.0.0.1:8082/v1`) → commit `PASS` or `requires_human_review=True`, write the 5-artifact `output_format` bundle (`{doc_stem}.md`, `{doc_stem}.html`, `{doc_stem}_with_crops.md`, `{doc_stem}.json`, `crops/*.png`), and patch Phase-2 fixes back into final outputs.
4. **Empirical Validation Gate:** Run an A/B benchmark on real DLD scanned PDFs (`a07-1.pdf`, `C010.pdf`) — comparing `typhoon-ocr2-2b` vs `typhoon-ocr1.5-2b` handwriting recall in Colab — and inspect false-negative rate before running 100-page unattended batches.

### Repo Pitfalls
- **Never edit `src/datalab_ocr/`** unless explicitly requested.
- **Windows Sandbox Note:** Running `pytest` inside a restricted Windows sandbox may fail LanceDB tests with `os error 5` (Access Denied copying temp manifests in `%TEMP%`); run pytest unsandboxed if that occurs.
