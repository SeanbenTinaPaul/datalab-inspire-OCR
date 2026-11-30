# Hybrid OCR-to-RAG Dataset Creation Workflow & Cross-Chat Handoff

Use this runbook to resume, extend, audit, or rebuild the chemical Hybrid RAG dataset in `E:\side_projects\datalab-inspire-OCR` across chat sessions without re-running completed OCR calls or losing accuracy guardrails.

---

## 1. Why This Workflow Is Hybrid (Fixed Scripts + Agent Accuracy Gates)

Mechanical ingestion, SHA-256 checkpointing, CAS math checks, and LanceDB indexing stay in deterministic scripts. **Do not collapse everything into one blind end-to-end auto-script**—API probing, `RECITATION` recovery, visual PNG-vs-`.md` review, and chemical grounding checks require agent judgment.

| Stage | Ownership | Script / Action |
|---|---|---|
| **0. Resume Check** | Script | `scripts/audit_and_recover_ocr.py --mode status` |
| **1. Corpus Triage** | Script | `scripts/triage_chem_corpus.py` |
| **Gate 1: API & Quota Probe** | **Agent** | Inspect `.env` (never print keys), run 1-file live test, pick fast healthy Free-Tier model |
| **2. Batch OCR (Checkpointed)** | Script | `scripts/run_chem_ocr.py` (SHA-256 resumable; single-agent mode preferred over `/swarm` to save tokens) |
| **Gate 2: Quality Audit & Visual Fix** | **Agent + Script** | `audit_and_recover_ocr.py --mode audit / recover-dedup / recover-png / render-samples` + inspect PNGs via `read_file` |
| **3. Chemical Mining & Filtering** | Script | `scripts/build_chem_glossary.py` (CAS mod-10, chemical-section extraction, non-chemical exclusion) |
| **4. Hybrid RAG Index & Export** | Script | `scripts/index_chem_hybrid_rag.py --rebuild` (or `--reembed-jsonl` on Rig 2 `D:`) |
| **Gate 3: Grounding & Hygiene QA** | **Agent + Script** | `audit_and_recover_ocr.py --mode verify`, `pytest tests -v`, `rag-correction-plug.exe status/query`, `review_dataset.py` |

> **Overlapping Option:** After any `chem_core` or `chem_secondary` OCR batch finishes (e.g., while `non_chemical` PDFs are still running), you can run `build_chem_glossary.py` and `index_chem_hybrid_rag.py --rebuild` early on already-completed `ocr_outputs/`, because `ocr_checkpoint.sqlite` and `ocr_outputs/` are independent from `data/lancedb/` and `chem_glossary.sqlite` (assuming `review_dataset.py --ui` isn't holding an old lock).

---

## 2. Stage 0 — Instant Cross-Chat Resume (Always Run First)

Run the read-only resume probe (works inside or outside a sandbox):

```powershell
E:\side_projects\datalab-inspire-OCR\.venv\Scripts\python.exe E:\side_projects\datalab-inspire-OCR\scripts\audit_and_recover_ocr.py --mode status
```

| Observed State | Next Action |
|---|---|
| `manifest.total_pdfs == 0` | Start at **Stage 1** (`triage_chem_corpus.py`). |
| `ocr_checkpoint.remaining_by_tier` has `chem_core` or `chem_secondary` > 0 | Run **Gate 1** (1-file test on `.env`), then **Stage 2** (`run_chem_ocr.py`). |
| `ocr_checkpoint.non_completed_items` has `RECITATION` / network failures or `remaining_by_tier` > 0 | Run `recover-dedup` first, then `recover-png` or `run_chem_ocr.py` for remaining PDFs (**Gate 2**). |
| `ocr_checkpoint.completed == manifest.total_pdfs` and `hybrid_rag.parity_ok == false` (or stale counts) | Run **Stage 3** (`build_chem_glossary.py`) → **Stage 4** (`index_chem_hybrid_rag.py --rebuild`). |
| `all_ocr_done` & `parity_ok == true` | Run **Gate 3** (`verify` + `pytest` + `rag-correction-plug` queries) or check Rig 2 ONNX re-embedding. |

---

## 3. Stages 1–6 Playbook

*(All write/network steps require running outside a restricted sandbox.)*

### Stage 1: Corpus Triage (0 OCR cost)
```powershell
$py = "E:\side_projects\datalab-inspire-OCR\.venv\Scripts\python.exe"
& $py "E:\side_projects\datalab-inspire-OCR\scripts\triage_chem_corpus.py"
```
Outputs `data/chem_corpus/corpus_manifest.jsonl` and `corpus_summary.json` (`chem_core`, `chem_secondary`, `non_chemical`, `needs_ocr` vs `clean_digital_text`, SHA-256 duplicate flags).

### Gate 1 + Stage 2: Checkpointed Gemini OCR (`E:\side_projects\datalab-inspire-OCR\.env`)
1. **1-file live test first (never print `.env` secrets):**
   ```powershell
   & $py "E:\side_projects\datalab-inspire-OCR\scripts\run_chem_ocr.py" --tiers chem_core --limit 1 --verify-parser --max-pages-per-request 5 --max-retries 1 --timeout-seconds 35
   ```
2. **Batch run (idempotent — automatically skips SHA-256-completed PDFs):**
   ```powershell
   & $py "E:\side_projects\datalab-inspire-OCR\scripts\run_chem_ocr.py" --tiers chem_core,chem_secondary,non_chemical --verify-parser --max-pages-per-request 5 --max-rpm 14 --concurrency 1 --max-retries 2 --base-backoff 2.0 --timeout-seconds 60 --model gemini-3.5-flash-lite --fallback-models gemini-3.1-flash-lite,gemini-3-flash-preview,gemini-3.6-flash,gemini-3.8-flash,gemini-flash-lite-latest --progress-every 20
   ```
3. **Known Gemini API Runbook:**
   - **HTTP 402 (`prepay_credits_depleted`):** Stop immediately (`ocr_client.py` raises `OCRQuotaExhaustedError` without burning fallbacks). User must switch `.env` to a Free-Tier project with no billing or top up Prepay.
   - **`gemini-flash-latest` 503 / timeout:** Skip straight to `--model gemini-3.5-flash-lite` (or `gemini-3-flash-preview`) via CLI `--model`.
   - **Free Tier ~500 RPD / 5–15 RPM:** `_exhausted_models` caches daily-exhausted/`404` models per run and fails over automatically. If all models hit RPD, checkpointed progress is safe in `data/chem_corpus/ocr_checkpoint.sqlite`; resume next reset.
   - **`finishReason=RECITATION`:** Re-run the specific PDF page-by-page as PNG (`recover-png` below).

### Gate 2: Automated Audit, Recovery & Visual Spot-Check
```powershell
& $py "E:\side_projects\datalab-inspire-OCR\scripts\audit_and_recover_ocr.py" --mode recover-dedup
& $py "E:\side_projects\datalab-inspire-OCR\scripts\audit_and_recover_ocr.py" --mode recover-png
& $py "E:\side_projects\datalab-inspire-OCR\scripts\audit_and_recover_ocr.py" --mode audit
& $py "E:\side_projects\datalab-inspire-OCR\scripts\audit_and_recover_ocr.py" --mode render-samples --count 8
```
- **Mandatory Agent Accuracy Gate:** Open rendered PNGs from `render-samples` alongside their `.md` outputs using `read_file`. Check:
  - No duplicated output (e.g., model emitting both a pipe table and an HTML `<table>` for the same page).
  - Exact chemical specs, CAS numbers, units, and Thai vs Arabic numerals (`๐-๙` vs `0-9`).
  - Re-OCR any defective stem with `--mode recover-png --stems <stem1,stem2> --force`.

### Stage 3 & Stage 4: Chemical Mining & Hybrid RAG Rebuild
```powershell
& $py "E:\side_projects\datalab-inspire-OCR\scripts\build_chem_glossary.py"
if ($LASTEXITCODE -eq 0) { & $py "E:\side_projects\datalab-inspire-OCR\scripts\index_chem_hybrid_rag.py" --rebuild }
```
- `build_chem_glossary.py` validates CAS mod-10 (`0` invalid tolerated), preserves the 40 seed records, emits chemical-section Markdowns (`data/chem_corpus/chemical_sections_md/`), skips `non_chemical` docs, updates `chem_glossary.sqlite` + `chem_analytics.duckdb`, and dedupes `config/custom_chem_thai_words.txt`.
- `index_chem_hybrid_rag.py --rebuild` excludes `non_chemical` manifest stems, builds LanceDB `rag_chunks` (Dense + whitespace FTS on `bm25_tokens`), and exports portable `data/chem_corpus/hybrid_rag_chunks.jsonl`.
- **On Rig 2 (`D:` with ONNX `BAAI/bge-m3` + `bge-reranker-v2-m3`):** Re-embed in one step without re-chunking:
  ```powershell
  & $py "E:\side_projects\datalab-inspire-OCR\scripts\index_chem_hybrid_rag.py" --reembed-jsonl "E:\side_projects\datalab-inspire-OCR\data\chem_corpus\hybrid_rag_chunks.jsonl"
  ```

### Gate 3: Final Verification & Docs Update
Update [docs/VIEW_DATASET.md](VIEW_DATASET.md) if counts changed, then run:
```powershell
$root = "E:\side_projects\datalab-inspire-OCR"
$venv = "$root\.venv\Scripts"
git -C $root diff -- src/datalab_ocr src/rag_correction_plug
& "$venv\python.exe" "$root\scripts\audit_and_recover_ocr.py" --mode verify
& "$venv\python.exe" "$root\scripts\review_dataset.py"
Push-Location $root
& "$venv\rag-correction-plug.exe" status
& "$venv\rag-correction-plug.exe" query "Acetonitrile CH3CN 75-05-8 HPLC grade"
Pop-Location
& "$venv\pytest.exe" "$root\tests" -v
```

---

## 4. Non-Negotiable Rules & Windows Pitfalls
1. **Never edit** `src/datalab_ocr/` or `src/rag_correction_plug/` (unless explicitly instructed).
2. **Never print, log, or commit** `.env` keys; verify `.env` stays in `.gitignore`.
3. **Never write data, caches, or venvs to `C:`** (keep everything on `E:` / `D:`, or transient audit PNGs in `data/chem_corpus/_audit_pngs/` / agent scratch).
4. **PowerShell 5.1 syntax:** Never chain commands with `&&` — use newlines or `; if ($LASTEXITCODE -eq 0) { ... }`.
5. **Windows Sandbox:** Unsandboxed execution is required for network calls (`run_chem_ocr.py`), writing to `E:` (`build_chem_glossary.py`, `index_chem_hybrid_rag.py`), and LanceDB tests (`pytest` hits `%TEMP%` `os error 5` in a sandbox).
6. **Single-agent mode over `/swarm`:** Prefer normal single-agent execution to minimize token consumption; only use `/swarm` when explicitly requested.
7. **DuckDB locking:** `scripts/review_dataset.py` copies `chem_analytics.duckdb` into memory and `DETACH`es immediately so it won't block rebuilds (still close old viewer consoles if a lock error appears).

---

## 5. Copy-Paste Fresh-Chat Handoff Prompt

```text
Continue the chemical Hybrid RAG dataset workflow in E:\side_projects\datalab-inspire-OCR.
First read E:\side_projects\datalab-inspire-OCR\AGENTS.md and E:\side_projects\datalab-inspire-OCR\docs\HYBRID_RAG_WORKFLOW.md.
Run `E:\side_projects\datalab-inspire-OCR\.venv\Scripts\python.exe E:\side_projects\datalab-inspire-OCR\scripts\audit_and_recover_ocr.py --mode status` first to inspect current OCR, glossary, and LanceDB counts, then continue only from the incomplete stage in single-agent mode (no /swarm). Obey all OCR/RAG accuracy gates (visual PNG spot-check, CAS mod-10, non_chemical filtering, zero edits to src/datalab_ocr/ or src/rag_correction_plug/, never print .env secrets, never write to C:).
```
