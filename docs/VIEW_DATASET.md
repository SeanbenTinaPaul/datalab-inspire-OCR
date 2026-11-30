# View the chemical Hybrid RAG dataset

## Fastest way
Double-click [`view_dataset.bat`](../view_dataset.bat) (or run it in PowerShell).
Then open **http://localhost:4213** (the DuckDB UI usually opens it automatically).
Read-only & lock-free: loads `chem_analytics.duckdb` into memory and immediately `DETACH`es, so nothing under `data/` is modified or locked. Stop with `Ctrl+C`.

Equivalent command:
```powershell
E:\side_projects\datalab-inspire-OCR\.venv\Scripts\python.exe E:\side_projects\datalab-inspire-OCR\scripts\review_dataset.py --ui
```
Without `--ui` (or via `view_dataset.bat --check`) it only prints dataset counts per table/collection as a quick headless sanity check.

## What you get in the UI
| Name | Source | Content |
|---|---|---|
| `chunks` (view) | `data/chem_corpus/hybrid_rag_chunks.jsonl` | **843** RAG chunks (from 813 chemical-focused specs): `chunk_id, doc_id, collection, spec_code, header_path, raw_content, bm25_tokens, cas_numbers, chemical_names, grades, formulas, contains_table, is_chemical_focused` |
| `extracted_chemicals` (view) | `data/chem_corpus/extracted_chemicals.jsonl` | **524** mined DLD chemical entities (`0` invalid CAS mod-10 checksums) |
| `manifest` (view) | `data/chem_corpus/corpus_manifest.jsonl` | **1,085** triaged PDFs across all 4 collections (`chem_tier`, `page_count`, `catalog_title`, including the 272 excluded `non_chemical` docs) |
| `glossary.*` (in-memory copy) | `data/chem_analytics.duckdb` | **564**-entity glossary (`glossary.chem_glossary_analytics`: 40 seed + 524 mined DLD; 331 with CAS) |

## Example queries (paste in a UI notebook cell)
```sql
SELECT collection, count(*) FROM chunks GROUP BY 1;
SELECT collection, chem_tier, count(*) FROM manifest GROUP BY 1, 2 ORDER BY 1, 3 DESC;
SELECT spec_code, header_path, left(raw_content, 300) FROM chunks WHERE list_contains(cas_numbers, '75-05-8');
SELECT * FROM chunks WHERE raw_content ILIKE '%LC/MS%' LIMIT 20;
SELECT * FROM chunks WHERE NOT is_chemical_focused;
SELECT cas_no, canonical_name, thai_standard_name, gov_standard_limit FROM glossary.chem_glossary_analytics WHERE cas_no <> 'N/A' LIMIT 50;
```

## Other raw files (open in VS Code / any editor)
- OCR text per PDF (**1,085/1,085** PDFs): `data/chem_corpus/ocr_outputs/<collection>/<stem>.md` (+ `.json`)
- Chemical-only sections (**336** curated files from `downloads_science`, `spec-t`, `spec-g`): `data/chem_corpus/chemical_sections_md/`
- OCR job status: `data/chem_corpus/ocr_checkpoint.sqlite` (table `ocr_checkpoints`, `1,085` completed, `0` failed)
- Corpus triage: `data/chem_corpus/corpus_summary.json`
- Vector index: `data/lancedb/rag_chunks.lance` (`843` rows; read via `lancedb.connect("data/lancedb")`, or DuckDB `INSTALL lance; LOAD lance;` — needs network, untested)

## Test retrieval (CLI)
```powershell
cd E:\side_projects\datalab-inspire-OCR
.\.venv\Scripts\rag-correction-plug.exe status
.\.venv\Scripts\rag-correction-plug.exe query "Acetonitrile CH3CN 75-05-8 HPLC grade"
```

## Notes & Caveats
- Embeddings are `deterministic-cpu-hash` (not BGE-M3) on this rig; re-embed on Rig 2 with `scripts/index_chem_hybrid_rag.py --reembed-jsonl`.
- All **1,085/1,085** PDFs (`downloads` + `downloads_science`) are OCR'd (`0` failed). Only **813** chemical-focused specs are indexed into the Hybrid RAG (`spec-c1`: 477, `spec-t`: 162, `spec-g`: 138, `downloads_science`: 36); **272** `non_chemical`/hardware-only documents (e.g., PDPA/cyber policy, committee memos) remain in `ocr_outputs/` without polluting chemical queries.
- Automated checks across all 1,085 outputs (`0` empty parses, `0` PUA characters) plus visual spot-checks on 9 rendered PDF pages (`C110`, `C463`, `69-21`, `69-54`, `69-102`, `G479-69`, `dd69-27`, `69-07`, `PDPA_Policy`) verified accurate chemical names, formulas, CAS numbers, HTML tables, and numeric limits; minor OCR errors still appear occasionally on handwritten margin codes/years (e.g., handwritten `คว.54/69` -> `คส.54/69` or handwritten `2569` -> `25.๖๗`) and faint stamps.
- If the UI does not start: run `scripts/review_dataset.py` without `--ui`; if `Access is denied`, run outside a sandbox.
