# 빠진 사실 진단 데모 (missing-fact diagnosis)

AI shopping models stop picking a product when the fact a shopper asks about is missing from the page
(answer sentence removed: Gemma −61, Gemini −46, Qwen −34, Haiku −32 pp; docs/FINDINGS.md F3). Wording polish failed
(F5, F8). This demo turns that into a seller tool:

1. Product page in → retrieve real shopper queries (RAG index) → **questions shoppers will ask** (weights = query counts).
2. Rules v0.3 (`rules/page_rules.md`) diagnose which asked facts the page lacks → **seller checklist** (yes / no / don't know), largest demand first.
3. Answers become the fact sheet → **one plain sentence per fact**, standard terms, nothing outside the sheet;
   checks: originals kept verbatim, fact judge, no copied query text, length cap (R8).
4. **Before / after on several models** (Haiku 5.5, Gemini 3.5 Flash-Lite) on the 8-jacket shelf, held-out fit queries ×
   4 rotations, paired; R16 verdict (one model falls ≥ 5 pp → warning, several → revert).

0. (optional) **Read the page from a link or a PDF** (`demo/extract.py`): visible text, JSON-LD Product data and spec
   tables → product name, the description **as written** (every sentence must be found in the source, otherwise dropped),
   and a fact sheet from structured data (editable on screen). Text-less PDFs go to the model as a document.
   Images are counted, not read: image facts (R15) are later work. Script-rendered or blocked pages → paste the text.

Image facts (R15) are not in the demo.

### Scenario (user, 2026-12-13 02:43 KST)
- **Service scenario (steps 1–4):** upload → *risk* = "M of N shopper questions have no answer on the page" and
  "share of real query demand with no answer (estimate)" (question weights; partly = half). Basis: when the answering
  sentence was removed, selection fell from 44–71% to 3–13% on average (12 fixed pairs, five models). Not a calibrated
  probability; the screen says so. Checklist answer "don't know" shows a warning: until supplied, that attribute may
  be invisible to AI recommendations. After the sentences, the same risk is measured on the new page.
- **Demo only (step 5):** a real model picks one of 8 jackets (the product in T's slot) before / after, 4 rotations.
  Sample T: held-out fit queries plus misfit queries side by side (inflation check). Imported products: their own
  retrieved ESCI queries that were held out from the question list (rank-parity split of the top 60).
- **Index:** ESCI only by default (production rule; `DEMO_INDEX=all` adds VACOS for research runs).
- **Demo inputs:** `demo/samples/corrie_spec_sheet.pdf` (fictional brand and product written for the demo; .html is
  its source) and one real wholesale product page read live by link (its text is never committed).

## Run (PC, no GPU)

```powershell
# from a separate worktree so the experiment checkout never changes branch
cd C:\Users\junhyuk\Documents
git -C shopping-pref fetch origin 12_12_service_demo
git -C shopping-pref worktree add ..\shopping-pref-demo 12_12_service_demo
cd shopping-pref-demo
$env:DEMO_DATA_ROOT = "C:\Users\junhyuk\Documents\shopping-pref"   # .env keys, RAG index, runs/cost_extra.jsonl
..\shopping-pref\.venv\Scripts\python.exe demo\app.py                # http://localhost:8800
```

- `DEMO_MOCK=1` → canned outputs, no keys and no index (screen test anywhere).
- Query encoder BGE-M3 runs on CPU (first request waits for it to load). Without the index the demo falls back to
  word overlap over the 100 ESCI queries in `data/public_queries.jsonl` and says so on screen.
- Settings: `DEMO_MODELS` (default `haiku,gemini`), `DEMO_MEASURE_N` (12 queries), `DEMO_K` (30), `DEMO_CAP_USD`
  (3 per provider, demo measure spend guard), `DEMO_PORT` (8800).
- Every model call is logged with its cost in `runs/cost_extra.jsonl` as `demo …`.
- "저장된 시연 다시 보기" replays a stored session with no API calls (backup for the talk).

## Storage (user decision 2026-12-12 22:49 KST: local demo, production as design only)

| | Demo (built) | Production (design) |
|---|---|---|
| Seller page text, images | `demo/storage/demo.db` on this PC (git-ignored) | S3, per-seller prefix, KMS, retention limit; never used for other sellers or training |
| Checklist answers, sentences, results | same SQLite | Postgres; each answer keeps who / when (audit trail for "no invented facts") |
| Query index | `data/external/rag` (ESCI train + VACOS, BGE-M3 vectors, numpy) | snapshots in S3, search in pgvector (later OpenSearch hybrid); category question lists cached |
| Model calls | direct API calls, keys in `.env` | queue (SQS) + workers, per-seller spend cap, keys in Secrets Manager |
| Licences | VACOS is CC BY-NC-SA (research demo only) | VACOS removed; ESCI (Apache-2.0) + consented own search logs; Korean queries still missing (F20) |

Diagram for the talk: `docs/figs/service_architecture.png` (.svg). `demo/store.py` is the only storage code (`Store` interface, `LocalStore` = SQLite), so a production store replaces one file.

## Limits shown on screen
One English men's jacket shelf; selection = which of 8 products a model picks; not sales, not web-wide discovery.
The shelf check is set up for the sample product (fake T). Numbers from cloud models vary run to run.
