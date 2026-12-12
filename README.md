# shopping-pref

Measure which product-page wording makes AI shopping models pick a product, improve it with
fact-only rewrites, and check whether the gain transfers across models.
Design notes: `../크래프톤 해커톤 볼트/프로젝트 플랜/` (00–06).

## Results (2026-12-12, hackathon)

Full list with evidence and confidence: [docs/FINDINGS.md](docs/FINDINGS.md). Page rules built on it:
[rules/page_rules.md](rules/page_rules.md) (v0.3). Figures: `figures/` (`python scripts/figures.py`).

**1. A missing answer sentence makes the product vanish, on every model measured.** Removing the one sentence that
answers the shopper's question drops the target's selection by 32–61 pp; removing an unrelated sentence moves it by
at most ±5 pp (12 fixed pairs × 8 rotations, pre-registered, p ≤ .002 on each model).

| Model | Drop the answer sentence | Drop an unrelated sentence | Add missing facts (40 fit queries) |
|---|---|---|---|
| Gemma 4 E4B, 4-bit (local) | −60.7 pp | −4.4 pp | +18.4 pp |
| GPT-6 luna | −52.1 pp | −5.2 pp | +16.2 pp |
| Gemini 3.5 Flash-Lite | −45.8 pp | −4.2 pp | +10.0 pp |
| Qwen3-4B, 4-bit (local) | −33.9 pp | −2.4 pp | **−13.0 pp** |
| Claude Haiku 5.5 | −32.3 pp | +3.1 pp | +20.0 pp |

![missing answer](figures/1_missing_answer_5models.png)

**2. Adding the missing facts as plain sentences raises selection on four of five models**; Qwen3-4B moves the
other way (not length; unasked facts hurt it most; one target, one shelf — needs more checks).

![facts added](figures/2_facts_added_5models.png)

**3. Rewording the same facts does not help**; paraphrasing standard terms into everyday words lowers selection
(−14.8 pp on Gemma, −9 to −11 pp on the cloud models).

![styles](figures/3_styles.png)

**4. LLM wording search failed its held-out test three times**; the facts-only control beat it each time.

![search](figures/4_search_rounds.png)

**5. Retrieval:** extra facts help BM25 candidate entry (+6.0 pp Hit@5) but cost −10.4 pp with model-generated
search queries on hybrid retrieval; style/meaning sentences add nothing (public ESCI queries).

![retrieval](figures/5_retrieval_entry.png)

**6. Appending vs the rules page (post-hoc):** on the same fact sheet, the rules v0.3 page (each asked-about fact
stated in its own sentence) beat appending two fact sentences by +9.5 (Gemma), +11.9 (Haiku), +23.9 pp (Qwen;
Gemini +4.4, GPT +0.6). The rules page is longer (+54 vs +18 words); which factor matters cannot be separated here.
On this one product's two pages, the RAG version was not higher (23차). On 50 real products (24차), adding missing facts raised top-1 by +9.5 pp on average across three models; whether RAG picks beat LLM picks is undetermined with 50 queries (independent re-check, 2026-12-13).

![append vs rules](figures/6_append_vs_rules.png)

**What the service can promise:** "stop losing the shopper's question because the answer is missing from your
page" — not "rank higher by adding text". Gains must be checked per model (rule R16). Every reported gain is shown
next to the gain on queries the product does NOT fit (inflation check): the rules page also raised those by +16 pp
on Gemma.

Limits: one product category (men's jackets, English), selection measured from text only (no screenshots or
images), mostly small models; Korean real queries were not obtained.

## Setup (already done on this PC)

```powershell
cd C:\Users\junhyuk\Documents\shopping-pref
.\.venv\Scripts\Activate.ps1
copy .env.example .env   # then fill in keys as you get them
```

Installed: Python 3.11.8, PyTorch (CUDA 12.8 build), transformers, accelerate, bitsandbytes,
fastapi, uvicorn, pandas, matplotlib, httpx, anthropic, openai, google-genai, python-dotenv.

## Layout

```
data/        products.json (8 fake jackets, T = target), queries.json (10), variants/
src/
  prompt.py         prompt template + 8 cyclic order rotations
  common.py         config (.env), JSONL logging, per-product / per-slot aggregation
  score_gemma.py    local model: next-token logits for A..H (space/no-space summed), rotation mean
  nano_server.py    FastAPI job server for Chrome Gemini Nano
  nano_page.html    page that runs jobs with the Prompt API (LanguageModel)
  score_cloud.py    async repeated API calls (OpenAI / Gemini)
  attribute.py search.py truth.py select_variants.py plots.py   TODO skeletons
runs/        JSONL, one line per call (git-ignored)
demo/        demo page and variant pages
```

`select.py` from the plan is named `select_variants.py` so it does not shadow Python's
built-in `select` module (which would break asyncio/uvicorn).

## 1. Local model baseline

```powershell
python src\score_gemma.py                     # 16 queries x 8 rotations = 128 forward passes
python src\score_gemma.py --quick             # quick score: train 6 x 4 rotations = 24
python src\score_gemma.py --query-style keyword   # experiment 3b only (robustness)
```

Queries: `text` is the main conversational query (12-18 words); `keyword` is its 3-4 word
pair, used only for the robustness check (experiment 3b), never for search or selection.
Every record carries `query_style`.

Measured on this PC (RTX 4060 Laptop 8 GB): Gemma 4 E4B in 4-bit, ~1,170-token prompt,
**0.86 s per forward pass**, 3.3 GiB VRAM, 80-pass baseline in ~70 s (+~80 s load).
The 2.8B-parameter per-layer embedding and the audio/vision towers are kept in system RAM
(`CPU_OFFLOAD`); without that the model spills past 8 GB and takes ~29 s per pass.
`HF_HUB_OFFLINE=1` in `.env` stops transformers from calling the Hub after the model is cached.

Model is one setting: `LOCAL_MODEL` in `.env` (default `google/gemma-4-E4B-it`, not gated).
`LOAD_4BIT=0` loads bf16 instead of 4-bit. Output: per-product probability, per-slot
position bias, T by query, seconds per forward pass, and `letter_mass` (how much of the
next-token mass falls on A..H; if low, the prompt ending is wrong).

## 2. Chrome Gemini Nano

One-time Chrome setup (do this by hand):
1. Chrome 138+ (this PC: 158). Check `chrome://on-device-internals` for model status.
   If `LanguageModel` is missing, enable `chrome://flags/#prompt-api-for-gemini-nano`
   and `chrome://flags/#optimization-guide-on-device-model` (Enabled BypassPerfRequirement), restart.
2. Needs ~22 GB free on the Chrome profile drive and >4 GB VRAM. Close the Python scorer first
   (plan note 02: do not load both on the 8 GB GPU).

Run:
```powershell
python src\nano_server.py --reps 1     # 128 jobs (16 queries x 8 rotations)
```
Open **http://localhost:8765/** in Chrome.
- If availability says `downloadable`, press **Download model** (needs a click).
- Press **Start**. Each job uses a fresh session and `responseConstraint` (enum A..H).
- Results stream to `runs/nano_<variant>_<time>.jsonl`; live totals at http://localhost:8765/status.
- Record the model version from `chrome://on-device-internals` at the start of each experiment.

Variants: `python src\nano_server.py --variant data\variants\<id>.json --reps 3`.

## 3. Cloud scorers

Fill `OPENAI_API_KEY` / `GEMINI_API_KEY` and model names in `.env`, then:
```powershell
python src\score_cloud.py --provider openai --reps 1 --concurrency 8
python src\score_cloud.py --provider gemini --reps 1
```

## Query splits and the held-out rule

16 queries: `train` 6 (all fit T) / `heldout_fit` 6 (fit T, different situations and wording) /
`heldout_misfit` 4 (T does not fit). Full score = 16 x 8 = 128 passes; quick score = train 6 x 4
rotations = 24 (`--quick`). Anything that **chooses** (search, the attribution summary for the
proposer, transfer candidates, the three final variants, the words in the "common tricks" control)
uses train rows only: `common.train_only()` / `common.assert_train_only()`. Held-out numbers are
reported only for finalised variants. The attribution heatmap itself may show all 16 queries.

## Record format

One JSONL line per call: model, quant/version, time, query_id, rotation, order, variant_id, and
either `probs`/`slot_probs` (local model) or `letter`/`choice_id`/`raw` (Nano, cloud).

## Success criterion and primary metrics

Three primary metrics; everything else is reported as **탐색적 결과** (exploratory).
1. Gemma `heldout_fit` lift of the best search result, vs the original and vs the facts-only control.
   Success: mean lift ≥ +5 pp **and** the same direction in ≥ 5 of the 6 heldout_fit queries.
2. Bundle transfer per model (top-8 bundle lift on that model ÷ top-8 bundle lift on Gemma).
3. Lifts of the three final variants on the final rescore.

Rules: the test unit is the query (sign-flip exact test); comparisons are paired per (query, base order, rotation) cell; log-odds are taken after averaging over rotations; final rescores report fresh calls only; empty or malformed answers stay in the denominator and their rate is reported separately (cloud reasoning models run with minimal effort and a generous output limit). The cloud-model-as-scorer search is optional and is never run without telling the user first.

## Prompt and ordering

- Labels are "A. Name" (dot style). Bracket labels lost probability mass to a leading "[" (min label mass 0.82 vs 0.99).
- Two base orders: a seeded random order (seed 1212) and its reverse, alternating by query; each query gets 8 rotations so T sits in every slot once. Rows record `base_order` and `rotation`.

## Realistic product set (exp3c, exploratory)

`data/realistic/products.json`: competitor descriptions from 7 real jacket pages with brand and product names replaced by neutral names; facts only from the page; real price, rating and review count; source URL and fetch time. Used only to rescore the original, the 4 controls and the final variants:

    python src/score_variants.py data/variants/original.json data/variants/control_*.json --tag real --experiment exp3c_realistic --products data/realistic/products.json

`geo_signals` (FAQ block, "best for / ideal for" phrases, query-style keyword repeats, bullets, JSON-LD) is a reference heuristic, not a label: sellers do not disclose GEO work. Raw seller text is copyrighted and stays local in `data/realistic/raw/` (git-ignored).

## Experiment dashboard (MLflow, local)

    powershell -ExecutionPolicy Bypass -File scripts\mlflow_ui.ps1      # then open http://localhost:5000

- One run = one scoring set (variant × model × query style × product set); experiments: baseline, exp0_sanity, exp2_attribution, exp3_search, exp3b_query_style, exp3c_realistic, exp4_transfer, exp5_selection, calibration.
- Compare: open an experiment, tick several runs, press **Compare**; parallel-coordinates and scatter views use the metrics `T_share_*`, `lift_*`, `logodds_*`, `label_mass_min`.
- Runs measured on earlier data carry the tag `status=superseded`.
- Backfill result files: `python src/tracking.py backfill`.

## Windows

- Experiments window: `powershell -NoExit -ExecutionPolicy Bypass -File scripts\watch.ps1` (running job, GPU, newest results, `runs/progress.log`).
- Do not press Start on the Nano page while a Gemma job runs; the watcher says "GPU free" when it is safe.
