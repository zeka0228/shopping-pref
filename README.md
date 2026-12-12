# shopping-pref

Measure which product-page wording makes AI shopping models pick a product, improve it with
fact-only rewrites, and check whether the gain transfers across models.
Design notes: `../크래프톤 해커톤 볼트/프로젝트 플랜/` (00–06).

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
python src\score_gemma.py                     # 10 queries x 8 rotations = 80 forward passes
python src\score_gemma.py --split train --rot 4   # quick score: 24 passes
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
python src\nano_server.py --reps 1     # 80 jobs (10 queries x 8 rotations)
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

## Record format

One JSONL line per call: model, quant/version, time, query_id, rotation, order, variant_id, and
either `probs`/`slot_probs` (local model) or `letter`/`choice_id`/`raw` (Nano, cloud).
