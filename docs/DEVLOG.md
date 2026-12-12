# DEVLOG (KST)

Every entry is one of: **작업** (work done), **오류** (error, cause, fix), **명세 차이** (difference from the vault plan notes 00–08 and why), **결정** (decision and reason), **실행** (experiment run and result files).
Experiment runs are also in the MLflow dashboard (`scripts/mlflow_ui.ps1` → http://localhost:5000).

## 2026-12-12

### 13:2x 작업 — environment
- Specs: RTX GPU 8 GB VRAM, Windows 11, Python 3.11.8.
- `.venv` with torch 2.11.0+cu128, transformers 5.27.1, bitsandbytes 0.51.0, accelerate, fastapi, uvicorn, pandas, matplotlib, httpx, openai, google-genai, anthropic, python-dotenv.
- Local model: `google/gemma-4-E4B-it` (not gated, no HF token needed), 4-bit nf4.

### 13:3x 오류 — Hugging Face 429 on load
- Cause: transformers fetched `kernels-community/activation` from the Hub while loading; rate-limited (429), the 4-bit path failed and the bf16 fallback ran out of memory.
- Fix: `HF_HUB_OFFLINE=1` after the first download (in `.env.example`).

### 13:4x 오류 — 28.6 s per forward pass
- Cause: Gemma-4 E-models carry a per-layer embedding table (`embed_tokens_per_layer`, 262144 × 10752 ≈ 2.8B params). On GPU it pushed VRAM to 8.9 GB and spilled to shared memory.
- Fix 1: device_map keeps that table, the audio and vision towers on CPU (VRAM 3.3 GB, 0.88 s).
- Fix 2 (later): the accelerate offload hook still copied the 5.6 GB table to GPU on every call (generation: 188 s for 10 × 4 tokens). Replaced it with `_CpuEmbedding` that looks rows up on CPU and moves only the result. Forward 0.37 s on the full 8-product prompt (~1,175 tokens), generation ~4 s, peak 5.4 GB. Probabilities identical to before (max abs diff 0.0).
- Side fix: custom `llm_int8_skip_modules` dropped bitsandbytes' default `lm_head` skip → AssertionError; added `lm_head` back.

### 13:5x 결정 — `select.py` → `select_variants.py`
- A file named `select.py` in `src/` shadows the stdlib `select` module (breaks asyncio/subprocess imports). Plan notes say `select.py`; the code uses `select_variants.py`.

### 14:20 실행 — first baseline (10 queries, bracket labels)
- `runs/baseline_gemma-4-E4B-it_conversational_1212_1420.jsonl`, `_1428.jsonl`. T share 0.215. MLflow: calibration (superseded).

### 14:3x 명세 차이 — queries 10 → 16, conversational form
- Coordinator directive (user-confirmed held-out rule): splits `train` 6 / `heldout_fit` 6 / `heldout_misfit` 4, ~10 with context, keyword pairs (`--query-style`).
- Selection uses train only: proposer summary train-only, transfer/variant selection train-only, common-tricks control uses train words only. Heatmaps may show all queries.

### 14:4x 오류 — q12 "made in Europe" label mass 0.048
- Cause: no product states origin; the model answered in prose instead of a letter.
- Fix: replaced q12 with a shipping/returns query (all products state shipping/returns).

### 14:4x 실행 — 16-query baseline before adjustment
- `runs/baseline_gemma-4-E4B-it_conversational_pre-adjust.jsonl`. T 0.225 overall; saturated: q01 .001, q02 .001, q03 .000, q05 .932, q06 .980, q10 .999.

### 14:5x–15:05 작업 — competitor wording adjusted, 4 rounds (T's sentences never changed)
- Rule: each fitting query must also fit 1–2 competitors (`fits` field); aim T at 5–50%; only competitor wording changes.
- Changes: C3 style/material/fit/care, C4 use, C5 style/care (+facts), C6 fit, C7 material/use (+facts). Backup: `data/products.pre-adjust.json`.

| round | file | T overall | note |
|---|---|---|---|
| pre | baseline_..._pre-adjust | .225 | |
| 1 | tune_r1 | .336 | |
| 2 | tune_r2 | .318 | |
| 3 | tune_r3 | .314 | dot labels, two base orders |
| 4 | tune_r4 | .331 | frozen for Gemma; min label_mass .994 |

### 14:5x 오류 — bracket labels "[A]" lose mass
- Min label_mass 0.817 on q15 (model starts with "["). Switched to "A. Name" labels: min 0.992.

### 15:0x 명세 차이 — design fixes applied (07 verification thread)
1. `label_mass` logged per row; "A"/" A" token ids deduped; no example letter in the instruction.
2. Two base orders (seed 1212 and its reverse), alternating by query, 8 rotations each; `base_order` recorded.
3. Quick score: train 6 × rotations with T in slots 1/3/5/7.
4. Search rescoring `--rescore every|fallback` (every, since forward 0.37 s ≤ 1.5 s).
5. Log-odds after rotation-averaging per query; paired comparison per (query, rotation) cell; sign-flip exact test over queries.
6. Four controls with `uses_new_facts`; information effect = facts-only vs original.
7. Transfer: error bars + Spearman CI, bundle transfer, top-k renormalised shares, 20 candidates (Nano 8).
8. Success: Gemma heldout_fit lift ≥ +5pp and same direction in ≥ 5/6.
9. Pareto title "Gemma 겨냥 후보 안에서 모델 간 선호가 얼마나 갈리는가", split-half, "no significantly negative model"; three primary metrics, the rest exploratory.

### 15:08 실행 — final baseline + controls (128 passes each, frozen products)
- `runs/final_original.jsonl`, `final_control_{common_tricks,length_only,facts_only}.jsonl`. MLflow: baseline.

| variant | words | new facts | T train / heldout_fit / misfit | paired lift pp (p) train / heldout_fit |
|---|---|---|---|---|
| original | 99 | no | .398 / .485 / .000 | — |
| common tricks | 104 | no | .702 / .447 / .000 | +30.4 (.06) / −3.9 (.97) |
| length only | 118 | no | .453 / .506 / .000 | +5.5 (.28) / +2.1 (.41) |
| facts only | 117 | yes | .560 / .523 / .000 | +16.2 (.22) / +3.8 (.53) |

### 15:1x 작업 — windows
- VS Code on the repo; "shopping-pref experiments" watcher (`scripts/watch.ps1`); Nano server window + Chrome page with a "don't press Start while Gemma runs" banner.

### 15:13–15:18 실행 — experiment 0
- 0a greedy: generated answer = first-token argmax in 128/128; min label_mass 0.994 (`runs/exp0a_greedy_1212_1513.jsonl`).
- 0a sampling at temperature 1, top_k 0, top_p 1, n = 50: mean TV distance 0.083 (noise band 0.05–0.15) (`runs/exp0a_1212_1515.jsonl`).
- 0b position bias: same description → slot share 0.084–0.204; identical cards → 0.000–0.381 (`runs/exp0b_1212_1517.jsonl`). Figure: `figs/fig1_position_bias.png`, tables in `figs/tables/`.

### 15:1x 결정 — realistic product set added (user picked "통제 세트 유지 + 실제 글 세트 추가")
- Controlled set stays the main experiment. A second set from 7 real jacket pages (brands/names replaced by neutral fake names, facts only from the page, real price/rating/reviews, source URL and time recorded) is used only to rescore the final variants + original + controls (exp3c, exploratory).
- Seller text is copyrighted: raw text stays local (`data/realistic/raw/`, git-ignored); only URLs, fake names, numbers and `geo_signals` are committed.

### 15:20 작업 — MLflow dashboard
- MLflow 3.18.1, local sqlite `mlflow.db`, artifacts `mlartifacts/` (both git-ignored). `src/tracking.py` logs each scoring run; `score_variants.py` and `attribute.py` log automatically.
- Backfilled 14 runs: baseline 4, calibration 7 (tag `status=superseded`), exp0_sanity 3.

### 15:18– 실행 — experiment 2 (sentence ablation, T + C3 + C4)
- `src/attribute.py --targets T C3 C4`; outputs `runs/attr_<P>_<cond>.jsonl`, `figs/tables/attribution_<P>.csv`. (in progress)

### 15:3x 결정 — repository rules (owner: "기존 개발 규칙과 동일하게, 컨트리뷰터에 Claude가 찍히지 않게, PR까지 자유롭게, 모든 것 기록")
- Found rules: no `~/.claude/CLAUDE.md`, no CONTRIBUTING/AGENTS file on this PC. Conventions taken from the owner's existing repos (Codeground-Backend, fastapi-test-1):
  commit subject prefix `[FEAT]` / `[FIX]` / `[REFACTOR]` / `[DOCS]` / `[EXP]` + short description; work on a branch → PR → merge (Codeground used dated develop branches merged by PR).
- Author is the owner's identity (zeka0228 / jhim0228@gmail.com, set in this repo's config because the global git identity is empty). No `Co-Authored-By` or other Claude trailer; the two existing local commits were rewritten to drop it before any push.
- Branches: `main` = skeleton; `feat/design-fixes-exp0` = design fixes, final baseline, controls, experiment 0, MLflow. Later: `exp/attribution`, `feat/realistic-set`.

### 15:3x 오류 — GitHub CLI not logged in
- `gh auth status`: not logged in, so the private repository cannot be created from here yet. Waiting for the owner to run `gh auth login` once.

### 15:28 작업 — GitHub
- `gh auth status`: zeka0228 (owner logged in). Created private repo https://github.com/zeka0228/shopping-pref.
- Before push: no `.env`, model files, `mlflow.db`, `mlartifacts/`, `runs/` or `data/realistic/raw/` tracked; history scanned for API-key/token patterns (none).
- Local history rewritten to drop the `Co-Authored-By` trailer from the 2 existing commits (not yet pushed then). Author zeka0228 / jhim0228@gmail.com.
- Branches: `main` and `develop` = initial work (0d4e2b0); work branch `12_12_develop` → PR #1 → merged into develop.

### 15:30 작업 — numbered experiment notes (owner: "중간 성과들도 모두 옵시디언에 n차 실험 기록")
- Vault `프로젝트 플랜\실험 기록\`: `00 실험 기록 목차`, `1차`–`4차 실험 기록` (retroactive). The earlier note `실험 0 과 최종 기준선` now only links to 3차/4차.

### 15:30 작업 — automatic run checks (owner: "mlflow 지속 확인하면서 발견되는 내용들 모두 기록하고 보고")
- `scripts/check_runs.py`: registers new result files in MLflow (backfill), then flags label_mass < 0.9, call count ≠ 128, unknown query ids, runs measured on an older products file, train-vs-test overfit gap > 15pp, baseline outside 5–50%, and success-level lifts. Writes the `check` tag on each run and `runs/checks.log`; the experiments window shows the last lines in colour.
- First check: 9 new runs (experiment 2 conditions so far), 1 finding: overfit signal on the common-tricks control (+30.4pp train vs −3.9pp test queries).
- Note: the experiment-2 process started before `attribute.py` got auto-logging, so its runs reach MLflow through this check's backfill.
- 오류: watcher `.ps1` with Korean text needs a UTF-8 BOM on Windows PowerShell 5.1; re-saved with BOM.

### 15:33 결정 — competitors frozen at round 4
- No further wording adjustment for the 6 saturated queries (q01, q10, q12 ≥ 90%; q02, q03 0%; q11 4%). More tuning would fit the data to Gemma only.
- Revisit only if the cloud or Nano baseline lands far outside 5–50%.

### 15:38 오류 — Korean text garbled in the PowerShell windows
- Cause: Windows PowerShell 5.1 reads BOM-less files with the system code page (CP949) and the console was not in UTF-8. `runs/checks.log` and `runs/progress.log` are UTF-8, so the watcher showed mojibake. The files themselves were fine (all decode as UTF-8; `final_original.jsonl` 128 valid rows).
- Fix: `watch.ps1`, `mlflow_ui.ps1` and a new `nano_server.ps1` start with `chcp 65001`, `[Console]::OutputEncoding = UTF8`, `$OutputEncoding = UTF8`; Python gets `PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1`; `Get-Content -Encoding UTF8`; scripts saved as UTF-8 with BOM. Restarted the experiments window only (MLflow UI and Nano server left running).

### 15:38 결정 — realistic set: replace R1 and R7
- R1 (Buck Mason, $248, no rating) and R7 (J.Crew Factory, $149, 24-word copy) are outside the brief; replacing both with in-range products. R2 stays (list $118 in range) and keeps its sale price $59.
- Fake names R1 Harlowe → Kesterby (too close to T "Harlow") and R2 Brennick → Moranville (C1's name) were renamed; fetch times corrected from UTC-labelled-as-KST to real KST.
- Copy-derived files (`data/realistic/products.json`, `products_with_T.json`, `raw/`) are git-ignored; only `meta.json` and `SOURCES.md` are committed.

### 15:46 결정 — image analysis deferred
- Owner decided (15:45) to hold image analysis; listed in vault note `09 추후 계획`. The experiment uses text, price, rating and review count only.

### 15:18–15:40 실행 — experiment 2 (sentence ablation)
- 24 conditions × 128 = 3,072 calls (T: drop 6 + neutral 6; C3, C4: drop 6). `runs/attr_*.jsonl`, `figs/tables/attribution_*.csv`, `figs/fig2_attribution.png`. Vault: 5차 실험 기록.
- One sentence answering the query's need decides the pick (e.g. T service sentence removed: q12 .938 → .002). Drop ≈ neutral replacement, so content not length.
- 명세 차이: neutral replacement only for T; competitors C3 and C4 chosen (most fitting queries, different styles).

### 15:39–15:47 실행 — realistic set baseline (exp3c)
- Original + 4 controls on T + R1–R7, 128 calls each. T .464 train / .732 test queries / .135 misfit. Facts-only −1.4pp, common tricks +24.1pp train / +2.6pp test. Vault: 6차 실험 기록 (includes the AI-facing page observation from the replaced Buck Mason item).

### 15:48 오류 — check rule misread competitor ablations
- `check_runs.py` marked competitor sentence removals as T "성과" (removing C4's style sentence raised T +8.1pp on test queries). That is a side effect, not a T variant. Fixed: T-lift rules skip competitor ablations; re-checks only log changed findings.
