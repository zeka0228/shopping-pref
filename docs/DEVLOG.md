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
- Author is the owner's identity (zeka0228, set in this repo's config because the global git identity is empty). No `Co-Authored-By` or other Claude trailer; the two existing local commits were rewritten to drop it before any push.
- Branches: `main` = skeleton; `feat/design-fixes-exp0` = design fixes, final baseline, controls, experiment 0, MLflow. Later: `exp/attribution`, `feat/realistic-set`.

### 15:3x 오류 — GitHub CLI not logged in
- `gh auth status`: not logged in, so the private repository cannot be created from here yet. Waiting for the owner to run `gh auth login` once.

### 15:28 작업 — GitHub
- `gh auth status`: zeka0228 (owner logged in). Created private repo https://github.com/zeka0228/shopping-pref.
- Before push: no `.env`, model files, `mlflow.db`, `mlartifacts/`, `runs/` or `data/realistic/raw/` tracked; history scanned for API-key/token patterns (none).
- Local history rewritten to drop the `Co-Authored-By` trailer from the 2 existing commits (not yet pushed then). Author zeka0228.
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

### 16:04–16:08 실행 — Gemini Nano baseline (7차)
- 128/128 answers, 0 empty or malformed. Nano T .479 train / .542 test queries / .031 misfit vs Gemma .398 / .485 / .000. Per-query Spearman .72.
- Spec difference: the page recorded `params: null` and an empty session, so Nano's default topK/temperature are unknown; the "Gemma under Nano sampling" column equals raw Gemma. To fix on the next Nano run.

### 16:06–16:13 오류 — search judge too strict, then proposer invented uses (experiment 3)
- First search run (s1): 0/8 candidates passed. The judge rejected style adjectives and plain uses already in the original ("errands"). Re-wrote the judge prompt: facts table and original description count as supported; style adjectives are not claims; new performance claims, new activities, durability words and "waterproof" are rejected. Re-judging the same 8 gave 1/8; the rest invented uses (weekend trips, cycling) or durability ("rugged", "sturdy").
- Proposer prompt now lists allowed uses and banned claim types, and each generation receives the claims rejected in the previous one. The aborted run's log is in runs/aborted/. Cost of the aborted part: about $0.06.
- Spec difference: candidates may add up to two extra sentences (features/origin/weight/colors), as control_facts_only does; the six typed sentences stay in order. Length cap 120 words.
- Spec difference: the search waits for Nano to finish before loading Gemma (GPU shared), and runs generation 1 proposals and fact check before loading the model.

### 16:12 명세 차이 — search score clipped (run s1 → s2)
- Run s1 generation 1: the best candidate by mean train log-odds (−0.13 vs original −2.13) had a −2.7pp train lift. The gain came from q02/q03, where T sits near 0 (.002, .0001): moving them to ~.01 adds several log-odds while the share hardly moves. Log-odds rewarded the saturated tails instead of the shares the success criterion measures.
- Change: search score = mean logit of the rotation-averaged share clipped to [.02, .98] (`--clip 0.02`). Run s1 stopped after generation 1 (logs in runs/aborted/), restarted as s2. LLM cost of s1: $0.08.

### 16:12–16:33 실행 — search s2 and final test (8차)
- 8 generations, 59 candidates, pass rates 7/8 5/8 6/8 8/8 8/8 8/8 7/8 1/2. Best s2_g5_c6: train +27.5pp (p .03), test queries −0.7pp (p .97), same direction 2/6. Facts-only control on the same run: +16.2 / +3.8. Success criterion not met; overfit, flagged by check_runs.
- Issue: generation 8 proposer returned 2 candidates instead of 8.
- Cost: 16 LLM calls, 46,372 in + 22,491 out tokens, $0.32. Cumulative estimate in runs/cost_total.json, shown in the experiments window.
- Decision (coordinator, 16:20): report cost every time the cumulative total passes another $10, do not stop at $10.
- Decision (owner, 16:31): add experiment 7, a real-product case: 8 real products, optimise the least-picked product that fits the queries, facts from its own page only. Runs after experiment 3 and 3b.

### 16:34–16:38 실행 — query style comparison (9차, exp3b)
- Keyword queries vs conversational, original and facts-only, 128 calls each. Per-query Spearman .96 (original). T higher with keywords (test queries .485 → .620). Facts-only effect same direction (+24.2 / +4.4 vs +16.2 / +3.8).

### 16:35–16:45 준비 — search v2 and experiment 7 (not run)
- data/queries_v2.json: 16 old queries (q07–q12 relabelled heldout_seen) + 6 new train (v01–v06) + 6 new test queries (h01–h06), fixed before any variant is scored on them.
- search.py options: --queries, --lam (penalty on per-query log-odds losses), --max-drop (reject if any train query drops > x), --preserve (truth rule: none of 19 attribute phrases of the original may disappear; the 8차 best would have failed on "office commutes"). score_variants.py: --queries and per-split same-direction counts.
- Waiting for the owner's go before running v2 (coordinator 16:35).
- Experiment 7: section added to vault note 08; collecting one more real product (R8).

### 16:41 실행 시작 — search v2a (owner picked "개선판 탐색을 한 번 더", 16:39)
- Spec differences vs experiment 3: train 12 queries (q01–q06 + v01–v06); score = clipped mean log-odds − 1 × mean per-query log-odds loss vs original; reject if any train query drops > 5pp; --preserve keeps 19 attribute phrases of the original. Judged on new test queries h01–h06; q07–q12 are now "heldout_seen" (seen after 8차, reported for reference only).
- Fix: proposer count checked, asks again for missing candidates (s2 generation 8 returned 2/8).
- MLflow experiment exp3_search_v2.

### 16:51 명세 차이 — v2a stopped after 3 generations, restarted as v2b
- v2a: every scored candidate (16 of 16) was rejected by --max-drop 0.05, so the best stayed the original for 3 generations. With 12 train queries and 4 quick rotations, at least one query moved down more than 5pp for every candidate (the best quick lifts were +12 to +20pp overall). The hard rule blocked the search.
- v2b: no hard drop rule; the penalty alone keeps lifts even (--lam 2: score = clipped mean log-odds − 2 × mean per-query log-odds loss vs original). The proposer now sees each parent's per-question change vs original (train questions only) and is asked to raise weak questions without lowering any. Candidate files now keep per-query lifts.
- v2a logs in runs/aborted/. LLM cost of v2a: $0.13.

### 17:17–17:22 실행 — v2 judgement on new test queries (10차)
- 28 queries × 8 rotations for original, facts-only, v1 best (s2_g5_c6), v2 best (v2b_g2_c0).
- New test queries h01–h06: facts-only +4.5pp (p .03, 6/6); v1 best +7.7pp (p .09, 5/6); v2 best −6.7pp (p .03, 0/6). v2 fails the success criterion. v1 passes it numerically on the new set but failed on its own test set (−0.7pp); reported as a post-hoc check only.
- v2 best traded broad queries for the train queries that ask about the facts it added (v01 +76, v02 +78, v05 +55; q01 −19, q05 −15). The λ=2 penalty did not stop it. On the 12 train queries it is below facts-only (+21.6 vs +26.1).
- Error fixed earlier: v2 first start failed with KeyError in train_summary (attribution has q01–q06 only).

### 17:24–17:28 오류 — bf16 device map (quantization check)
- First bf16 run: accelerate's infer_auto_device_map put the whole language model on CPU (it counted the 5.6 GB per-layer embedding against the GPU budget) and the forward failed with a cuda/cpu device mismatch in an embedding. Fixed: start from the nf4 leaf map (per-layer embedding, audio and vision towers on CPU), then move whole decoder layers, last first, to CPU until the GPU part fits 5.5 GiB. Result: decoder layers 16–41 on CPU, 5.37 GiB of bf16 weights on GPU, 1.9 s per pass (nf4: 0.4 s).
- Setup recorded: nf4 = bitsandbytes 4-bit NF4, compute dtype bf16, lm_head and CPU modules not quantized. bf16 = no quantization, same CPU modules.

### 17:42 결과 — quantization check (11차)
- bf16 vs nf4 on 128 prompts × 3 variants: per-cell top-1 agreement 79.7% / 86.7% / 85.2% (below the 90% bar: warning), per-query T Spearman .95–.97, effect directions unchanged (v1 best overfit in both; facts-only small + in both). nf4 reads T about 4–6pp higher; bf16 slot bias favours later slots like Nano.
- Conclusion: nf4 is a fair proxy for ordering and effect direction, not for exact shares. Whether to switch the main model to bf16 is the owner's decision. Logged to MLflow exp_quant_check.

### 17:43–17:46 실행 — experiment 7 shelf baseline (12차)
- 8 real products × 28 queries × 8 rotations. Lowest share on fitting queries: R8 .072 (rain-relevant queries .002/.006 despite DWR on its page). Tentative client R8, to be confirmed after hand review of fit labels.
- Error: MLflow logging failed ('T' key) because metrics assume T. To fix with a target parameter.

### 17:47–18:02 실행 — search round 3 query set (13차, design note "10 탐색 보완 설계")
- 30 needs → 300 queries (Claude Sonnet 5.5, no product information shown), fit labels from facts tables.
- Difference from the design: the first (strict) labels left only 50 fit queries (170 with no product), short of 120. Relabelled with "the facts give a concrete stated reason" (price, rating and reviews included): 131 fit. Strict labels kept in data/queries_v3_pool_strict.json. A 30-query spot check (by Claude, not a person) found 5 clear errors, all omissions.
- Baseline: 131 fit + 30 random misfit queries × 8 rotations (1288 passes). 6 dropped for label_mass < 0.9.
- Split (seed 1213, judge-only needs 5, 15, 16, 23, 25, 26): train 24, dev 16, judge_fit 85, judge_misfit 12. Judge got all remaining fit queries (85, design target 80).
- Committed before any search run: this commit time is the pre-registration evidence.
- `sign_flip_p`: exact enumeration is 2^n; for n > 16 it now uses 20,000 seeded random flips.
- Spec additions (user 17:54–17:55): wording-only style versions S1–S5 (spec list, everyday words, situation narrative, benefit second person, short sentences), same facts, ±10% words, writer sees only the original text and facts table. Judge variants 5 → 6 (+style_S2); S1, S3, S4, S5 scored on the judge set right after. The same five styles for real R8 on the experiment 7 shelf (exploratory; texts local only).
- Reword length: first drafts all passed the fact check but missed the ±10% word window; from the second attempt the writer revises its previous draft for length only (not a full regeneration). Attempts are recorded.
- R8 fit labels hand-reviewed before scoring (q10, v04 changed to not fitting): data/exp7/r8_fit_fixed.json.

### 18:05–18:18 결과 — experiment 7: R8 wording-only styles (14차, exploratory)
- Five styles (S1 spec list … S5 short sentences), same facts, ±10% words, scored on the real 8-product shelf (28 queries × 8 rotations), paired with the 12차 baseline by (query, product order).
- R8 share on its 11 fitting queries: original .084, styles .084–.088 (all within ±0.4pp, p ≥ .54). Wording alone does not move R8. Style texts are seller-derived and kept local (data/exp7/local, git-ignored).

### 18:24–18:42 실행 — search round 3 (13차)
- Fact units (train 24 × 4 rotations): all nine positive, +1.8 to +7.5pp; fact-pick control = mild winter + phone pocket + four pockets (119 words).
- Search stopped after generation 2 by the pre-set patience rule (2 generations without beating the original's 8-rotation train score of 0). Note: the counter starts at the original, so generation 1 already counts as one stale generation.
- Only 4 candidates had 8-rotation train scores, so dev selection compared 4 (design said top 5). Dev pp2: v3_g2_c6 −8.1 (best), v3_g1_c2 −10.8, v3_g2_c7 −13.9, v3_g1_c6 −20.1. Search-3 best fixed as v3_g2_c6 before the judge run.
- Judge variants fixed: original, control_facts_only, control_fact_pick, v3_g2_c6, s2_g5_c6 (reference), style_S2; then style_S1, S3, S4, S5.

### 19:00–19:10 실행 — experiments 14–16 setup (plan note "11 후속 실험 실행안", user 18:53)
- ESCI (amazon-science/esci-data, Apache-2.0 confirmed via the GitHub API) downloaded to data/external/esci/ (git-ignored; products parquet 1.1 GB). Fields: query, query_id, product_id, product_locale, esci_label, small/large_version, split; products: title, description, bullet_point, brand, color. No price or images.
- Selection (scripts/esci_select.py, seed 1213): us locale; a garment word, no exclusion word (accessories, pets, novelty), and at least one wearable attribute word (added after a first pass picked "polo bags", "shirt collar protectors" and slogan shirts); ≥10 candidates, ≥2 Exact; near-duplicates (token Jaccard ≥ 0.6) dropped. 2,103 apparel queries pass; dev 20 (ESCI train), eval 80 (ESCI test). Target = random Exact product with a garment word in its title, no reuse. Committed before any variant exists.
- WildChat-1M: ODC-BY, not gated; Korean conversations read through the datasets-server filter API (no shard download). Raw text local only.
- VACOS_NLQ not used (CC BY-NC-SA 3.0). K-Fashion not used.
- Experiment 16 note: candidate-set median is 16 products per query.

### 19:10–19:20 실행 — experiment 15 variants, WildChat
- WildChat-1M Korean: 2,719 conversations scanned; 1 first turn matches clothing + purchase intent. Korean real-query claims are deferred (not enough data); no Korean query enters the experiments.
- Variant template tuned on the 20 dev products only. First pass: the fact check flagged style tags themselves (e.g. "sporty", "streetwear") as unsupported claims, 7/80 additions failed. Changed: the check treats style/mood descriptors as opinions unless they contradict the fields (still flags warmth, weather protection, fit and material claims), and A1 states facts directly. Second pass: 1/80 failed. First pass kept in data/external/exp15/v1/.
- Eval cost estimate before running: dev cost $0.68 for 20 products → about $2.7 for 80 products. Template fixed from here.

### 19:15 사전 등록 — experiment 15/16 judgement (before any eval scoring)
- Exploratory target: on eval, A2 or A3 beats A1 by ≥ +10pp Hit@5, also beats A4, and recommendation / C-I recommendation metrics (experiment 16) do not get worse.
- Query-level paired differences with 95% bootstrap intervals resampled by query group (garment type), 10,000 draws, seed 1213; comparisons A1−A0, A2−A1, A3−A1, A4−A1, A2−A4, A3−A4, reported separately for BM25, BGE-M3 and hybrid RRF. Unclear → "needs larger validation".
- Added rule: additions that failed the fact check (eval: 13 A2, 1 A4 over the word cap) stay as generated; the main analysis uses queries whose A1–A4 all passed, with all 80 queries as a sensitivity check. Original queries first, generated queries second.
- Eval variants: $2.76 (estimate $2.7). Mean added words: A1 113.4, A2 40.6, A3 40.1, A4 44.4.

### 19:19–19:29 VACOS_NLQ (user decision 19:19)
- The earlier "not used" decision is reversed by the user: used for non-commercial research only; neither the data nor anything derived from it is used at a commercial stage. Source: git.gesis.org/papenmaa/chiir21_naturallanguagequeries (v1), public, no login or terms click. License text: "available under a CC BY-NC-SA 3.0 licence". Cite Papenmeier et al., CHIIR 2021 (arXiv:2302.06355). Raw text local only.
- Pre-registered (before scoring): 60 random jacket texts (seed 1213, ids in data/vacos_ids.json); relaxed fit labels with the queries_v3 judge; label_mass < 0.9 dropped; fixed 13차 variants (facts-only, fact-pick, style_S2). Main comparison: facts-only vs original on fitting queries (mean lift, sign-flip p, share of queries down > 5pp, misfit lift). Interpretation limited to the direction of the +17.8pp seen on synthetic queries.
- Labels: fit 13, T only 2, misfit 19, no product 26 of 60 ($0.03).

### 19:11 / 19:33 결과 — search round 3 judgement (13차)
- Primary (v3_g2_c6 vs original, 85 judge_fit queries): +2.5pp, p .32, 24% of queries down > 5pp → fails all three criteria. Pre-registered conclusion: free search wobbles with the queries; only fact addition rises evenly.
- facts-only +17.8pp (p < .0001, 1% down), fact-pick +13.4pp; misfit +8.4 / +8.2 (over the +2pp overclaim flag). Expression share (search − fact-pick) −10.9pp [−15.6, −6.0].
- Wording-only styles (same facts): S1 +0.0, S2 −14.8, S3 −4.0, S4 −5.7, S5 +2.5 (Holm p .99, <.0001, .0024, <.0001, .018).

### 19:44 결과 — experiment 15, original queries, eval (15차)
- Main analysis (67 queries whose A1–A4 passed): Hit@5 A2−A1 / A3−A1 = −1.5 / 0.0 (BM25), +3.0 / 0.0 (BGE-M3), −1.5 / 0.0 (hybrid). None reaches the +10pp exploratory target → pre-registered reading: no added value from style/meaning wording beyond A1; switch to fact-omission and accessibility diagnosis. A1−A0 BM25 +6.0pp [2.2, 9.5]. All 80 queries: same picture.
- BGE-M3 ran on CPU (the GPU was busy with the 13차 judge); first embedding pass started before the eval variants were finished, so 320 texts were embedded in a second pass.

### 19:33–19:46 오류 — 13차 bf16 check loaded the wrong precision (run discarded)
- `judge_v3.py bf16` built `Bf16Scorer()` without `load_4bit=False`, so it loaded nf4 weights with the bf16 device map: decoder layers 16–41 went to CPU with 4-bit quantization. Its outputs were wrong (T share .16 vs .86 for the same prompt and token count in the stored nf4 baseline; mean |diff| .097 over 160 cells). The row's own "quant" field said nf4, which is how it was caught.
- Stopped at 160 passes (original only), file renamed runs/DISCARDED_judge_v3_bf16_nf4cpu_original.jsonl, not used anywhere. Fix: `Bf16Scorer(load_4bit=False)` plus `assert sc.quant == "bf16"` (same guard as quant_check.score). Rerun queued after the other GPU jobs (runs/gpu_queue2.sh).

### 19:54 결과 — VACOS re-check of 13차 (16차)
- Human-written jacket texts, fake-T shelf, fixed 13차 variants, nf4 × 8 rotations: facts-only vs original on 13 fitting queries +15.8pp (exact sign-flip p .029, 1/13 down > 5pp); fact-pick +13.6 (p .005); style_S2 −9.1 (p .035). Misfit (19): +6.7 / +8.0 / −4.3. Original fit share .336. Same direction and similar size as the synthetic judge set (+17.8 / +13.4 / −14.8). x1609 dropped (label mass < 0.9). MLflow exp_vacos_recheck. Non-commercial research data.

### 20:05 점검 — did the 13차 bf16 mix-up also affect 11차 (exp_quant_check)? No.
- 11차 used `quant_check.score`, which builds `Bf16Scorer(load_4bit=False)` and asserts `sc.quant == "bf16"`. In `LocalScorer.__init__` the quantization_config is added only when load_4bit is true, and `quant` becomes "nf4" only on that path, so a 4-bit layer could not be loaded. All 384 rows (bf16_original / bf16_control_facts_only / bf16_s2_g5_c6) carry quant "bf16"; the log shows the bf16 map (5.37 GiB on GPU, layers 16–41 on CPU in bf16). 11차 numbers stand.
- Correction to the 19:46 entry: I wrote that the discarded run's outputs were "wrong" from a .16 vs .86 cell. 11차 itself shows true bf16 vs nf4 cells differing by mean .117 (max .96), so a cell gap of that size does not prove broken output. The run is still discarded because its precision was mixed (4-bit layers on GPU, offloaded layers on CPU) and matches neither setting.
- Guard added: `LocalScorer._check_weights()` runs after every load and inspects the modules actually loaded. nf4 requires Linear4bit layers with none mapped to CPU/disk; bf16 requires no Linear4bit and bfloat16 decoder linears. Mismatch → RuntimeError before scoring. The result is printed as `[check] ...` in each log.

### 20:02 / 20:10 결과 — experiment 14 (Gemma, ESCI) and experiment 15 with generated queries
- Gemma query generation: 100 queries, mean 2.3 searches, token coverage .94, 0 tool errors, first query identical to the user query in 82/100.
- Experiment 15 on generated queries (67 passed): A2/A3−A1 within ±3pp on all methods (same conclusion). New: hybrid A1−A0 −10.4pp [−17.4, −3.6] (original queries: +1.5). Exploratory, cause not checked.
- Spec difference: runs/gpu_queue.sh was edited with sed while running; bash kept reading the old copy, so the Gemma VACOS query-generation step did not run. Will run it separately.
- MLflow: exp14_queries, exp15_retrieval.

### 20:16 결과 — 13차 bf16 check (160 cells, same cells as nf4)
- fact-pick lift bf16 +10.9 vs nf4 +11.5pp (both p < .0001), query lift sign agreement 83%; search3 best −0.1 vs +3.2pp (p .94 / .30), sign agreement 63%. Per-query T rank correlation .89–.94. nf4 puts the T share 6–9pp higher in absolute level. data/variants/v3/bf16_compare.json.

### 20:23–20:30 오류 — experiment 16 first run and Qwen loading
- Experiment 16 (recommendation): `max_new_tokens=24` was too short. Gemma wraps its JSON in a ```json fence with line breaks, so every reply was cut before the closing brace (3/3 parse errors). Stopped, 3 rows moved to runs/DISCARDED_recommendations_trunc24.jsonl, limit raised to 64, restarted 20:26.
- Qwen3-4B (experiment 14): transformers tried to fetch a Hub kernel (kernels-community/rotary) and failed under HF_HUB_OFFLINE. I did not download kernel code; instead set USE_HUB_KERNELS=NO (plain PyTorch rotary). A CPU load test passed. Qwen runs requeued after experiment 16 (runs/gpu_queue5.sh).
- Gemma VACOS query generation (60 texts): mean 2.7 searches, user-word coverage .28 (texts are long conversational descriptions; generated queries average 6.7 words), 0 tool errors.

### 20:45 사전 등록 — Qwen shelf re-check (before scoring)
- Qwen3-4B-Instruct-2507 nf4, fake-T shelf, 40 random judge_fit queries (seed 1213, same as the 13차 bf16 subset) × 4 QUICK rotations; fixed 13차 variants: original, facts-only, fact-pick, style S2, style S1. Main comparison: facts-only vs original — same direction and similar size as Gemma on the same cells? Letter reading checked first (median label_mass ≥ 0.9, else stop and report). src/qwen_shelf.py.

### 20:36–20:45 발견 목록과 규칙 초안 (user request 20:31)
- docs/FINDINGS.md (vault "12 발견 목록") F1–F20, rules/page_rules.md (vault "13 LLM 규칙") v0.1: English rule prompt + Korean notes + limits. Qwen and experiment 16 entries are marked "진행 중" and will be filled in.
- Rule check (src/apply_rules.py, Sonnet 5.5, $0.20): R8 and 4 random ESCI dev targets (seed 1213). All 5 passed the fact judge; added 5–7 sentences each; seller questions 5–11. Original sentences kept 1/1, 1/1, 9/9, 18/18 and 6/7 for R8 — the R8 "miss" is my own artefact: `truth.original_sentences` appends "." to sentences that already end with ".", so the R8 input had one ".." that the model corrected to "." (no wording change). Texts stay local.
- Note 09 got the "서비스 방향 연장선" section as dictated (coordinator 20:36).
- GPU queue rebuilt as one ordered script (runs/gpu_queue7.sh): R8 rules version on the real shelf → Qwen queries (ESCI, VACOS) → Qwen shelf → experiment 16 with Qwen. The two waiting queue scripts (5, 6) were stopped before they ran anything.

### 21:25 사전 등록 — RAG diagnosis check (exploratory, before running v0.2)
- User decision 21:14: diagnosis rules built with RAG; metric learning recorded as later work (note 09).
- Compare rules-only (v0.1, apply_rules outputs already made) vs rules + RAG (v0.2) on R8 and the same 4 ESCI dev products: overlap of the question list with the v0.1 attribute list, new attributes found, fact check pass, added sentences, seller questions, copied query text; R8 selection share on the real shelf (original vs v0.1 vs v0.2, 8 rotations, 28 queries; those queries are not in the index). Exploratory, no pass/fail threshold.
- Index: ESCI train us apparel queries minus dev/eval query ids and every query with a dev/eval target among its candidates, plus VACOS jacket texts minus the 60 used in 13차/16차. BGE-M3 CLS, numpy cosine, k = 30. Glossary: 14 attribute groups, surface forms counted in 115,329 ESCI us apparel bullet lists.
- Spec choice: the glossary is used only for spelling of a term the fact sheet already states (R14), because frequency ranks "waterproof" above "water-repellent", which are different facts.

### 21:27–21:45 제안서 실험 16 결과, 클라우드 검증 준비, 키 문제
- Experiment 16 (Gemma, ESCI eval 80 × A0–A4 × 2 settings = 800 generations, 0 parse errors, 0 "none" answers): A2/A3−A1 top-1 +3.0/+1.5pp (fixed candidates), 0 with retrieval; pre-registered +10pp target not met; C/I share 0–0.4% in every condition. A1−A0 fixed top-1 +6.0pp [0, 9.4]. 17차 note, MLflow exp16_recommend.
- Cloud check code (src/cloud_check.py): claude-haiku-5-5 ($0.10/$0.50, thinking disabled, from Anthropic's model table) and gemini-3.5-flash-lite ($0.30/$2.50 incl. thinking, thinking level minimal; checked on aistudio.google.com/docs/pricing 21:40 — newest Flash-Lite; gemini-2.5-flash-lite $0.10/$0.40 also listed). ~1,300 calls per model; estimate Haiku ~$0.2, Gemini ~$0.8.
- Blocked: ANTHROPIC_API_KEY now returns 401 invalid x-api-key (worked at 20:44; .env modified 21:22). GEMINI_API_KEY returns 402 prepayment credits depleted. OPENAI_API_KEY empty. Values not printed. Reported to the user. RAG v0.2 run and the cloud check wait for keys.

### 21:32 결과 — rules v0.1 on R8, real shelf (18차)
- Fit queries (11): R8 .084 → +1.6pp (p .24), 4 up / 3 down; non-fit +0.4pp. Larger than the wording-only styles (±0.4) but not significant. data/exp7/rules_R8_report.json.

### 21:45 사전 등록 — cloud check (19차; before any scoring call)
- Keys re-tested 21:41 after the user re-entered them: Anthropic, Gemini, OpenAI all OK (minimal calls; values not printed).
- Models: claude-haiku-5-5 ($0.10/$0.50, thinking disabled), gemini-3.5-flash-lite ($0.30/$2.50 incl. thinking, thinking level minimal), gpt-6-luna ($0.10/$0.50, reasoning_effort none; newest-generation cheapest model on developers.openai.com/api/docs/pricing). Generated letter, one call per cell, vendor-default temperature, unparsed answers stay in the denominator.
- (a) 12 pairs fixed in data/cloud_pairs.json (7 from 5차 + 5 from 13차 train/dev with Gemma T ≥ .3 and one answer sentence); original / drop answer / drop unrelated × 8 rotations. Main: is the drop-answer fall larger than the drop-unrelated fall? Gemma nf4 re-scored on the same cells.
- (b) 40 judge_fit (seed 1213) × 4 rotations + 12 judge_misfit × 4; original, facts-only, fact-pick, style S2. Main: facts-only vs original, direction and size. Per model, never pooled. 1,120 calls per model; estimate ~$0.75 in total.

### 21:50 결과 — Qwen shelf and cloud check (19차)
- Qwen3-4B nf4 (same 40 × 4 cells): facts-only −13.0pp (p .0005), fact-pick −21.9pp (p < .0001), S2 +4.4 (p .08), S1 +6.2 (p .035). Opposite to Gemma (+18.4 / +11.5 / −14.8). Letter reading fine (min label_mass .98); T's share moves to C3 and C6.
- Haiku 5.5: (a) drop answer −32.3pp vs drop unrelated +3.1 (diff p .001); (b) facts-only +20.0pp, fact-pick +12.5, S2 −10.6. Unparsed 3.5%.
- Gemini 3.5 Flash-Lite: (a) −45.8 vs −4.2 (p .001); (b) +10.0 (p .042), +1.9 (n.s.), −11.2. Unparsed 0.
- gpt-6-luna: stopped at 39 calls — the OpenAI organisation is limited to 50 requests per day / 10 per minute (429). No result; partial file renamed PARTIAL_… and unused. Reported.
- RAG v0.2 (5 products): all pass the fact check, no copied query text; question lists overlap the v0.1 attribute lists 36–72% (crude word-overlap match; "colour" vs "color" counts as new). R8 retrieved 29/30 VACOS texts.
- Queue mistake again: I edited runs/gpu_queue8.sh while it waited; stopped and relaunched it (nothing had run).

### 22:00 사전 등록 — Qwen diagnosis (exploratory; src/qwen_diag.py)
- Why does Qwen3-4B drop when facts are added? (1) the 12 fixed cloud pairs × 3 conditions × 8 rotations (missing-answer vanishing on Qwen — main); (2) 4차 length-only control on the same 40 × 4 cells (if it drops as much as facts-only → length aversion); (3) the 9 13차 fact units one at a time on the 24 v3 train queries × 4 rotations, split by "does this query ask for this fact" (Sonnet label, fixed in data/qwen_diag_asks.json at 21:59 before any Qwen unit score; $0.03); (4) table of queries where T falls > 5pp under facts-only and which product gains. ~1,400 Qwen passes (~20 min, over the 15-min guide). Queue: runs/gpu_queue9.sh (replaces queue8, which only waited; nothing ran).

### 22:10 결과 — experiment 16 on Qwen (17차)
- 800 rows, 0 parse errors. Fixed top-1 is .125 for A1–A4 (all diffs 0.0); retrieved A1−A0 −4.5 [−11.5, 3.2]. C/I ≤ 0.9%.
- Position bias: Qwen's top-1 is the first candidate in 77% of answers (Gemma 59%) and never the fifth slot in the fixed setting, where the target is inserted when retrieval missed it. Spec gap found after the fact: experiment 16 did not rotate candidate order (the shelf experiments rotate 8 ways), so position is confounded for both models. Recorded in 17차.

### 22:27 결과 — Qwen diagnosis (20차) and spend guard
- Pairs on Qwen: drop answer −33.9pp (p .0005) vs drop unrelated −2.4 (diff p .001). Length-only +4.4pp (p .012) → not length aversion. Single facts: not-asked −11.3pp (p < .001), asked −4.2pp (n.s.); only colors positive overall. Losses go to C6/C3 on "simple / no-hassle / gift / returns" queries (hypothesis: added features read as complexity).
- Rules: R8 and R16 raised to MUST; R1 kept MUST.
- Mistake: I ran `qwen_diag.py report` once before the last three units had finished (nan rows); reran after; only the second output is used.
- OpenAI still 429 at 22:30 (50 requests/day, free tier; the user's $20 spend limit does not raise it). One check call only, no retry loop. cloud_check.py now has a per-provider spend guard ($5 each, from runs/cost_extra.jsonl plus the running total), at most 5 retries with exponential backoff, and stops at once on daily-quota / credit errors.
- Spend so far (est.): Anthropic ~$7.10, Gemini ~$0.40, OpenAI ~$0.004; total ~$7.50.

### 22:40 사전 등록 — Qwen on the real R8 shelf (exploratory, 20차 follow-up)
- Qwen3-4B nf4 on the 7차 real shelf (28 queries × 8 rotations): R8 original vs rules v0.1 vs RAG v0.2 pages, each paired with Qwen's own original. Question: does Qwen's drop under added facts appear on another shelf and another target? `apply_rules.py score --qwen` / `report --qwen`. 672 passes.

### 22:45 결과·변경 — Gemma pairs, RAG R8, rules v0.3, note table fix
- Gemma nf4 on the 12 pairs: drop answer −60.7pp vs drop unrelated −4.4 (diff p .0005). All four models agree.
- RAG v0.2 page for R8 (Gemma shelf): fit +1.2pp (p .41), like v0.1 (+1.6).
- Rules v0.3 (user decision 22:32 — do not narrow rules to one model): R8 back to SHOULD and narrowed to facts the retrieved queries almost never ask about; R16 one-model fall = warning, several = revert; new R17 (core facts in body, rest in spec table / structured data; untested); R1 evidence wording made exact. F11 gets the Qwen limitation (one target, one shelf).
- Note table bug (reported by the user): the third table of 20차 had its header row in CP949 — I printed it from Python without PYTHONIOENCODING=utf-8 and appended it to a UTF-8 note. New scripts/check_notes.py checks encoding, cell counts, '<'/'>' in cells, a missing blank line before a table, indented tables and unbalanced ** / `; `--fix` repaired my notes (10–20차, 10, 12, 13, docs). Notes 00–07 not touched (03 has one paragraph-before-table spot). I run it after every note write from now on.

### 22:45 OpenAI tier raised (user topped up $6) — gpt-6-luna cloud check
- One check call: request limit now 5,000/min, 2M tokens/min. Running the 19차 pre-registered cloud check on gpt-6-luna (1,120 calls, same jobs, reasoning_effort none, conc 8). Spend guard $5; estimate ~$0.15. The earlier 39-call partial file stays unused.
- 22:50 result: gpt-6-luna 1,120 calls, 0 unparsed, 0 errors, $0.129. (a) drop answer −52.1pp vs drop unrelated −5.2 (diff p .002); (b) facts-only +16.2pp (p .0001), fact-pick +2.5 (n.s.), S2 −8.8 (p .023); misfit facts-only 0.0. Same direction as Gemma/Haiku/Gemini. 19차, F3, F11, R1 updated.
### 22:45–23:20 서비스 데모 (branch 12_12_service_demo; user request 22:44, architecture decision 22:49)
- User chose: local demo + production architecture as design only (decision card A). Coordinator addition: storage behind one interface → `demo/store.py` (`Store`, `LocalStore` SQLite in git-ignored `demo/storage/`).
- `demo/`: FastAPI (`app.py`) + one page (`static/`), pipeline in `pipeline.py`: RAG questions → rules v0.3 diagnosis + seller checklist → sentences from answers + checks → before/after on Haiku and Gemini Flash-Lite. No GPU (BGE-M3 on CPU, cloud models). `src/` untouched: imported only (`rag_diagnose.Retriever` with its module `INDEX` pointed at `DEMO_DATA_ROOT`, `cloud_check.call`, `prompt.iter_jobs`, `common.sign_flip_p`).
- Spec choices (mine): (1) the published page text is put into FACT_SHEET as `page_text_as_published`, and checklist answers as `seller_answers`; "don't know" is not a fact. (2) The rule output schema gains `question_ko` and `needs_value` for the checklist (demo format note appended to the v0.3 prompt; rule text unchanged). (3) Fact judge is a new short Sonnet prompt, not `truth.check` (its rule checks are T-specific and ban the word "waterproof", which a true "not waterproof" sentence needs). (4) Failing sentences are dropped; if the model's page_after misses an original or keeps a failing sentence, the page is rebuilt as original + passing sentences appended. (5) Shelf check: 12 judge_fit queries from queries_v3 (seed 1214, not 1213, so it is not the 19차 subset) × 4 quick rotations, T's slot; a model "falls" at ≤ −5pp (R16 threshold my choice). (6) Sample product = fake T; "answer as the seller" uses only T's fact sheet from data/products.json (copied unchanged to demo/samples/T.json).
- Tested in mock mode only so far (no keys or index in the cloud container): all five steps and the replay through the browser (headless Chrome), no console errors. Real-key run on the PC still to do.

### 23:20 결과 — demo run on the PC with real keys (worktree shopping-pref-demo, CPU, DEMO_DATA_ROOT = main checkout)
- All steps HTTP 200, no traceback, no code change needed. Index = RAG (30 retrieved: 29 VACOS, 1 ESCI → VACOS is non-commercial; say so in the talk). 19 attributes (water resistance 15, colour 14, …); 12 checklist questions.
- Sentences (4, all pass the fact judge, placed by the model): pockets, zipper/collar/cuffs, colours, weight. Originals 6/6, 99 → 137 words, cap +59 kept, copied query text 0.
- Shelf check (12 held-out fit queries × 4 rotations, paired): Haiku .312 → .646 (+33.3pp, p .0039, 9 up / 0 down), Gemini .125 → .333 (+20.8pp, p .031, 6 up / 0 down). Verdict keep. One run, cloud answers vary run to run.
- Issue: the demo-only "answer as the seller" said "yes" to the insulation question while quoting the material line (T's sheet says nothing about insulation). generate did not turn it into a sentence (insulation stayed in the remaining checklist), but the screen showed a wrong "yes". Fixed the auto-answer prompt (yes only when the sheet states exactly that property); not re-run yet. Also seen: remaining_checklist can hold an attribute that was not in the first checklist ("Comfort"); left as is (not shown on screen).
- Demo spend so far ~$0.19 (runs/cost_extra.jsonl lines "demo …").
- Production architecture diagram for the talk: docs/figs/service_architecture.png/.svg.

### 23:30 사전 등록 — 31차 추론 단서 실험 (branch 12_12_cue_check; src/cue_check.py, data/cue_pairs.json)
- Why (user, 22:50–22:54): "missing fact → not chosen" alone is close to obvious. The open question is whether models *connect* other facts on the page to what the query asks, or only react to the stated answer. User asked for flagship models, not the cheap ones. Numbering agreed with the experiment thread: this thread uses 31차+.
- Design: the 12 fixed 19차 pairs × {original, drop_answer, drop_unrelated} (replicates 19차 on new models) + 9 of them × {cue, neutral} × 8 rotations = 432 calls per model. cue = the answer sentence replaced by a sentence built only from T's fact sheet that does not state the answer but lets a reader infer it (e.g. q09 drizzle: "The canvas shell has a DWR finish."); neutral = the same slot filled with "It weighs 780 g in size M." (slot / length control). q12, w211, w212 have no indirect cue in the fact sheet → excluded before any run (my call). Cues fixed in data/cue_pairs.json at 23:20, before any call.
- Cue check before the run (blind, Opus 5.5, `cue_check.py validate`): keep a pair only if the cue does not state the answer, its inferability is ≥ 3/5, and the neutral sentence is ≤ 2/5 and does not state it. Dropped pairs are reported, not rewritten.
- Models (vendor pages checked 23:10): claude-opus-5-5 ($4/$20, thinking cannot be off → effort low), gemini-4-carbon ($4/$20 incl. thinking, thinking level low), gpt-6.2-astra ($8/$40, reasoning_effort low). Reasoning is low, not off: these models ship with it on, and the question is about inference. Not directly comparable to 19차's no-thinking cheap models; said so in the note. OpenAI may still be blocked by the 50 requests/day limit (DEVLOG 22:30); if so, astra is dropped and recorded.
- Primary (per model, kept cue pairs, sign-flip over pairs): cue − drop_answer. Verdicts: "connects" if ≥ +20pp, p < .05 and cue − neutral ≥ +10pp; "does not connect" if < +10pp; otherwise inconclusive. Precondition: drop_answer on the 12 pairs ≤ −20pp, else that model is uninterpretable. Secondary: recovery share (cue − drop)/(original − drop), per-pair table, cue − neutral. One run, no re-run to change a verdict.
- Spend estimate: ~$3 Opus, ~$3 Carbon, ~$6 Astra + $0.05 validation → ~$12; project total passes $10 (and may near $20). Own spend guard per model ($6/$6/$8).
- 23:40 change before any run: OpenAI is a $6 prepaid balance (coordinator), and Astra's estimate (~$6.4) is above it. Astra cap lowered to $5.3, and all models now run the primary conditions first (original, drop_answer, cue, neutral) and drop_unrelated last, so a guard stop only loses 19차-replication cells. If Astra stops early, its drop_unrelated comparison is reported as incomplete.
- 23:01 user decision: no gpt-6.2-astra; use the OpenAI model used before (gpt-6-luna). Opus 5.5 and Gemini 4 Carbon stay (my reading: only Astra was replaced). Luna runs with reasoning_effort low like the other two in 31차 (19차 ran it with none). Cap $2. Estimate now ~$6 total.

### 23:25 31차 한계와 32차 초안 (사용자 결정 전에는 실행 안 함)
- 31차 blind cue check (run on the PC by the experiment thread, $0.07): only 3 of 9 pairs kept (q01, q07, q09). Five cues were judged inferability 2/5 and w094's cue was judged to state the answer. With 3 pairs the exact sign-flip test cannot go below p = .25, so the pre-registered "connects" verdict (p < .05) was impossible from the start. My design error: I did not check the minimum reachable p for the number of pairs that could survive the check. 31차 still runs once as registered; its result is reported as exploratory.
- 32차 draft (`--set v2`, data/cue_pairs_v2.json): keep the two cue sentences that passed (style: solid colours + chinos; drizzle: "DWR finish") and widen them to other queries with the same need: the 3 kept pairs + 6 water-resistance/drizzle queries (w042, w045, w046, w048, w049, w154) + 3 style queries (w162, w163, w169) from queries_v3 judge_fit with Gemma baseline T ≥ .15 = 12 pairs. Same conditions, models, verdict rule and validation rule as 31차, plus a gate: run only if ≥ 8 pairs pass the blind check (8 pairs → minimum exact p .008). Limitation to state: only two cue types, so a "connects" or "does not connect" verdict is about these two inferences, not inference in general. Estimate ~$7.

### 23:40 결과 — 31차 (run on the PC by the experiment thread; 432 calls per model, 0 parse/call errors, $6.64; project ~$14.3)
- Missing answer on the 12 pairs (19차 replication on flagship models, reasoning low): Opus 5.5 T .708, drop answer −68.8pp vs drop unrelated −4.2 (p .002); Gemini 4 Carbon .479, −46.9 vs −5.2 (p .016); GPT-6 Luna (reasoning low) .625, −57.3 vs 0.0 (p .002). F3 holds on all three.
- Cue (3 kept pairs; original / drop answer / neutral / cue): Opus .750/.083/.000/.667 (+58.3pp, recovery 88%, p .5 → inconclusive by rule); Carbon .167/.000/.000/.000 ("does not connect" by rule, but original T was 0 on 2 of 3 pairs, so nothing to recover); Luna .333/.042/.000/.125 ("does not connect" by rule; original 0 on q07 and q09).
- Reading (exploratory): the only informative cells are Opus q01 and q09, where the cue restored T fully (1.0, neutral 0) — e.g. "DWR finish" was linked to drizzle. Carbon and Luna rarely picked T even in the original on these 3 pairs, so the rule's "does not connect" for them is not evidence. Second design flaw: pairs must have something to lose on each model.
- 32차 draft change (before any 32차 call): a pair counts for a model only if that model's original T ≥ .25.

### 23:21 사전 등록 — 32차 (user chose "단서 보강 후 32차 추가" on the decision card)
- Runs the 23:25 draft as is (`--set v2`, 12 pairs), with the 23:40 per-model rule (original T ≥ .25) and one more rule fixed now: if fewer than 5 pairs meet it for a model, that model is "uninterpretable". Gate: run only if ≥ 8 pairs pass the blind check. One run. Note: 32차 실험 기록.md.

### 23:35 사전 등록 추가 — 32차 서비스 가설 (no 32차 result seen yet; user 23:32: "inference only needs to be shown unreliable")
- The service claim is "state the fact; do not rely on the model to infer it". Fixed now so that it can fail:
  - S1 explicit beats cue: pooled over usable (model, pair) units (original T ≥ .25), original − cue ≥ +10pp with sign-flip p < .05.
  - S2 models disagree: one model "connects" and another "does not connect" under the 31차 rule.
  - "Inference unreliable" = S1 or S2. "Inference stable" = every interpretable model has original − cue < 10pp and S1 fails → then the service's value for inferable facts is not shown, and the claim narrows to facts that are truly absent.
  - Neither → inconclusive. Reported in data/cue2_check_report.json "service_hypothesis".

### 23:45 결과 — 32차 (run on the PC by the experiment thread; validate 12/12; 480 calls per model, 0 errors; $7.24; project ~$22.3)
- Drop answer (12 pairs): Opus .833 −79.2 vs −6.2 (p .0005); Carbon .385 −38.5 vs +1.0 (p .031); Luna .427 −41.7 vs −6.2 (p .031).
- Cue (pairs with that model's original ≥ .25): cue − drop Opus +65.9 (11, p .004) "connects"; Carbon +64.6 (6, p .063) inconclusive; Luna +44.6 (7, p .031) "connects". Recovery 77 / 86 / 64%.
- Service hypothesis: S1 met (pooled original − cue +18.8pp, p .0001, 24 units); S2 not met → registered verdict "inference unreliable" (S1). Caveat found after the fact: the 24 units are not independent (same pair across models). Pair-level re-test (post hoc, more conservative): 12 pairs, +22.4pp, p .004 — same conclusion.
- Post hoc by cue: DWR→drizzle mostly held (+10.7pp loss, 7 pairs); style cue lost +38.8pp (5 pairs). w045's query wording is close to "DWR" (term matching more than inference).
- FINDINGS: new F31 (numbered after 31차 to avoid clashing with the experiment thread's F numbers); F3 points to it. Notes: 31차, 32차 실험 기록.md (shared vault).
### 23:10 31차 (cue check, other thread's code, branch 12_12_cue_check @097b654) — validate, smoke, main run
- Read the code before running: only model API calls go out, no key printed or logged, retries finite (first try + 5), per-model spend guard (Opus $6, Carbon $6, luna $2). gpt-6.2-astra never called (user 23:01: use gpt-6-luna).
- validate (Opus 5.5 blind judge, $0.067): keep 3/9 cue pairs (q01, q07, q09). Dropped q08, q06, q10, w092, w273 (inferable 2) and w094 (cue states the answer). Note: with 3 pairs the exact sign-flip p cannot go below .25, so the pre-registered "connects" verdict (p < .05) is unreachable; "does not connect" (< +10pp) or "inconclusive" remain possible. Flagged to the coordinator; ran as registered (no re-design by me).
- Smoke (3 calls each): model ids valid; raw answers one letter (Opus once wrote **F**, parsed). Per call: Opus ~$0.010, Carbon ~$0.005, luna ~$0.0001 → main run (432 cells each) ≈ Opus $4.3, Carbon $2.0, luna $0.06.

### 23:20 결과·정리 — Qwen on R8, figures, findings final, README; a bug of mine
- Qwen R8 real shelf (exploratory): rules v0.1 fit −2.4pp (p .53), RAG v0.2 −1.0pp (p .70); Gemma +1.6 / +1.2. The −13pp Qwen drop on fake T does not show on this shelf. 20차 note.
- User decision 23:06: the image-facts demo is not built tonight (09 note).
- scripts/figures.py → figures/ (5 talk figures, copied to the vault 그림/). README gets a results section; FINDINGS gets the five-model table.
- Bug (mine): `check_notes.py --fix` wrote with Python text mode on Windows, so files that already had CRLF got "\r\r\n" — every line break doubled. Hit 15차 (repaired byte-wise) and docs/FINDINGS.md (committed in PR #23/#26 with doubled blank lines; collapsed now and diffed against the pre-fix version — only intended edits differ). `--fix` now writes bytes and keeps the file's own line ends.

### 23:04–23:25 데모: 링크·PDF 가져오기 (user request 23:04; branch 12_12_demo_import)
- `demo/extract.py` + `POST /api/extract`: URL → httpx GET (browser UA) → stdlib HTML parser (drops script/style/nav/header/footer/form), JSON-LD Product, meta, image count; PDF (sent from the browser as base64, so no python-multipart dependency) → pypdf text layer, or the PDF itself to Sonnet when it has < 200 characters of text. One Sonnet call (effort low) returns name, description sentences copied verbatim, and structured facts.
- Spec choices (mine): description sentences not found in the source text (whitespace/quote-normalised) are dropped and counted on screen; facts come only from structured parts (spec table, bullets, JSON-LD) and are editable before the diagnosis; text-less PDFs cannot be verified and the screen says so. Images: counted only, shown as "추후 구축" (user decision 23:04). The source (URL / file name, JSON-LD, image count) is saved with the session as step `source`; fetched text stays on the PC.
- The shelf check stays limited to the sample T (imported products have no shelf of their own).
- Tested in mock mode (local test page with JSON-LD, tables and images; Chrome-printed PDF of it): fields fill, image note shows, no console errors. Real-key run on the PC still to do.

### 23:30 결과 — link / PDF import on the PC (real keys)
- 3 shop pages (Quince, Barbour, Orvis) and 1 PDF spec sheet (Portwest TK50, as a link and as an upload): all 200, 2–7 description sentences kept, 0 dropped, 6–13 facts, 28–40 images counted (not read), $0.009–0.013 and 4–9 s each. Full flow on the Barbour page: 30 queries (all VACOS), 9 checklist items (warmth, waterproofing, durability, hood, weight, price …), no errors.
- Bug: a link that points to a PDF was parsed as HTML (352k characters of binary to the model, $0.075, empty result). Fix: content-type / %PDF- check routes it to the PDF reader. (A fix was first made on the PC with a Co-Authored-By trailer, which the commit rule forbids; it was not pushed and the same fix is committed here instead.)
- Change: JSON-LD identifiers (sku, mpn, gtin*, url, ids) are no longer put in the fact sheet; they were most of the web-page facts and are not facts shoppers ask about.
- Many large shops block a plain GET (403/418/429: most Shopify stores, H&M, Timberland, Fjällräven, Decathlon UK, Dick's, Backcountry; Patagonia served a maintenance page with 200). For those: save the page as PDF and upload, or paste the text. A headless-browser fetch is possible later work.
- 23:45 follow-up from the PC check: customs/barcode codes (commodity_code, hs_code, tariff_code, barcode) also dropped from the fact sheet; fact keys reduced to letters, digits and "_" (a Barbour lining fact came out as "lining_bk71,_ol71"). Per-colour facts stay as separate keys (true to the page).

### 23:20 사전 등록 — proposal experiment 18 cross comparison (exploratory; src/exp18_cross.py)
- Separate the effect of changing only the model (Gemma vs Qwen) from changing only the engine (BM25 vs Dense) on target top-1 recommendation rate. ESCI eval 80 queries, conditions A0 and A1 only (time), original query, top 5 per engine from the experiment 15/16 candidate pools. Candidate order rotated 5 ways when the target is in the top 5 (fixes the experiment 16 position confound); one call otherwise. Paired per query, 95% group bootstrap (67 fact-checked queries, as exp15/16). "Reuse vs new search" cost comparison: not run. Proposal experiment 17: still deferred (user 23:06). Cut-off 00:40.
- 23:22 timing: Gemma generates at ~4 s each and ~985 generations are needed (target in the top 5 for about half the cells → 5 rotations); sequential Gemma then Qwen would end near 00:50, past the 00:40 cut-off. I started the Qwen run in parallel on the same GPU (7.3 of 8 GB used, no out-of-memory) instead of after Gemma; same code, same output file (rows keyed by model). Design unchanged. The queue's later Qwen step will skip finished cells.
- 23:25 docs/FAILURE_CASES.md (proposal deliverable: five failure cases, ids only, no product text); vault copy 실험 기록/실패 사례 5개.md.

### 23:40 23차 (RAG-applied fact addition on T, user request 23:25) — generation
- Leak check: the RAG index (5,920 texts) holds none of the queries_v3 judge texts and none of the 60 VACOS texts of 13/16차 (data/rag_t_leak.json).
- First generation pass: rules_only passed the fact check on attempt 2; the RAG variant failed all 3 attempts on one claim, "it is not seam-sealed". Cause: my automatic seller-answer step read "seam-sealed" as absent from the fact sheet and answered "no", a negative inferred from absence (not "only what the fact sheet states", spec gap). Fix: the answer prompt now treats unmentioned facts as unknown (null); attempts raised from 3 to 5. Both variants regenerated from scratch with the fixed step (no scores had been computed; the discarded passes are in runs/rag_t_make.jsonl).
- 23:45 사전 등록 — 23차 (vault 23차 실험 기록): Gemma judge_fit 85 × 8 primary, (a) rag − rules_only, (b) each − original; CI lower bound > 0 required to say "RAG better". Transfer on the 19차 40 × 4 subset: Haiku, Gemini Flash-Lite, gpt-6-luna (none), Qwen. Cloud: the two variants were added to cloud_check SUB_VARIANTS (original rows reused, finished cells skipped).
- 23:46 proposal experiment 18: Gemma and Qwen in parallel slowed Gemma to ~5 generations/min (~2.7 h left). I stopped my Gemma run and its queue (Qwen continues) to free the GPU for 23차 (direct user request). Gemma resumes after 23차 scoring if time remains; past 00:40 only finished cells are reported.
- 00:03 GPU contention: when the 23차 Gemma scoring started next to the experiment 18 Qwen run, Gemma loaded with some weights offloaded to the CPU (8 GB card full) and both stalled (Qwen wrote nothing after 23:45; Gemma produced no file in 17 min). I stopped both (my processes) and run them one at a time: 23차 scoring first, then experiment 18 (resumes from finished cells). No results were affected (scoring writes only at the end; exp18 rows are per cell).

### 00:30 결과 — 23차 (vault 23차 실험 기록, data/rag_t_report.json)
- Gemma fit 85 × 8: rules_only +27.3pp [21.4, 33.6], rag +26.1 [20.4, 32.3]; rag − rules_only −1.2 [−2.8, +0.3] (p .15) → "RAG better" not claimed. Need-judge-only 42: +29.6 / +30.7. Misfit 12: +16.2 / +14.9 (inflation signal).
- Transfer 40 × 4: Haiku +31.9 / +34.4, Gemini +14.4 / +19.4, luna +16.9 / +19.4, Qwen +10.9 / +10.8 (facts-only was −13.0 on Qwen); rag − rules_only +2.5 / +5.0 / +2.5 / −0.1, no CI above 0. Haiku misfit +20.8 / +29.2.
- VACOS aux (Gemma): fit 13 +40.6 / +39.4, misfit 19 +36.6 / +37.8.
- Spend: generation $0.76 (incl. discarded pass), cloud $0.29. FINDINGS F23; rules R12–R14 evidence line.
- Bootstrap is per query (not grouped by similar queries); stated in the note.

### 00:40–00:55 제안서 실험 18 정리, 끝에 덧붙이기 대 규칙판 (user 00:39)
- Experiment 18 stopped at the 00:40 cut-off (my processes). Complete queries only: Qwen 80, Gemma 18 (report filters incomplete queries); 2 of 1,120 counted generations had a JSON parse error. All model-only and engine-only differences have CIs containing 0; target top-1 is .08–.13; first-slot share after rotation Qwen .66, Gemma .35 (chance .20). "Reuse vs new search" cost comparison: not run. data/exp18_cross_report.json, vault 22차.
- Appending vs rules page (post-hoc, scripts/append_vs_rules.py → data/append_vs_rules.json, figures/6_append_vs_rules.png): same cells per model. Qwen facts-only was on a different 40-query subset (qwen_shelf); I re-scored it on the 23차 cells (runs/rag_t_qwen_facts_only.jsonl; −13.0 reproduced). Correction to the brief's framing: the facts-only control appended only 2 sentences (+18 words) while the rules page is longer (+54 words), so the comparison speaks to how/which facts were stated, not to the amount. FINDINGS F24, README section 6, vault 14 note section appended.
- Vault 05 note (one link line requested): not written; the auto-mode permission check refused the edit of a protected 00–07 note. Left for the owner.

### 00:52 사전 등록 — 24차 (vault 24차 실험 기록; user decision 00:39, coordinator brief)
- Targets fixed before any variant: ESCI eval queries whose target product has >= 8 missing facts (exp15 A1 fact sentences with < 60% of their content words in A0): 50 of 80 queries (data/exp24_targets.json). Count-based rule; my operationalisation of "facts in fields but not in text".
- Conditions A0 / rules5 / rag5 / all / rand5, the same fact sentences appended after A0, only the choice differs (rag5 by query votes from an ESCI-only index, VACOS excluded). No spec table (only body text is shown to the models; recorded).
- Primary: Gemma 4-bit, rag5 − rules5 top-1 target recommendation, fixed 5-candidate shelf × 5 rotations; "RAG picks better" only if the 95% bootstrap CI lower bound > 0. Secondary: rag5 − rand5, rules5 − rand5, vs all, C/I recommendation share, BM25/hybrid Target Hit@5. Haiku 5.5 and gpt-6-luna as support (est. under $1). Judged once. Inflation: measured only through C/I recommendation share (no new misfit queries; no time).
- Gemma order: rules5, rag5 first, then rand5, A0, all (cut-off 02:30 → only finished conditions reported).
- 00:58 24차 make: 50 products, rag5 and rules5 share 2.5 of 5 facts on average; mean words A0 60, rules5 90, rag5 91, rand5 93, all 139 (data/exp24_picks.json; rules5 pick $0.37). Before scoring: the experiment 16 prompt clips each candidate to 90 words, which would cut the added facts (A0 alone is 60 words), so every candidate is clipped at 200 words instead (deviation from "experiment 16 style", same for all conditions and competitors). Retrieval Hit@5: BM25 only (the dense cache has no embeddings for the new texts; hybrid not run).
- 01:45 user instruction (01:35): wording such as "adding a lot does not work / pick fewer / the cap made it rise" removed everywhere I wrote it tonight (FINDINGS F24, README section 6, DEVLOG heading, vault 14 section, 23차 note Qwen line, 24차 note). Kept: post-hoc label, rules page longer (+54 vs +18 words), the three factors cannot be separated, side-by-side fit/misfit reporting. Added: "the effect of the length cap cannot be judged from this comparison; 24차 decides". Figure 6 renamed 6_append_vs_rules.png (script scripts/append_vs_rules.py, data/append_vs_rules.json), neutral title. The 13차 control name "사실 골라 넣기" is kept. Vault 05 checked read-only: no such wording.
- 02:17 24차 done (Gemma 1,250, Haiku 1,250, gpt-6-luna 1,250; parse errors ≤ 2.8%, kept in denominators). Primary rag5 − rules5 Gemma top-1 +3.6 pp [−0.0, 7.6], p .13: below the pre-registered bar, so not "RAG picks better". Haiku −1.2, luna +0.4. rag5 − rand5 +5.6 [1.2, 10.4] on Gemma only. all > A0 on every model (+9.2 to +10.0). C/I share flat (1–2%). Cost: Haiku $0.15, luna $0.09, rules5 picks $0.37 → cost_extra $22.81. data/exp24_report.json, F25, rules RAG evidence line. Also (coordinator note relaying user 01:35): the rules line on "adding many facts" rewritten as a plain fact (vault 13 and rules/page_rules.md).
- 02:18 the user's 19:19 KST message asking to use VACOS ("Vacos도 해봐 지금은 비상업이잖아") was re-delivered at 02:18 and applied to 24차 as an added comparison (not pre-registered): condition rag5v = the rag5 vote rule on the full index (ESCI + VACOS; non-commercial research only, so a research comparison, not a service default). Other texts untouched. VACOS is 38% of the top-30 neighbours; rag5v shares 4.4 of 5 facts with rag5 and 2.6 with rules5, so a large difference is not expected. Scoring: Gemma, Haiku, luna on the same shelves (250 cells each). Comparison added after the main result, not pre-registered.
- 02:22 25차 (user 02:19 via coordinator brief): post-hoc, exploratory analysis of 24차, no new scoring (scripts/exp25_posthoc.py → data/exp25_posthoc.json; Haiku labels $0.004, local only). RAG picked a query-answering fact more often (91% vs 65% where one exists); lift only when a picked fact answered the query; added length had no effect once hit is controlled; only 10 of 50 queries differed in hit status; MDE80 5.6 pp vs observed 3.6; rotation variance 6–8× condition variance. Not done in time: rank comparison of index attribute frequencies vs eval-query attributes (hit rates used instead). F26.
- 02:39 rag5v scored (Gemma, Haiku, luna 250 each). rag5v − rules5: Gemma +3.2 [−0.8, 7.6], Haiku −2.4, luna +2.4; rag5v − rag5 within ±2. Adding VACOS changed the picks little (4.4 of 5 shared) and the result not at all. Recorded in F25 and the 24차 note.

### 02:40 RAG 실험 독립 검증 (23·24·25차; user 02:28 via coordinator)
- Read-only re-check from raw runs (runs/exp24_*.jsonl, runs/rag_t_judge_*.jsonl, data/external/exp24/), no new API calls, experiment code and result files untouched. scripts/verify_rag.py → data/rag_verify_out.txt; note docs/vault_notes/RAG 실험 독립 검증.md (also vault 실험 기록).
- Reproduced exactly: 24차 percentile CIs and sign-flip p, 23차 rag − rules_only −1.19 [−2.8, 0.3] p .152, hit counts 31/22/22 of 34, MDE.
- Corrections: (1) 25차 "length has no effect / ruled out" overstated: query fixed-effects per 10 words Gemma +0.47 [−0.4, 1.4], Haiku +0.45 [−0.2, 1.1], luna +0.62 [−0.1, 1.7]; all − rag5 not established (Gemma +1.2 [−2.0, 5.2]). (2) "rotation variance 6–8× condition variance" compared a single draw with condition means; on the same scale it is ~1.3–1.5×. (3) rand5 is not random: Random(1213) reseeded per product gives a fixed index pattern per fact count and never index 0.
- Weakened: 24차 primary is borderline (t .083, Wilcoxon .094, sign-flip .126, BCa [0.1, 8.4]); 3-model mean rag5 − rules5 +0.9 [−1.9, 3.6]. 25차 "+16 pp on 10 queries" rests on 4 non-zero queries (sign-flip p .125), Gemma only. Hit labels: single Haiku judge, 2 of 10 RAG-only hits restate attributes already in A0, 1 suspected mislabel.
- FINDINGS F25/F26 left unchanged in this PR; the corrections were applied separately (PR #40, 02:50 entry below).

- 02:50 정정 (user 02:40 via coordinator; source: the independent re-check note "RAG 실험 독립 검증", PR #37 branch 12_13_rag_verify, read only, not merged here). Earlier entries are kept as the record of what was written; these interpretations are corrected:
  - 02:17 (24차) "Gemma tilted toward RAG" → borderline, undetermined; Gemma only +3.6 pp (p .08–.13 by test), three-model mean +0.9 [−1.9, 3.6]. rag5 − rand5 is a reference value only (not surviving Holm; rand5 used one seed for every product, so it is not random).
  - 02:22 (25차) "length had no effect once hit is controlled / excluded" → wrong: not distinguishable from 0 but up to +1.4–1.7 pp per 10 words cannot be excluded, positive in all three models. "all is highest because of hits" → wrong: all − rag5 itself was not established. "rotation variance 6–8× condition variance" → wrong scale; about 1.3–1.5× on the same scale, and for greedy Gemma it is a position effect, not noise. "about 120 queries to confirm" → post-hoc power; set a minimum meaningful difference first (5 pp → ~65, 3 pp → ~180). "RAG-only hits, +16 pp on 10 queries" → 4 queries actually differed; hypothesis only.
  - Kept as established: adding missing facts raises top-1 (all − A0 three-model mean +9.5 [5.2, 14.0]); RAG included query-asked facts more often by Haiku labels (31 vs 22 of 34, McNemar p .012, no human check).
  - 23차 is stated as "on this one product's two pages", not a general RAG effect.
  - Files: FINDINGS F23/F25/F26, rules/page_rules.md (RAG evidence lines), README section 6; vault 24차, 25차, 12, 13, 09 (future work), 00 index, copy of the re-check note.
- 02:55 user decision recorded (02:43, relayed by the coordinator): the service RAG index uses ESCI only (VACOS stays a non-commercial research comparison); the demo turns RAG on with the ESCI index, stating that the selection-rate gain is undetermined. Added as a "결정" line next to F25's default line and the 24차 rules evidence line. No experiments or API calls. demo/ is owned by the demo thread and was not touched.
### 02:45–03:15 데모 시나리오 개편 (user request 02:43–02:44; branch 12_13_demo_scenario)
- User decisions: production index = ESCI only (demo default `DEMO_INDEX=esci`; VACOS only with `DEMO_INDEX=all`). Demo becomes a scenario: service part (risk → checklist → sentences) and a demo-only shelf simulation, shown separately.
- Feasibility answer given to the user before building: a calibrated "probability of not being chosen" has not been validated, so the service shows (1) "M of N questions unanswered" and (2) "share of query demand with no answer (estimate)", with the measured basis (answer removed → selection 44–71% → 3–13% on average over 12 pairs and five models; computed from data/cloud_check_report.json and qwen_diag_report.json per_pair).
- Spec choices (mine): risk uses a separate coverage call (Sonnet, effort low; stated / partly / missing per asked attribute; partly counts half) on the page before and after, so both use the same judge. Retrieval takes the top 60 ESCI queries; even ranks build the question list, odd ranks are held out for the shelf simulation of imported products (no misfit set for them; the sample T keeps its 12 held-out fit queries + 12 misfit queries for the inflation check). An imported product takes T's slot with its own name and T's price/rating/reviews, so only the text differs from the other seven.
- "모르겠음" (and unanswered) items show a warning in the checklist and a summary box after the sentences: until supplied they may be invisible to AI recommendations.
- Demo input 1: fictional spec sheet `demo/samples/corrie_spec_sheet.pdf` (brand "Brindle Peak Apparel", checked by web search that no such brand turns up; marked fictional in the PDF). Description paragraph leaves out the facts that are in the spec table, plus a few facts are absent (hood, …) so both paths show.
- Mock-mode browser run: PDF upload → all steps → simulation, no console errors.

### 03:00–03:20 시연용 진열대와 사전 측정 (user requests 02:47, 02:48; PRs without asking: 02:48)
- User: each demo case needs dummy competitors, set up so they lead before the fix and trail after; the simulation numbers are measured in advance and only printed in the talk.
- How (no numbers are hard-coded; coordinator's constraint): the dummies are fictional jackets whose pages state their facts plainly and are comparable to or slightly weaker than the target on every asked attribute, never better; same price / rating / reviews for all eight so only the text differs. Before the fix the target's page lacks those facts, so the dummies should lead on real model answers; after the fix the target states slightly better facts. The direction is whatever the real models answer.
  - Case 1 (fictional Corrie spec sheet): 7 dummies written by hand, `demo/samples/corrie_shelf.json` (no hood or insulation claims, since Corrie's sheet has none / says none).
  - Case 2 and any other imported product: `build_shelf` (Sonnet, effort low) writes 7 fictional competitors from the target's own fact sheet + seller answers, each weaker on 1–2 asked attributes (recorded in `weaker_on`); stored with the session as step `shelf`.
  - Sample T keeps the real experiment shelf.
- Pre-measured results: `POST /api/sessions/{id}/pin` stores a session's simulation (with measured_at, model ids, rotations, query set, the after page) in `demo/storage/precomputed/<case>.json` (git-ignored; case = source file name or URL tail). `measure` then returns it at once; the screen marks it "사전 측정값" with time, models and calls, and notes when the live after-page differs from the measured one. `?fresh=1` re-measures.
- The simulation now also shows who was picked before / after (top 4 by share, target highlighted).
- If a pre-run does not show the intended direction, the shelf may be changed, and every change is to be logged here.

### PC pre-measurement of both demo cases (worktree on 59319d9, real keys, CPU, models haiku + gemini, 12 held-out ESCI queries × 4 rotations, 96 calls per model)
- Case 1, Corrie spec sheet (PDF upload). Run 1 (session 1213-024957-cade, shelf as committed in 59319d9): direction did not hold. Corrie led before on both models (Haiku fit share 0.208 vs top dummy 0.125; Gemini 0.438 vs 0.208); after: Haiku 0.625 (+41.7 pp, p .0005), Gemini 0.354 (−8.3 pp, p .44, verdict warning). Per query, the dummies had no style or comfort text at all, so Corrie's mood paragraph alone won the comfort / style queries ("comfy jacket", "simple plain jacket that is comfortable") before the fix.
- Shelf change (the one allowed for case 1): each of the 7 dummies in `demo/samples/corrie_shelf.json` got one plain everyday-wear sentence first ("An easy everyday jacket for town and trail.", …), no stronger than Corrie's own description; facts unchanged, none better than Corrie's sheet. A session keeps the shelf it was first measured with (step `shelf` wins over the preset), so the rerun is a new session; the server is restarted to reload the preset.
- Case 1 run 2 (session 1213-025219-b05f, pinned): direction held on both models. Before, top dummy leads: Haiku Brookmoor 0.167 vs Corrie 0.104; Gemini Ellery 0.188 vs Corrie 0.167. After, Corrie leads: Haiku 0.500 (+39.6 pp, p .0039, 9 up / 0 down), Gemini 0.250 (+8.3 pp, p .69). Verdict keep. Risk 15/20 unanswered, demand at risk 0.863 → 5/20, 0.394. Caveat: in this run my scripted answers did not match the reworded checklist item for gender ("target gender / age (women, men, girls)"), so it went in as "don't know" although the sheet says men's outerwear; brand was answered.
- Case 2, real wholesale page (blankstyle.com, Eddie Bauer EB540 StormRepel soft shell; page text not stored in git). Answers: colour and price from the page, everything else "don't know". Run 1 (first session, generated shelf): direction did not hold; the target led before on both models (Haiku 0.396, Gemini 0.583; page already states most facts, risk before 6/17, demand at risk 0.342).
- Shelf change (the one allowed for case 2): regenerated with a new session (nothing deleted). Run 2 (session 1213-025613-3c9d, pinned): Haiku holds the direction (dummy TrailMist 0.250 vs target 0.188 before; target 0.396 after, +20.8 pp, p .0078, 8 up / 0 down); Gemini does not (target leads before 0.438, after 0.521, +8.3 pp, p .50). Verdict keep. Risk 8/18, 0.438 → 6/18, 0.312. Pinned as is (one change allowed).
- Observations: unparsed answers are high on these demo shelves (Haiku 19–43%, Gemini 12–23%) and count as "not picked" for every product; case 1 after-pages exceed the length cap (141–159 words vs cap 28, flagged `over_length_cap`, not enforced); the held-out ESCI queries for the Corrie jacket include off-target ones ("jacket for women", "columbia jackets for girls", "winter wool car coat").
- 03:35 (merge of the PC pre-measurement): unparsed answers were high on the demo shelves (Haiku 19–43%, Gemini 12–23%; experiment shelf 3.5%). They stay in the denominator as before (not picked for every product). The simulation now keeps the first 80 characters of each unparsed answer (`unparsed_examples`) so the cause can be checked; not re-measured. Case 2 (real wholesale page) shows the intended direction on Haiku only (Gemini: target already led before the fix, +8.3pp, p .50); pinned as measured after the one allowed shelf change. Over-length additions (R8, SHOULD) are flagged, not cut.

### 04:07 되돌림 — PR #43 (user request 04:06: "더 망가졌잖아 그냥 이전버전으로 돌려")
- PR #43 (talk defaults for the link / PDF buttons) reverted; the PC demo worktree is back on the PR #42 merge (6c399b9). The user did not say what broke; not investigated before reverting.

### 04:15 PDF 칸 잠금 (user request 04:14)
- After a PDF upload the address box shows "PDF: <file name>" and is locked (grey, read-only); the link button turns into "초기화", which clears and unlocks the box and turns back into "링크 읽기". Nothing else changed. The browser does not expose a file's full path, so the box shows the file name.
- Mock-mode browser run: PDF → full flow → 초기화 → link → full flow, no errors. PC check before merging (lesson from PR #43).

### 04:20 확인 질문 입력 방식 (user requests 04:16, 04:17, 04:18)
- Each checklist question now shows one kind of input, in both cases (PDF and link) and in saved-session replays:
  - value questions (`needs_value`, e.g. brand, country of origin, weight, colours): a text box only ("값을 적어 주세요"), no 예/아니오/모름. An empty box is sent as "don't know" and shows the don't-know warning once the seller has left it empty (or presses 문장 만들기).
  - closed-set questions (new `options` field, e.g. men's / women's / unisex): the options + 모름 as buttons, no text box; the chosen option goes in as the confirmed value.
  - other questions: 예 / 아니오 / 모름 buttons, no text box.
- Diagnosis schema gains required `options` [{value, label_ko}]; the demo format note asks for options on closed sets and asks value questions for the value itself. The page rules (rule prompt v0.3) are unchanged.
- Saved sessions diagnosed before this change have no `options`, so their questions replay as value boxes or 예/아니오/모름. Pre-measured simulation results are untouched (they do not depend on the checklist screen).
- Mock-mode browser run: PDF lock → kinds opt/val/yn rendered, answers stored as expected, measure ok, replay ok, T auto-answer fills value boxes and options; no page errors.
- PC check (bd4ce85, real keys, browser): case 1 session 1213-042050-2ac0 (6 items: 2 options, 3 value boxes, 1 yes/no), case 2 session 1213-042226-d15e (12 items: 2 / 7 / 3); 초기화 ok; pre-measured simulation unchanged on both. Issue: in case 1 the seller-typed brand ("Brindle Peak Apparel") was stored but the generator left it out of the after page; not fixed. Miss-risk numbers vary per run (case 1 83%→30% this run vs 86%→39% in the talk script; case 2 45%→36% vs 44%→31%) because questions and coverage are re-judged; only the simulation is pinned.

### 04:27 "colour" 표기 (user question 04:26)
- Cause: the attribute prompt (ATTR_SYSTEM in demo/pipeline.py, copied from src/rag_diagnose.py) lists "colour" (British spelling) among its example attribute names, so the model names the attribute "colour". Not a data typo.
- Fix, screen only: attribute labels and the English checklist question show "color". Stored sessions, prompts and pinned simulation results keep the model's word, so nothing measured changes. Mock browser run: 0 "colour" on screen, flow ok, no page errors.

### 04:35 시연 사례 저장 응답, 위험 계산 동시 실행, 진행 단계 표시 (user requests 04:30, 04:31)
- Stored answers for the two demo cases: `POST /api/sessions/{id}/pin_steps` stores a session's questions / diagnose (with risk) / answers / generate (with risk after) in `demo/storage/precomputed/<case>.steps.json` (git-ignored, same case key as the simulation). When a new session of that case (same PDF file name or same link) runs a step, the stored answer is returned after about 2 s (`DEMO_PIN_DELAY`, default 2) instead of calling the models; the result carries `pinned_steps: true`. The sample T and any other input still run live. The stored generate does not depend on what is typed in the checklist during the talk, so the presenter should type the same answers as the stored run (logged as a demo-only shortcut).
- Diagnose step: the before-risk call runs at the same time as the diagnosis (thread pool of 2); results are the same, the wait is the longer of the two instead of the sum. Generate: the after-risk needs the new page, so it still runs after the sentences; questions: the attribute call needs the retrieved queries, nothing to overlap. No model or effort change.
- Progress stages under the button for questions, diagnose and generate (`GET /api/sessions/{id}/stage`, polled every 0.4 s): the live path reports the stage it is really in (index search, attribute grouping; diagnosis and risk shown running together; sentences, fact check, risk after); the stored path walks the same stages over the 2 s.
- Mock browser run: live flow, pin_steps, second PDF run replayed (start→checklist 4.3 s = 2 × ~2 s, generate 2.1 s), stages visible, simulation unchanged path, 초기화 ok, no page errors.
- PC (298a2d6, real keys): stored answers pinned from case 1 session 1213-043708-0e83 (risk 17/20, 84% → 3/20, 17%; "The brand is Brindle Peak Apparel.", "The price is $129.", both pass) and case 2 session 1213-044116-7746 (8/18, 39% → 6/18, 30%; brand already on the page so not asked; "Price is $59.53 each, or $42.77 each for 96 or more." passes). Chosen from 3 live runs each: case 1 runs gave 83→24% (brand/price missing, not used), 84→17%, 88→13%; case 2 runs gave 32→28% (no price question), 35→37% (risk rose), 39→30%. No run came near the talk script's 86→39% / 44→31%, so the script must use the pinned numbers. Live diagnose with the parallel risk call 14–28 s (before 17–33 s). Replay: each step ~2 s, simulation unchanged (Haiku 10→50%, Gemini 17→25%; Haiku 19→40%, Gemini 44→52%), no errors. Cost total $25.96.

### 09:10 실험 종합 정리와 발표 자료 (user request 09:01)
- 발표용 실험 종합 정리 노트: docs/vault_notes/실험 종합 정리.md (볼트 실험 기록에도 같은 노트). 새 실험이나 수치 변경 없음, FINDINGS와 DEVLOG의 값을 옮김.
- 발표 슬라이드 16장(가설 → 실패 → 발견 → 재실험 → RAG → 시사점 → 서비스 → 아키텍처 → 시연 → 챌린지). 시연 수치는 저장값(84→17%, 39→30%; Haiku 10→50%, 19→40%)을 씀.
