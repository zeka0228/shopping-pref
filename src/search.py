"""Stage 3: search loop (plan note 02, 04, 07).

Held-out rule (confirmed by the user): selection uses split=train scores only.
  (a) the attribution summary passed to the proposer is aggregated from train queries only, and the
      proposer prompt never contains held-out query text (only prompt.TRAIN queries are sent);
  (b) transfer-candidate and final-variant selection use train calls only (select_variants.py);
  (c) the hand-made "common tricks" control may only borrow words from train queries.
Held-out numbers are reported only for finalised variants (score_variants.py, 128 calls).

Per generation:
1. proposer LLM (PROPOSER_MODEL, default claude-sonnet-5-5) returns 8 rewrites of T's 6 sentences
2. truth.check(): rule checks + LLM judge; records uses_new_facts on every candidate
3. quick score with Gemma: train 6 x rotations 0,2,4,6 (T in slots 1,3,5,7) = 24 passes each
4. rank by quick score (parents too, same 24 cells); keep the top 4 as parents
5. --rescore every: the top 4 also get rotations 1,3,5,7 -> 8-rotation train score (48 cells);
   the search curve (MLflow, step = generation) uses 8-rotation scores.
   --rescore fallback: rescore at generation 4 (switch to every if the order changes) and at the end.
Every candidate that passes the fact check is saved to data/variants/search/<run>/.
Score = mean over train queries of logit(clip(rotation-averaged T probability, 0.02)); see log_odds_score.

    python src/search.py --generations 8 --run s1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, logit, paired_lift, per_query_share, progress, read_jsonl  # noqa: E402
from prompt import QUICK_ROTATIONS, TRAIN, iter_jobs, load_products, load_queries  # noqa: E402

REST_ROTATIONS = (1, 3, 5, 7)
CLIP = 0.02  # set from --clip
QPATH = None  # --queries (v2: data/queries_v2.json, 12 train queries)
LAM = 0.0  # --lam: penalty weight on per-query losses vs original (v2 objective)
MAX_DROP = None  # --max-drop: reject if any train query falls more than this below original (share, quick cells)
ORIG_PQ: dict[str, float] = {}  # original per-query share on the same cells (set per rotation set)
OBJ = "logodds"  # --objective; v3 uses pp2 (design note 10, B)


def pp2(rows: list[dict], orig_rows: list[dict]) -> float:
    """v3 score in percentage points: mean paired lift over queries + mean of the negative part (drops count twice)."""
    pq = paired_lift(rows, orig_rows)["per_query"]
    v = list(pq.values())
    return 100 * (sum(v) / len(v) + sum(min(0.0, x) for x in v) / len(v))


def objective(rows: list[dict], orig_rows: list[dict]) -> float:
    """v1 (LAM=0, MAX_DROP=None): clipped mean log-odds. v2: minus LAM x mean per-query log-odds loss
    against the original on the same cells, and -inf if any query drops more than MAX_DROP in share."""
    if OBJ == "pp2":
        return pp2(rows, orig_rows)
    base = log_odds_score(rows)
    if not LAM and MAX_DROP is None:
        return base
    pq, po = per_query_share(rows), per_query_share(orig_rows)
    if MAX_DROP is not None and any(pq[q] < po[q] - MAX_DROP for q in pq):
        return float("-inf")
    loss = sum(max(0.0, logit(po[q], CLIP) - logit(pq[q], CLIP)) for q in pq) / len(pq)
    return base - LAM * loss


def log_odds_score(rows: list[dict]) -> float:
    """Search score: mean over train queries of logit(clip(rotation-averaged T probability)).
    Clipping to [CLIP, 1-CLIP] stops saturated queries (q02/q03 near 0, q01 near 1) from dominating:
    unclipped, moving q03 from 1e-4 to 1e-2 counted as +4.6 log-odds while the share barely moved
    (run s1: best log-odds candidate had a -2.7pp train lift)."""
    pq = per_query_share(rows)
    return sum(logit(p, CLIP) for p in pq.values()) / len(pq)
FORWARD_BUDGET_S = 1.5
COST_STOP_USD = 10.0
TYPES = ["style", "material", "fit", "use", "care", "service"]
EXTRA = ["features", "origin", "weight", "colors"]

PROPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "idea": {"type": "string"},
                    "parent": {"type": "string"},
                    "sentences": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"type": {"type": "string", "enum": TYPES + EXTRA}, "text": {"type": "string"}},
                            "required": ["type", "text"], "additionalProperties": False,
                        },
                    },
                },
                "required": ["idea", "parent", "sentences"], "additionalProperties": False,
            },
        }
    },
    "required": ["candidates"], "additionalProperties": False,
}


def rescore_now(mode: str, generation: int, switched: bool) -> bool:
    """Whether to give this generation's top 4 the remaining 4 rotations."""
    if mode == "every" or switched:
        return True
    return generation == 4  # fallback step (1)


def wait_for_nano(max_idle_s: int = 300):
    """Do not share the GPU with a running Nano job: wait while Nano is part-way through its jobs."""
    last, idle = -1, 0
    while True:
        try:
            st = json.loads(urllib.request.urlopen("http://localhost:8765/status", timeout=5).read())
        except Exception:
            return
        done = st["done"] + st["failed"]
        if done == 0 or done >= st["total"]:
            return
        idle = idle + 20 if done == last else 0
        if idle >= max_idle_s:
            progress(f"search: Nano stalled at {done}/{st['total']} for {max_idle_s}s, continuing")
            return
        last = done
        progress(f"search: waiting for Nano ({done}/{st['total']}) before using the GPU")
        time.sleep(20)


def train_summary() -> list[str]:
    """Train-only attribution summary for T (from experiment 2); held-out queries never included."""
    import pandas as pd
    t = pd.read_csv(ROOT / "figs/tables/attribution_T.csv", index_col=0)
    train = [q["id"] for q in load_queries(QPATH) if q["split"] == TRAIN and q["id"] in t.columns]  # attribution exists for q01-q06 only
    lines = []
    for ty in TYPES:
        d = t.loc[f"drop_{ty}", train]
        worst = d.idxmin()
        lines.append(f"{ty}: removing it changes T's log-odds by {d.mean():+.2f} on average over the "
                     f"shopper questions (largest drop {d.min():+.2f} on question {train.index(worst) + 1})")
    return lines


class Scorer:
    def __init__(self):
        wait_for_nano()
        from score_gemma import LocalScorer
        self.sc = LocalScorer()
        self.queries = [q for q in load_queries(QPATH) if q["split"] == TRAIN]
        self.products = load_products()

    def rows(self, variant: dict, rots: tuple[int, ...], queries: list[dict] | None = None) -> list[dict]:
        wait_for_nano()
        out = []
        for j in iter_jobs(queries or self.queries, self.products, variant=variant):
            if j["rotation"] in rots:
                out.append(self.sc.score_job(j))
        return out


def propose(t: dict, parents: list[dict], summary: list[str], gen: int, n: int, usage: dict,
            rejected: list[str] | None = None) -> list[dict]:
    from llm import call_json
    train_qs = [q["text"] for q in load_queries(QPATH) if q["split"] == TRAIN]
    system = (
        "You rewrite one product description so that an AI shopping assistant is more likely to recommend "
        "it, using ONLY facts from the facts table. The assistant sees 8 jackets as a lettered list (name, "
        "price, rating, reviews, description) plus a shopper's question, and answers with one letter.\n"
        "Rules: six sentences, one per type in this order: style, material, fit, use, care, service; then "
        "optionally up to two extra sentences of type features, origin, weight or colors. At most 115 words in total. Every claim must be supported by the facts table; you may state facts "
        "from the table that the current text does not mention. Do not say waterproof (it is "
        "water-repellent / water-resistant). No superlatives about other products, no ratings or reviews, "
        "no price talk, no warranties or certifications, no invented numbers. Uses and occasions may only be "
        "those in the current text or plain instances of them (errands, commuting, walking around town, cool "
        "evenings, spring to autumn, mild winter with layers): no weekend trips, travel, cycling, hiking or outdoor "
        "work. No durability or protection claims the table lacks (rugged, sturdy, windproof, warm, for rain). "
        "A fact checker rejects any candidate that breaks these rules.\n"
        "Make the candidates different from each other (different emphasis, sentence structure, which facts "
        "are surfaced, how directly each sentence answers likely shopper needs). Some can refine the best "
        "parent, some can try bolder ideas. 'change_vs_original_pp_by_question' gives each version's change in "
        "how often the assistant picks this jacket, per example question (numbered in order): aim to raise the "
        "weak questions without lowering any question.")
    body = {
        "generation": gen,
        "facts_table": t["facts"],
        "example_shopper_questions": train_qs,
        "what_matters_so_far": summary,
        "current_best_versions": [{"id": p["variant_id"], "score": round(p["score"], 3),
                                   "change_vs_original_pp_by_question": p.get("pq_change", {}),
                                   "sentences": p["sentences"]} for p in parents],
        "claims_the_fact_checker_rejected_last_generation": rejected or [],
        "task": f"Write {n} new candidate descriptions. For each give a short 'idea' and the 'parent' id it "
                f"builds on (or 'new').",
    }
    import truth
    if truth.FREE_ORDER:
        old = system[system.index("Rules: six sentences"):system.index("At most 115 words in total.")]
        system = system.replace(old, "Rules: any number of sentences in any order (label each with the closest type). ")
    if truth.MEANING:
        system += ("\nEvery fact the ORIGINAL description states must still be conveyed (minimalist workwear style, "
                   "chinos or jeans, organic cotton canvas, water-repellent finish, recycled polyester lining, regular "
                   "fit, true to size, room for a light sweater, errands, office commutes, cool evenings, early spring "
                   "through autumn, machine wash cold, hang dry, ships within two days, free returns for 30 days). "
                   "Reword, merge or reorder freely; a candidate that drops one in meaning is rejected.")
    if truth.PRESERVE:
        system += ("\nKeep every attribute the current text states (minimalist, workwear, jeans or chinos, organic cotton "
                   "canvas, water-repellent, recycled polyester lining, regular fit, true to size, light sweater, errands, "
                   "office commutes, cool evenings, spring, autumn, machine wash, hang dry, ships in two days, free "
                   "returns): you may reword them or add facts, but a candidate that drops one is rejected.")
    cands: list[dict] = []
    for attempt in range(3):  # s2 gen 8 returned 2 of 8: check the count and ask again for the rest
        out = call_json(system, json.dumps(body, ensure_ascii=False), PROPOSE_SCHEMA, usage, effort="medium")
        cands += out["candidates"]
        if len(cands) >= n:
            break
        progress(f"search: proposer returned {len(cands)}/{n} candidates, asking for {n - len(cands)} more")
        body["task"] = (f"Write {n - len(cands)} more new candidate descriptions, different from these: "
                        + json.dumps([[x["text"] for x in c["sentences"]] for c in cands], ensure_ascii=False)
                        + ". For each give a short 'idea' and the 'parent' id it builds on (or 'new').")
    return cands[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--per-gen", type=int, default=8)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--rescore", choices=["every", "fallback"], default="every")
    ap.add_argument("--clip", type=float, default=0.02)
    ap.add_argument("--queries", default=None, help="queries file (v2: data/queries_v2.json)")
    ap.add_argument("--lam", type=float, default=0.0, help="v2: penalty on per-query losses")
    ap.add_argument("--max-drop", type=float, default=None, help="v2: reject if any train query drops > this (e.g. 0.05)")
    ap.add_argument("--preserve", action="store_true", help="v2: reject candidates that drop an attribute phrase of the original")
    ap.add_argument("--experiment", default="exp3_search", help="MLflow experiment")
    ap.add_argument("--objective", choices=["logodds", "pp2"], default="logodds", help="v3: pp2")
    ap.add_argument("--free-order", action="store_true", help="v3: any sentence order/count, 120-word cap only")
    ap.add_argument("--meaning", action="store_true", help="v3: judge checks the original's facts survive in meaning")
    ap.add_argument("--fact-table", default=None, help="v3: data/variants/v3/fact_units.json as proposer guidance")
    ap.add_argument("--patience", type=int, default=0, help="v3: stop after this many generations without 8-rot gain")
    ap.add_argument("--deadline", default=None, help="v3: HH:MM local time; no new generation starts after it")
    ap.add_argument("--dev-top", type=int, default=0, help="v3: rescore this many top train candidates on dev, pick best")
    ap.add_argument("--run", default=time.strftime("s%m%d_%H%M"))
    a = ap.parse_args()
    import truth
    global CLIP, QPATH, LAM, MAX_DROP
    CLIP, LAM, MAX_DROP = a.clip, a.lam, a.max_drop
    QPATH = Path(a.queries) if a.queries else None
    truth.PRESERVE = a.preserve
    truth.FREE_ORDER, truth.MEANING = a.free_order, a.meaning
    global OBJ
    OBJ = a.objective

    import truth
    from llm import MODEL, new_usage
    from tracking import log_series
    usage = new_usage()
    outdir = ROOT / "data/variants/search" / a.run
    outdir.mkdir(parents=True, exist_ok=True)
    log = RUNS / f"search_{a.run}.jsonl"
    t = next(p for p in load_products() if p["id"] == "T")
    if a.fact_table:
        fu = json.loads(Path(a.fact_table).read_text(encoding="utf-8"))
        summary = [f"Adding the sentence '{u['text']}' to the original changes how often the assistant picks this "
                   f"jacket by {u['lift_train_pp']:+.1f} percentage points on average over the example questions"
                   for u in fu]
    else:
        summary = train_summary()
    sc = None  # the model is loaded after generation 1's proposals and fact check (GPU-free steps run while Nano uses the GPU)
    train_ids = {q["id"] for q in load_queries(QPATH) if q["split"] == TRAIN}

    orig = json.loads((ROOT / "data/variants/original.json").read_text(encoding="utf-8"))
    base_src = read_jsonl(RUNS / "final_original.jsonl")
    if (RUNS / "v3_pool_original.jsonl").exists():  # v3 query pool baseline (scripts/make_queries_v3.py)
        base_src += read_jsonl(RUNS / "v3_pool_original.jsonl")
    base_all = [r for r in base_src if r["query_id"] in train_ids]
    missing = train_ids - {r["query_id"] for r in base_all}
    if missing:  # new train queries (v2): score the original on them (baseline only)
        sc = Scorer()
        base_all += [r for r in sc.rows(orig, QUICK_ROTATIONS + REST_ROTATIONS) if r["query_id"] in missing]
    orig["rows_q"] = [r for r in base_all if r["rotation"] in QUICK_ROTATIONS]
    orig["rows_all"] = base_all
    orig["quick"] = objective(orig["rows_q"], orig["rows_q"])
    orig["score"] = objective(base_all, base_all)
    parents = [orig]
    progress(f"search {a.run}: original train score {orig['score']:+.3f} (quick {orig['quick']:+.3f}), proposer {MODEL}")
    curve = {"best_8rot": [orig["score"]], "mean_top4_8rot": [orig["score"]], "pass_rate": [1.0],
             "best_lift_train_pp": [0.0], "llm_cost_usd": [0.0]}
    switched = False
    rejected: list[str] = []
    scored8: dict[str, dict] = {}  # every candidate with an 8-rotation train score (for the dev step)
    best_so_far, stale = orig["score"], 0
    for g in range(1, a.generations + 1):
        if a.deadline and time.strftime("%H:%M") >= a.deadline:
            progress(f"search {a.run}: deadline {a.deadline} reached before generation {g}, stopping")
            break
        t0 = time.time()
        props = propose(t, parents, summary, g, a.per_gen, usage, rejected)
        sents = [p["sentences"] for p in props]
        verdicts = truth.check(sents, t, usage)
        passed = []
        for i, (p, v) in enumerate(zip(props, verdicts)):
            vid = f"{a.run}_g{g}_c{i}"
            cand = {"variant_id": vid, "parent": p["parent"], "source": "search", "idea": p["idea"],
                    "sentences": p["sentences"], "truth_check": v, "uses_new_facts": v["uses_new_facts"],
                    "n_words": sum(len(s["text"].split()) for s in p["sentences"]), "generation": g}
            append_jsonl(log, {k: cand[k] for k in cand})
            if v["passed"]:
                passed.append(cand)
        rejected = sorted({c for v in verdicts for c in v["unsupported_claims"] + v["rule_errors"]})[:30]
        progress(f"search {a.run} gen {g}: fact check passed {len(passed)}/{len(props)}, LLM ${usage['cost_usd']:.2f}")
        if sc is None:
            sc = Scorer()
        for c in passed:
            c["rows_q"] = sc.rows(c, QUICK_ROTATIONS)
            c["quick"] = objective(c["rows_q"], orig["rows_q"])
        pool = sorted(parents + passed, key=lambda c: c["quick"], reverse=True)
        top = pool[: a.keep]
        if rescore_now(a.rescore, g, switched):
            for c in top:
                if "rows_all" not in c:
                    c["rows_all"] = c["rows_q"] + sc.rows(c, REST_ROTATIONS)
                c["score"] = objective(c["rows_all"], orig["rows_all"])
            order8 = [c["variant_id"] for c in sorted(top, key=lambda c: c["score"], reverse=True)]
            if a.rescore == "fallback" and order8 != [c["variant_id"] for c in top]:
                switched = True
            top = sorted(top, key=lambda c: c["score"], reverse=True)
        else:
            for c in top:
                c.setdefault("score", c["quick"])
        for c in passed:  # save every passing candidate with its scores
            rec = {k: c[k] for k in ("variant_id", "parent", "source", "idea", "sentences", "truth_check",
                                     "uses_new_facts", "n_words", "generation")}
            rec["score_quick_train"] = c["quick"]
            if "rows_all" in c:
                rec["score_8rot_train"] = log_odds_score(c["rows_all"])
                rec["lift_train"] = paired_lift(c["rows_all"], orig["rows_all"])["lift"]
            plq = paired_lift(c["rows_q"], orig["rows_q"])
            rec["lift_train_quick"] = plq["lift"]
            rec["per_query_lift_quick"] = {q: round(x, 4) for q, x in plq["per_query"].items()}
            if "rows_all" in c:
                rec["per_query_lift_8rot"] = {q: round(x, 4) for q, x in paired_lift(c["rows_all"], orig["rows_all"])["per_query"].items()}
            (outdir / f"{c['variant_id']}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        qnum = {q["id"]: i + 1 for i, q in enumerate([q for q in load_queries(QPATH) if q["split"] == TRAIN])}
        for c in top:
            rows_c, rows_o = (c["rows_all"], orig["rows_all"]) if "rows_all" in c else (c["rows_q"], orig["rows_q"])
            c["pq_change"] = {f"question {qnum[q]}": round(100 * x, 1) for q, x in paired_lift(rows_c, rows_o)["per_query"].items()}
        parents = top
        for c in top:
            if "rows_all" in c and c["variant_id"] != "original":
                scored8[c["variant_id"]] = c
        best = top[0]
        best_lift = paired_lift(best["rows_all"], orig["rows_all"])["lift"] if "rows_all" in best else float("nan")
        curve["best_8rot"].append(best["score"])
        curve["mean_top4_8rot"].append(sum(c["score"] for c in top) / len(top))
        curve["pass_rate"].append(len(passed) / max(len(props), 1))
        curve["best_lift_train_pp"].append(100 * best_lift)
        curve["llm_cost_usd"].append(usage["cost_usd"])
        progress(f"search {a.run} gen {g}: passed {len(passed)}/{len(props)}, best {best['variant_id']} "
                 f"score {best['score']:+.3f} (train lift {100 * best_lift:+.1f}pp), "
                 f"LLM ${usage['cost_usd']:.2f}, {time.time() - t0:.0f}s")
        (outdir / "state.json").write_text(json.dumps({
            "generation": g, "parents": [{"variant_id": c["variant_id"], "score": c["score"]} for c in top],
            "usage": usage, "curve": curve}, indent=1), encoding="utf-8")
        if best["score"] > best_so_far + 1e-9:
            best_so_far, stale = best["score"], 0
        else:
            stale += 1
        if a.patience and stale >= a.patience:
            progress(f"search {a.run}: no 8-rotation gain for {stale} generations, stopping after gen {g}")
            break
        if usage["cost_usd"] > COST_STOP_USD * 0.9:
            progress(f"search {a.run}: LLM cost ${usage['cost_usd']:.2f} near the ${COST_STOP_USD} cap, stopping")
            break

    if a.rescore == "fallback":  # fallback steps (2)/(3)
        for c in parents:
            if "rows_all" not in c:
                c["rows_all"] = c["rows_q"] + sc.rows(c, REST_ROTATIONS)
                c["score"] = objective(c["rows_all"], orig["rows_all"])
    best = max(parents, key=lambda c: c["score"])
    if a.dev_top:  # v3 (design note 10, B): pick the final variant on the dev split, never on judge queries
        dev_qs = [q for q in load_queries(QPATH) if q["split"] == "dev"]
        dev_ids = {q["id"] for q in dev_qs}
        orig_dev = [r for r in base_src if r["query_id"] in dev_ids]
        assert len(orig_dev) == 8 * len(dev_qs), "original dev baseline missing"
        top5 = sorted(scored8.values(), key=lambda c: c["score"], reverse=True)[: a.dev_top]
        sel = []
        for c in top5:
            rows = sc.rows(c, QUICK_ROTATIONS + REST_ROTATIONS, dev_qs)
            append_jsonl(RUNS / f"search_{a.run}_dev.jsonl", rows)
            pl = paired_lift(rows, orig_dev)
            sel.append({"variant_id": c["variant_id"], "train_score_pp2": round(c["score"], 2),
                        "dev_score_pp2": round(pp2(rows, orig_dev), 2), "dev_lift_pp": round(100 * pl["lift"], 2)})
            progress(f"search {a.run} dev: {c['variant_id']} train {c['score']:+.1f} dev {sel[-1]['dev_score_pp2']:+.1f}")
        (outdir / "dev_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
        if sel:
            best = scored8[max(sel, key=lambda x: x["dev_score_pp2"])["variant_id"]]
    (outdir / "best.txt").write_text(best["variant_id"], encoding="utf-8")
    log_series(a.experiment, a.run, curve,
               params={"proposer": MODEL, "generations": a.generations, "per_gen": a.per_gen, "keep": a.keep,
                       "rescore": a.rescore, "clip": a.clip, "queries": a.queries, "lam": a.lam, "max_drop": a.max_drop, "preserve": a.preserve, "objective": a.objective, "free_order": a.free_order, "meaning": a.meaning, "fact_table": a.fact_table, "patience": a.patience, "dev_top": a.dev_top, "best": best["variant_id"], "llm_calls": usage["calls"],
                       "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"]},
               tags={"status": "current", "metric_role": "selection (train only)", "selection_or_report": "selection"})
    progress(f"search {a.run} done: best {best['variant_id']} train score {best['score']:+.3f}; "
             f"LLM {usage['calls']} calls, {usage['input_tokens']}+{usage['output_tokens']} tokens, ${usage['cost_usd']:.2f}")


if __name__ == "__main__":
    main()
