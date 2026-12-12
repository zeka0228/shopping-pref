"""Does the fake-T shelf result hold on Qwen3-4B-Instruct-2507 (nf4)?

    USE_HUB_KERNELS=NO python src/qwen_shelf.py score
    python src/qwen_shelf.py report

Pre-registered (DEVLOG 20:45, before scoring): main comparison facts-only vs original on 40 random judge_fit queries
(seed 1213) x QUICK rotations; question = same direction and similar size as Gemma on the same cells. Variants are the
fixed 13차 files; nothing is generated or selected. Letter-probability reading is checked first (label_mass); if it
fails (median < 0.9) the run stops and that is reported.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, paired_lift, progress, read_jsonl  # noqa: E402
from judge_v3 import judge_queries  # noqa: E402
from prompt import QUICK_ROTATIONS, iter_jobs, load_products  # noqa: E402

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
VARIANTS = {"original": ROOT / "data/variants/original.json",
            "control_facts_only": ROOT / "data/variants/control_facts_only.json",
            "control_fact_pick": ROOT / "data/variants/v3/control_fact_pick.json",
            "style_S2": ROOT / "data/variants/v3/style_S2_T.json",
            "style_S1": ROOT / "data/variants/v3/style_S1_T.json"}
GEMMA = {"original": RUNS / "v3_pool_original.jsonl", "control_facts_only": RUNS / "judge_v3_control_facts_only.jsonl",
         "control_fact_pick": RUNS / "judge_v3_control_fact_pick.jsonl", "style_S2": RUNS / "judge_v3_style_S2.jsonl",
         "style_S1": RUNS / "judge_v3_style_S1.jsonl"}


def subset():
    qs = [q for q in judge_queries() if q["split"] == "judge_fit"]
    return sorted(random.Random(1213).sample(qs, min(40, len(qs))), key=lambda q: q["id"])


def score():
    from score_gemma import LocalScorer
    sc, prods, sub = LocalScorer(MODEL), load_products(), subset()
    assert sc.quant == "nf4"
    for name, f in VARIANTS.items():
        v = json.loads(f.read_text(encoding="utf-8"))
        rows = [sc.score_job(j) for j in iter_jobs(sub, prods, variant=v) if j["rotation"] in QUICK_ROTATIONS]
        out = RUNS / f"qwen_shelf_{name}.jsonl"
        if out.exists():
            out.unlink()
        append_jsonl(out, rows)
        lm = statistics.median(r["label_mass"] for r in rows)
        progress(f"qwen shelf: {name} {len(rows)} passes, median label_mass {lm:.3f}")
        if name == "original" and lm < 0.9:
            progress("qwen shelf: letter reading fails on Qwen (median label_mass < 0.9); stopping")
            return


def report():
    from scipy.stats import spearmanr
    k = lambda r: (r["query_id"], r.get("base_order", 0), r["rotation"])
    q = {n: read_jsonl(RUNS / f"qwen_shelf_{n}.jsonl") for n in VARIANTS}
    cells = {k(r) for r in q["original"]}
    g = {n: [r for r in read_jsonl(f) if k(r) in cells] for n, f in GEMMA.items()}
    out = {"n_queries": len({r["query_id"] for r in q["original"]}), "cells": len(cells),
           "qwen_label_mass_min": round(min(r["label_mass"] for r in q["original"]), 4),
           "qwen_T_share_original": round(sum(r["probs"]["T"] for r in q["original"]) / len(q["original"]), 4),
           "gemma_T_share_original": round(sum(r["probs"]["T"] for r in g["original"]) / len(g["original"]), 4)}
    for n in list(VARIANTS)[1:]:
        lq, lg = paired_lift(q[n], q["original"]), paired_lift(g[n], g["original"])
        qs = sorted(set(lq["per_query"]) & set(lg["per_query"]))
        out[n] = {"qwen_lift_pp": round(100 * lq["lift"], 2), "qwen_p": round(lq["p_signflip"], 4),
                  "qwen_frac_drop_gt5": round(sum(x < -0.05 for x in lq["per_query"].values()) / len(lq["per_query"]), 3),
                  "gemma_lift_pp": round(100 * lg["lift"], 2), "gemma_p": round(lg["p_signflip"], 4),
                  "query_lift_spearman": round(float(spearmanr([lq["per_query"][x] for x in qs],
                                                               [lg["per_query"][x] for x in qs])[0]), 3)}
        print(n, out[n])
    print({kk: v for kk, v in out.items() if not isinstance(v, dict)})
    (ROOT / "data/qwen_shelf_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
