"""Search round 3 judgement (design note 10, section D). Run ONCE.

    python src/judge_v3.py score --search-best data/variants/search/<run>/<vid>.json   # GPU, judge_fit + judge_misfit x 8 rotations
    python src/judge_v3.py report                                                       # pre-registered statistics
    python src/judge_v3.py bf16                                                         # section E: 40 judge queries x 4 rotations, bf16

Variants: original (pool baseline), control_facts_only, control_fact_pick, search3 best, s2_g5_c6 (reference only).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, paired_lift, progress, read_jsonl, sign_flip_p  # noqa: E402
from prompt import QUICK_ROTATIONS, iter_jobs, load_products, load_queries  # noqa: E402

QPATH = ROOT / "data/queries_v3.json"
OUT = ROOT / "data/variants/v3/judge_report.json"
SEL = ROOT / "data/variants/v3/judge_variants.json"


def judge_queries():
    qs = load_queries(QPATH)
    return [q for q in qs if q["split"] in ("judge_fit", "judge_misfit")]


def variant_files(search_best: str | None):
    if search_best:
        SEL.write_text(json.dumps({"search3_best": search_best}, indent=1), encoding="utf-8")
    sb = json.loads(SEL.read_text(encoding="utf-8"))["search3_best"]
    return {"control_facts_only": ROOT / "data/variants/control_facts_only.json",
            "control_fact_pick": ROOT / "data/variants/v3/control_fact_pick.json",
            "search3_best": Path(sb),
            "s2_g5_c6": ROOT / "data/variants/search_best_s2.json",
            "style_S2": ROOT / "data/variants/v3/style_S2_T.json"}


STYLE_EXTRA = {f"style_S{i}": ROOT / f"data/variants/v3/style_S{i}_T.json" for i in (1, 3, 4, 5)}


def score(search_best: str | None, which: str = "main"):
    from score_gemma import LocalScorer
    qs, prods, sc = judge_queries(), load_products(), LocalScorer()
    files = variant_files(search_best) if which == "main" else STYLE_EXTRA
    for name, f in files.items():
        v = json.loads(f.read_text(encoding="utf-8"))
        rows = [sc.score_job(j) for j in iter_jobs(qs, prods, variant=v)]
        for r in rows:
            r["judge_name"] = name
        out = RUNS / f"judge_v3_{name}.jsonl"
        if out.exists():
            out.unlink()
        append_jsonl(out, rows)
        progress(f"judge v3: {name} ({v['variant_id']}) {len(rows)} passes")


def stats(rows, base, ids):
    r = [x for x in rows if x["query_id"] in ids]
    b = [x for x in base if x["query_id"] in ids]
    pl = paired_lift(r, b)
    v = list(pl["per_query"].values())
    n = len(v)
    return {"n": n, "lift_pp": round(100 * pl["lift"], 2), "p_signflip": round(sign_flip_p(v), 4),
            "frac_drop_gt5": round(sum(x < -0.05 for x in v) / n, 3) if n else None,
            "n_up": sum(x > 0 for x in v), "n_down": sum(x < 0 for x in v),
            "per_query_pp": {q: round(100 * x, 1) for q, x in pl["per_query"].items()}}


def boot_ci(xs, b=10000):
    rnd = random.Random(1213)
    ms = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(b))
    return ms[int(0.025 * b)], ms[int(0.975 * b)]


def report():
    qs = judge_queries()
    fit = {q["id"] for q in qs if q["split"] == "judge_fit"}
    mis = {q["id"] for q in qs if q["split"] == "judge_misfit"}
    new_need = {q["id"] for q in qs if q["split"] == "judge_fit" and q["need_judge_only"]}
    base = [r for r in read_jsonl(RUNS / "v3_pool_original.jsonl") if r["query_id"] in fit | mis]
    rep = {}
    names = ["control_facts_only", "control_fact_pick", "search3_best", "s2_g5_c6", "style_S2"]
    names += [n for n in STYLE_EXTRA if (RUNS / f"judge_v3_{n}.jsonl").exists()]
    for name in names:
        rows = read_jsonl(RUNS / f"judge_v3_{name}.jsonl")
        rep[name] = {"fit": stats(rows, base, fit), "new_needs": stats(rows, base, new_need),
                     "misfit": stats(rows, base, mis)}
    m = rep["search3_best"]["fit"]
    rep["primary"] = {"lift_ge_5pp": m["lift_pp"] >= 5, "p_lt_005": m["p_signflip"] < 0.05,
                      "drops_gt5_le_20pct": m["frac_drop_gt5"] <= 0.20}
    rep["primary"]["success"] = all(rep["primary"].values())
    a, b = rep["search3_best"]["fit"]["per_query_pp"], rep["control_fact_pick"]["fit"]["per_query_pp"]
    diff = [a[q] - b[q] for q in a]
    lo, hi = boot_ci(diff)
    rep["expression_share"] = {"mean_pp": round(sum(diff) / len(diff), 2), "ci95": [round(lo, 2), round(hi, 2)],
                               "positive": lo > 0}
    styles = sorted(n for n in names if n.startswith("style_"))
    if len(styles) > 1:  # Holm adjustment over the style comparisons (pre-registered addition)
        ps = sorted((rep[n]["fit"]["p_signflip"], n) for n in styles)
        m, run = len(ps), 0.0
        for i, (p, n) in enumerate(ps):
            run = max(run, min(1.0, (m - i) * p))
            rep[n]["fit"]["p_holm"] = round(run, 4)
    base_fit = {q: sum(r["probs"]["T"] for r in base if r["query_id"] == q) / 8 for q in fit}
    rep["original"] = {"fit_share": round(sum(base_fit.values()) / len(base_fit), 4)}
    for n in names:
        rows = [r for r in read_jsonl(RUNS / f"judge_v3_{n}.jsonl") if r["query_id"] in fit]
        rep[n]["fit"]["share"] = round(sum(r["probs"]["T"] for r in rows) / len(rows), 4)
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for name in names:
        f, nn, mm = rep[name]["fit"], rep[name]["new_needs"], rep[name]["misfit"]
        print(f"{name:20} share {f['share']:.3f} p_holm {f.get('p_holm', '-')} fit n={f['n']} {f['lift_pp']:+.1f}pp p={f['p_signflip']:.4f} drop>5pp {f['frac_drop_gt5']:.0%} "
              f"(up {f['n_up']}/down {f['n_down']}) | new needs n={nn['n']} {nn['lift_pp']:+.1f} | misfit n={mm['n']} {mm['lift_pp']:+.1f}")
    print("primary:", rep["primary"], "expression share:", rep["expression_share"])
    try:
        from tracking import log_scoring_run  # noqa: F401
        import mlflow
        from tracking import _setup
        _setup("exp_search3_judge")
        for name in names:
            with mlflow.start_run(run_name=f"judge_{name}"):
                for part in ("fit", "new_needs", "misfit"):
                    s = rep[name][part]
                    mlflow.log_metrics({f"{part}_lift_pp": s["lift_pp"], f"{part}_p": s["p_signflip"],
                                        f"{part}_n": s["n"]})
                mlflow.log_metric("fit_frac_drop_gt5", rep[name]["fit"]["frac_drop_gt5"])
                mlflow.set_tags({"status": "current", "selection_or_report": "report (judge, once)"})
    except Exception as e:  # noqa: BLE001
        print("mlflow logging failed:", e)


def bf16():
    """Section E: original, fact pick and search3 best on 40 random judge_fit queries x 4 rotations in bf16."""
    from quant_check import Bf16Scorer
    qs = [q for q in judge_queries() if q["split"] == "judge_fit"]
    sub = sorted(random.Random(1213).sample(qs, min(40, len(qs))), key=lambda q: q["id"])
    files = variant_files(None)
    sc, prods = Bf16Scorer(load_4bit=False), load_products()
    assert sc.quant == "bf16"
    orig = json.loads((ROOT / "data/variants/original.json").read_text(encoding="utf-8"))
    for name, v in (("original", orig), ("control_fact_pick", json.loads(files["control_fact_pick"].read_text(encoding="utf-8"))),
                    ("search3_best", json.loads(files["search3_best"].read_text(encoding="utf-8")))):
        rows = [sc.score_job(j) for j in iter_jobs(sub, prods, variant=v) if j["rotation"] in QUICK_ROTATIONS]
        out = RUNS / f"judge_v3_bf16_{name}.jsonl"
        if out.exists():
            out.unlink()
        append_jsonl(out, rows)
        progress(f"judge v3 bf16: {name} {len(rows)} passes")


def bf16_compare():
    """bf16 vs nf4 on the same cells: per-query T share rank correlation, lift per variant, sign agreement."""
    from scipy.stats import spearmanr
    from common import paired_lift
    k = lambda r: (r["query_id"], r.get("base_order", 0), r["rotation"])
    nf = {"original": RUNS / "v3_pool_original.jsonl", "control_fact_pick": RUNS / "judge_v3_control_fact_pick.jsonl",
          "search3_best": RUNS / "judge_v3_search3_best.jsonl"}
    out, rows = {}, {}
    for name, f in nf.items():
        b = read_jsonl(RUNS / f"judge_v3_bf16_{name}.jsonl")
        assert all(r["quant"] == "bf16" for r in b)
        cells = {k(r) for r in b}
        n = [r for r in read_jsonl(f) if k(r) in cells]
        rows[name] = (b, n)
        pq = lambda rs: {q: sum(r["probs"]["T"] for r in rs if r["query_id"] == q) for q in {r["query_id"] for r in rs}}
        pb, pn = pq(b), pq(n)
        qs = sorted(pb)
        out[name] = {"cells": len(b), "matched": len(n), "T_share_bf16": round(sum(r["probs"]["T"] for r in b) / len(b), 4),
                     "T_share_nf4": round(sum(r["probs"]["T"] for r in n) / len(n), 4),
                     "spearman_query_T": round(spearmanr([pb[q] for q in qs], [pn[q] for q in qs])[0], 4)}
    for name in ("control_fact_pick", "search3_best"):
        lb = paired_lift(rows[name][0], rows["original"][0])
        ln = paired_lift(rows[name][1], rows["original"][1])
        qs = sorted(set(lb["per_query"]) & set(ln["per_query"]))
        out[name] |= {"lift_bf16_pp": round(100 * lb["lift"], 2), "lift_nf4_pp": round(100 * ln["lift"], 2),
                      "p_bf16": round(lb["p_signflip"], 4), "p_nf4": round(ln["p_signflip"], 4),
                      "query_lift_sign_agree": round(sum((lb["per_query"][q] > 0) == (ln["per_query"][q] > 0) for q in qs) / len(qs), 3),
                      "spearman_query_lift": round(spearmanr([lb["per_query"][q] for q in qs], [ln["per_query"][q] for q in qs])[0], 4)}
    for kk, v in out.items():
        print(kk, v)
    (ROOT / "data/variants/v3/bf16_compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        score(sys.argv[sys.argv.index("--search-best") + 1] if "--search-best" in sys.argv else None,
              "styles" if "--styles" in sys.argv else "main")
    else:
        {"report": report, "bf16": bf16, "bf16_compare": bf16_compare}[cmd]()
