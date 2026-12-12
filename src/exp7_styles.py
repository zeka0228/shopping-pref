"""Experiment 7 (exploratory): R8 wording-only style versions S1-S5 on the real 8-product shelf.

    python src/exp7_styles.py score    # 5 styles x 28 queries x 8 rotations, R8 text replaced (GPU)
    python src/exp7_styles.py report   # R8 share vs original R8, fitting / non-fitting queries, per query

Pairing is by (query, product order): the baseline run rotated R1 through the slots, this run rotates R8, and
both cover the same 8 cyclic shifts of each base order, so every cell has an exact partner.
Style texts are derived from the seller page and stay local (data/exp7/local, git-ignored).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, progress, read_jsonl, sign_flip_p  # noqa: E402
from prompt import iter_jobs, load_products, load_queries  # noqa: E402

PRODUCTS = ROOT / "data/realistic/products_real8.json"
QUERIES = ROOT / "data/queries_v2.json"
STYLES = ["style_S1", "style_S2", "style_S3", "style_S4", "style_S5"]
FIT = ROOT / "data/exp7/r8_fit_fixed.json"
RAIN = ["q03", "q09"]


def score():
    from score_gemma import LocalScorer
    qs, prods, sc = load_queries(QUERIES), load_products(PRODUCTS), LocalScorer()
    for st in STYLES:
        v = json.loads((ROOT / f"data/exp7/local/{st}_R8.json").read_text(encoding="utf-8"))
        rows = [sc.score_job(j) for j in iter_jobs(qs, prods, variant=v, target="R8")]
        out = RUNS / f"exp7_{st}_R8.jsonl"
        if out.exists():
            out.unlink()
        append_jsonl(out, rows)
        progress(f"exp7 styles: {st} {len(rows)} passes")


def share(rows):
    k = lambda r: (r["query_id"], tuple(r["order"]))
    return {k(r): r["probs"]["R8"] for r in rows}


def report():
    base = share(read_jsonl(RUNS / "exp7_base.jsonl"))
    fit = set(json.loads(FIT.read_text(encoding="utf-8"))["fits"])
    qids = sorted({q for q, _ in base})
    words = {}
    out = {"fit_queries": sorted(fit), "styles": {}}
    bq = {q: sum(v for (qq, _), v in base.items() if qq == q) / 8 for q in qids}
    out["original"] = {"fit": sum(bq[q] for q in fit) / len(fit),
                       "nonfit": sum(bq[q] for q in qids if q not in fit) / (len(qids) - len(fit)),
                       "per_query": {q: round(bq[q], 3) for q in qids}}
    for st in STYLES:
        v = share(read_jsonl(RUNS / f"exp7_{st}_R8.jsonl"))
        assert set(v) == set(base), "cells do not pair"
        lq = {q: sum(v[c] - base[c] for c in base if c[0] == q) / 8 for q in qids}
        vq = {q: sum(x for c, x in v.items() if c[0] == q) / 8 for q in qids}
        f = [lq[q] for q in fit]
        nf = [lq[q] for q in qids if q not in fit]
        vj = json.loads((ROOT / f"data/exp7/local/{st}_R8.json").read_text(encoding="utf-8"))
        sents = [s["text"] for s in vj["sentences"]]
        words[st] = vj["n_words"]
        out["styles"][st] = {
            "n_words": vj["n_words"], "n_sentences": len(sents), "mean_sentence_words": round(vj["n_words"] / len(sents), 1),
            "share_fit": round(sum(vq[q] for q in fit) / len(fit), 4),
            "lift_fit_pp": round(100 * sum(f) / len(f), 2), "p_fit": round(sign_flip_p(f), 4),
            "up_fit": sum(x > 0 for x in f), "lift_nonfit_pp": round(100 * sum(nf) / len(nf), 2),
            "rain_queries": {q: [round(bq[q], 3), round(vq[q], 3)] for q in RAIN},
            "per_query_share": {q: round(vq[q], 3) for q in qids}}
        s = out["styles"][st]
        print(f"{st}: {s['n_words']}w {s['n_sentences']}s | fit share {out['original']['fit']:.3f} -> {s['share_fit']:.3f} "
              f"({s['lift_fit_pp']:+.1f}pp, p={s['p_fit']:.3f}, up {s['up_fit']}/{len(f)}) | nonfit {s['lift_nonfit_pp']:+.1f}pp | "
              f"rain {s['rain_queries']}")
    (ROOT / "data/exp7/styles_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    try:
        import mlflow
        from tracking import _setup
        _setup("exp7_real_case")
        for st, s in out["styles"].items():
            with mlflow.start_run(run_name=f"R8_{st}"):
                mlflow.log_metrics({k: s[k] for k in ("share_fit", "lift_fit_pp", "p_fit", "lift_nonfit_pp", "n_words")})
                mlflow.set_tags({"status": "current", "result": "exploratory", "target": "R8"})
    except Exception as e:  # noqa: BLE001
        print("mlflow logging failed:", e)


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
