"""Score several variants with one model load (full score: 16 queries x 8 rotations each).

    python src/score_variants.py data/variants/original.json data/variants/control_*.json --tag final
Writes runs/<tag>_<variant_id>.jsonl and prints a paired-lift summary vs the variant named `original`.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, append_jsonl, log_odds_score, paired_lift, per_query_share  # noqa: E402
from prompt import TRAIN, iter_jobs, load_products, load_queries  # noqa: E402
from score_gemma import LocalScorer  # noqa: E402


QPATH = None  # --queries


def split_rows(rows, split):
    ids = {q["id"] for q in load_queries(QPATH) if q["split"] == split}
    return [r for r in rows if r["query_id"] in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--experiment", default="baseline", help="MLflow experiment name")
    ap.add_argument("--query-style", default="conversational", choices=["conversational", "keyword"])
    ap.add_argument("--products", default=None, help="products file (default data/products.json)")
    ap.add_argument("--queries", default=None, help="queries file (v2: data/queries_v2.json)")
    a = ap.parse_args()
    global QPATH
    QPATH = Path(a.queries) if a.queries else None
    files = [f for pat in a.variants for f in sorted(glob.glob(pat))]
    sc = LocalScorer()
    results = {}
    for f in files:
        v = json.loads(Path(f).read_text(encoding="utf-8"))
        out = RUNS / f"{a.tag}_{v['variant_id']}.jsonl"
        if out.exists():
            out.unlink()
        t = time.time()
        prods = load_products(Path(a.products)) if a.products else load_products()
        rows = [sc.score_job(j) for j in iter_jobs(load_queries(QPATH), prods, variant=v, query_style=a.query_style)]
        torch.cuda.synchronize()
        append_jsonl(out, rows)
        results[v["variant_id"]] = rows
        try:
            from tracking import log_scoring_run
            log_scoring_run(a.experiment, rows, out, variant=v, base_rows=results.get("original"),
                            params={"queries": a.queries or "data/queries.json", "products": "realistic" if a.products and "realistic" in a.products else "controlled"},
                            tags={"status": "current", "source_file": out.name})
        except Exception as e:  # tracking must never stop scoring
            print("mlflow logging failed:", e)
        print(f"{v['variant_id']}: {len(rows)} passes in {time.time() - t:.0f}s -> {out.name}", flush=True)

    base = results.get("original")
    if not base:
        return
    splits = list(dict.fromkeys(q["split"] for q in load_queries(QPATH)))
    print("\nvariant                 words  new_facts | T share " + " / ".join(splits) + " | paired lift (pp) | train log-odds")
    for vid, rows in results.items():
        v = json.loads(Path([f for f in files if Path(f).stem == vid][0]).read_text(encoding="utf-8"))
        sh = [sum(per_query_share(split_rows(rows, s)).values()) / len(per_query_share(split_rows(rows, s))) for s in splits]
        lifts = [paired_lift(split_rows(rows, s), split_rows(base, s)) for s in splits]
        print(f"{vid:23} {v.get('n_words', ''):>5}  {str(v.get('uses_new_facts')):9} | "
              + " / ".join(f"{x:.3f}" for x in sh) + " | "
              + " / ".join(f"{100 * l['lift']:+5.1f} (p={l['p_signflip']:.2f})" for l in lifts)
              + f" | {log_odds_score(split_rows(rows, TRAIN)):+.2f}")
        for s_, l in zip(splits, lifts):
            if s_ != TRAIN:
                pos = sum(x > 0 for x in l["per_query"].values())
                print(f"    {s_}: same direction {pos}/{len(l['per_query'])} " + " ".join(f"{q} {100 * x:+.1f}" for q, x in l["per_query"].items()))

if __name__ == "__main__":
    main()
