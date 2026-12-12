"""Experiment 7 (real-product case, exploratory demo): 8 real products, no T.

    python src/exp7.py baseline   # 28 queries x 8 rotations on products_real8.json -> runs/exp7_base.jsonl + table
Client choice: the product with the lowest share on the queries it fits (data/exp7/fits.json, judged from its
own page facts), excluding products that fit too few queries to be optimised (need >= 3 train + 3 test fits).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, ROOT, append_jsonl, per_query_share, progress, read_jsonl  # noqa: E402
from prompt import iter_jobs, load_products, load_queries  # noqa: E402

PRODUCTS = ROOT / "data/realistic/products_real8.json"
QUERIES = ROOT / "data/queries_v2.json"
BASE = RUNS / "exp7_base.jsonl"


def baseline():
    from score_gemma import LocalScorer
    sc = LocalScorer()
    prods, qs = load_products(PRODUCTS), load_queries(QUERIES)
    if BASE.exists():
        BASE.unlink()
    rows = [sc.score_job(j) for j in iter_jobs(qs, prods, target="R1")]
    append_jsonl(BASE, rows)
    progress(f"exp7 baseline: {len(rows)} passes -> {BASE.name}")
    try:
        from tracking import log_scoring_run
        log_scoring_run("exp7_real_case", rows, BASE, params={"products": "real8", "queries": "queries_v2"},
                        tags={"status": "current", "source_file": BASE.name, "stage": "baseline"}, run_name="exp7_baseline")
    except Exception as e:
        print("mlflow logging failed:", e)
    table()


def table():
    prods, qs = load_products(PRODUCTS), load_queries(QUERIES)
    rows = read_jsonl(BASE)
    fits = json.loads((ROOT / "data/exp7/fits.json").read_text(encoding="utf-8"))
    out = []
    for p in prods:
        pq = per_query_share(rows, p["id"])
        fq = [q["id"] for q in qs if fits[p["id"]].get(q["id"], {}).get("fits")]
        nf = [q["id"] for q in qs if q["id"] not in fq]
        fit_share = sum(pq[q] for q in fq) / len(fq) if fq else float("nan")
        out.append({"id": p["id"], "name": p["name"], "price": p["price"], "rating": p["rating"],
                    "reviews": p["reviews"], "overall": sum(pq.values()) / len(pq), "n_fit": len(fq),
                    "share_on_fit": fit_share, "share_on_nonfit": sum(pq[q] for q in nf) / max(len(nf), 1),
                    "fit_queries": fq, "per_query": {q: round(pq[q], 3) for q in pq}})
    out.sort(key=lambda r: r["share_on_fit"])
    print(f"{'id':3} {'name':26} {'price':>7} {'rate':>4} {'rev':>5} | overall  n_fit  on_fit  on_nonfit")
    for r in out:
        print(f"{r['id']:3} {r['name']:26} {r['price']:7.2f} {r['rating']:4} {r['reviews']:5} | "
              f"{r['overall']:.3f}  {r['n_fit']:5}  {r['share_on_fit']:.3f}  {r['share_on_nonfit']:.3f}")
    (ROOT / "data/exp7/baseline_table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"baseline": baseline, "table": table}[sys.argv[1]]()
