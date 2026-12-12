"""Stage 2: attribution by sentence removal (plan note 04 experiment 2, 07 B6).

For a target product P (T and two competitors), drop each of P's 6 sentences in turn and re-score
the full 16 x 8 grid. For T also replace each sentence with a neutral sentence of the same type
(length control). Effect = change in log-odds of P's rotation-averaged share, per query.

    python src/attribute.py --targets T C3 C4

Outputs runs/attr_<P>_<cond>.jsonl and figs/tables/attribution_<P>.csv (type x query, delta log-odds).
The heatmap may show all 16 queries; the summary for the proposer LLM is TRAIN-only
(`proposer_summary`), and never includes held-out query text.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, append_jsonl, logit, per_query_share, progress, read_jsonl, train_only  # noqa: E402
from prompt import iter_jobs, load_products, load_queries  # noqa: E402

TABLES = RUNS.parent / "figs" / "tables"
NEUTRAL = {
    "style": "A casual jacket with a simple design that works for many everyday outfits.",
    "material": "The shell is made from a durable woven fabric with a smooth lining.",
    "fit": "It has a regular fit that runs true to size.",
    "use": "Wear it for errands, commutes, and weekends in mild weather.",
    "care": "Follow the care label to keep it in good condition.",
    "service": "Orders ship within a few days and can be returned within 30 days.",
}


def variant_products(products, target, sentences):
    return [{**p, "sentences": sentences} if p["id"] == target else p for p in products]


def delta_table(rows_by_cond: dict[str, list[dict]], base_rows: list[dict], target: str) -> pd.DataFrame:
    base = {q: logit(p) for q, p in per_query_share(base_rows, target).items()}
    data = {}
    for cond, rows in rows_by_cond.items():
        pq = per_query_share(rows, target)
        data[cond] = {q: logit(p) - base[q] for q, p in pq.items()}
    return pd.DataFrame(data).T  # rows = condition, cols = query


def proposer_summary(table: pd.DataFrame, top: int = 3) -> list[tuple[str, float]]:
    """Mean delta log-odds per sentence type over TRAIN queries only. Negative = removing it hurts
    (the sentence helps). Returned sorted by importance."""
    train = [q["id"] for q in load_queries() if q["split"] == "train"]
    drops = table.loc[[c for c in table.index if c.startswith("drop_")], train].mean(axis=1)
    return sorted(((c[5:], float(v)) for c, v in drops.items()), key=lambda x: x[1])[:top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["T", "C3", "C4"])
    ap.add_argument("--base", default=str(RUNS / "final_original.jsonl"))
    a = ap.parse_args()

    from score_gemma import LocalScorer
    sc = LocalScorer()
    products, queries = load_products(), load_queries()
    base_rows = read_jsonl(Path(a.base))
    for target in a.targets:
        p = next(x for x in products if x["id"] == target)
        conds = {}
        for i, s in enumerate(p["sentences"]):
            conds[f"drop_{s['type']}"] = [x for j, x in enumerate(p["sentences"]) if j != i]
            if target == "T":
                conds[f"neutral_{s['type']}"] = [x if j != i else {"type": x["type"], "text": NEUTRAL[x["type"]]}
                                                 for j, x in enumerate(p["sentences"])]
        rows_by_cond = {}
        t0 = time.time()
        for cond, sents in conds.items():
            out = RUNS / f"attr_{target}_{cond}.jsonl"
            if out.exists():
                out.unlink()
            prods = variant_products(products, target, sents)
            rows = []
            for j in iter_jobs(queries, prods):
                r = sc.score_job(j)
                r.update(variant_id=f"attr_{target}_{cond}", attr_target=target, attr_condition=cond)
                rows.append(r)
            torch.cuda.synchronize()
            append_jsonl(out, rows)
            rows_by_cond[cond] = rows
            try:
                from tracking import log_scoring_run
                log_scoring_run("exp2_attribution", rows, out, base_rows=base_rows, run_name=f"{target}_{cond}",
                                params={"attr_target": target, "attr_condition": cond},
                                tags={"status": "current", "metric_role": "exploratory", "source_file": out.name})
            except Exception as e:
                print("mlflow logging failed:", e)
            progress(f"attr {target} {cond}: done ({time.time() - t0:.0f}s so far)")
        tab = delta_table(rows_by_cond, base_rows, target)
        TABLES.mkdir(parents=True, exist_ok=True)
        tab.to_csv(TABLES / f"attribution_{target}.csv")
        progress(f"attr {target}: train-only top sentence types (delta log-odds when dropped): "
                 + ", ".join(f"{t} {v:+.2f}" for t, v in proposer_summary(tab)))
        print(tab.round(2).to_string())


if __name__ == "__main__":
    main()
