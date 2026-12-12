"""Stage 4/5 analysis: transfer, candidate selection, the three variants, Pareto.
(Named select_variants.py, not select.py, so it does not shadow the stdlib `select` module.)

Rules fixed before running (plan note 04, 07):
- Selection uses TRAIN rows only (common.train_only / assert_train_only). Held-out numbers are
  reported only for the finalised variants.
- Lifts are paired by (query, base_order, rotation) cell against the original (common.paired_lift).
- Per-candidate transfer RATIOS are never computed. Per candidate: lift with an error bar, and a
  Spearman rho with its CI across candidates. Main transfer metric = bundle lift:
  pool the calls of the Gemma-train top-8 candidates (and the bottom bundle) and take the mean
  paired lift vs original per model. Transfer rate per model = top-bundle lift on that model /
  top-bundle lift on Gemma (one number per model).
- Gemma vs Nano: also compute Gemma shares renormalised over its top-k letters (k = Nano topK).
- Success criterion (pre-registered): Gemma heldout_fit mean lift >= +5 pp AND the same direction
  in at least 5 of the 6 heldout_fit queries.

TODO when the search has produced candidates: Pareto frontier with split-half validation
(odd rotations choose, even rotations draw), error bars per point.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import assert_train_only, paired_lift, spearman_ci, train_only  # noqa: E402
from prompt import HELDOUT_FIT, load_queries  # noqa: E402

N_NANO_VARIANTS = 8          # top 4, middle 2, controls 2
N_TRANSFER_CANDIDATES = 20   # top 8, middle 2-3, ablations 3-4, bottom 3, controls 4
SUCCESS_MIN_LIFT = 0.05
SUCCESS_MIN_SAME_DIR = 5     # of 6 heldout_fit queries


def candidate_scores(gemma_rows: dict[str, list[dict]], original: list[dict]) -> dict[str, float]:
    """Gemma TRAIN paired lift per candidate (the only score used for choosing)."""
    base = train_only(original)
    return {vid: paired_lift(assert_train_only(train_only(rows)), base)["lift"] for vid, rows in gemma_rows.items()}


def pick_transfer_candidates(scores: dict[str, float], parents: dict[str, str], ablations: list[str],
                             controls: list[str], seed: int = 0) -> list[str]:
    """Top 8, middle 2-3, ablation variants 3-4 (low end), bottom 3, controls 4; prefer distinct parents."""
    ranked = sorted(scores, key=scores.get, reverse=True)

    def distinct(pool, k):
        out, seen = [], set()
        for v in pool:
            if parents.get(v, v) not in seen:
                out.append(v); seen.add(parents.get(v, v))
            if len(out) == k:
                return out
        return out + [v for v in pool if v not in out][: k - len(out)]

    top = distinct(ranked, 8)
    rest = [v for v in ranked if v not in top]
    mid_pool = rest[len(rest) // 3: 2 * len(rest) // 3]
    mid = distinct(random.Random(seed).sample(mid_pool, len(mid_pool)), 3)
    bottom = distinct(list(reversed([v for v in rest if v not in mid])), 3)
    return top + mid + ablations[:4] + bottom + controls[:4]


def pick_nano(scores: dict[str, float], transfer: list[str], controls: list[str]) -> list[str]:
    ranked = [v for v in sorted(scores, key=scores.get, reverse=True) if v in transfer and v not in controls]
    top, middle = ranked[:4], ranked[len(ranked) // 2 - 1: len(ranked) // 2 + 1]
    return top + middle + controls[:2]


def bundle_transfer(model_rows: dict[str, dict[str, list[dict]]], original: dict[str, list[dict]],
                    bundle: list[str], topk: dict[str, int] | None = None) -> dict[str, dict]:
    """Pool the calls of `bundle` per model; mean paired lift vs that model's original rows.
    model_rows[model][variant] -> rows (train rows only for selection-facing numbers)."""
    out = {}
    for m, by_v in model_rows.items():
        pooled = [r for v in bundle for r in by_v.get(v, [])]
        k = (topk or {}).get(m)
        out[m] = paired_lift(train_only(pooled), train_only(original[m]), topk=k)
    g = out.get("gemma", {}).get("lift")
    for m in out:
        out[m]["transfer_rate"] = (out[m]["lift"] / g) if g and m != "gemma" else None
    return out


def candidate_spearman(gemma_lift: dict[str, float], other_lift: dict[str, float]):
    common = [v for v in gemma_lift if v in other_lift]
    return spearman_ci([gemma_lift[v] for v in common], [other_lift[v] for v in common])


def three_variants(lifts: dict[str, dict[str, dict]], nano: str = "nano") -> dict[str, str]:
    """lifts[variant][model] = paired_lift(...) on TRAIN rows. 'Not significantly negative' replaces
    'lift >= 0' (07 B3): a model counts as negative only if its sign-flip p < 0.05 and lift < 0."""
    def ok(v):
        return all(not (d["lift"] < 0 and d["p_signflip"] < 0.05) for d in lifts[v].values())

    def others(v):
        xs = [d["lift"] for m, d in lifts[v].items() if m != nano]
        return sum(xs) / len(xs)

    cand = [v for v in lifts if ok(v)]
    return {
        "universal": max(cand, key=lambda v: sum(d["lift"] for d in lifts[v].values()) / len(lifts[v])),
        "nano": max((v for v in lifts if nano in lifts[v]), key=lambda v: lifts[v][nano]["lift"]),
        "compromise": max((v for v in cand if nano in lifts[v]),
                          key=lambda v: 0.6 * lifts[v][nano]["lift"] + 0.4 * others(v)),
    }


def success(final_rows: list[dict], original_rows: list[dict]) -> dict:
    """Pre-registered criterion on Gemma heldout_fit (report-only, finalised variant)."""
    ids = {q["id"] for q in load_queries() if q["split"] == HELDOUT_FIT}
    res = paired_lift([r for r in final_rows if r["query_id"] in ids], [r for r in original_rows if r["query_id"] in ids])
    same = sum(1 for x in res["per_query"].values() if x > 0)
    res["same_direction"] = same
    res["pass"] = res["lift"] >= SUCCESS_MIN_LIFT and same >= SUCCESS_MIN_SAME_DIR
    return res


if __name__ == "__main__":
    print(__doc__)
