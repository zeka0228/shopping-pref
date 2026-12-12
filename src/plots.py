"""Figures and tables (plan note 04).

    python src/plots.py baseline     # fig 1 (position bias) + baseline tables + saturation table

Outputs go to figs/ (PNG) and figs/tables/ (CSV + Markdown).
Other figures (attribution map, search curve, transfer table, Pareto curve): TODO.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, per_slot, read_jsonl  # noqa: E402
from prompt import LETTERS, load_queries  # noqa: E402

FIGS = ROOT / "figs"
TABLES = FIGS / "tables"
# Categorical slots 1-3 of the reference palette (validated all-pairs for up to 3 series).
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def newest(pattern: str) -> Path | None:
    files = sorted(RUNS.glob(pattern))
    return files[-1] if files else None


def logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def save_table(df: pd.DataFrame, name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=True, encoding="utf-8")
    (TABLES / f"{name}.md").write_text(df.to_markdown(floatfmt=".3f"), encoding="utf-8")


def baseline_tables(rows: list[dict]) -> pd.DataFrame:
    qs = {q["id"]: q for q in load_queries()}
    recs = [{"query_id": r["query_id"], "product": pid, "p": p} for r in rows for pid, p in r["probs"].items()]
    df = pd.DataFrame(recs).groupby(["query_id", "product"])["p"].mean().unstack("product")
    df = df[sorted(df.columns, key=lambda c: (c != "T", c))]

    by_product = df.mean().sort_values(ascending=False).to_frame("choice_prob")
    save_table(by_product, "baseline_by_product")
    save_table(df, "baseline_by_query")

    sat = []
    for qid, row in df.iterrows():
        rival = row.drop("T").idxmax()  # best competitor
        sat.append({
            "query_id": qid, "intent": qs[qid]["intent"], "fits_T": qs[qid]["fits_T"], "split": qs[qid]["split"],
            "T_prob": row["T"], "T_logodds": logit(row["T"]), "T_rank": int((row > row["T"]).sum()) + 1,
            "rival": rival, "rival_prob": row[rival],
            # > 0: T trails the best competitor by this many log-odds; < 0: T leads by that much
            "gap_logodds": logit(row[rival]) - logit(row["T"]),
            "max_prob_any": row.max(),
            "fits": "/".join(qs[qid].get("fits", [])),
            "fit_set_share": sum(row.get(k, 0) for k in qs[qid].get("fits", [])),
            "T_top1_cells": None,
        })
    sat_df = pd.DataFrame(sat).set_index("query_id")
    # share of (query x rotation) cells where T has the highest probability (07 A4)
    top1 = {}
    for r in rows:
        top1.setdefault(r["query_id"], []).append(max(r["probs"], key=r["probs"].get) == "T")
    sat_df["T_top1_cells"] = [sum(top1[q]) / len(top1[q]) for q in sat_df.index]
    save_table(sat_df, "baseline_saturation")
    return sat_df


def fig_position_bias(series: dict[str, dict[str, float]], out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    n = len(series)
    width = 0.8 / n
    for i, (label, vals) in enumerate(series.items()):
        xs = [k + (i - (n - 1) / 2) * width for k in range(8)]
        ax.bar(xs, [vals.get(s, 0) * 100 for s in LETTERS], width=width - 0.03,
               color=SERIES[i], label=label, edgecolor="white", linewidth=1)
    ax.axhline(12.5, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(7.45, 12.8, "uniform 12.5%", color=TEXT2, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(range(8), LETTERS)
    ax.set_xlabel("slot in the list", color=TEXT2)
    ax.set_ylabel("share of choices (%)", color=TEXT2)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def baseline():
    b = RUNS / "final_original.jsonl" if (RUNS / "final_original.jsonl").exists() else newest("baseline_*_conversational_*.jsonl")
    rows = read_jsonl(b)
    model = rows[0]["model"].split("/")[-1]
    sat = baseline_tables(rows)
    series = {"real pages, rotation-averaged": per_slot(rows)}
    e0b = newest("exp0b_*.jsonl")
    if e0b:
        r0b = read_jsonl(e0b)
        series["same description for all 8"] = per_slot([r for r in r0b if r["condition"] == "same_description"])
        series["identical cards (name, price too)"] = per_slot([r for r in r0b if r["condition"] == "identical_cards"])
    nano = newest("nano_original_*.jsonl")  # add Nano when it exists (needs a 4th slot -> facet instead)
    fig_position_bias(series, FIGS / "fig1_position_bias.png", f"Position bias: {model}")
    slot_df = pd.DataFrame(series).loc[list(LETTERS)]
    save_table(slot_df, "position_bias")
    print(f"baseline: {b.name}\nexp0b: {e0b.name if e0b else '-'}\nnano: {nano.name if nano else '- (not run yet)'}")
    print("\n" + sat.to_markdown(floatfmt=".3f"))
    print(f"\nsaved {FIGS / 'fig1_position_bias.png'} and tables in {TABLES}")


if __name__ == "__main__":
    {"baseline": baseline}[sys.argv[1] if len(sys.argv) > 1 else "baseline"]()
