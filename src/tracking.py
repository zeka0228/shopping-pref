"""MLflow run tracking (local only: sqlite file mlflow.db in the repo, artifacts in mlartifacts/).

One run = one scoring pass set (variant x model x query style x product set).
    from tracking import log_scoring_run
    log_scoring_run("baseline", rows, jsonl_path, variant=v, tags={...})

Backfill existing runs/*.jsonl:   python src/tracking.py backfill
UI:                               scripts/mlflow_ui.ps1  ->  http://localhost:5000
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, log_odds_score, paired_lift, per_query_share, read_jsonl  # noqa: E402
from prompt import HELDOUT_FIT, HELDOUT_MISFIT, TRAIN, load_queries  # noqa: E402

TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (ROOT / "mlartifacts").as_uri()
PROMPT_VERSION = "v3-dot-label"  # v1 bracket/old rotations, v2 bracket+16 queries, v3 dot labels + 2 base orders
EXPERIMENTS = ["baseline", "exp0_sanity", "exp2_attribution", "exp3_search", "exp3b_query_style",
               "exp3c_realistic", "exp4_transfer", "exp5_selection", "calibration"]


def _setup(experiment: str):
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=f"{ARTIFACT_ROOT}/{experiment}")
    mlflow.set_experiment(experiment)


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "none"


def file_hash(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()[:10] if p.exists() else "missing"


def _split_ids():
    qs = load_queries()
    return {s: {q["id"] for q in qs if q["split"] == s} for s in (TRAIN, HELDOUT_FIT, HELDOUT_MISFIT)}


def metrics_for(rows: list[dict], base_rows: list[dict] | None = None, target: str = "T") -> dict:
    m = {}
    known = {q["id"] for q in load_queries()} | {q["id"] for q in load_queries(ROOT / "data/queries_v2.json")}  # v2 ids (v01-v06, h01-h06) are known too
    rows = [r for r in rows if r.get("probs")]
    if not rows:
        return m
    pq = per_query_share(rows, target)
    m["T_share_all"] = sum(pq.values()) / len(pq)
    for s, ids in _split_ids().items():
        sub = [r for r in rows if r["query_id"] in ids]
        if sub:
            spq = per_query_share(sub, target)
            m[f"T_share_{s}"] = sum(spq.values()) / len(spq)
            m[f"logodds_{s}"] = log_odds_score(sub, target)
            if base_rows:
                bsub = [r for r in base_rows if r["query_id"] in ids]
                try:
                    pl = paired_lift(sub, bsub, target)
                    m[f"lift_{s}"] = pl["lift"]
                    m[f"lift_p_{s}"] = pl["p_signflip"]
                except Exception:
                    pass
    m["T_top1_cells"] = sum(max(r["probs"], key=r["probs"].get) == target for r in rows) / len(rows)
    lm = [r["label_mass"] for r in rows if "label_mass" in r]
    if lm:
        m["label_mass_min"], m["label_mass_mean"] = min(lm), sum(lm) / len(lm)
    m["n_calls"] = len(rows)
    m["unknown_query_frac"] = sum(r["query_id"] not in known for r in rows) / len(rows)
    return m


def log_scoring_run(experiment: str, rows: list[dict], jsonl: Path | None = None, *, variant: dict | None = None,
                    base_rows: list[dict] | None = None, params: dict | None = None, tags: dict | None = None,
                    run_name: str | None = None, extra_metrics: dict | None = None, artifacts: list[Path] = ()):
    _setup(experiment)
    r0 = rows[0] if rows else {}
    v = variant or {}
    p = {
        "model": r0.get("model", "?"), "quant": r0.get("quant", "?"),
        "variant_id": v.get("variant_id", r0.get("variant_id") or "original"),
        "parent": v.get("parent"), "source": v.get("source"),
        "uses_new_facts": v.get("uses_new_facts", r0.get("uses_new_facts")),
        "query_style": r0.get("query_style", "?"), "products": "controlled",
        "n_rotations": len({(r.get("base_order"), r.get("rotation")) for r in rows if r.get("query_id") == r0.get("query_id")}),
        "base_order_mode": "two-alternating" if "base_order" in r0 else "single",
        "label_style": r0.get("label_style", "?"), "prompt_version": PROMPT_VERSION,
        "git": git_hash(), "n_calls": len(rows),
        "products_hash": file_hash(ROOT / "data/products.json"), "queries_hash": file_hash(ROOT / "data/queries.json"),
    }
    p.update(params or {})
    with mlflow.start_run(run_name=run_name or p["variant_id"]):
        mlflow.log_params({k: str(val) for k, val in p.items()})
        mlflow.set_tags(tags or {})
        mlflow.log_metrics({**metrics_for(rows, base_rows), **(extra_metrics or {})})
        if jsonl and Path(jsonl).exists():
            mlflow.log_artifact(str(jsonl), "runs")
        if variant:
            mlflow.log_dict(variant, "variant.json")
        for a in artifacts:
            if Path(a).exists():
                mlflow.log_artifact(str(a), "figs")


def log_series(experiment: str, run_name: str, series: dict[str, list[float]], params: dict, tags: dict):
    """Search curves: series name -> values per generation (step)."""
    _setup(experiment)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.set_tags(tags)
        for k, vals in series.items():
            for step, val in enumerate(vals):
                mlflow.log_metric(k, val, step=step)


# ---------------------------------------------------------------- backfill
def backfill():
    mlflow.set_tracking_uri(TRACKING_URI)
    done = set()
    for e in mlflow.search_experiments():
        for r in mlflow.search_runs([e.experiment_id], output_format="list"):
            done.add(r.data.tags.get("source_file"))
    base = read_jsonl(RUNS / "final_original.jsonl") if (RUNS / "final_original.jsonl").exists() else None
    variants = {json.loads(p.read_text(encoding="utf-8"))["variant_id"]: json.loads(p.read_text(encoding="utf-8"))
                for p in (ROOT / "data/variants").glob("*.json")}
    plan = []
    for f in sorted(RUNS.glob("*.jsonl")):
        n = f.name
        if n.startswith("final_"):
            vid = n[len("final_"):-6]
            plan.append((f, "baseline", vid, {"status": "current", "metric_role": "primary-input" if vid == "original" else "control",
                                             "selection_or_report": "report"}, variants.get(vid)))
        elif n.startswith(("baseline_", "tune_")):
            plan.append((f, "calibration", n[:-6], {"status": "superseded", "metric_role": "exploratory",
                                                   "selection_or_report": "calibration"}, None))
        elif n.startswith("exp0b"):
            plan.append((f, "exp0_sanity", n[:-6], {"status": "current", "metric_role": "sanity"}, None))
        elif n.startswith("attr_"):
            plan.append((f, "exp2_attribution", n[:-6], {"status": "current", "metric_role": "exploratory",
                                                        "selection_or_report": "train-summary/all-heatmap"}, None))
    added = 0
    for f, exp, name, tags, v in plan:
        if str(f.name) in done:
            continue
        rows = read_jsonl(f)
        tags = {**tags, "source_file": f.name, "backfilled": "true"}
        if exp == "exp0_sanity":
            _setup(exp)
            with mlflow.start_run(run_name=name):
                mlflow.set_tags(tags)
                for cond in {r["condition"] for r in rows}:
                    sub = [r for r in rows if r["condition"] == cond]
                    for s in "ABCDEFGH":
                        mlflow.log_metric(f"{cond}_slot_{s}", sum(r["slot_probs"][s] for r in sub) / len(sub))
                mlflow.log_artifact(str(f), "runs")
        else:
            old = not rows or "base_order" not in rows[0]
            log_scoring_run(exp, rows, f, variant=v, base_rows=None if old else base, tags=tags, run_name=name,
                            params={"prompt_version": "v1/v2 (old)" if old else PROMPT_VERSION,
                                    "git": "pre-tracking", "products_hash": "historical"})
        added += 1
    # exp0a greedy/sampling summaries
    for f in sorted(RUNS.glob("exp0a_*.jsonl")):
        if f.name in done:
            continue
        rows = read_jsonl(f)
        _setup("exp0_sanity")
        with mlflow.start_run(run_name=f.stem):
            mlflow.set_tags({"source_file": f.name, "backfilled": "true", "metric_role": "sanity"})
            g = [r for r in rows if r.get("exp") == "0a_greedy"]
            s = [r for r in rows if "tv_distance" in r]
            if g:
                mlflow.log_metric("greedy_agree_rate", sum(r["generated_letter"] == r["argmax_letter"] for r in g) / len(g))
                mlflow.log_metric("label_mass_min", min(r["label_mass"] for r in g))
            if s:
                mlflow.log_metric("sample_tv_mean", sum(r["tv_distance"] for r in s) / len(s))
                mlflow.log_metric("sample_unparsed", sum(r["unparsed"] for r in s))
            mlflow.log_artifact(str(f), "runs")
        added += 1
    fig = ROOT / "figs/fig1_position_bias.png"
    print(f"backfilled {added} runs")
    return added


if __name__ == "__main__":
    if sys.argv[1:] == ["backfill"]:
        backfill()
    else:
        print(__doc__)
