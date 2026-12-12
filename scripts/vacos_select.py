"""VACOS_NLQ (GESIS, CC BY-NC-SA 3.0, non-commercial research only) — human-written jacket need descriptions.

    python scripts/vacos_select.py select     # 60 random jacket texts (seed 1213) -> data/vacos_ids.json (ids only)
    python scripts/vacos_select.py label      # fit labels on the fake-T shelf (relaxed rule, same judge as queries_v3)
    python scripts/vacos_select.py score      # original + baseline filter, then facts-only, fact-pick, style_S2 (GPU)
    python scripts/vacos_select.py report

Source: https://git.gesis.org/papenmaa/chiir21_naturallanguagequeries (VACOS_NLQ_v1), Papenmeier, Kern, Hienert,
Sliwa, Aker, Fuhr: "Dataset of Natural Language Queries for E-Commerce" (CHIIR 2021, arXiv:2302.06355).
Raw texts stay in data/external/vacos/ (git-ignored). Not to be used, nor anything derived from it, at a
commercial stage (user decision 19:19).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
RAW = ROOT / "data/external/vacos/VACOS_NLQ_data.jsonl"
IDS = ROOT / "data/vacos_ids.json"
LOCAL = ROOT / "data/external/vacos/vacos_queries.json"
RUNS = ROOT / "runs"
SEED = 1213
VARIANTS = {"control_facts_only": ROOT / "data/variants/control_facts_only.json",
            "control_fact_pick": ROOT / "data/variants/v3/control_fact_pick.json",
            "style_S2": ROOT / "data/variants/v3/style_S2_T.json"}


def select():
    rows = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines()]
    jackets = sorted((r for r in rows if r["domain"] == "jacket"), key=lambda r: r["ID"])
    pick = sorted(random.Random(SEED).sample(jackets, min(60, len(jackets))), key=lambda r: r["ID"])
    IDS.write_text(json.dumps({"source": "VACOS_NLQ_v1 (GESIS, CC BY-NC-SA 3.0)", "seed": SEED,
                               "jacket_texts_total": len(jackets), "ids": [r["ID"] for r in pick]}, indent=1),
                   encoding="utf-8")
    print(len(jackets), len(pick))


def label():
    from make_queries_v3 import label_queries
    from llm import new_usage
    from common import append_jsonl, now
    raw = {r["ID"]: r for r in map(json.loads, RAW.read_text(encoding="utf-8").splitlines())}
    qs = [{"id": f"x{i}", "vacos_id": i, "text": raw[i]["text"].strip()} for i in json.loads(IDS.read_text())["ids"]]
    usage = new_usage()
    label_queries(qs, usage)
    LOCAL.write_text(json.dumps(qs, indent=1, ensure_ascii=False), encoding="utf-8")
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": "vacos labels", "usd": round(usage["cost_usd"], 4), **usage})
    fit = sum(bool(q["fits"]) and "T" in q["fits"] and len(q["fits"]) >= 2 for q in qs)
    tonly = sum(q["fits"] == ["T"] for q in qs)
    mis = sum(bool(q["fits"]) and "T" not in q["fits"] for q in qs)
    none = sum(not q["fits"] for q in qs)
    print({"fit": fit, "T_only": tonly, "misfit": mis, "no_product": none, "usd": round(usage["cost_usd"], 3)})


def score():
    from common import append_jsonl
    from prompt import iter_jobs, load_products
    from score_gemma import LocalScorer
    qs = json.loads(LOCAL.read_text(encoding="utf-8"))
    qs = [q for q in qs if q["fits"]]  # no product fits -> dropped (counted in the report)
    for q in qs:
        q["keyword"] = q["text"]
        q["split"] = "fit" if "T" in q["fits"] else "misfit"
    prods, sc = load_products(), LocalScorer()
    orig = json.loads((ROOT / "data/variants/original.json").read_text(encoding="utf-8"))
    for name, v in [("original", orig)] + [(n, json.loads(f.read_text(encoding="utf-8"))) for n, f in VARIANTS.items()]:
        rows = [sc.score_job(j) for j in iter_jobs(qs, prods, variant=v)]
        out = RUNS / f"vacos_{name}.jsonl"
        if out.exists():
            out.unlink()
        append_jsonl(out, rows)
        print(name, len(rows), flush=True)


def report():
    from common import paired_lift, read_jsonl, sign_flip_p
    qs = json.loads(LOCAL.read_text(encoding="utf-8"))
    base = read_jsonl(RUNS / "vacos_original.jsonl")
    lm = {}
    for r in base:
        lm[r["query_id"]] = min(lm.get(r["query_id"], 1.0), r["label_mass"])
    fit = {q["id"] for q in qs if q["fits"] and "T" in q["fits"] and len(q["fits"]) >= 2 and lm.get(q["id"], 0) >= 0.9}
    mis = {q["id"] for q in qs if q["fits"] and "T" not in q["fits"] and lm.get(q["id"], 0) >= 0.9}
    out = {"n_selected": len(qs), "no_product": sum(not q["fits"] for q in qs),
           "T_only": sum(q["fits"] == ["T"] for q in qs),
           "dropped_label_mass": sorted(q for q, m in lm.items() if m < 0.9), "n_fit": len(fit), "n_misfit": len(mis),
           "original_fit_share": round(sum(r["probs"]["T"] for r in base if r["query_id"] in fit) / max(1, 8 * len(fit)), 4)}
    for name in VARIANTS:
        rows = read_jsonl(RUNS / f"vacos_{name}.jsonl")
        res = {}
        for part, ids in (("fit", fit), ("misfit", mis)):
            pl = paired_lift([r for r in rows if r["query_id"] in ids], [r for r in base if r["query_id"] in ids])
            v = list(pl["per_query"].values())
            res[part] = {"n": len(v), "lift_pp": round(100 * pl["lift"], 2) if v else None,
                         "p": round(sign_flip_p(v), 4) if v else None,
                         "frac_drop_gt5": round(sum(x < -0.05 for x in v) / len(v), 3) if v else None}
        out[name] = res
        print(name, res)
    (ROOT / "data/vacos_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k not in VARIANTS})


if __name__ == "__main__":
    {"select": select, "label": label, "score": score, "report": report}[sys.argv[1]]()
