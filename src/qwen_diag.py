"""Why does Qwen3-4B move the other way when facts are added? (exploratory, 19차 follow-up)

    USE_HUB_KERNELS=NO python src/qwen_diag.py score    # GPU, Qwen nf4
    python src/qwen_diag.py report                       # needs Anthropic for the "does the query ask this" labels

Pre-registered one line (DEVLOG 22:00): exploratory; (1) drop-answer vs drop-unrelated on the same 12 fixed cloud
pairs x 8 rotations; (2) length-only control vs original on the same 40 judge_fit x 4 rotations as qwen_shelf;
(3) the 9 fact units one at a time on the 24 v3 train queries x 4 rotations, split by whether the query asks for that
unit's attribute (LLM label, fixed before reading Qwen numbers per query); (4) where T's share goes under facts-only.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, paired_lift, progress, read_jsonl  # noqa: E402
from prompt import QUICK_ROTATIONS, iter_jobs, load_products, load_queries  # noqa: E402
from qwen_shelf import MODEL, subset  # noqa: E402
from fact_units import UNITS, original  # noqa: E402

OUT = ROOT / "data/qwen_diag_report.json"
ASKS = ROOT / "data/qwen_diag_asks.json"


def score():
    from score_gemma import LocalScorer
    from cloud_check import jobs as cloud_jobs
    sc, prods = LocalScorer(MODEL), load_products()
    assert sc.quant == "nf4"
    out = RUNS / "qwen_diag_pairs.jsonl"
    out.unlink(missing_ok=True)
    js = [j for j in cloud_jobs() if j["part"] == "a"]
    append_jsonl(out, [{**sc.score_job(j), "part": "a", "cond": j["cond"]} for j in js])
    progress(f"qwen diag: pairs {len(js)} passes")
    v = json.loads((ROOT / "data/variants/control_length_only.json").read_text(encoding="utf-8"))
    out = RUNS / "qwen_diag_length_only.jsonl"
    out.unlink(missing_ok=True)
    append_jsonl(out, [sc.score_job(j) for j in iter_jobs(subset(), prods, variant=v) if j["rotation"] in QUICK_ROTATIONS])
    progress("qwen diag: length-only done")
    train = [q for q in load_queries(ROOT / "data/queries_v3.json") if q["split"] == "train"]
    out = RUNS / "qwen_diag_units.jsonl"
    out.unlink(missing_ok=True)
    for key, typ, text in [("none", None, None)] + UNITS:
        v = original()
        v["variant_id"] = f"unit_{key}"
        if text:
            v["sentences"] = v["sentences"] + [{"type": typ, "text": text}]
        rows = [{**sc.score_job(j), "unit": key} for j in iter_jobs(train, prods, variant=v) if j["rotation"] in QUICK_ROTATIONS]
        append_jsonl(out, rows)
        progress(f"qwen diag: unit {key} {len(rows)} passes")


def asks():
    """LLM label: which of the 9 unit attributes does each train query ask for (fixed once, saved)."""
    if ASKS.exists():
        return json.loads(ASKS.read_text(encoding="utf-8"))["labels"]
    from llm import call_json, new_usage
    usage, labels = new_usage(), {}
    keys = [k for k, _, _ in UNITS]
    schema = {"type": "object", "properties": {"asked": {"type": "array", "items": {"type": "string", "enum": keys}}},
              "required": ["asked"], "additionalProperties": False}
    for q in [q for q in load_queries(ROOT / "data/queries_v3.json") if q["split"] == "train"]:
        r = call_json("A shopper query and nine product facts (key: sentence). Return the keys of the facts that the "
                      "query asks for or clearly needs to decide. Return an empty list if none.",
                      json.dumps({"query": q["text"], "facts": {k: t for k, _, t in UNITS}}, ensure_ascii=False),
                      schema, usage, effort="low")
        labels[q["id"]] = sorted(set(r["asked"]))
    ASKS.write_text(json.dumps({"labels": labels, "cost_usd": usage["cost_usd"]}, indent=1), encoding="utf-8")
    progress(f"qwen diag asks: {len(labels)} queries, ${usage['cost_usd']:.3f}")
    return labels


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def report():
    from cloud_check import t_rate
    from common import sign_flip_p as signflip_p
    res = {}
    rows = read_jsonl(RUNS / "qwen_diag_pairs.jsonl")
    a = {c: t_rate([r for r in rows if r["cond"] == c]) for c in ("original", "drop_answer", "drop_unrelated")}
    qs = sorted(a["original"])
    da = [a["drop_answer"][q] - a["original"][q] for q in qs]
    du = [a["drop_unrelated"][q] - a["original"][q] for q in qs]
    res["pairs"] = {"n": len(qs), "T_original": round(mean(list(a["original"].values())), 3),
                    "drop_answer_pp": round(100 * mean(da), 1), "drop_answer_p": round(signflip_p(da), 4),
                    "drop_unrelated_pp": round(100 * mean(du), 1), "drop_unrelated_p": round(signflip_p(du), 4),
                    "answer_minus_unrelated_p": round(signflip_p([x - y for x, y in zip(da, du)]), 4),
                    "per_pair": {q: [round(a[c][q], 3) for c in a] for q in qs}}
    base = read_jsonl(RUNS / "qwen_shelf_original.jsonl")
    lo = paired_lift(read_jsonl(RUNS / "qwen_diag_length_only.jsonl"), base)
    fo = paired_lift(read_jsonl(RUNS / "qwen_shelf_control_facts_only.jsonl"), base)
    res["length_only"] = {"lift_pp": round(100 * lo["lift"], 1), "p": round(lo["p_signflip"], 4),
                          "facts_only_lift_pp": round(100 * fo["lift"], 1)}
    u = read_jsonl(RUNS / "qwen_diag_units.jsonl")
    ub = [r for r in u if r["unit"] == "none"]
    lab = asks()
    gem = {x["unit"]: x for x in json.loads((ROOT / "data/variants/v3/fact_units.json").read_text(encoding="utf-8"))}
    res["units"], asked_all, other_all = {}, [], []
    for key, _, _ in UNITS:
        pl = paired_lift([r for r in u if r["unit"] == key], ub)
        pq = pl["per_query"]
        asked = [pq[q] for q in pq if key in lab.get(q, [])]
        other = [pq[q] for q in pq if key not in lab.get(q, [])]
        asked_all += asked
        other_all += other
        res["units"][key] = {"qwen_lift_pp": round(100 * pl["lift"], 1), "qwen_p": round(pl["p_signflip"], 4),
                             "gemma_lift_pp": gem[key]["lift_train_pp"], "n_asked": len(asked),
                             "asked_pp": round(100 * mean(asked), 1) if asked else None,
                             "not_asked_pp": round(100 * mean(other), 1) if other else None}
        print(key, res["units"][key])
    res["units_pooled"] = {"asked_n": len(asked_all), "asked_pp": round(100 * mean(asked_all), 1) if asked_all else None,
                           "asked_p": round(signflip_p(asked_all), 4) if asked_all else None,
                           "not_asked_n": len(other_all), "not_asked_pp": round(100 * mean(other_all), 1),
                           "not_asked_p": round(signflip_p(other_all), 4)}
    o = {(r["query_id"], r["rotation"]): r for r in base}
    f = read_jsonl(RUNS / "qwen_shelf_control_facts_only.jsonl")
    per = defaultdict(lambda: defaultdict(float))
    n = defaultdict(int)
    for r in f:
        b = o[(r["query_id"], r["rotation"])]
        n[r["query_id"]] += 1
        for k in r["probs"]:
            per[r["query_id"]][k] += r["probs"][k] - b["probs"][k]
    qtext = {q["id"]: q["text"] for q in load_queries(ROOT / "data/queries_v3.json")}
    tab = []
    for q in per:
        d = {k: v / n[q] for k, v in per[q].items()}
        if d["T"] < -0.05:
            gain = max((k for k in d if k != "T"), key=lambda k: d[k])
            tab.append({"query_id": q, "query": qtext[q], "T_pp": round(100 * d["T"], 1), "to": gain,
                        "to_pp": round(100 * d[gain], 1)})
    res["shift_table"] = sorted(tab, key=lambda x: x["T_pp"])
    print({k: v for k, v in res.items() if k not in ("units", "shift_table")})
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    {"score": score, "report": report, "asks": asks}[sys.argv[1]]()
