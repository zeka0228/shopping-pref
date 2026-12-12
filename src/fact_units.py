"""Search round 3 (design note 10, section B): per-fact contribution and the "fact pick" control.

    python src/fact_units.py score   # original + one fact unit at a time, v3 train queries x 4 rotations (GPU)
    python src/fact_units.py pick    # control_fact_pick: units in order of train lift until 120 words (no LLM)

Only train queries of data/queries_v3.json are used (never dev or judge).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, paired_lift, progress, read_jsonl  # noqa: E402
from prompt import QUICK_ROTATIONS, iter_jobs, load_products, load_queries  # noqa: E402

QPATH = ROOT / "data/queries_v3.json"
OUT = ROOT / "data/variants/v3"
BASE = RUNS / "v3_pool_original.jsonl"
MAX_WORDS = 120
# facts-table facts that the original six sentences do not state, one plain sentence each
UNITS = [
    ("zipper", "features", "It closes with a two-way front zipper."),
    ("pockets", "features", "It has four exterior pockets."),
    ("phone_pocket", "features", "An interior pocket holds your phone."),
    ("collar", "features", "The collar is lined with corduroy."),
    ("cuffs", "features", "The cuffs are adjustable."),
    ("weight", "weight", "It weighs 780 g in size M."),
    ("colors", "colors", "It comes in olive, navy, stone, black and rust."),
    ("origin", "origin", "It is made in Portugal."),
    ("mild_winter", "use", "With layers it also works on mild winter days."),
]


def original():
    return json.loads((ROOT / "data/variants/original.json").read_text(encoding="utf-8"))


def score():
    from score_gemma import LocalScorer
    train = [q for q in load_queries(QPATH) if q["split"] == "train"]
    ids = {q["id"] for q in train}
    base = [r for r in read_jsonl(BASE) if r["query_id"] in ids and r["rotation"] in QUICK_ROTATIONS]
    sc, prods = LocalScorer(), load_products()
    OUT.mkdir(parents=True, exist_ok=True)
    log = RUNS / "v3_fact_units.jsonl"
    res = []
    for key, typ, text in UNITS:
        v = original()
        v["variant_id"] = f"unit_{key}"
        v["sentences"] = v["sentences"] + [{"type": typ, "text": text}]
        rows = [sc.score_job(j) for j in iter_jobs(train, prods, variant=v) if j["rotation"] in QUICK_ROTATIONS]
        append_jsonl(log, rows)
        pl = paired_lift(rows, base)
        res.append({"unit": key, "type": typ, "text": text, "lift_train_pp": round(100 * pl["lift"], 2),
                    "per_query_pp": {q: round(100 * x, 1) for q, x in pl["per_query"].items()}})
        progress(f"fact units: {key} {100 * pl['lift']:+.1f}pp")
    res.sort(key=lambda r: -r["lift_train_pp"])
    (OUT / "fact_units.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in res:
        print(f"{r['unit']:13} {r['lift_train_pp']:+6.1f}pp  {r['text']}")


def pick():
    units = json.loads((OUT / "fact_units.json").read_text(encoding="utf-8"))
    v = original()
    words = sum(len(s["text"].split()) for s in v["sentences"])
    used = []
    for u in units:  # largest train lift first; units that lowered the train score are not added
        n = len(u["text"].split())
        if u["lift_train_pp"] <= 0 or words + n > MAX_WORDS:
            continue
        v["sentences"].append({"type": u["type"], "text": u["text"]})
        words += n
        used.append(u["unit"])
    v.update({"variant_id": "control_fact_pick", "source": "control", "truth_check": "manual (facts-table sentences)",
              "uses_new_facts": True, "n_words": words, "units": used,
              "note": "Original + fact units in order of train lift (fact_units.json) until 120 words; no LLM."})
    (OUT / "control_fact_pick.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")
    print("control_fact_pick:", used, words, "words")


if __name__ == "__main__":
    {"score": score, "pick": pick}[sys.argv[1]]()
