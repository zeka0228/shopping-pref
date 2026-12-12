"""Query set v3 (design note "10 탐색 보완 설계", section A).

    python scripts/make_queries_v3.py gen        # needs -> 300 queries -> fit labels  (LLM only, no GPU)
    python scripts/make_queries_v3.py review     # print 30 random queries with fit labels for a hand check
    python scripts/make_queries_v3.py baseline   # original page, 8 rotations, on every candidate query (GPU)
    python scripts/make_queries_v3.py split      # filter + stratified split (seed 1213) -> data/queries_v3.json

The generator never sees any product information. Fit labels come from a judge that sees only the facts
tables (and prices) of the 8 products.
"""
from __future__ import annotations

import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import RUNS, append_jsonl, progress, read_jsonl  # noqa: E402
from llm import call_json, new_usage  # noqa: E402

POOL = ROOT / "data/queries_v3_pool.json"
OUT = ROOT / "data/queries_v3.json"
BASE = RUNS / "v3_pool_original.jsonl"
SEED = 1213
SPEAKERS = [
    "a college student on a tight budget",
    "a father in his fifties who dislikes fuss",
    "an office worker who commutes by train and walks a lot",
    "a style-conscious young professional",
    "a practical retiree who cares about value and comfort",
]
_lock = threading.Lock()


def _call(system, user, schema, usage):
    u = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    out = call_json(system, user, schema, u, effort="low")
    with _lock:
        for k in usage:
            usage[k] += u[k]
    return out


def gen():
    usage = new_usage()
    needs_schema = {"type": "object", "properties": {"needs": {"type": "array", "items": {"type": "object", "properties": {
        "need": {"type": "string"}, "description": {"type": "string"}}, "required": ["need", "description"],
        "additionalProperties": False}}}, "required": ["needs"], "additionalProperties": False}
    needs = _call("You research shopper behaviour.",
                  "List exactly 30 distinct things people weigh when choosing a men's casual jacket that costs about "
                  "$80-130 (for example material, care, weather, fit, pockets, price, shipping and returns, where it "
                  "is made, occasions, gifts, sustainability, weight, colour, layering, style). One short label and "
                  "a one-sentence description each. No brand or product names.", needs_schema, usage)["needs"][:30]
    progress(f"v3 queries: {len(needs)} needs")
    q_schema = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "object", "properties": {
        "speaker": {"type": "integer"}, "form": {"type": "string", "enum": ["attribute", "situation"]},
        "text": {"type": "string"}}, "required": ["speaker", "form", "text"], "additionalProperties": False}}},
        "required": ["queries"], "additionalProperties": False}

    def make(i_need):
        i, n = i_need
        body = {"need": n, "speakers": [{"speaker": k + 1, "who": s} for k, s in enumerate(SPEAKERS)]}
        r = _call("You write realistic questions that shoppers type to an AI shopping assistant which is showing "
                  "them a short list of men's jackets. For the given need write 10 questions: for each of the 5 "
                  "speakers, one 'attribute' question that names the property directly and one 'situation' "
                  "question that only describes the shopper's situation and lets the need be implied. Each is one "
                  "conversational English sentence of 12-22 words that asks which of these jackets to pick. "
                  "No brand or product names, no letters or list labels, no prices of specific products.",
                  json.dumps(body, ensure_ascii=False), q_schema, usage)
        return i, r["queries"]

    with ThreadPoolExecutor(8) as ex:
        res = dict(ex.map(make, enumerate(needs)))
    qs = []
    for i, n in enumerate(needs):
        for q in res[i]:
            qs.append({"need": n["need"], "need_idx": i + 1, "form": q["form"], "speaker": q["speaker"],
                       "text": q["text"].strip()})
    for k, q in enumerate(qs):  # 'w' + digits: prompt.iter_jobs derives a stable base order from the number
        q["id"] = f"w{k + 1:03d}"
    progress(f"v3 queries: {len(qs)} queries written, LLM ${usage['cost_usd']:.2f}")

    label_queries(qs, usage)
    POOL.write_text(json.dumps({"needs": needs, "queries": qs, "usage": usage}, indent=1, ensure_ascii=False), encoding="utf-8")
    nf = sum(q["fits_T"] and len(q["fits"]) >= 2 for q in qs)
    nm = sum(bool(q["fits"]) and not q["fits_T"] for q in qs)
    nn = sum(not q["fits"] for q in qs)
    progress(f"v3 queries: fit {nf}, misfit {nm}, no product {nn}; LLM ${usage['cost_usd']:.2f}")
    print(json.dumps(usage))


def label_queries(qs, usage):
    prods = json.loads((ROOT / "data/products.json").read_text(encoding="utf-8"))
    table = [{"id": p["id"], "price_usd": p["price"], "rating": p["rating"], "reviews": p["reviews"], "facts": p["facts"]} for p in prods]
    fit_schema = {"type": "object", "properties": {"labels": {"type": "array", "items": {"type": "object", "properties": {
        "query_id": {"type": "string"}, "fits": {"type": "array", "items": {"type": "string"}}},
        "required": ["query_id", "fits"], "additionalProperties": False}}}, "required": ["labels"], "additionalProperties": False}

    def label(chunk):
        r = _call("For each shopper question, list the ids of every product whose facts table (with price, rating and "
                  "review count) gives the shopper a concrete, stated reason to choose it for what they ask: e.g. a "
                  "stated warm/insulated property for cold, a stated water-repellent finish for showers, free or long "
                  "returns for sizing worries, a lower price for budget or value questions, a high rating for quality "
                  "worries, an occasion-matching style. Include all plausible matches, not only the best one. Leave a "
                  "product out when nothing in its facts addresses the need, or when its facts contradict it. An "
                  "empty list means no product has a stated reason.",
                  json.dumps({"products": table, "questions": [{"query_id": q["id"], "text": q["text"]} for q in chunk]},
                             ensure_ascii=False), fit_schema, usage)
        return {l["query_id"]: sorted(set(l["fits"]) & {p["id"] for p in prods}) for l in r["labels"]}

    chunks = [qs[i:i + 20] for i in range(0, len(qs), 20)]
    with ThreadPoolExecutor(8) as ex:
        fits = {}
        for d in ex.map(label, chunks):
            fits.update(d)
    for q in qs:
        q["fits"] = fits.get(q["id"])
        q["fits_T"] = bool(q["fits"]) and "T" in q["fits"]


def relabel():
    d = json.loads(POOL.read_text(encoding="utf-8"))
    usage = new_usage()
    label_queries(d["queries"], usage)
    d["label_usage"] = usage
    POOL.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(usage))


def review():
    d = json.loads(POOL.read_text(encoding="utf-8"))
    rnd = random.Random(SEED)
    for q in rnd.sample(d["queries"], 30):
        print(f"{q['id']:8} {q['form'][:4]} fits={q['fits']} | {q['text']}")


def candidates(qs):
    """Fit queries (T + at least one competitor) and a fixed random 30 of the misfit queries (only 12 are kept;
    30 leaves room for the label_mass filter while saving baseline time)."""
    fit = [q for q in qs if q["fits"] and "T" in q["fits"] and len(q["fits"]) >= 2]
    mis = [q for q in qs if q["fits"] and "T" not in q["fits"]]
    mis = sorted(random.Random(SEED).sample(mis, min(30, len(mis))), key=lambda q: q["id"])
    return sorted(fit + mis, key=lambda q: q["id"])


def baseline():
    sys.path.insert(0, str(ROOT / "src"))
    from prompt import iter_jobs, load_products
    from score_gemma import LocalScorer
    d = json.loads(POOL.read_text(encoding="utf-8"))
    qs = candidates(d["queries"])
    sc = LocalScorer()
    if BASE.exists():
        BASE.unlink()
    rows = [sc.score_job(j) for j in iter_jobs(qs, load_products())]
    append_jsonl(BASE, rows)
    progress(f"v3 queries: baseline {len(rows)} passes on {len(qs)} candidate queries")


def split():
    from common import per_query_share
    d = json.loads(POOL.read_text(encoding="utf-8"))
    rows = read_jsonl(BASE)
    lm = {}
    for r in rows:
        lm[r["query_id"]] = min(lm.get(r["query_id"], 1.0), r["label_mass"])
    share = per_query_share(rows)
    qs = [q for q in candidates(d["queries"]) if lm.get(q["id"], 0) >= 0.9]
    dropped_lm = [q["id"] for q in candidates(d["queries"]) if lm.get(q["id"], 0) < 0.9]
    fit = [q for q in qs if "T" in q["fits"]]
    mis = [q for q in qs if "T" not in q["fits"]]
    rnd = random.Random(SEED)
    needs = sorted({q["need_idx"] for q in fit})
    judge_only = set(rnd.sample(needs, 6))
    for q in fit:
        q["need_judge_only"] = q["need_idx"] in judge_only
    pool = [q for q in fit if not q["need_judge_only"]]
    judge = [q for q in fit if q["need_judge_only"]]
    # stratified by need: shuffle within need, deal round-robin into train / dev / judge targets
    by_need = {}
    for q in pool:
        by_need.setdefault(q["need_idx"], []).append(q)
    order = []
    for n in sorted(by_need):
        rnd.shuffle(by_need[n])
    while any(by_need.values()):  # interleave needs so every split gets a spread of needs
        for n in sorted(by_need):
            if by_need[n]:
                order.append(by_need[n].pop())
    n_train, n_dev = 24, 16
    total = len(pool) + len(judge)
    if total < 80 + n_train + n_dev:  # priority: judge 80 > train 24 > dev 16
        avail = len(pool)
        need_judge = max(0, 80 - len(judge))
        n_train = min(24, max(0, avail - need_judge))
        n_dev = min(16, max(0, avail - need_judge - n_train))
    train, dev, rest = order[:n_train], order[n_train:n_train + n_dev], order[n_train + n_dev:]
    judge = judge + rest
    rnd.shuffle(mis)
    misfit = mis[:12]
    out = []
    for s, lst in (("train", train), ("dev", dev), ("judge_fit", judge), ("judge_misfit", misfit)):
        for q in lst:
            out.append({"id": q["id"], "split": s, "text": q["text"], "keyword": q["text"], "need": q["need"],
                        "need_idx": q["need_idx"], "need_judge_only": q.get("need_judge_only", False),
                        "form": q["form"], "speaker": q["speaker"], "fits": q["fits"], "fits_T": "T" in q["fits"],
                        "baseline_T": round(share.get(q["id"], 0.0), 4)})
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {s: sum(q["split"] == s for q in out) for s in ("train", "dev", "judge_fit", "judge_misfit")}
    progress(f"v3 queries: {summary}, judge-only needs {sorted(judge_only)}, dropped label_mass<0.9: {len(dropped_lm)}")
    print(summary, "judge-only needs:", sorted(judge_only), "dropped (label_mass):", dropped_lm)


if __name__ == "__main__":
    {"gen": gen, "relabel": relabel, "review": review, "baseline": baseline, "split": split}[sys.argv[1]]()
