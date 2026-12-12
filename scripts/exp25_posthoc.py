"""25차: post-hoc, exploratory analysis of 24차 (why rag5 ≈ rules5, why all is highest). No new scoring.

    python scripts/exp25_posthoc.py label     # Haiku 5.5 labels, one call per eval query (cost-capped $0.30)
    python scripts/exp25_posthoc.py analyze   # -> data/exp25_posthoc.json

Labels per query: the attributes the query asks for (besides the product type), which of them the original text
(A0) already states, and which missing-fact sentences state an asked attribute. "Hit" for a condition = at least one
added sentence states an asked attribute. Word-overlap hit = a query content word, absent from A0, appears in an
added sentence.
"""
from __future__ import annotations

import json
import random
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import RUNS, append_jsonl, now, read_jsonl, sign_flip_p  # noqa: E402
from exp24_pick import OUT, TARGETS, words  # noqa: E402

LAB = ROOT / "data/external/exp24/labels_haiku.jsonl"
CONDS = ("rules5", "rag5", "rand5", "all")
PROMPT = """A shopper typed this search query: "{q}"

PRODUCT TEXT (original):
{a0}

EXTRA FACT SENTENCES (numbered):
{facts}

Return JSON only:
{{"asked": [the attributes the query asks for besides the basic product type, e.g. colour, size, material, fit, use, gender, brand; short phrases; [] if none],
 "in_original": [those asked attributes that the original text already states],
 "answering_facts": [numbers of the extra sentences that state an asked attribute]}}"""


def queries():
    qs = {json.loads(l)["query_id"]: json.loads(l) for l in (ROOT / "data/public_queries.jsonl").read_text(encoding="utf-8").splitlines()}
    T = json.loads(TARGETS.read_text(encoding="utf-8"))["targets"]
    tx = {r["product_id"]: r for r in json.loads((OUT / "texts.json").read_text(encoding="utf-8"))}
    return [(t, qs[t["query_id"]], tx[t["product_id"]]) for t in T]


def label():
    import anthropic
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    c = anthropic.Anthropic()
    done = {r["query_id"] for r in read_jsonl(LAB)} if LAB.exists() else set()
    usd = 0.0
    for t, q, r in queries():
        if q["query_id"] in done:
            continue
        facts = "\n".join(f"{i}. {f}" for i, f in enumerate(r["facts"]))
        m = c.messages.create(model="claude-haiku-5-5", max_tokens=300, thinking={"type": "disabled"},
                              messages=[{"role": "user", "content": PROMPT.format(q=q["query"], a0=r["texts"]["A0"], facts=facts)}])
        txt = "".join(b.text for b in m.content if b.type == "text")
        usd += m.usage.input_tokens / 1e6 * 0.10 + m.usage.output_tokens / 1e6 * 0.50
        try:
            j = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
        except Exception:  # noqa: BLE001
            j = {"error": txt[:200]}
        append_jsonl(LAB, {"query_id": q["query_id"], **j})
        if usd > 0.30:
            break
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": "exp25 haiku labels", "usd": round(usd, 4)})
    print("labels $", round(usd, 4))


def ci(x):
    rnd = random.Random(1213)
    ms = sorted(sum(rnd.choice(x) for _ in x) / len(x) for _ in range(10000))
    return [round(100 * ms[250], 1), round(100 * ms[9750], 1)]


def analyze():
    lab = {r["query_id"]: r for r in read_jsonl(LAB)}
    Q = queries()
    per = {}  # (model, cond, qid) -> list of top1 over rotations
    rot = {}
    for m in ("gemma", "haiku", "openai"):
        for r in read_jsonl(RUNS / f"exp24_{m}.jsonl"):
            t1 = int(bool(r["recommended"]) and r["recommended"][0] == r["target"])
            per.setdefault((m, r["cond"], r["query_id"]), []).append(t1)
            rot.setdefault((m, r["cond"], r["query_id"]), {})[r["rotation"]] = r["recommended"][0] if r["recommended"] else None
    out = {"note": "post-hoc, exploratory (25차); no new scoring"}
    # 1) hits
    rows = []
    for t, q, r in Q:
        L = lab.get(q["query_id"], {})
        ans = set(L.get("answering_facts") or [])
        qw = words(q["query"]) - words(r["texts"]["A0"])
        row = {"query_id": q["query_id"], "query_words": len(q["query"].split()), "n_asked": len(L.get("asked") or []),
               "n_in_original": len(L.get("in_original") or []), "n_missing": len(r["facts"]), "n_answering": len(ans),
               "new_query_words": len(qw)}
        for c in CONDS:
            ix = r["pick"][c]
            row[f"hit_llm_{c}"] = int(bool(ans & set(ix)))
            row[f"hit_word_{c}"] = int(any(qw & words(r["facts"][i]) for i in ix))
            row[f"add_words_{c}"] = len(r["texts"][c].split()) - len(r["texts"]["A0"].split())
            for m in ("gemma", "haiku", "openai"):
                a, b = per.get((m, c, q["query_id"])), per.get((m, "A0", q["query_id"]))
                if a and b and len(a) == 5 and len(b) == 5:
                    row[f"lift_{m}_{c}"] = (sum(a) - sum(b)) / 5
        rows.append(row)
    out["hit_rate"] = {k: {c: round(st.mean(r[f"hit_{k}_{c}"] for r in rows), 3) for c in CONDS} for k in ("llm", "word")}
    strat = {}
    for m in ("gemma", "haiku", "openai"):
        for c in CONDS:
            for k in ("llm", "word"):
                for h in (0, 1):
                    xs = [r[f"lift_{m}_{c}"] for r in rows if r[f"hit_{k}_{c}"] == h and f"lift_{m}_{c}" in r]
                    if xs:
                        strat[f"{m} {c} {k}-hit={h}"] = {"n": len(xs), "lift_pp": round(100 * st.mean(xs), 1),
                                                         "ci95": ci(xs) if len(xs) >= 5 else None}
    out["lift_by_hit"] = strat
    # 2) answered already / ceiling
    out["queries"] = {"mean_query_words": round(st.mean(r["query_words"] for r in rows), 2),
                      "share_asking_any_attribute": round(st.mean(r["n_asked"] > 0 for r in rows), 3),
                      "share_all_asked_in_original": round(st.mean(r["n_asked"] > 0 and r["n_in_original"] >= r["n_asked"] for r in rows), 3),
                      "share_some_missing_fact_answers": round(st.mean(r["n_answering"] > 0 for r in rows), 3),
                      "mean_answering_facts": round(st.mean(r["n_answering"] for r in rows), 2),
                      "mean_missing_facts": round(st.mean(r["n_missing"] for r in rows), 2),
                      "share_no_new_query_word": round(st.mean(r["new_query_words"] == 0 for r in rows), 3)}
    a0 = {m: [sum(per[(m, "A0", q["query_id"])]) for _, q, _ in Q if (m, "A0", q["query_id"]) in per] for m in ("gemma", "haiku", "openai")}
    out["A0_top1_distribution"] = {m: {str(k): v.count(k) for k in range(6)} for m, v in a0.items()}
    # 3) RAG-seen attributes vs asked attributes (via fact positions picked by rag5 vs answering facts)
    out["rag5_vs_answering"] = {"rag5_hits_when_answering_exists": round(st.mean(r["hit_llm_rag5"] for r in rows if r["n_answering"]) , 3) if any(r["n_answering"] for r in rows) else None,
                                "rules5": round(st.mean(r["hit_llm_rules5"] for r in rows if r["n_answering"]), 3) if any(r["n_answering"] for r in rows) else None,
                                "rand5": round(st.mean(r["hit_llm_rand5"] for r in rows if r["n_answering"]), 3) if any(r["n_answering"] for r in rows) else None,
                                "n": sum(1 for r in rows if r["n_answering"])}
    # 4) length vs lift; hit-controlled
    import numpy as np
    for m in ("gemma", "haiku", "openai"):
        X, y = [], []
        for r in rows:
            for c in CONDS:
                if f"lift_{m}_{c}" in r:
                    X.append([1, r[f"add_words_{c}"] / 10, r[f"hit_llm_{c}"]]); y.append(r[f"lift_{m}_{c}"])
        X, y = np.array(X, float), np.array(y, float)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        rnd = random.Random(1213); qn = len(rows); B = []
        for _ in range(2000):  # cluster bootstrap by query
            idx = [rnd.randrange(qn) for _ in range(qn)]
            Xi = np.concatenate([X[4 * i:4 * i + 4] for i in idx]); yi = np.concatenate([y[4 * i:4 * i + 4] for i in idx])
            B.append(np.linalg.lstsq(Xi, yi, rcond=None)[0])
        B = np.sort(np.array(B), 0)
        out[f"regression_{m}"] = {"per_10_added_words_pp": [round(100 * beta[1], 2), round(100 * B[50, 1], 2), round(100 * B[1950, 1], 2)],
                                  "hit_llm_pp": [round(100 * beta[2], 2), round(100 * B[50, 2], 2), round(100 * B[1950, 2], 2)],
                                  "rows": len(y), "note": "lift over A0 ~ added words/10 + LLM hit, all four conditions, query-cluster bootstrap 95%"}
    # 5) power
    d = [(sum(per[("gemma", "rag5", q["query_id"])]) - sum(per[("gemma", "rules5", q["query_id"])])) / 5 for _, q, _ in Q]
    sd = st.pstdev(d)
    mde = 2.8 * sd / len(d) ** 0.5
    out["power_gemma_rag5_rules5"] = {"n": len(d), "mean_pp": round(100 * st.mean(d), 1), "sd_pp": round(100 * sd, 1),
                                      "mde80_pp": round(100 * mde, 1),
                                      "n_needed_for_observed": int((2.8 * sd / max(1e-9, abs(st.mean(d)))) ** 2) + 1,
                                      "share_queries_zero_diff": round(sum(x == 0 for x in d) / len(d), 3)}
    # 6) model difference concentrated in hits?
    out["gemma_rag5_minus_rules5_by_rag5_hit"] = {}
    for h in (0, 1):
        xs = [x for x, r in zip(d, rows) if r["hit_llm_rag5"] - r["hit_llm_rules5"] == (1 if h else 0) or (not h and r["hit_llm_rag5"] == r["hit_llm_rules5"])]
    for lab_, f in (("rag5 hits, rules5 not", lambda r: r["hit_llm_rag5"] and not r["hit_llm_rules5"]),
                    ("rules5 hits, rag5 not", lambda r: r["hit_llm_rules5"] and not r["hit_llm_rag5"]),
                    ("same hit status", lambda r: r["hit_llm_rag5"] == r["hit_llm_rules5"])):
        for m in ("gemma", "haiku", "openai"):
            xs = [(sum(per[(m, "rag5", r["query_id"])]) - sum(per[(m, "rules5", r["query_id"])])) / 5 for r in rows if f(r)]
            out["gemma_rag5_minus_rules5_by_rag5_hit"][f"{m} | {lab_}"] = {"n": len(xs), "pp": round(100 * st.mean(xs), 1) if xs else None}
    # 7) position: share of first-slot picks; within-query rotation variance vs condition variance
    pos = {}
    for m in ("gemma", "haiku", "openai"):
        first = []; within = []; between = []
        for r in read_jsonl(RUNS / f"exp24_{m}.jsonl"):
            if r["recommended"] and r["cond"] != "rag5v":
                first.append(r["recommended"][0] == r["candidates"][0])
        for _, q, _ in Q:
            cm = []
            for c in ("A0",) + CONDS:
                v = per.get((m, c, q["query_id"]))
                if v and len(v) == 5:
                    within.append(st.pvariance(v)); cm.append(st.mean(v))
            if len(cm) >= 2:
                between.append(st.pvariance(cm))
        pos[m] = {"first_slot_share_of_top_picks": round(st.mean(first), 3), "chance": 0.2,
                  "mean_within_query_rotation_var": round(st.mean(within), 4), "mean_between_condition_var": round(st.mean(between), 4)}
    out["position"] = pos
    out["rows"] = [{k: v for k, v in r.items()} for r in rows]
    (ROOT / "data/exp25_posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    {"label": label, "analyze": analyze}[sys.argv[1]]()
