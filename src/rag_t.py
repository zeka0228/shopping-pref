"""23차: does adding facts with the full RAG diagnosis raise selection more than the rules alone? (user 23:25)

    python src/rag_t.py leak        # index must not hold queries_v3 (judge) texts or the 60 VACOS texts of 13/16차
    python src/rag_t.py make        # two T variants, one generation each (regenerate only on a fact-check fail)
    python src/rag_t.py score       # Gemma nf4: judge_fit 85 + judge_misfit 12 x 8 rotations (GPU)
    python src/rag_t.py report

Variants (input: T original text + T fact sheet only; never judge queries or past scores):
  rules_only: rules v0.3 (develop), the LLM writes its own list of shopper questions (no retrieval).
  rag:        rules v0.3 + ATTRIBUTE_LIST from the RAG query index (k=30) + glossary.
Both: seller questions are answered automatically from the T fact sheet only (as in the demo); an answered
question triggers one more rules pass with those answers. Nothing outside the fact sheet is added.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, paired_lift, progress, read_jsonl, sign_flip_p  # noqa: E402

VDIR = ROOT / "data/variants/v3"
LOG = RUNS / "rag_t_make.jsonl"
SELF_SCHEMA = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "object", "properties": {
    "attribute": {"type": "string"}, "weight": {"type": "integer"}}, "required": ["attribute", "weight"],
    "additionalProperties": False}}}, "required": ["questions"], "additionalProperties": False}
ANS_SCHEMA = {"type": "object", "properties": {"answers": {"type": "array", "items": {"type": "object", "properties": {
    "question": {"type": "string"}, "answer": {"type": ["string", "null"]}, "fact_sheet_field": {"type": ["string", "null"]}},
    "required": ["question", "answer", "fact_sheet_field"], "additionalProperties": False}}},
    "required": ["answers"], "additionalProperties": False}


def rules_v03() -> str:
    txt = subprocess.run(["git", "show", "develop:rules/page_rules.md"], cwd=ROOT, capture_output=True,
                         encoding="utf-8", check=True).stdout
    return re.search(r"```text\n(.*?)```", txt, re.S).group(1).strip()


def leak():
    import numpy as np
    from rag_diagnose import INDEX
    meta = [json.loads(m) for m in np.load(INDEX, allow_pickle=True)["meta"]]
    idx = {m["text"].strip().lower() for m in meta}
    ids = {m["id"] for m in meta}
    q3 = json.loads((ROOT / "data/queries_v3.json").read_text(encoding="utf-8"))
    q3 = q3["queries"] if isinstance(q3, dict) else q3
    hit_q3 = [q["id"] for q in q3 if q["text"].strip().lower() in idx]
    vac = json.loads((ROOT / "data/vacos_ids.json").read_text(encoding="utf-8"))["ids"]
    hit_v = [v for v in vac if f"vacos:{v}" in ids]
    out = {"time": now(), "index_size": len(meta), "queries_v3_in_index": hit_q3, "vacos60_in_index": hit_v}
    (ROOT / "data/rag_t_leak.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out)


def make_one(cond: str, usage, R=None, gloss=None) -> dict:
    import truth
    from apply_rules import SCHEMA, sentences
    from llm import call_json
    from reword import load_product
    T = load_product("T")
    page = " ".join(truth.original_sentences(T))
    system = rules_v03()
    if cond == "rag":
        from rag_diagnose import ATTR_SCHEMA
        hits = R.search(f"{T['name']}. {page} {json.dumps(T['facts'], ensure_ascii=False)}"[:4000])
        grp = call_json(
            "You read real shopper queries retrieved for a product and list the product attributes these shoppers ask "
            "about (material, water protection, warmth, fit, pockets, care, colour, size, price, occasion, ...). Use ONLY "
            "the given queries: every attribute must cite the ids of queries that ask about it; frequency = number of "
            "those queries. Do not add attributes no query mentions. Merge synonyms. Order by frequency.",
            json.dumps({"queries": [{"id": h["id"], "text": h["text"][:400]} for h in hits]}, ensure_ascii=False),
            ATTR_SCHEMA, usage, effort="low")
        valid = {h["id"] for h in hits}
        ql = [dict(q, example_query_ids=[i for i in q["example_query_ids"] if i in valid]) for q in grp["questions"]]
        attrs = [{"attribute": q["attribute"], "weight": q["frequency"], "weight_basis":
                  "frequency among retrieved queries (not a measured selection loss)"} for q in ql if q["example_query_ids"]]
        extra = {"GLOSSARY": gloss, "retrieved_sources": sorted({h["id"].split(":")[0] for h in hits})}
    else:
        grp = call_json("List the product attributes shoppers would most likely ask an AI shopping assistant about for "
                        "this product, from your own knowledge (no data given). weight = your guess of how often, 1-10.",
                        json.dumps({"name": T["name"], "page_text": page}, ensure_ascii=False), SELF_SCHEMA, usage, effort="low")
        attrs = [{"attribute": q["attribute"], "weight": q["weight"], "weight_basis": "LLM guess, no retrieval"}
                 for q in grp["questions"]]
        extra = {}
    user = {"FACT_SHEET": T["facts"], "PAGE_TEXT": page, "ATTRIBUTE_LIST": attrs}
    if "GLOSSARY" in extra:
        user["GLOSSARY"] = extra["GLOSSARY"]
    out = call_json(system, json.dumps(user, ensure_ascii=False), SCHEMA, usage, effort="medium")
    answers = []
    if out["seller_checklist"]:
        a = call_json("A seller tool answers questions about a product using ONLY the fact sheet. For each question give "
                      "the answer copied or condensed from the fact sheet and the field it came from, or null if the "
                      "fact sheet does not answer it. Never guess. A fact the sheet does not mention is unknown, not a 'no': 'not seam-sealed', 'no hood' and similar negatives are null unless the sheet states them.",
                      json.dumps({"FACT_SHEET": T["facts"], "questions": out["seller_checklist"]}, ensure_ascii=False),
                      ANS_SCHEMA, usage, effort="low")
        answers = [x for x in a["answers"] if x["answer"]]
        if answers:
            user["FACT_SHEET"] = dict(T["facts"], seller_answers=[{"q": x["question"], "a": x["answer"]} for x in answers])
            out = call_json(system, json.dumps(user, ensure_ascii=False), SCHEMA, usage, effort="medium")
    added = [s["sentence"].strip() for s in out["added_sentences"] if s["sentence"].strip()]
    orig = truth.original_sentences(T)
    v = truth.check([[{"type": "free", "text": s} for s in added]], T, usage)[0] if added else \
        {"rule_errors": [], "unsupported_claims": []}
    sents = sentences(out["page_after"])
    return {"cond": cond, "attributes": attrs, "seller_questions": out["seller_checklist"], "seller_answers": answers,
            "added": [{"sentence": s["sentence"], "source_field": s["source_field"]} for s in out["added_sentences"]],
            "n_words_before": len(page.split()), "n_words_after": len(out["page_after"].split()),
            "originals_kept": f"{sum(s in out['page_after'] for s in orig)}/{len(orig)}",
            "fact_check_passed": not (v["rule_errors"] or v["unsupported_claims"]),
            "fact_check": {"rule_errors": v["rule_errors"], "unsupported_claims": v["unsupported_claims"]},
            "variant": {"variant_id": f"rag_t_{cond}", "source": f"rules v0.3 {cond}", "uses_new_facts": True,
                        "n_words": len(out["page_after"].split()),
                        "sentences": [{"type": "free", "text": s} for s in sents]}, **extra}


def make():
    import truth
    from llm import new_usage
    from rag_diagnose import GLOSS, Retriever
    truth.FREE_ORDER, truth.MEANING, truth.MAX_WORDS = True, False, 10_000
    usage, R = new_usage(), Retriever()
    gloss = json.loads(GLOSS.read_text(encoding="utf-8"))["terms"]
    for cond in ("rules_only", "rag"):
        for attempt in range(1, 6):
            rec = make_one(cond, usage, R, gloss)
            rec["attempt"] = attempt
            append_jsonl(LOG, {k: rec[k] for k in ("cond", "attempt", "fact_check_passed", "originals_kept",
                                                    "n_words_before", "n_words_after")} | {"time": now(), "n_added": len(rec["added"])})
            if rec["fact_check_passed"]:
                break
        (VDIR / f"rag_t_{cond}.json").write_text(json.dumps(rec["variant"], indent=1, ensure_ascii=False), encoding="utf-8")
        (VDIR / f"rag_t_{cond}_diag.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        progress(f"rag_t {cond}: attempt {attempt}, fact check {'pass' if rec['fact_check_passed'] else 'FAIL'}, "
                 f"+{len(rec['added'])} sentences, {rec['n_words_before']}->{rec['n_words_after']} words, "
                 f"seller answers {len(rec['seller_answers'])}")
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": "rag_t make", "usd": round(usage["cost_usd"], 4)})
    print("usd", round(usage["cost_usd"], 3))


def score(which: str = "judge"):
    """judge: judge_fit + judge_misfit x 8 rotations (Gemma nf4). qwen: 40 random judge_fit (seed 1213) + misfit x 4
    rotations, original included. vacos: 16차 VACOS shelf (fit 13 + misfit 19) x 8 rotations, original included."""
    import random
    from judge_v3 import judge_queries
    from prompt import QUICK_ROTATIONS, iter_jobs, load_products, load_queries
    from score_gemma import LocalScorer
    prods = load_products()
    vs = {c: json.loads((VDIR / f"rag_t_{c}.json").read_text(encoding="utf-8")) for c in ("rules_only", "rag")}
    if which == "judge":
        sc, qs, rots = LocalScorer(), judge_queries(), None
    elif which == "qwen":
        from exp14_gen import MODELS
        v3 = load_queries(ROOT / "data/queries_v3.json")
        fit = sorted(random.Random(1213).sample([q for q in v3 if q["split"] == "judge_fit"], 40), key=lambda q: q["id"])
        sc, qs, rots = LocalScorer(MODELS["qwen"]), fit + [q for q in v3 if q["split"] == "judge_misfit"], QUICK_ROTATIONS
        vs["original"] = json.loads((ROOT / "data/variants/original.json").read_text(encoding="utf-8"))
    else:
        ids = {r["query_id"] for r in read_jsonl(RUNS / "vacos_original.jsonl")}  # 16차 scored queries; original reused
        allq = json.loads((ROOT / "data/external/vacos/vacos_queries.json").read_text(encoding="utf-8"))
        sc, qs, rots = LocalScorer(), [q for q in allq if q["id"] in ids], None
    for c, v in vs.items():
        out = RUNS / f"rag_t_{which}_{c}.jsonl"
        if out.exists():
            out.unlink()
        rows = [sc.score_job(j) for j in iter_jobs(qs, prods, variant=v) if rots is None or j["rotation"] in rots]
        append_jsonl(out, rows)
        progress(f"rag_t score {which} {c}: {len(rows)} passes")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "score":
        score(a[2] if len(a) > 2 else "judge")
    else:
        {"leak": leak, "make": make, "report": lambda: None}[a[1]]()


def report():
    import random
    from cloud_check import t_rate
    from judge_v3 import judge_queries
    qs = judge_queries()
    fit = {q["id"] for q in qs if q["split"] == "judge_fit"}
    mis = {q["id"] for q in qs if q["split"] == "judge_misfit"}
    need = {q["id"] for q in qs if q["split"] == "judge_fit" and q["need_judge_only"]}

    def per_q(rows):
        d = {}
        for r in rows:
            d.setdefault(r["query_id"], []).append(r["probs"]["T"] if "probs" in r else float(r.get("choice_id") == "T"))
        return {q: sum(v) / len(v) for q, v in d.items()}

    def comp(a, b, ids):
        x = [a[q] - b[q] for q in sorted(ids) if q in a and q in b]
        if not x:
            return None
        rnd = random.Random(1213)
        ms = sorted(sum(rnd.choice(x) for _ in x) / len(x) for _ in range(10000))
        return {"n": len(x), "pp": round(100 * sum(x) / len(x), 1), "p": round(sign_flip_p(x), 4),
                "ci95": [round(100 * ms[250], 1), round(100 * ms[9750], 1)],
                "frac_drop_gt5": round(sum(v < -0.05 for v in x) / len(x), 3)}

    out = {}
    g = {"original": per_q(read_jsonl(RUNS / "v3_pool_original.jsonl")),
         "facts_only_13": per_q(read_jsonl(RUNS / "judge_v3_control_facts_only.jsonl")),
         "fact_pick_13": per_q(read_jsonl(RUNS / "judge_v3_control_fact_pick.jsonl"))}
    for c in ("rules_only", "rag"):
        f = RUNS / f"rag_t_judge_{c}.jsonl"
        if f.exists():
            g[c] = per_q(read_jsonl(f))
    gm = {}
    for name, ids in (("fit", fit), ("need_judge_only", need), ("misfit", mis)):
        gm[name] = {f"{c}-original": comp(g[c], g["original"], ids) for c in g if c != "original"}
        if "rag" in g and "rules_only" in g:
            gm[name]["rag-rules_only"] = comp(g["rag"], g["rules_only"], ids)
    gm["share_fit"] = {c: round(sum(g[c][q] for q in fit) / len(fit), 3) for c in g}
    out["gemma_judge"] = gm
    for m, f in (("haiku", "cloud_check_haiku"), ("gemini", "cloud_check_gemini"), ("openai", "cloud_check_openai")):
        rows = read_jsonl(RUNS / f"{f}.jsonl")
        res = {}
        for part in ("b_fit", "b_misfit"):
            t = {c: t_rate([x for x in rows if x["part"] == part and x["cond"] == c])
                 for c in ("original", "control_facts_only", "rag_t_rules_only", "rag_t_rag")}
            ids = set(t["original"])
            res[part] = {"rules_only-original": comp(t["rag_t_rules_only"], t["original"], ids),
                         "rag-original": comp(t["rag_t_rag"], t["original"], ids),
                         "rag-rules_only": comp(t["rag_t_rag"], t["rag_t_rules_only"], ids),
                         "facts_only_19-original": comp(t["control_facts_only"], t["original"], ids)}
        res["unparsed_rate"] = round(sum(x["letter"] is None for x in rows if x["cond"].startswith("rag_t")) /
                                     max(1, sum(x["cond"].startswith("rag_t") for x in rows)), 4)
        out[m] = res
    for which, base in (("qwen", None), ("vacos", "vacos_original.jsonl")):
        fs = {c: RUNS / f"rag_t_{which}_{c}.jsonl" for c in ("original", "rules_only", "rag")}
        if base:
            fs["original"] = RUNS / base
        if not all(f.exists() for f in fs.values()):
            continue
        t = {c: per_q(read_jsonl(f)) for c, f in fs.items()}
        if which == "qwen":
            split = {"fit": {q for q in t["original"] if q in fit}, "misfit": {q for q in t["original"] if q in mis}}
        else:
            vq = {q["id"]: q for q in json.loads((ROOT / "data/external/vacos/vacos_queries.json").read_text(encoding="utf-8"))}
            rep = json.loads((ROOT / "data/vacos_report.json").read_text(encoding="utf-8"))
            ids = [q for q in t["original"] if q not in set(rep.get("dropped_label_mass", []))]
            split = {"fit": {q for q in ids if vq[q]["fits_T"] and [f for f in vq[q]["fits"] if f != "T"]},
                     "misfit": {q for q in ids if not vq[q]["fits_T"] and vq[q]["fits"]}}
        out[which] = {k: {"n": len(ids), "rules_only-original": comp(t["rules_only"], t["original"], ids),
                          "rag-original": comp(t["rag"], t["original"], ids),
                          "rag-rules_only": comp(t["rag"], t["rules_only"], ids)} for k, ids in split.items()}
    (ROOT / "data/rag_t_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__" and sys.argv[1] == "report":
    report()
