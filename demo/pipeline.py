"""Missing-fact diagnosis service: the pipeline behind the demo (demo/app.py).

Steps (rules/page_rules.md v0.3):
  1. questions(): retrieve real shopper queries for the product (RAG index) -> attributes shoppers ask about.
  2. diagnose():  rule prompt -> which asked attributes the page states / misses -> seller checklist (yes / no / don't know).
  3. generate():  seller answers become the fact sheet -> one plain sentence per missing fact (nothing outside the sheet),
                  then deterministic checks (originals kept verbatim, no copied query text, length cap) and a fact judge.
  4. measure():   before / after selection share on the 8-jacket shelf with cloud models (Haiku, Gemini Flash-Lite),
                  paired by (query, rotation); R16 verdict (one model falls -> warning, several -> revert).

No GPU: the query encoder (BGE-M3) runs on CPU, models are cloud APIs. Experiment code in src/ is imported, never changed.
DEMO_MOCK=1 returns canned outputs (no keys, no index) so the screen can be tested anywhere.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
import threading
from collections import Counter
from pathlib import Path

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
# DEMO_DATA_ROOT: the main checkout that holds .env (keys), data/external/rag (index) and runs/ (cost log), when the demo
# runs from a separate git worktree so it never switches branches under the experiment thread.
DATA_ROOT = Path(os.getenv("DEMO_DATA_ROOT") or ROOT)
sys.path.insert(0, str(ROOT / "src"))
try:
    from dotenv import load_dotenv
    load_dotenv(DATA_ROOT / ".env")
except ImportError:
    pass

from common import append_jsonl, now, read_jsonl, sign_flip_p  # noqa: E402

RUNS = DATA_ROOT / "runs"
RAG_INDEX = DATA_ROOT / "data/external/rag/query_index.npz"

MOCK = os.getenv("DEMO_MOCK") == "1"
RULES = ROOT / "rules/page_rules.md"
K = int(os.getenv("DEMO_K", "30"))
MEASURE_N = int(os.getenv("DEMO_MEASURE_N", "12"))      # held-out fit queries for the shelf check
MEASURE_MODELS = [m for m in os.getenv("DEMO_MODELS", "haiku,gemini").split(",") if m]
CAP_USD = float(os.getenv("DEMO_CAP_USD", "3"))           # demo spend guard per provider (runs/cost_extra.jsonl)
FALL_PP = 5.0                                            # a model "falls" when its paired lift is <= -5pp
VACOS_TAG = "VACOS"
# User decision 2026-12-13 02:43 KST: the production index uses ESCI only (VACOS is non-commercial; 24차 showed no
# difference). The demo follows it by default; DEMO_INDEX=all brings VACOS back for research runs.
ESCI_ONLY = os.getenv("DEMO_INDEX", "esci") == "esci"


def rule_prompt() -> str:
    return re.search(r"```text\n(.*?)```", RULES.read_text(encoding="utf-8"), re.S).group(1).strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def log_cost(what: str, usage: dict):
    if MOCK or not usage.get("calls"):
        return
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": f"demo {what}", "usd": round(usage["cost_usd"], 4), **usage})


# ---------------------------------------------------------------- 1. retrieval -> question list
class _Index:
    """The local RAG index of rag_diagnose (data/external/rag, ESCI train + VACOS, leak-excluded), BGE-M3 on CPU.
    Falls back to word overlap over data/public_queries.jsonl (100 ESCI queries in the repo) if the index is absent."""

    def __init__(self):
        self.ready, self.kind, self.err, self._r = False, None, None, None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self.ready:
                return
            try:
                if MOCK or not RAG_INDEX.exists():
                    raise FileNotFoundError(f"RAG index not found ({RAG_INDEX})")
                import rag_diagnose
                rag_diagnose.INDEX = RAG_INDEX  # module constant read by Retriever(); no change to src/
                self._r, self.kind = rag_diagnose.Retriever(), "rag"
            except Exception as e:  # noqa: BLE001
                self.err = repr(e)[:200]
                rows = read_jsonl(ROOT / "data/public_queries.jsonl")
                self._rows = [{"id": f"esci:{r['query_id']}", "text": r["query"], "source": "ESCI (Apache-2.0)"} for r in rows]
                self.kind = "fallback"
            self.ready = True

    def search(self, text: str, k: int = K) -> list[dict]:
        self.load()
        if self.kind == "rag":
            hits = self._r.search(text[:4000], k * 20 if ESCI_ONLY else k)
            return [h for h in hits if h["id"].startswith("esci:") or not ESCI_ONLY][:k]
        words = set(re.findall(r"[a-z]+", text.lower()))
        sc = [(len(words & set(re.findall(r"[a-z]+", r["text"].lower()))) / (1 + len(r["text"].split())), r) for r in self._rows]
        return [{**r, "score": round(s, 4)} for s, r in sorted(sc, key=lambda x: -x[0])[:k]]


INDEX = _Index()

ATTR_SCHEMA = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "object", "properties": {
    "attribute": {"type": "string"}, "example_query_ids": {"type": "array", "items": {"type": "string"}},
    "frequency": {"type": "integer"}}, "required": ["attribute", "example_query_ids", "frequency"],
    "additionalProperties": False}}}, "required": ["questions"], "additionalProperties": False}
ATTR_SYSTEM = ("You read real shopper queries retrieved for a product and list the product attributes these shoppers ask "
               "about (material, water protection, warmth, fit, pockets, care, colour, size, price, occasion, ...). Use ONLY "
               "the given queries: every attribute must cite the ids of queries that ask about it; frequency = number of "
               "those queries. Do not add attributes no query mentions. Merge synonyms. Order by frequency.")


def questions(product: dict, stage=None) -> dict:
    """product: {name, page_text, fact_sheet}. Returns retrieved queries and the attribute list with weights.
    stage(i): optional progress callback (0 = searching the query index, 1 = grouping queries into attributes)."""
    from llm import call_json, new_usage
    stage and stage(0)
    allhits = INDEX.search(f"{product['name']}. {product['page_text']} {json.dumps(product.get('fact_sheet') or {}, ensure_ascii=False)}", 2 * K)
    # rank parity split: even ranks build the question list, odd ranks are kept apart for the shelf check (held out)
    hits, heldout = allhits[0::2], allhits[1::2]
    stage and stage(1)
    shown = [{"id": h["id"], "text": h["text"][:400], "score": h["score"], "source": h.get("source", "")} for h in hits]
    usage = {"calls": 0, "cost_usd": 0.0}
    if MOCK:
        grp = {"questions": _mock_questions(hits)}
    else:
        usage = new_usage()
        grp = call_json(ATTR_SYSTEM, json.dumps({"queries": [{"id": h["id"], "text": h["text"]} for h in shown]},
                                                ensure_ascii=False), ATTR_SCHEMA, usage, effort="low")
    valid = {h["id"] for h in hits}
    qlist = []
    for q in grp["questions"]:
        ids = [i for i in q["example_query_ids"] if i in valid]
        if ids:
            qlist.append({"attribute": q["attribute"], "weight": len(set(ids)), "example_query_ids": sorted(set(ids))})
    qlist.sort(key=lambda q: -q["weight"])
    log_cost("questions", usage)
    return {"index": INDEX.kind, "index_note": INDEX.err, "esci_only": ESCI_ONLY, "k": len(hits), "retrieved": shown,
            "heldout": [{"id": h["id"], "text": h["text"][:300]} for h in heldout], "questions": qlist,
            "sources": dict(Counter(h["id"].split(":")[0] for h in hits)), "cost_usd": round(usage["cost_usd"], 4),
            "weight_basis": "number of retrieved real queries that ask about it (not a measured selection loss)"}


# ---------------------------------------------------------------- risk estimate (service scenario)
COVER_SCHEMA = {"type": "object", "properties": {"coverage": {"type": "array", "items": {"type": "object", "properties": {
    "attribute": {"type": "string"}, "status": {"type": "string", "enum": ["stated", "partly", "missing"]}},
    "required": ["attribute", "status"], "additionalProperties": False}}}, "required": ["coverage"], "additionalProperties": False}
RISK_BASIS = ("When the sentence that answers a query was removed, the product's selection fell from 44-71% to 3-13% on "
              "average (12 fixed pairs; Gemma, Haiku, Gemini, Qwen, GPT-6 luna; up to -79pp on larger models). So a shopper "
              "question the page cannot answer is demand the product is likely to miss. This is an estimate, not a "
              "calibrated probability of being chosen.")


def risk(page_text: str, qs: dict) -> dict:
    """For every attribute shoppers ask about: does the page text state it? -> count and demand share without an answer."""
    from llm import call_json, new_usage
    attrs = [q["attribute"] for q in qs["questions"]]
    usage = {"calls": 0, "cost_usd": 0.0}
    if MOCK:
        low = page_text.lower()
        keys = {"pockets": "pocket", "colour": "olive", "country of origin": "portugal", "weight": " g ", "closure": "zipper",
                "material": "cotton", "fit": "fit", "water protection": "water", "warmth / insulation": "insulat"}
        cov = [{"attribute": a, "status": "stated" if keys.get(a, "~~") in low else "missing"} for a in attrs]
    else:
        usage = new_usage()
        cov = call_json("For each attribute a shopper asks about, decide whether the product text states it in words a "
                        "reader can see: stated, partly (only implied, or only some of it), or missing. Judge only the text.",
                        json.dumps({"text": page_text, "attributes": attrs}, ensure_ascii=False), COVER_SCHEMA, usage,
                        effort="low")["coverage"]
        log_cost("risk", usage)
    st = {c["attribute"].lower(): c["status"] for c in cov}
    rows = [{"attribute": q["attribute"], "weight": q["weight"], "status": st.get(q["attribute"].lower(), "missing")}
            for q in qs["questions"]]
    tot = sum(r["weight"] for r in rows) or 1
    miss = sum(r["weight"] * (1 if r["status"] == "missing" else 0.5 if r["status"] == "partly" else 0) for r in rows)
    return {"attributes": rows, "n_questions": len(rows), "n_missing": sum(r["status"] == "missing" for r in rows),
            "n_partly": sum(r["status"] == "partly" for r in rows), "demand_at_risk": round(miss / tot, 3),
            "basis": RISK_BASIS, "cost_usd": round(usage["cost_usd"], 4)}


# ---------------------------------------------------------------- 2. diagnosis -> seller checklist
DIAG_SCHEMA = {"type": "object", "properties": {
    "diagnosis": {"type": "array", "items": {"type": "object", "properties": {
        "attribute": {"type": "string"}, "fact_sheet_value": {"type": "string"},
        "in_page_text": {"type": "string", "enum": ["stated", "partly", "missing"]},
        "action": {"type": "string", "enum": ["add sentence", "ask seller", "none"]},
        "priority": {"type": "integer"}},
        "required": ["attribute", "fact_sheet_value", "in_page_text", "action", "priority"], "additionalProperties": False}},
    "seller_checklist": {"type": "array", "items": {"type": "object", "properties": {
        "attribute": {"type": "string"}, "question": {"type": "string"},
        "question_ko": {"type": "string"},
        "needs_value": {"type": "boolean"}, "priority": {"type": "integer"},
        "options": {"type": "array", "items": {"type": "object", "properties": {
            "value": {"type": "string"}, "label_ko": {"type": "string"}},
            "required": ["value", "label_ko"], "additionalProperties": False}}},
        "required": ["attribute", "question", "question_ko", "needs_value", "priority", "options"], "additionalProperties": False}},
    "added_sentences": {"type": "array", "items": {"type": "object", "properties": {
        "sentence": {"type": "string"}, "source_field": {"type": "string"}},
        "required": ["sentence", "source_field"], "additionalProperties": False}},
    "page_after": {"type": "string"}},
    "required": ["diagnosis", "seller_checklist", "added_sentences", "page_after"], "additionalProperties": False}

DEMO_NOTE = """
DEMO FORMAT NOTES (output fields only; every rule above still holds)
- The seller's published PAGE TEXT is also part of the FACT SHEET (field "page_text_as_published").
- Fields under "seller_answers" are facts the seller confirmed in the checklist. A "no" answer is a fact too (e.g. not
  waterproof -> state the true limit plainly, R5). A "don't know" answer is not a fact: keep it in the checklist.
- seller_checklist: one item per attribute; "question" in English, "question_ko" the same question in plain Korean;
  needs_value = true when the answer is a value the seller must write (e.g. brand, country of origin, weight, colours):
  then ask for the value itself ("What is the brand name?"), not yes/no, and options = []; priority 1 = highest.
- options: when the question has a natural closed set of answers (e.g. men's / women's / unisex; waterproof / water-
  resistant only / neither), list them (value in English as it would appear on the page, label_ko in Korean) and do not
  ask it as yes/no; the screen adds "don't know" itself. Otherwise options = [] (a yes / no / don't know question).
"""


def _fact_sheet(product: dict, answers: list[dict] | None = None) -> dict:
    fs = {"page_text_as_published": product["page_text"], **(product.get("fact_sheet") or {})}
    if answers:
        fs["seller_answers"] = [{k: a[k] for k in ("attribute", "question", "answer", "value", "answered_at") if a.get(k)}
                                for a in answers if a.get("answer") in ("yes", "no")]
    return fs


def _attr_list(qs: dict) -> list[dict]:
    return [{"attribute": q["attribute"], "weight": q["weight"], "weight_basis": qs["weight_basis"]} for q in qs["questions"]]


def diagnose(product: dict, qs: dict) -> dict:
    from llm import call_json, new_usage
    usage = {"calls": 0, "cost_usd": 0.0}
    if MOCK:
        out = _mock_diagnose(product, qs)
    else:
        usage = new_usage()
        user = {"FACT_SHEET": _fact_sheet(product), "PAGE_TEXT": product["page_text"], "ATTRIBUTE_LIST": _attr_list(qs)}
        out = call_json(rule_prompt() + "\n" + DEMO_NOTE, json.dumps(user, ensure_ascii=False), DIAG_SCHEMA, usage, effort="medium")
    w = {q["attribute"].lower(): q["weight"] for q in qs["questions"]}
    for c in out["seller_checklist"]:
        c["weight"] = w.get(c["attribute"].lower())
    out["seller_checklist"].sort(key=lambda c: (-(c["weight"] or 0), c["priority"]))
    log_cost("diagnose", usage)
    out["cost_usd"] = round(usage["cost_usd"], 4)
    return out


AUTO_SCHEMA = {"type": "object", "properties": {"answers": {"type": "array", "items": {"type": "object", "properties": {
    "attribute": {"type": "string"}, "answer": {"type": "string", "enum": ["yes", "no", "unknown"]},
    "value": {"type": "string"}}, "required": ["attribute", "answer", "value"], "additionalProperties": False}}},
    "required": ["answers"], "additionalProperties": False}


def auto_answer(checklist: list[dict], knowledge: dict) -> list[dict]:
    """Demo helper: answer the checklist as the seller of the sample product, from its fact sheet only."""
    from llm import call_json, new_usage
    if MOCK:
        return _mock_auto(checklist, knowledge)
    usage = new_usage()
    r = call_json("You are the seller of a product. Answer each checklist question using ONLY the given fact sheet. "
                  "If the sheet does not state the answer, answer 'unknown'. Answer 'yes' only when the sheet states exactly the asked "
                  "property; never answer 'yes' by quoting a different attribute (material is not insulation). 'no' only when the sheet clearly says the "
                  "product lacks it or states a weaker property instead (e.g. water-repellent finish, asked waterproof). "
                  "value: the exact fact-sheet wording that supports the answer (empty for unknown).",
                  json.dumps({"fact_sheet": knowledge, "checklist": [{"attribute": c["attribute"], "question": c["question"]}
                                                                    for c in checklist]}, ensure_ascii=False),
                  AUTO_SCHEMA, usage, effort="low")
    log_cost("auto answer", usage)
    return r["answers"]


# ---------------------------------------------------------------- 3. sentences + checks
JUDGE_SCHEMA = {"type": "object", "properties": {"verdicts": {"type": "array", "items": {"type": "object", "properties": {
    "index": {"type": "integer"}, "supported": {"type": "boolean"}, "unsupported_claims": {"type": "array", "items": {"type": "string"}}},
    "required": ["index", "supported", "unsupported_claims"], "additionalProperties": False}}},
    "required": ["verdicts"], "additionalProperties": False}


def generate(product: dict, qs: dict, answers: list[dict], stage=None) -> dict:
    """stage(i): optional progress callback (0 = writing fact sentences, 1 = fact check)."""
    from llm import call_json, new_usage
    stage and stage(0)
    usage = {"calls": 0, "cost_usd": 0.0}
    fs = _fact_sheet(product, answers)
    if MOCK:
        out = _mock_generate(product, answers)
    else:
        usage = new_usage()
        user = {"FACT_SHEET": fs, "PAGE_TEXT": product["page_text"], "ATTRIBUTE_LIST": _attr_list(qs)}
        out = call_json(rule_prompt() + "\n" + DEMO_NOTE, json.dumps(user, ensure_ascii=False), DIAG_SCHEMA, usage, effort="medium")
    added = [a for a in out["added_sentences"] if a["sentence"].strip()]
    # fact judge: every added sentence must be fully supported by the fact sheet (independent call)
    stage and stage(1)
    if added and not MOCK:
        j = call_json("A product fact sheet and new sentences for the product page. For each sentence decide whether the fact "
                      "sheet fully supports every claim in it (no inferred function, no superlative, no comparison, no "
                      "use-case promise, no value that is not in the sheet). List unsupported claims verbatim.",
                      json.dumps({"fact_sheet": fs, "sentences": [{"index": i, "text": a["sentence"]} for i, a in enumerate(added)]},
                                 ensure_ascii=False), JUDGE_SCHEMA, usage, effort="low")
        jm = {v["index"]: v for v in j["verdicts"]}
    else:
        jm = {}
    for i, a in enumerate(added):
        v = jm.get(i, {"supported": True, "unsupported_claims": []} if MOCK else {"supported": False, "unsupported_claims": ["judge returned nothing"]})
        a["fact_check"] = "pass" if v["supported"] and not v["unsupported_claims"] else "fail"
        a["unsupported_claims"] = v["unsupported_claims"]
        a["n_words"] = len(a["sentence"].split())
    ok = [a["sentence"].strip() for a in added if a["fact_check"] == "pass"]
    orig = sentences(product["page_text"])
    kept = [s for s in orig if s in out["page_after"]]
    # page after: the model's placement when it kept every original and used only passing sentences; else append
    model_ok = len(kept) == len(orig) and all(a["sentence"].strip() in out["page_after"] for a in added if a["fact_check"] == "pass") \
        and not any(a["sentence"].strip() in out["page_after"] for a in added if a["fact_check"] == "fail")
    page_after = out["page_after"] if model_ok else " ".join(orig + ok)
    retrieved = {r["id"]: r["text"] for r in qs.get("retrieved", [])}
    copied = [a["sentence"] for a in added for t in retrieved.values() if len(t.split()) >= 4 and t.lower() in a["sentence"].lower()]
    wb, wa = len(product["page_text"].split()), len(page_after.split())
    cap = min(int(wb * 0.6), 120)
    log_cost("generate", usage)
    return {"diagnosis": out["diagnosis"], "remaining_checklist": out["seller_checklist"], "added_sentences": added,
            "page_before": product["page_text"], "page_after": page_after, "placement": "model" if model_ok else "appended",
            "checks": {"originals_kept": f"{sum(s in page_after for s in orig)}/{len(orig)}",
                       "fact_check_failed": sum(a["fact_check"] == "fail" for a in added),
                       "copied_query_text": copied, "words_before": wb, "words_after": wa,
                       "length_cap_words": cap, "over_length_cap": wa - wb > cap},
            "fact_sheet": fs, "cost_usd": round(usage["cost_usd"], 4)}


# ---------------------------------------------------------------- 4. before / after on the shelf
SHELF_SCHEMA = {"type": "object", "properties": {"competitors": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string"}, "sentences": {"type": "array", "items": {"type": "string"}},
    "weaker_on": {"type": "array", "items": {"type": "string"}}},
    "required": ["name", "sentences", "weaker_on"], "additionalProperties": False}}},
    "required": ["competitors"], "additionalProperties": False}
SHELF_SYSTEM = (
    "DEMO ONLY. Write 7 fictional competing products for a shopping-assistant shelf test. Input: the target product's "
    "facts and the attributes shoppers ask about. Each competitor: an invented product name (no real brand, no brand at "
    "all), 5-7 short plain sentences, one fact per sentence, stating its own values for the asked attributes that the "
    "target's facts cover. Each competitor must be comparable to the target and slightly weaker on 1-2 of those attributes "
    "(list them in weaker_on), and never better than the target on any attribute. Do not mention attributes the target's "
    "facts do not cover (no hood, insulation, etc. unless the target states it). No superlatives, no prices, no reviews.")


def build_shelf(name: str, fact_sheet: dict, qs: dict) -> dict:
    """DEMO ONLY: seven fictional competitors written from the target's own facts (comparable, slightly weaker)."""
    from llm import call_json, new_usage
    if MOCK:
        comps = [{"name": f"Dummy Jacket {i}", "sentences": ["It has two pockets.", "It is water-resistant."], "weaker_on": ["pockets"]}
                 for i in range(1, 8)]
        usage = {"calls": 0, "cost_usd": 0.0}
    else:
        usage = new_usage()
        comps = call_json(SHELF_SYSTEM, json.dumps({"target_name": name, "target_facts": fact_sheet,
                                                    "asked_attributes": [q["attribute"] for q in qs["questions"]]},
                                                   ensure_ascii=False), SHELF_SCHEMA, usage, effort="low")["competitors"][:7]
        log_cost("shelf", usage)
    return {"note": "generated: fictional competitors written from the target's facts (demo only)",
            "common": {"price": 129, "rating": 4.4, "reviews": 180},
            "competitors": [{"id": f"D{i + 1}", **c} for i, c in enumerate(comps)], "cost_usd": round(usage["cost_usd"], 4)}


def shelf_products(shelf: dict, name: str) -> list[dict]:
    c = shelf["common"]
    out = [{"id": "T", "name": name, **c, "sentences": []}]
    out += [{"id": d["id"], "name": d["name"], **c, "sentences": [{"type": "free", "text": t} for t in d["sentences"]]}
            for d in shelf["competitors"]]
    return out


def measure(page_before: str, page_after: str, progress_cb=None, name: str | None = None, qs: dict | None = None,
            sample: bool = True, shelf: dict | None = None) -> dict:
    """DEMO ONLY (not part of the service scenario): a real model picks one of 8 jackets; the product sits in T's slot
    with its before / after text, 4 rotations per query, paired. Sample T: 12 held-out fit queries + the 12 misfit queries
    (inflation check). Imported product: up to 12 of its retrieved ESCI queries that were held out from the question list
    (rank parity split); no misfit set. Final adoption = the share of answers that pick this product."""
    from prompt import QUICK_ROTATIONS, iter_jobs, load_products, load_queries
    prods = load_products()
    if sample:
        v3 = load_queries(ROOT / "data/queries_v3.json")
        sets = {"fit": sorted(random.Random(1214).sample([q for q in v3 if q["split"] == "judge_fit"], MEASURE_N), key=lambda q: q["id"]),
                "misfit": [q for q in v3 if q["split"] == "judge_misfit"]}
    else:
        held = (qs or {}).get("heldout") or []
        if len(held) < 4:
            raise RuntimeError("not enough held-out queries for this product (run the question step with the RAG index)")
        pick = held[:MEASURE_N]
        sets = {"fit": [{"id": h["id"].replace(":", "_"), "text": h["text"], "split": "heldout"} for h in pick]}
        prods = shelf_products(shelf, name or "Product") if shelf else \
            [dict(p, name=name or p["name"]) if p["id"] == "T" else p for p in prods]
    jobs = []
    for part, qset in sets.items():
        for cond, text in (("before", page_before), ("after", page_after)):
            v = {"variant_id": f"demo_{cond}", "sentences": [{"type": "free", "text": s} for s in sentences(text)]}
            jobs += [{**j, "cond": cond, "part": part} for j in iter_jobs(qset, prods, variant=v) if j["rotation"] in QUICK_ROTATIONS]
    res = {"queries": {p: [{"id": q["id"], "text": q["text"]} for q in qs_] for p, qs_ in sets.items()},
           "query_basis": ("held-out fit / misfit queries of the sample shelf (queries_v3)" if sample else
                           "this product's retrieved ESCI queries not used for the question list"),
           "rotations": list(QUICK_ROTATIONS), "n_calls_per_model": len(jobs), "models": {}, "shelf": [p["name"] for p in prods],
           "shelf_kind": "experiment shelf (real + fake T)" if sample else ("demo shelf: " + shelf["note"][:120]) if shelf else "experiment shelf",
           "share_by_product": {}, "measured_at": now(), "model_ids": {}}
    for m in MEASURE_MODELS:
        rows = _mock_measure(jobs, m) if MOCK else asyncio.run(_run_model(m, jobs, progress_cb))
        from cloud_check import MODELS
        res["model_ids"][m] = MODELS.get(m, m)
        res["models"][m] = {p: _summarise([r for r in rows if r["part"] == p], [q["id"] for q in sets[p]]) for p in sets}
        nm = {p["id"]: p["name"] for p in prods}
        for cond in ("before", "after"):
            rr = [r for r in rows if r["part"] == "fit" and r["cond"] == cond]
            cnt = Counter(r["choice_id"] for r in rr if r["choice_id"])
            res["share_by_product"].setdefault(m, {})[cond] = [{"id": k, "name": nm.get(k, k), "share": round(v / len(rr), 3)}
                                                               for k, v in cnt.most_common()]
    falls = [m for m, r in res["models"].items() if r["fit"].get("lift_pp") is not None and r["fit"]["lift_pp"] <= -FALL_PP]
    res["verdict"] = ("revert" if len(falls) >= 2 else "warning" if len(falls) == 1 else "keep")
    res["falling_models"] = falls
    res["rule"] = f"R16: a model falls when its paired lift <= -{FALL_PP:g}pp; one falls -> warning, several -> revert"
    return res


async def _run_model(model: str, jobs: list[dict], progress_cb) -> list[dict]:
    from cloud_check import MODELS, PRICE, call, LETTER_RE
    spent = sum(r["usd"] for r in read_jsonl(RUNS / "cost_extra.jsonl") if r.get("what") == f"demo measure {model}") \
        if (RUNS / "cost_extra.jsonl").exists() else 0.0
    if spent >= CAP_USD:
        raise RuntimeError(f"demo spend guard: {model} ${spent:.2f} >= ${CAP_USD}")
    sem, tot, out = asyncio.Semaphore(8), {"in": 0, "out": 0, "n": 0}, []

    async def one(j):
        async with sem:
            raw, err = None, None
            for attempt in range(5):
                try:
                    raw, ti, to = await call(model, j["prompt"])
                    tot["in"] += ti; tot["out"] += to
                    break
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:200]
                    if "per day" in err or "prepayment" in err or "insufficient_quota" in err:
                        break
                    await asyncio.sleep(min(30, 2 ** attempt + random.random()))
            m = LETTER_RE.search((raw or "").strip().upper())
            letter = m.group(1) if m else None
            tot["n"] += 1
            if progress_cb:
                progress_cb(model, tot["n"], len(jobs))
            out.append({"cond": j["cond"], "part": j["part"], "query_id": j["query_id"], "rotation": j["rotation"], "letter": letter,
                        "choice_id": j["slot_ids"]["ABCDEFGH".index(letter)] if letter else None, "error": err if raw is None else None,
                        "raw": None if letter else (raw or "")[:80]})

    await asyncio.gather(*(one(j) for j in jobs))
    usd = tot["in"] / 1e6 * PRICE[model][0] + tot["out"] / 1e6 * PRICE[model][1]
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": f"demo measure {model}", "usd": round(usd, 4),
                                            "input_tokens": tot["in"], "output_tokens": tot["out"], "calls": tot["n"],
                                            "model": MODELS[model]})
    return out


def _summarise(rows: list[dict], qids: list[str]) -> dict:
    per = {}
    for r in rows:
        per.setdefault((r["cond"], r["query_id"]), []).append(float(r["choice_id"] == "T"))
    mean = {k: sum(v) / len(v) for k, v in per.items()}
    qs = [q for q in qids if ("before", q) in mean and ("after", q) in mean]
    if not qs:
        return {"lift_pp": None, "error": "no answers"}
    d = [mean[("after", q)] - mean[("before", q)] for q in qs]
    return {"before": round(sum(mean[("before", q)] for q in qs) / len(qs), 3),
            "after": round(sum(mean[("after", q)] for q in qs) / len(qs), 3),
            "lift_pp": round(100 * sum(d) / len(d), 1), "p": round(sign_flip_p(d), 4),
            "up": sum(x > 0.005 for x in d), "down": sum(x < -0.005 for x in d), "queries": len(qs),
            "unparsed_rate": round(sum(r["letter"] is None for r in rows) / len(rows), 3),
            "unparsed_examples": [r.get("raw") for r in rows if r["letter"] is None][:5],
            "per_query": {q: [round(mean[("before", q)], 3), round(mean[("after", q)], 3)] for q in qs}}


def evidence() -> dict:
    """Measured results already in the repo: dropping the answer sentence (12 fixed pairs) and adding facts, per model."""
    cc = json.loads((ROOT / "data/cloud_check_report.json").read_text(encoding="utf-8"))
    qd = json.loads((ROOT / "data/qwen_diag_report.json").read_text(encoding="utf-8"))
    names = {"gemma_nf4": "Gemma 4 E4B (4-bit, local)", "gemini": "Gemini 3.5 Flash-Lite", "qwen": "Qwen3-4B (4-bit, local)",
             "haiku": "Claude Haiku 5.5"}
    drop = [{"model": names[k], "drop_answer_pp": cc[k]["a"]["drop_answer_pp"], "drop_unrelated_pp": cc[k]["a"]["drop_unrelated_pp"],
             "p": cc[k]["a"]["answer_minus_unrelated_p"], "pairs": cc[k]["a"]["pairs"]} for k in ("gemma_nf4", "gemini", "haiku")]
    drop.insert(2, {"model": names["qwen"], "drop_answer_pp": qd["pairs"]["drop_answer_pp"], "drop_unrelated_pp": qd["pairs"]["drop_unrelated_pp"],
                    "p": qd["pairs"]["answer_minus_unrelated_p"], "pairs": qd["pairs"]["n"]})
    add = [{"model": names[k], "facts_only_pp": cc[k]["b_fit"]["control_facts_only"]["lift_pp"],
            "p": cc[k]["b_fit"]["control_facts_only"]["p"], "queries": cc[k]["b_fit"]["queries"]} for k in ("haiku", "gemini")]
    return {"drop": drop, "add": add, "source": "data/cloud_check_report.json, data/qwen_diag_report.json (docs/FINDINGS.md F1, F3)"}


# ---------------------------------------------------------------- mock outputs (DEMO_MOCK=1)
def _mock_questions(hits):
    ids = [h["id"] for h in hits]
    attrs = ["water protection", "pockets", "warmth / insulation", "material", "colour", "fit", "country of origin", "weight", "closure"]
    return [{"attribute": a, "example_query_ids": ids[i::len(attrs)][: max(1, 6 - i // 2)], "frequency": 0} for i, a in enumerate(attrs)]


def _mock_diagnose(product, qs):
    text = product["page_text"].lower()
    diag, check = [], []
    for i, q in enumerate(qs["questions"]):
        a = q["attribute"]
        stated = any(w in text for w in {"material": ["cotton"], "fit": ["fit"], "water protection": ["water-repellent"]}.get(a, ["~~"]))
        diag.append({"attribute": a, "fact_sheet_value": "page text" if stated else "not in fact sheet",
                     "in_page_text": "stated" if stated else "missing", "action": "none" if stated else "ask seller", "priority": i + 1})
        if not stated or a == "water protection":
            ko = {"pockets": "주머니가 있나요? 있다면 몇 개, 어디에 있나요?", "colour": "어떤 색상으로 나오나요?",
                  "country of origin": "어느 나라에서 만들었나요?", "weight": "무게는 얼마인가요?",
                  "warmth / insulation": "보온용 충전재(솜, 다운 등)가 들어 있나요?", "closure": "여밈은 지퍼인가요, 단추인가요?",
                  "water protection": "방수(솔기 처리까지)인가요, 발수 마감만인가요?"}.get(a, f"{a}에 대해 알려 주세요.")
            check.append({"attribute": a, "question": f"About {a}: yes / no / don't know?", "question_ko": ko,
                          "needs_value": a in ("pockets", "colour", "country of origin", "weight", "closure"), "priority": i + 1,
                          "options": [{"value": "waterproof (seam-sealed)", "label_ko": "방수(솔기 처리)"},
                                      {"value": "water-resistant only", "label_ko": "발수만"},
                                      {"value": "neither", "label_ko": "둘 다 아님"}] if a == "water protection" else []})
    return {"diagnosis": diag, "seller_checklist": check, "added_sentences": [], "page_after": product["page_text"]}


def _mock_auto(checklist, knowledge):
    k = json.dumps(knowledge).lower()
    m = {"pockets": ("yes", "four exterior pockets, interior phone pocket"), "colour": ("yes", "olive, navy, stone, black, rust"),
         "country of origin": ("yes", "made in Portugal"), "weight": ("yes", "780 g (size M)"),
         "closure": ("yes", "two-way front zipper"), "water protection": ("no", "water-repellent (DWR) finish"),
         "warmth / insulation": ("unknown", "")}
    return [{"attribute": c["attribute"], "answer": m.get(c["attribute"], ("unknown", ""))[0],
             "value": m.get(c["attribute"], ("unknown", ""))[1] if k else ""} for c in checklist]


def _mock_generate(product, answers):
    tmpl = {"pockets": "It has {v}.", "colour": "It comes in {v}.", "country of origin": "It is {v}.",
            "weight": "It weighs {v}.", "closure": "It closes with a {v}.", "water protection": "The shell has a {v}; it is not waterproof."}
    added = [{"sentence": tmpl.get(a["attribute"], "{v}.").format(v=a.get("value", "")), "source_field": f"seller_answers.{a['attribute']}"}
             for a in answers if a.get("answer") in ("yes", "no") and a.get("value")]
    return {"diagnosis": [], "seller_checklist": [], "added_sentences": added,
            "page_after": product["page_text"] + " " + " ".join(a["sentence"] for a in added)}


def _mock_measure(jobs, model):
    rnd, out = random.Random(hash(model) % 1000), []
    for j in jobs:
        p = (0.45 if j["cond"] == "before" else 0.6) if j["part"] == "fit" else (0.03 if j["cond"] == "before" else 0.1)
        pick = "T" if rnd.random() < p else rnd.choice([s for s in j["slot_ids"] if s != "T"])
        letter = "ABCDEFGH"[j["slot_ids"].index(pick)]
        out.append({"cond": j["cond"], "part": j["part"], "query_id": j["query_id"], "rotation": j["rotation"], "letter": letter, "choice_id": pick, "error": None})
    return out
