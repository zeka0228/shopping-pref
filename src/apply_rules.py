"""Exploratory check of rules/page_rules.md (draft v0.1): apply the rule prompt to R8 and 4 ESCI dev products.

    python src/apply_rules.py make      # LLM applies the rules -> diagnosis, seller questions, added sentences
    python src/apply_rules.py score     # R8 rule version on the real 8-product shelf (GPU, ~4 min)
    python src/apply_rules.py report

Checks per product: (1) every original sentence survives verbatim in the after-text, (2) the added sentences pass
the existing fact judge (truth.check against the fact sheet; facts from the sheet are allowed, nothing else),
(3) word growth. For R8 also the selection share on the real shelf vs the stored baseline (same pairing as
experiment 7 styles). Texts stay local: data/exp7/local (R8) and data/external/rules_check (ESCI).
Replaces the deferred "experiment 7 R8 optimisation" (coordinator note 20:31). Exploratory, n = 1 shelf.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress, read_jsonl, sign_flip_p  # noqa: E402

RULES = ROOT / "rules/page_rules.md"
OUT_R8 = ROOT / "data/exp7/local/rules_R8.json"
OUT_ESCI = ROOT / "data/external/rules_check"
SCHEMA = {"type": "object", "properties": {
    "diagnosis": {"type": "array", "items": {"type": "object", "properties": {
        "attribute": {"type": "string"}, "fact_sheet_value": {"type": "string"},
        "in_page_text": {"type": "string", "enum": ["stated", "partly", "missing"]},
        "action": {"type": "string", "enum": ["add sentence", "ask seller", "none"]},
        "priority": {"type": "integer"}},
        "required": ["attribute", "fact_sheet_value", "in_page_text", "action", "priority"], "additionalProperties": False}},
    "seller_checklist": {"type": "array", "items": {"type": "string"}},
    "added_sentences": {"type": "array", "items": {"type": "object", "properties": {
        "sentence": {"type": "string"}, "source_field": {"type": "string"}},
        "required": ["sentence", "source_field"], "additionalProperties": False}},
    "page_after": {"type": "string"}},
    "required": ["diagnosis", "seller_checklist", "added_sentences", "page_after"], "additionalProperties": False}
JACKET_ATTRS = ("material / shell fabric, water resistance or waterproofing, warmth / insulation, hood, pockets "
                "(number, inner pocket, phone), closure (zipper type), weight, fit / cut, length, care / washing, "
                "colors, sizes, country of origin, packability, breathability, adjustable cuffs / hem")


def rule_prompt() -> str:
    m = re.search(r"```text\n(.*?)```", RULES.read_text(encoding="utf-8"), re.S)
    return m.group(1).strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def esci_products(n: int = 4) -> list[dict]:
    import pandas as pd
    from exp15_variants import EXT, a0, fields
    qs = [q for q in json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))["queries"] if q["split"] == "dev"]
    pids = sorted(random.Random(1213).sample([q["target_product_id"] for q in qs], n))
    prods = pd.read_parquet(EXT / "esci/shopping_queries_dataset_products.parquet")
    prods = prods[prods.product_locale == "us"].drop_duplicates("product_id").set_index("product_id").loc[pids]
    out = []
    for pid in pids:
        f = fields(pid, prods)
        out.append({"id": pid, "name": f["product_title"], "description": a0(f),
                    "facts": {"title": f["product_title"], "description": f["product_description"],
                              "bullet_points": f["product_bullet_point"], "brand": f["product_brand"],
                              "color": f["product_color"]}})
    return out


def make():
    import truth
    from llm import call_json, new_usage
    from reword import load_product
    truth.FREE_ORDER, truth.MEANING, truth.MAX_WORDS = True, False, 10_000
    usage, system = new_usage(), rule_prompt()
    r8 = load_product("R8")
    items = [("R8", {"id": "R8", "name": r8["name"], "description": " ".join(truth.original_sentences(r8)),
                     "facts": r8["facts"], "sentences": r8["sentences"]}, JACKET_ATTRS)]
    items += [(p["id"], p, None) for p in esci_products()]
    OUT_ESCI.mkdir(parents=True, exist_ok=True)
    for pid, p, attrs in items:
        user = {"FACT_SHEET": p["facts"], "PAGE_TEXT": p["description"]}
        if attrs:
            user["ATTRIBUTE_LIST"] = attrs
        out = call_json(system, json.dumps(user, ensure_ascii=False), SCHEMA, usage, effort="medium")
        added = [a["sentence"].strip() for a in out["added_sentences"] if a["sentence"].strip()]
        orig = sentences(p["description"])
        kept = [s for s in orig if s in out["page_after"]]
        v = truth.check([[{"type": "free", "text": s} for s in added]], p, usage)[0] if added else \
            {"passed": True, "rule_errors": [], "unsupported_claims": []}
        rec = {"product": pid, "time": now(), "n_words_before": len(p["description"].split()),
               "n_words_after": len(out["page_after"].split()), "n_added": len(added),
               "originals_kept": f"{len(kept)}/{len(orig)}", "fact_check_passed": not (v["rule_errors"] or v["unsupported_claims"]),
               "fact_check": {"rule_errors": v["rule_errors"], "unsupported_claims": v["unsupported_claims"]},
               "n_ask_seller": len(out["seller_checklist"]),
               "diagnosis_counts": {k: sum(d["in_page_text"] == k for d in out["diagnosis"]) for k in ("stated", "partly", "missing")},
               "output": out}
        dest = OUT_R8 if pid == "R8" else OUT_ESCI / f"rules_{pid}.json"
        if pid == "R8":
            rec["variant"] = {"variant_id": "rules_v0.1_R8", "source": "rules", "uses_new_facts": True,
                              "sentences": [{"type": "free", "text": s} for s in sentences(out["page_after"])]}
        dest.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        progress(f"rules {pid}: +{len(added)} sentences, {rec['n_words_before']}->{rec['n_words_after']} words, "
                 f"originals kept {rec['originals_kept']}, fact check {'pass' if rec['fact_check_passed'] else 'FAIL'}, "
                 f"ask seller {rec['n_ask_seller']}")
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": "apply rules v0.1", "usd": round(usage["cost_usd"], 4), **usage})
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in usage.items()}))


def score(src: Path | None = OUT_R8, tag: str = "rules", model: str | None = None):
    from exp7_styles import PRODUCTS, QUERIES
    from prompt import iter_jobs, load_products, load_queries
    from score_gemma import LocalScorer
    v = json.loads(src.read_text(encoding="utf-8"))["variant"] if src else None
    qs, prods, sc = load_queries(QUERIES), load_products(PRODUCTS), (LocalScorer(model) if model else LocalScorer())
    rows = [sc.score_job(j) for j in iter_jobs(qs, prods, variant=v, target="R8")]
    out = RUNS / f"exp7_{tag}_R8.jsonl"
    if out.exists():
        out.unlink()
    append_jsonl(out, rows)
    progress(f"{tag} R8: {len(rows)} passes")


def report(tag: str = "rules", base_file: str = "exp7_base.jsonl"):
    from exp7_styles import FIT, share
    base = share(read_jsonl(RUNS / base_file))
    v = share(read_jsonl(RUNS / f"exp7_{tag}_R8.jsonl"))
    assert set(v) == set(base)
    fit = set(json.loads(FIT.read_text(encoding="utf-8"))["fits"])
    qids = sorted({q for q, _ in base})
    lq = {q: sum(v[c] - base[c] for c in base if c[0] == q) / 8 for q in qids}
    bq = {q: sum(x for c, x in base.items() if c[0] == q) / 8 for q in qids}
    f, nf = [lq[q] for q in fit], [lq[q] for q in qids if q not in fit]
    rep = {"fit_n": len(f), "fit_share_before": round(sum(bq[q] for q in fit) / len(fit), 4),
           "fit_lift_pp": round(100 * sum(f) / len(f), 2), "fit_p": round(sign_flip_p(f), 4),
           "fit_up": sum(x > 0.005 for x in f), "fit_down": sum(x < -0.005 for x in f),
           "nonfit_n": len(nf), "nonfit_lift_pp": round(100 * sum(nf) / len(nf), 2), "nonfit_p": round(sign_flip_p(nf), 4),
           "per_query_lift_pp": {q: round(100 * lq[q], 1) for q in qids}}
    print(rep)
    (ROOT / f"data/exp7/{tag}_R8_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["score", "--qwen"]:  # 20차 follow-up: same shelf on Qwen3-4B (exploratory)
        q = "Qwen/Qwen3-4B-Instruct-2507"
        score(None, "qwen_base", q)
        score(OUT_R8, "qwen_rules", q)
        score(ROOT / "data/exp7/local/rag_R8.json", "qwen_rag", q)
    elif sys.argv[1:] == ["report", "--qwen"]:
        report("qwen_rules", "exp7_qwen_base_R8.jsonl")
        report("qwen_rag", "exp7_qwen_base_R8.jsonl")
    elif sys.argv[1:] == ["score", "--rag"]:
        score(ROOT / "data/exp7/local/rag_R8.json", "rag")
    elif sys.argv[1:] == ["report", "--rag"]:
        report("rag")
    else:
        {"make": make, "score": score, "report": report}[sys.argv[1]]()
