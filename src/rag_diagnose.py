"""RAG page diagnosis (rules/page_rules.md v0.2; user decision 21:14: diagnosis rules built with RAG).

    python src/rag_diagnose.py index [--device cuda]   # query index: ESCI train apparel queries + VACOS jacket texts
    python src/rag_diagnose.py glossary                # small standard-term glossary from ESCI apparel bullets
    python src/rag_diagnose.py run                     # R8 + the 4 ESCI dev products of apply_rules (v0.1)
    python src/rag_diagnose.py compare                 # v0.1 vs v0.2 (attribute lists, checks, counts)

Leakage guard: ESCI dev/eval query ids, every query that has a dev/eval target product among its candidates,
and the 60 VACOS texts used in 13차/16차 are left out of the index; the 28 R8-shelf queries are synthetic and
never indexed. Index, texts and outputs stay local (data/external/rag, git-ignored). VACOS rows carry
source "VACOS_NLQ (CC BY-NC-SA 3.0, non-commercial research only)".
Not built yet (interface only): mandatory product-information notice items, other sellers of the same model.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress  # noqa: E402

EXT = ROOT / "data/external"
RAG = EXT / "rag"
INDEX = RAG / "query_index.npz"
GLOSS = RAG / "glossary.json"
RULES = ROOT / "rules/page_rules.md"
K = 30
VACOS_SRC = "VACOS_NLQ (CC BY-NC-SA 3.0, non-commercial research only)"
# attribute -> surface-form patterns harvested from bullets (counts decide the standard form)
TERMS = {
    "water protection": r"waterproof|water[- ]resistant|water[- ]repellent|dwr|seam[- ]sealed|rain[- ]?proof",
    "wind protection": r"windproof|wind[- ]resistant|windbreaker",
    "insulation / warmth": r"\d+[- ]fill(?: power)?(?: down)?|down[- ]filled|synthetic insulation|insulated|fleece[- ]lined|sherpa[- ]lined|thermal",
    "shell material": r"\d+% (?:polyester|nylon|cotton|wool|merino wool|spandex|elastane|rayon|acrylic|linen)|ripstop|softshell|polyester|nylon|cotton|merino wool|wool|denim|fleece|corduroy",
    "stretch": r"stretch(?:y)?|4[- ]way stretch|spandex|elastane",
    "breathability": r"breathable|moisture[- ]wicking|quick[- ]dry(?:ing)?",
    "closure": r"(?:two|2)[- ]way zipper|ykk zipper|full[- ]zip|half[- ]zip|snap buttons?|button[- ]front|zipper closure|drawstring",
    "hood": r"detachable hood|adjustable hood|removable hood|hooded",
    "pockets": r"zip(?:pered)? pockets?|chest pocket|interior pocket|inner pocket|hand pockets?|\w+ pockets",
    "fit": r"slim fit|regular fit|relaxed fit|classic fit|athletic fit|loose fit|oversized",
    "care": r"machine wash(?:able)?(?: cold)?|hand wash|dry clean only|tumble dry low",
    "packability": r"packable|packs into",
    "cuffs and hem": r"adjustable cuffs|elastic cuffs|ribbed cuffs|adjustable hem|drawcord hem",
    "length": r"hip[- ]length|thigh[- ]length|knee[- ]length|cropped|longline",
}


def held_out() -> tuple[set[int], set[str]]:
    sp = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))["queries"]
    return {q["query_id"] for q in sp}, {q["target_product_id"] for q in sp}


def index(device: str = "cuda"):
    import numpy as np
    import pandas as pd
    from transformers import AutoModel, AutoTokenizer
    import torch
    garments = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))["summary"]["garments"]
    pat = r"\b(?:" + "|".join(map(re.escape, garments)) + r")\b"
    qids, tpids = held_out()
    e = pd.read_parquet(EXT / "esci/shopping_queries_dataset_examples.parquet",
                        columns=["query_id", "query", "product_id", "product_locale", "split"])
    e = e[e.product_locale == "us"]
    leak = set(e[e.product_id.isin(tpids)].query_id) | qids
    t = e[(e.split == "train") & ~e.query_id.isin(leak)].drop_duplicates("query_id")
    t = t[t["query"].str.lower().str.contains(pat, regex=True)]
    rows = [{"id": f"esci:{r.query_id}", "text": r.query, "source": "ESCI train (Apache-2.0)"} for r in t.itertuples()]
    used = set(json.loads((ROOT / "data/vacos_ids.json").read_text(encoding="utf-8"))["ids"])
    for l in (EXT / "vacos/VACOS_NLQ_data.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        if r["domain"] == "jacket" and r["ID"] not in used:
            rows.append({"id": f"vacos:{r['ID']}", "text": r["text"].strip(), "source": VACOS_SRC})
    progress(f"rag index: {sum(r['id'].startswith('esci') for r in rows)} ESCI + "
             f"{sum(r['id'].startswith('vacos') for r in rows)} VACOS texts (leak-excluded ESCI queries: {len(leak)})")
    tk = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    m = AutoModel.from_pretrained("BAAI/bge-m3", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    vecs = []
    for i in range(0, len(rows), 64):
        with torch.no_grad():
            x = tk([r["text"] for r in rows[i:i + 64]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            vecs.append(torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy())
    RAG.mkdir(parents=True, exist_ok=True)
    np.savez(INDEX, vecs=np.concatenate(vecs), meta=np.array([json.dumps(r) for r in rows], dtype=object))
    progress(f"rag index: saved {len(rows)} vectors")


def glossary():
    import pandas as pd
    p = pd.read_parquet(EXT / "esci/shopping_queries_dataset_products.parquet",
                        columns=["product_id", "product_locale", "product_title", "product_bullet_point"])
    garments = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))["summary"]["garments"]
    pat = r"\b(?:" + "|".join(map(re.escape, garments)) + r")\b"
    p = p[(p.product_locale == "us") & p.product_title.str.lower().str.contains(pat, regex=True, na=False)]
    p = p[p.product_bullet_point.notna()].drop_duplicates("product_id")
    text = p.product_bullet_point.str.lower()
    out = {}
    for attr, rx in TERMS.items():
        c = Counter(m.group(0) for t in text for m in re.finditer(r"\b(?:" + rx + r")\b", t))
        out[attr] = [{"term": k, "count": v} for k, v in c.most_common(12)]
    RAG.mkdir(parents=True, exist_ok=True)
    GLOSS.write_text(json.dumps({"source": f"ESCI us apparel product bullets (n={len(p)})", "terms": out}, indent=1),
                     encoding="utf-8")
    progress(f"rag glossary: {len(out)} attributes from {len(p)} apparel products")


class Retriever:
    def __init__(self):
        import numpy as np
        from transformers import AutoModel, AutoTokenizer
        z = np.load(INDEX, allow_pickle=True)
        self.vecs, self.meta = z["vecs"], [json.loads(m) for m in z["meta"]]
        self.tk = AutoTokenizer.from_pretrained("BAAI/bge-m3")
        self.m = AutoModel.from_pretrained("BAAI/bge-m3").eval()

    def search(self, text: str, k: int = K) -> list[dict]:
        import torch
        with torch.no_grad():
            x = self.tk([text], truncation=True, max_length=512, return_tensors="pt")
            v = torch.nn.functional.normalize(self.m(**x).last_hidden_state[:, 0], dim=-1).numpy()[0]
        s = self.vecs @ v
        top = s.argsort()[::-1][:k]
        return [{**self.meta[i], "score": round(float(s[i]), 4)} for i in top]


def other_sellers(product: dict) -> list[dict]:
    """Interface only (not built): facts for the same model from other sellers / wholesale pages."""
    return []


def notice_items(category: str) -> list[str]:
    """Interface only (not built): mandatory product-information notice items for the category."""
    return []


ATTR_SCHEMA = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "object", "properties": {
    "attribute": {"type": "string"}, "example_query_ids": {"type": "array", "items": {"type": "string"}},
    "frequency": {"type": "integer"}}, "required": ["attribute", "example_query_ids", "frequency"],
    "additionalProperties": False}}}, "required": ["questions"], "additionalProperties": False}


def rule_prompt() -> str:
    return re.search(r"```text\n(.*?)```", RULES.read_text(encoding="utf-8"), re.S).group(1).strip()


def run():
    import truth
    from apply_rules import JACKET_ATTRS, OUT_ESCI, OUT_R8, SCHEMA, esci_products, sentences  # noqa: F401
    from llm import call_json, new_usage
    from reword import load_product
    truth.FREE_ORDER, truth.MEANING, truth.MAX_WORDS = True, False, 10_000
    usage, system, R = new_usage(), rule_prompt(), Retriever()
    gloss = json.loads(GLOSS.read_text(encoding="utf-8"))["terms"]
    r8 = load_product("R8")
    items = [{"id": "R8", "name": r8["name"], "description": " ".join(truth.original_sentences(r8)), "facts": r8["facts"]}]
    items += esci_products()
    log = RUNS / "rag_diagnose.jsonl"
    for p in items:
        hits = R.search(f"{p['name']}. {p['description']} {json.dumps(p['facts'], ensure_ascii=False)}"[:4000])
        qtext = [{"id": h["id"], "text": h["text"][:400]} for h in hits]
        grp = call_json(
            "You read real shopper queries retrieved for a product and list the product attributes these shoppers ask "
            "about (material, water protection, warmth, fit, pockets, care, colour, size, price, occasion, ...). Use ONLY "
            "the given queries: every attribute must cite the ids of queries that ask about it; frequency = number of "
            "those queries. Do not add attributes no query mentions. Merge synonyms. Order by frequency.",
            json.dumps({"queries": qtext}, ensure_ascii=False), ATTR_SCHEMA, usage, effort="low")
        valid = {h["id"] for h in hits}
        qlist = [dict(q, example_query_ids=[i for i in q["example_query_ids"] if i in valid]) for q in grp["questions"]]
        qlist = [q for q in qlist if q["example_query_ids"]]
        attrs = [{"attribute": q["attribute"], "weight": q["frequency"], "weight_basis":
                  "frequency among retrieved queries (not a measured selection loss)"} for q in qlist]
        user = {"FACT_SHEET": p["facts"], "PAGE_TEXT": p["description"], "ATTRIBUTE_LIST": attrs, "GLOSSARY": gloss}
        out = call_json(system, json.dumps(user, ensure_ascii=False), SCHEMA, usage, effort="medium")
        added = [a["sentence"].strip() for a in out["added_sentences"] if a["sentence"].strip()]
        orig = sentences(p["description"])
        v = truth.check([[{"type": "free", "text": s} for s in added]], p, usage)[0] if added else \
            {"rule_errors": [], "unsupported_claims": []}
        copied = [s for s in added for h in hits if len(h["text"].split()) >= 4 and h["text"].lower() in s.lower()]
        rec = {"product": p["id"], "time": now(), "rules": "v0.2", "n_retrieved": len(hits),
               "retrieved_sources": dict(Counter(h["id"].split(":")[0] for h in hits)), "questions": qlist,
               "n_words_before": len(p["description"].split()), "n_words_after": len(out["page_after"].split()),
               "n_added": len(added), "originals_kept": f"{sum(s in out['page_after'] for s in orig)}/{len(orig)}",
               "fact_check_passed": not (v["rule_errors"] or v["unsupported_claims"]),
               "fact_check": {"rule_errors": v["rule_errors"], "unsupported_claims": v["unsupported_claims"]},
               "copied_query_text": copied, "n_ask_seller": len(out["seller_checklist"]), "output": out,
               "retrieved": [{"id": h["id"], "score": h["score"]} for h in hits]}
        dest = (ROOT / "data/exp7/local/rag_R8.json") if p["id"] == "R8" else OUT_ESCI / f"rag_{p['id']}.json"
        if p["id"] == "R8":
            rec["variant"] = {"variant_id": "rules_v0.2_rag_R8", "source": "rules+rag", "uses_new_facts": True,
                              "sentences": [{"type": "free", "text": s} for s in sentences(out["page_after"])]}
        dest.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        append_jsonl(log, {k: rec[k] for k in ("product", "time", "n_added", "fact_check_passed", "n_ask_seller")})
        progress(f"rag {p['id']}: {len(qlist)} questions from {len(hits)} queries {rec['retrieved_sources']}, "
                 f"+{len(added)} sentences, fact check {'pass' if rec['fact_check_passed'] else 'FAIL'}, "
                 f"ask seller {rec['n_ask_seller']}, copied query text {len(copied)}")
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": "rag diagnose v0.2", "usd": round(usage["cost_usd"], 4), **usage})


def compare():
    from apply_rules import OUT_ESCI
    stop = {"and", "or", "the", "of", "a", "type", "level", "/", "&"}
    words = lambda a: {w for w in re.findall(r"[a-z]+", a.lower()) if w not in stop}
    res = []
    for f1 in [ROOT / "data/exp7/local/rules_R8.json"] + sorted(OUT_ESCI.glob("rules_*.json")):
        f2 = f1.with_name(f1.name.replace("rules_", "rag_"))
        if not f2.exists():
            continue
        a, b = json.loads(f1.read_text(encoding="utf-8")), json.loads(f2.read_text(encoding="utf-8"))
        A = [d["attribute"] for d in a["output"]["diagnosis"]]
        B = [q["attribute"] for q in b["questions"]]
        hit = lambda x, ys: any(words(x) & words(y) for y in ys)
        res.append({"product": a["product"], "v01_attributes": len(A), "v02_questions": len(B),
                    "v02_also_in_v01": round(sum(hit(x, A) for x in B) / max(1, len(B)), 2),
                    "v02_only_examples": [x for x in B if not hit(x, A)][:5],
                    "v01_added": a["n_added"], "v02_added": b["n_added"],
                    "v01_fact_check": a["fact_check_passed"], "v02_fact_check": b["fact_check_passed"],
                    "v01_ask_seller": a["n_ask_seller"], "v02_ask_seller": b["n_ask_seller"],
                    "v02_copied_query_text": len(b["copied_query_text"]), "v02_sources": b["retrieved_sources"]})
    for r in res:
        print(r)
    (ROOT / "data/rag_compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "index":
        index(a[a.index("--device") + 1] if "--device" in a else "cuda")
    else:
        {"glossary": glossary, "run": run, "compare": compare}[a[1]]()
