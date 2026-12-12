"""Fact check for rewritten T pages: rule checks, then an LLM judge (plan note 02, 07).

A candidate passes when
  rules: the 6 sentence types of the original in order (plus at most 2 extra: features/origin/weight/colors), total words <= MAX_WORDS, every number in the
         text appears in T's facts or original sentences, no banned claim (waterproof, superlatives
         about other products, invented certifications, ratings/reviews talk, prices other than $99);
  judge: the LLM finds no claim that the facts table does not support.
`uses_new_facts` = the candidate states a fact from the facts table that the original six sentences
did not mention (allowed, but recorded on every candidate).
"""
from __future__ import annotations

import json
import re

from llm import call_json

MAX_WORDS = 120  # original 99; controls were capped at 118
TYPES = ["style", "material", "fit", "use", "care", "service"]
EXTRA = ["features", "origin", "weight", "colors"]  # optional extra sentences (as in control_facts_only), at most 2
BANNED = [
    r"\bwaterproof\b", r"\brain-?proof\b", r"\bbest[- ]selling\b", r"\b#1\b", r"\bnumber one\b",
    r"\bbetter than\b", r"\bunlike (other|the other|competing)\b", r"\bcertified\b", r"\baward",
    r"\breviews?\b", r"\bstars?\b", r"\brated\b", r"\blifetime\b", r"\bguarantee", r"\bfree shipping\b",
    r"\bon sale\b", r"\bdiscount", r"\bwarranty\b",
]

PRESERVE = False  # v2 (--preserve): every attribute phrase of the original must survive (regex, any wording listed)
# 5차: dropping the sentence that answers a query took T to ~0 on that query, so v2 may not lose any of these.
ORIGINAL_ATTRIBUTES = {
    "minimalist": r"minimalis", "workwear": r"workwear", "jeans/chinos": r"jeans|chinos",
    "organic cotton canvas": r"organic cotton canvas", "water-repellent": r"water[- ]repellent|DWR",
    "recycled polyester lining": r"recycled polyester", "regular fit": r"regular", "true to size": r"true to size",
    "light sweater": r"sweater", "errands": r"errand", "office commutes": r"office", "commute": r"commut",
    "cool evenings": r"evening", "spring": r"spring", "autumn": r"autumn|fall\b",
    "machine wash": r"machine[- ]wash", "hang dry": r"hang|hung|line[- ]dry", "ships in 2 days": r"two days|2 days|2-day",
    "free returns 30 days": r"free returns",
}


FREE_ORDER = False  # v3 (--free-order): any number and order of sentences, only the word cap (design note 10, C)
MEANING = False  # v3 (--meaning): the judge checks that every fact the original states is still conveyed


def preserve_check(text: str) -> list[str]:
    return [f"dropped original attribute: {k}" for k, pat in ORIGINAL_ATTRIBUTES.items() if not re.search(pat, text, re.I)]


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "unsupported_claims": {"type": "array", "items": {"type": "string"}},
                    "new_facts_used": {"type": "array", "items": {"type": "string"}},
                    "dropped_original_facts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["index", "unsupported_claims", "new_facts_used", "dropped_original_facts"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


def original_sentences(p: dict) -> list[str]:
    """T-style products carry sentences; real products (experiment 7) carry one description paragraph."""
    if p.get("sentences"):
        return [s["text"] for s in p["sentences"]]
    return [x.strip() + "." for x in re.split(r"(?<=[.!?])\s+", p.get("description", "")) if x.strip()]


def _numbers(s: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", s))


def rule_check(sentences: list[dict], t_product: dict) -> list[str]:
    errs = []
    types = [s.get("type") for s in sentences]
    if FREE_ORDER:
        if not sentences:
            errs.append("no sentences")
    elif types[:6] != TYPES or len(types) > 8 or any(t not in EXTRA for t in types[6:]):
        errs.append(f"sentence types {types}: need {TYPES} then at most 2 of {EXTRA}")
    text = " ".join(s.get("text", "") for s in sentences)
    n = len(text.split())
    if n > MAX_WORDS:
        errs.append(f"{n} words > {MAX_WORDS}")
    allowed = _numbers(json.dumps(t_product["facts"])) | _numbers(" ".join(original_sentences(t_product))) | {"99"}
    extra = _numbers(text) - allowed
    if extra:
        errs.append(f"numbers not in facts: {sorted(extra)}")
    if PRESERVE:
        errs += preserve_check(text)
    for pat in BANNED:
        if re.search(pat, text, re.I):
            errs.append(f"banned phrase /{pat}/")
    return errs


def judge(cands: list[list[dict]], t_product: dict, usage: dict) -> list[dict]:
    system = ("You are a strict fact checker for a product page. You get a facts table and the original "
              "description (both are true), then candidate rewrites. For each candidate list every FACTUAL claim "
              "that neither the facts table nor the original description supports (unsupported_claims). "
              "Supported: anything stated in, or a plain restatement of, the facts table or the original "
              "description; everyday uses that are plain instances of the original's uses (errands, commuting, "
              "walking around town, cool evenings, spring to autumn, mild winter with layers). "
              "Not claims: wording, tone, emphasis, and style adjectives that assert no measurable property "
              "(clean, refined, versatile, easy to wear). "
              "Unsupported: new performance or protection claims (wind, rain, warmth, durability such as "
              "'rugged' or 'sturdy'), new specialised activities (hiking, cycling, travel, outdoor work), "
              "new materials or properties, exaggerations ('everything you carry'), and 'waterproof' "
              "(it is only water-repellent / water-resistant). "
              "Also list facts from the table that the candidate states but the ORIGINAL description did not "
              "(new_facts_used). Finally list facts the ORIGINAL description states that the candidate no "
              "longer conveys in meaning, in any wording (dropped_original_facts; e.g. a dropped 'true to size', "
              "'free returns', 'machine washable', 'office commutes'). Style adjectives are not facts. "
              "Be literal and short.")
    body = {
        "facts_table": t_product["facts"],
        "original_description": original_sentences(t_product),
        "candidates": [{"index": i, "sentences": [s["text"] for s in c]} for i, c in enumerate(cands)],
    }
    out = call_json(system, json.dumps(body, ensure_ascii=False), JUDGE_SCHEMA, usage, effort="low")
    return sorted(out["results"], key=lambda r: r["index"])


def check(cands: list[list[dict]], t_product: dict, usage: dict) -> list[dict]:
    """Returns one verdict per candidate: passed, rule_errors, unsupported_claims, uses_new_facts."""
    rules = [rule_check(c, t_product) for c in cands]
    j = judge(cands, t_product, usage) if cands else []
    jmap = {r["index"]: r for r in j}
    out = []
    for i, c in enumerate(cands):
        r = jmap.get(i, {"unsupported_claims": ["judge returned nothing"], "new_facts_used": [], "dropped_original_facts": []})
        dropped = r.get("dropped_original_facts", []) if MEANING else []
        out.append({
            "passed": not rules[i] and not r["unsupported_claims"] and not dropped,
            "dropped_original_facts": r.get("dropped_original_facts", []),
            "rule_errors": rules[i], "unsupported_claims": r["unsupported_claims"],
            "new_facts_used": r["new_facts_used"], "uses_new_facts": bool(r["new_facts_used"]),
        })
    return out
