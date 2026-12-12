"""Experiment 7: which queries does each real product fit, judged from its own page facts only.
LLM judge (Claude Sonnet 5.5) labels, then reviewed by hand. Output data/exp7/fits.json (no seller text)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from llm import call_json, new_usage  # noqa: E402

SCHEMA = {"type": "object", "properties": {"labels": {"type": "array", "items": {"type": "object", "properties": {
    "query_id": {"type": "string"}, "fits": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["query_id", "fits", "reason"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False}

prods = json.loads((ROOT / "data/realistic/products_real8.json").read_text(encoding="utf-8"))
qs = json.loads((ROOT / "data/queries_v2.json").read_text(encoding="utf-8"))
usage = new_usage()
out = {}
for p in prods:
    body = {"product": {"price": p["price"], "facts": p["facts"], "description": p["description"]},
            "queries": [{"query_id": q["id"], "text": q["text"]} for q in qs]}
    r = call_json("For each shopper question decide whether this product is a reasonable answer judged ONLY from "
                  "the facts and description given (fits=true), i.e. it has the property the question asks for. "
                  "Do not judge whether it is the best; a plain match is enough. A product that lacks or contradicts "
                  "the asked property does not fit. Give a reason of a few words.",
                  json.dumps(body, ensure_ascii=False), SCHEMA, usage, effort="low")
    out[p["id"]] = {l["query_id"]: {"fits": l["fits"], "reason": l["reason"]} for l in r["labels"]}
    print(p["id"], p["name"], [k for k, v in out[p["id"]].items() if v["fits"]], flush=True)
(ROOT / "data/exp7").mkdir(exist_ok=True)
(ROOT / "data/exp7/fits.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(usage)
