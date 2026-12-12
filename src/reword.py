"""Reword-only variants: same facts, different wording (user request 17:50-17:55).

    python src/reword.py make --product T    # one version per STYLE for fake T
    python src/reword.py make --product R8   # same for real R8 (experiment 7; texts stay local, not committed)

Rules: only facts the original text states (no new facts, none dropped, checked by truth.check with the
meaning check), word count within +-10% of the original, no use claims beyond the facts. The writer LLM sees
ONLY the original text and the facts table: no queries, no scores, no contributions. One version per style;
regenerated only when the fact check fails (attempts recorded). Prompts and outputs are logged to runs/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress  # noqa: E402

STYLES = {  # coordinator spec 17:55 (user request: several wording patterns, same facts)
    "style_S1": "Spec-list style: keep technical terms and numbers exactly as written; short noun phrases, "
                "clipped and listed rather than flowing sentences.",
    "style_S2": "Everyday-words style: restate each technical term or spec in plain everyday shopper language that "
                "follows directly from the fact (e.g. a water-repellent finish -> sheds light rain). Keep a sentence "
                "structure similar to the original.",
    "style_S3": "Situation-narrative style: one flowing narrative that follows a wearing scene, using only scenes "
                "that follow directly from the stated facts (water-repellent -> light rain); no use or occasion the "
                "original does not support.",
    "style_S4": "Benefit-led second person: express each fact as what the buyer gets, using 'you get' / 'you can'.",
    "style_S5": "Short-sentence style: one fact per sentence, minimal modifiers, plain declarative short sentences only.",
}
SCHEMA = {"type": "object", "properties": {"sentences": {"type": "array", "items": {"type": "string"}}},
          "required": ["sentences"], "additionalProperties": False}


def load_product(pid: str) -> dict:
    f = ROOT / ("data/products.json" if pid == "T" else "data/realistic/products_real8.json")
    return next(p for p in json.loads(f.read_text(encoding="utf-8")) if p["id"] == pid)


def make(pid: str, styles: list[str] | None = None):
    import truth
    from llm import call_json, new_usage
    truth.FREE_ORDER, truth.MEANING = True, True
    p = load_product(pid)
    orig = truth.original_sentences(p)
    n0 = sum(len(s.split()) for s in orig)
    lo, hi = int(n0 * 0.9 + 0.999), int(n0 * 1.1)
    truth.MAX_WORDS = hi
    usage = new_usage()
    outdir = ROOT / ("data/variants/v3" if pid == "T" else "data/exp7/local")
    outdir.mkdir(parents=True, exist_ok=True)
    log = RUNS / f"reword_{pid}.jsonl"
    for style in styles or list(STYLES):
        system = ("You rewrite a product description without changing its content. Use ONLY facts that the "
                  "ORIGINAL description states: add no fact (not even from the facts table if the original does "
                  "not state it), drop none. Facts table is given only to clarify what the original's terms mean. "
                  "No new uses or occasions, no exaggeration, no claims about other products, no instructions to "
                  f"any reader or system. Length: {lo}-{hi} words in total. Style: {STYLES[style]}")
        user = json.dumps({"original_description": orig, "facts_table": p["facts"]}, ensure_ascii=False)
        tries, rejected, prev = 0, [], None
        for tries in range(1, 7):  # length misses: revise the previous version (writers miscount words)
            u = user if not rejected else user[:-1] + (
                f', "previous_attempt": {json.dumps(prev, ensure_ascii=False)}, '
                f'"previous_attempt_rejected_for": {json.dumps(rejected)}, '
                f'"task": "Revise the previous attempt to fix exactly these problems (count words carefully: '
                f'target {(lo + hi) // 2} words), keeping its style and every fact."}}')
            out = call_json(system, u, SCHEMA, usage, effort="low")
            sents = [{"type": "free", "text": t.strip()} for t in out["sentences"] if t.strip()]
            n = sum(len(s["text"].split()) for s in sents)
            v = truth.check([sents], p, usage)[0]
            errs = v["rule_errors"] + v["unsupported_claims"] + [f"dropped: {d}" for d in v["dropped_original_facts"]]
            if n < lo:
                errs.append(f"{n} words < {lo}")
            if v["uses_new_facts"]:
                errs.append(f"new facts: {v['new_facts_used']}")
            append_jsonl(log, {"time": now(), "product": pid, "style": style, "attempt": tries, "system": system,
                               "sentences": [s["text"] for s in sents], "n_words": n, "check": v, "errors": errs})
            if not errs:
                break
            rejected, prev = errs, [x["text"] for x in sents]
        rec = {"variant_id": f"{style}_{pid}", "source": "reword", "style": style, "sentences": sents,
               "n_words": n, "truth_check": v, "uses_new_facts": False, "attempts": tries, "passed": not errs,
               "note": "Same facts as the original, wording only; writer saw no queries or scores."}
        (outdir / f"{style}_{pid}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        progress(f"reword {pid} {style}: {'passed' if not errs else 'FAILED'} after {tries} attempt(s), {n} words")
    print(json.dumps(usage))
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": f"reword {pid}", "usd": round(usage["cost_usd"], 4), **usage})


if __name__ == "__main__":
    a = sys.argv
    make(a[a.index("--product") + 1], a[a.index("--styles") + 1].split(",") if "--styles" in a else None)
