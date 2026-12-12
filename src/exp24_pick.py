"""24차 (user decision 00:39): RAG's role changed from "list the questions" to "pick which facts go into the body".

    python src/exp24_pick.py select     # targets: ESCI eval target products with >= 8 facts in fields but not in text
    python src/exp24_pick.py make       # A0 / rules5 / rag5 / all / rand5 texts (local, data/external/exp24)
    python src/exp24_pick.py score --model gemma|haiku|openai
    python src/exp24_pick.py report

Facts: the experiment 15 A1 fact sentences (written once from the product's own fields, already fact-checked).
A fact counts as missing when fewer than 60% of its content words (3+ letters) appear in A0 (title + description).
All conditions use the same fact sentences appended after A0; only the choice differs:
  rules5: the writer LLM picks 5 by rules v0.3 (R1/R9: what shoppers ask most), without data.
  rag5:   each of the product's top-30 retrieved queries (ESCI-only index; eval/dev queries and queries with an
          eval/dev target among candidates were excluded when the index was built) votes for its most similar
          missing fact (BGE-M3 cosine); top 5 by votes, ties by mean cosine.
  all:    every missing fact (reference).  rand5: 5 at random (seed 1213), the floor of picking.
Scoring: per eval query of a target product, a fixed 5-candidate shelf (target + 4 other labelled candidates, seed
1213), 5 rotations (target in each slot once), the experiment 16 prompt (up to 3 recommendations or none).
Retrieval: BM25 and hybrid Target Hit@5 over the query's labelled pool with the original query.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress, read_jsonl, sign_flip_p  # noqa: E402

OUT = ROOT / "data/external/exp24"
TARGETS = ROOT / "data/exp24_targets.json"
CONDS = ("A0", "rules5", "rag5", "all", "rand5")
STOP = set("the and for with this that are its from has have into your you our can not but all one per".split())


def sents(t: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t or "") if s.strip()]


def words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9%]+", t.lower()) if len(w) >= 3 and w not in STOP}


def missing(a0: str, add: str) -> list[str]:
    w0 = words(a0)
    out = []
    for s in sents(add):
        w = words(s)
        if w and len(w & w0) / len(w) < 0.6:
            out.append(s)
    return out


def select(min_n: int = 8):
    from exp15_retrieval import load
    qs, tg, var, base = load()
    ev = [q for q in qs if q["split"] == "eval"]
    rows = []
    for q in ev:
        p = tg[q["query_id"]]
        v = var.get(p)
        if not v or not v.get("A1_passed"):
            continue
        rows.append({"query_id": q["query_id"], "product_id": p, "n_missing": len(missing(v["A0"], v["A1_add"])),
                     "n_facts": len(sents(v["A1_add"]))})
    dist = sorted(r["n_missing"] for r in rows)
    keep = [r for r in rows if r["n_missing"] >= min_n]
    if len(keep) < 20:
        min_n, keep = 6, [r for r in rows if r["n_missing"] >= 6]
    out = {"time": now(), "rule": f"ESCI eval target products with >= {min_n} fact sentences (exp15 A1) whose content "
           "words are < 60% present in A0", "min_missing": min_n, "n_eval_with_facts": len(rows),
           "missing_distribution": dist, "targets": keep}
    TARGETS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(len(rows), "eval queries; kept", len(keep), "at >=", min_n, "; dist", dist)


if __name__ == "__main__":
    a = sys.argv
    {"select": select}[a[1]]()
