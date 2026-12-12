"""Proposal experiment 18 (plan note 11, P1): model x retrieval-engine cross comparison, rotated candidate order.

    python src/exp18_cross.py run --model gemma|qwen
    python src/exp18_cross.py report

Pre-registered (DEVLOG 23:20, exploratory): separate the effect of changing only the model from changing only the
engine, on target top-1 recommendation rate. ESCI eval 80 queries, conditions A0 and A1 only (time), original query,
engines BM25 and Dense (BGE-M3) top 5 from the same per-query candidate pool as experiments 15/16.
Candidate order is rotated (fixes the experiment 16 position confound): when the target is in the top 5, 5 cyclic
rotations so the target sits in every slot once; when it is not, one call (its top-1 rate is 0 in every order).
"Reuse vs new search" cost comparison is not run (recorded as not done).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress  # noqa: E402
from exp15_retrieval import EMB, load, ranks  # noqa: E402
from exp16_recommend import LAB, PROMPT, clip  # noqa: E402

OUT = RUNS / "exp18_cross.jsonl"
CONDS = ("A0", "A1")
ENGINES = ("bm25", "dense")


def run(tag: str):
    import numpy as np
    import torch
    from exp14_gen import MODELS
    from score_gemma import LocalScorer
    qs, tg, var, base = load()
    z = np.load(EMB, allow_pickle=True)
    emb = dict(zip(z["keys"].tolist(), z["vecs"]))
    sc = LocalScorer(MODELS[tag])
    done = set()
    if OUT.exists():
        for l in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            done.add((r["query_id"], r["cond"], r["engine"], r["rotation"], r["model_tag"]))
    n = 0
    for q in [q for q in qs if q["split"] == "eval"]:
        t = tg[q["query_id"]]
        labels = {p: l for p, l in q["candidates"].items() if p in base}
        for c in CONDS:
            docs = {p: base[p] for p in labels}
            docs[t] = base[t] if c == "A0" else var[t][c]
            rk = ranks([q["query"]], docs, emb)
            for eng in ENGINES:
                top = rk[eng][:5]
                rots = range(len(top)) if t in top else range(1)
                for rot in rots:
                    if (q["query_id"], c, eng, rot, tag) in done:
                        continue
                    cand = top[rot:] + top[:rot]
                    items = "\n\n".join(f"[{LAB[i]}] {clip(docs[p])}" for i, p in enumerate(cand))
                    msgs = [{"role": "user", "content": PROMPT.format(q=q["query"], items=items)}]
                    kw = {"enable_thinking": False} if tag == "qwen" else {}
                    x = sc.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", **kw)
                    x = (x["input_ids"] if hasattr(x, "keys") else x).to(sc.device)
                    with torch.no_grad():
                        o = sc.model.generate(x, max_new_tokens=64, do_sample=False)
                    reply = sc.tok.decode(o[0, x.shape[1]:], skip_special_tokens=True).strip()
                    m = re.search(r"\{.*?\}", reply, re.S)
                    recs, err = [], None
                    try:
                        recs = [str(s).strip("[] ").upper() for s in json.loads(m.group(0))["recommend"]][:3]
                        recs = [cand[LAB.index(s)] for s in recs if s in LAB[:len(cand)]]
                    except Exception:  # noqa: BLE001
                        err = reply[:80]
                    append_jsonl(OUT, {"time": now(), "query_id": q["query_id"], "group": q["group"], "cond": c,
                                       "engine": eng, "rotation": rot, "n_rot": len(rots), "model_tag": tag,
                                       "precision": sc.quant, "target": t, "target_in_candidates": t in top,
                                       "target_slot": cand.index(t) if t in cand else None, "candidates": cand,
                                       "recommended": recs, "labels": [labels.get(p) for p in recs], "error": err})
                    n += 1
        if n and n % 100 < 6:
            progress(f"exp18 {tag}: {n} generations")
    progress(f"exp18 {tag}: done, {n} generations")


def report():
    from exp15_retrieval import boot, passed_queries
    df = pd.DataFrame([json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()])
    # cut-off rule (00:40): keep only queries whose 4 cells (A0/A1 x BM25/Dense) finished every rotation for that model
    full = df.groupby(["model_tag", "query_id", "cond", "engine"]).agg(k=("rotation", "nunique"), n=("n_rot", "first"))
    full = (full.k == full.n).groupby(["model_tag", "query_id"]).agg(["all", "size"])
    ok = set(full[(full["all"]) & (full["size"] == 4)].index)
    df = df[[(m, q) in ok for m, q in zip(df.model_tag, df.query_id)]]
    print("complete queries:", df.groupby("model_tag").query_id.nunique().to_dict())
    df["top1"] = [int(bool(r) and r[0] == t) for r, t in zip(df.recommended, df.target)]
    df["first_slot"] = [int(bool(r) and r[0] == c[0]) for r, c in zip(df.recommended, df.candidates)]
    pq = df.groupby(["model_tag", "engine", "cond", "query_id", "group"]).agg(
        top1=("top1", "mean"), t_in=("target_in_candidates", "first")).reset_index()
    keep = passed_queries()
    out = {"cells": pq.groupby(["model_tag", "engine", "cond"]).agg(top1=("top1", "mean"), target_in=("t_in", "mean"),
                                                                     n=("top1", "size")).round(3).reset_index().to_dict("records"),
           "first_slot_share": df.groupby("model_tag").first_slot.mean().round(3).to_dict(),
           "first_slot_share_note": "share of answers whose top-1 is the first-listed candidate (5 rotations: chance .2)",
           "errors": int(df.error.notna().sum()), "generations": len(df), "diffs": []}
    piv = pq[pq.query_id.isin(keep)].pivot_table(index=["query_id", "group"], columns=["model_tag", "engine", "cond"],
                                                 values="top1")
    def d(a, b, name):
        x = (piv[a] - piv[b]).dropna()
        lo, hi = boot(x.reset_index(drop=True), pd.Series(x.index.get_level_values("group")))
        out["diffs"].append({"comp": name, "n": len(x), "diff_pp": round(100 * x.mean(), 1),
                             "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1)})
    models = sorted(df.model_tag.unique())
    for c in CONDS:
        for e in ENGINES:
            if len(models) == 2:
                d((models[1], e, c), (models[0], e, c), f"model only ({models[1]}-{models[0]}), {e}, {c}")
        for m in models:
            d((m, "dense", c), (m, "bm25", c), f"engine only (dense-bm25), {m}, {c}")
    for m in models:
        for e in ENGINES:
            d((m, e, "A1"), (m, e, "A0"), f"facts A1-A0, {m}, {e}")
    for r in out["diffs"]:
        print(r)
    print(out["cells"], out["first_slot_share"])
    (ROOT / "data/exp18_cross_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    run(a[a.index("--model") + 1]) if a[1] == "run" else report()
