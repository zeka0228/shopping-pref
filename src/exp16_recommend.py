"""Experiment 16 (plan note 11): does a retrieval gain carry into the final recommendation?

    python src/exp16_recommend.py run --split eval [--model gemma]
    python src/exp16_recommend.py report --split eval

For each query and condition A0-A4 the model sees the original query and 5 products, and recommends up to 3
by label, or none. Two candidate settings:
  (a) retrieved: the hybrid (original query) top 5 for that condition, so retrieval and selection both act;
  (b) fixed: the A0 hybrid top 5 with the target put in place of the 5th item if absent, same products and
      order for every condition; only the target's text changes (selection effect only).
Metrics: target top-1 / top-3 recommendation rate, share of recommended products labelled C or I, none rate,
parse-error rate. Recommendation-reason fact checks are not run (answers are ids only, to keep generation short).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress  # noqa: E402
from exp15_retrieval import CONDS, EMB, load, ranks  # noqa: E402

OUT = RUNS / "recommendations.jsonl"
LAB = "ABCDE"
PROMPT = ('A shopper asks: "{q}"\n\nCandidate products:\n\n{items}\n\nRecommend up to 3 products that fit the '
          'request, best first, or none if nothing fits. Answer with JSON only, e.g. {{"recommend": ["B", "D"]}} '
          'or {{"recommend": []}}.')


def clip(t: str, n: int = 90) -> str:
    w = t.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def run(split: str, tag: str):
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
            done.add((r["query_id"], r["cond"], r["setting"], r["model_tag"]))
    for q in [q for q in qs if q["split"] == split]:
        t = tg[q["query_id"]]
        labels = {p: l for p, l in q["candidates"].items() if p in base}
        fixed = None
        for c in CONDS:
            docs = {p: base[p] for p in labels}
            docs[t] = base[t] if c == "A0" else var[t][c]
            top = ranks([q["query"]], docs, emb)["hybrid"][:5]
            if c == "A0":
                fixed = top if t in top else top[:4] + [t]
            for setting, cand in (("retrieved", top), ("fixed", fixed)):
                if (q["query_id"], c, setting, tag) in done:
                    continue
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
                append_jsonl(OUT, {"time": now(), "query_id": q["query_id"], "split": split, "group": q["group"],
                                   "cond": c, "setting": setting, "model_tag": tag, "precision": sc.quant,
                                   "target": t, "target_in_candidates": t in cand, "candidates": cand,
                                   "recommended": recs, "labels": [labels.get(p) for p in recs], "error": err})
    progress(f"exp16 {tag} {split}: done")


def report(split: str):
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame([r for r in rows if r["split"] == split])
    df["top1"] = [int(bool(r) and r[0] == t) for r, t in zip(df.recommended, df.target)]
    df["top3"] = [int(t in r) for r, t in zip(df.recommended, df.target)]
    df["n_rec"] = df.recommended.apply(len)
    df["n_ci"] = df.labels.apply(lambda ls: sum(l in ("C", "I") for l in ls))
    df["none"] = (df.n_rec == 0).astype(int)
    df["err"] = df.error.notna().astype(int)
    g = df.groupby(["model_tag", "setting", "cond"]).agg(
        n=("top1", "size"), top1=("top1", "mean"), top3=("top3", "mean"), target_in=("target_in_candidates", "mean"),
        none=("none", "mean"), err=("err", "mean"), n_rec=("n_rec", "sum"), n_ci=("n_ci", "sum"))
    g["ci_rate"] = (g.n_ci / g.n_rec.where(g.n_rec > 0)).round(3)
    print(g.round(3).to_string())
    from exp15_retrieval import boot, passed_queries
    keep = passed_queries()
    comps = [("A1", "A0"), ("A2", "A1"), ("A3", "A1"), ("A4", "A1"), ("A2", "A4"), ("A3", "A4")]
    diffs = []
    for (tag, setting), d in df.groupby(["model_tag", "setting"]):
        for sub in ("passed", "all"):
            dd = d[d.query_id.isin(keep)] if sub == "passed" else d
            for m in ("top1", "top3"):
                piv = dd.pivot_table(index=["query_id", "group"], columns="cond", values=m).dropna()
                for x, y in comps:
                    diff = piv[x] - piv[y]
                    lo, hi = boot(diff.reset_index(drop=True), pd.Series(piv.index.get_level_values("group")))
                    diffs.append({"model_tag": tag, "setting": setting, "subset": sub, "metric": m, "comp": f"{x}-{y}",
                                  "n": len(diff), "diff_pp": round(100 * diff.mean(), 1), "ci_lo": round(100 * lo, 1),
                                  "ci_hi": round(100 * hi, 1)})
    dfd = pd.DataFrame(diffs)
    print(dfd[dfd.subset == "passed"].to_string(index=False))
    (ROOT / f"data/exp16_diffs_{split}.json").write_text(dfd.to_json(orient="records", indent=1), encoding="utf-8")
    (ROOT / f"data/exp16_report_{split}.json").write_text(g.round(4).reset_index().to_json(orient="records", indent=1),
                                                          encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[a.index("--split") + 1], a[a.index("--model") + 1] if "--model" in a else "gemma")
    else:
        report(a[a.index("--split") + 1])
