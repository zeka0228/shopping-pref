"""Experiment 15 (plan note 11): does the target's text condition (A0-A4) raise it inside its query's labelled
candidate set? Retrieval only: BM25, BGE-M3 dense cosine, hybrid RRF (k=60). Same tokenisation and settings for
every condition. Only the target's text changes; every other candidate is indexed as title + description.

    python src/exp15_retrieval.py embed --device cpu      # BGE-M3 embeddings cache (all candidates + variants + queries)
    python src/exp15_retrieval.py score [--queries original|generated]
    python src/exp15_retrieval.py report --split eval

Metrics per query: target Hit@5 (primary), target MRR, Recall@5 of Exact products, nDCG@10 (E=3, S=1, C/I=0).
This is retrieval inside the labelled candidate set, not discovery on the open web.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, progress  # noqa: E402

EXT = ROOT / "data/external"
CONDS = ["A0", "A1", "A2", "A3", "A4"]
GAIN = {"E": 3, "S": 1, "C": 0, "I": 0}
EMB = EXT / "exp15/bge_m3_cache.npz"


def tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def load():
    qs = [json.loads(l) for l in (ROOT / "data/public_queries.jsonl").read_text(encoding="utf-8").splitlines()]
    tg = {q["query_id"]: q["target_product_id"] for q in json.loads((ROOT / "data/splits.json").read_text())["queries"]}
    var = {}
    for split in ("dev", "eval"):
        f = EXT / f"exp15/variants_{split}.jsonl"
        if f.exists():
            for l in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(l)
                var[r["product_id"]] = r
    pids = sorted({p for q in qs for p in q["candidates"]})
    prods = pd.read_parquet(EXT / "esci/shopping_queries_dataset_products.parquet",
                            columns=["product_id", "product_locale", "product_title", "product_description"])
    prods = prods[(prods.product_locale == "us") & prods.product_id.isin(pids)].drop_duplicates("product_id")
    base = {r.product_id: " ".join(x for x in (r.product_title, r.product_description) if isinstance(x, str) and x)
            for r in prods.itertuples()}
    return qs, tg, var, base


def gen_queries() -> dict[int, list[str]]:
    f = RUNS / "search_trace.jsonl"
    out: dict[int, list[str]] = {}
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if r.get("model_tag") == "gemma" and r.get("generated_queries"):
                out[r["query_id"]] = r["generated_queries"]
    return out


def embed(device: str):
    from transformers import AutoModel, AutoTokenizer
    import torch
    qs, tg, var, base = load()
    texts = {}
    for q in qs:
        texts[f"q:{q['query']}"] = q["query"]
        for p in q["candidates"]:
            if p in base:
                texts[f"d:{base[p]}"] = base[p]
        t = tg[q["query_id"]]
        if t in var:
            for c in CONDS[1:]:
                texts[f"d:{var[t][c]}"] = var[t][c]
    for g in gen_queries().values():
        for s in g:
            texts[f"q:{s}"] = s
    cache = {}
    if EMB.exists():
        z = np.load(EMB, allow_pickle=True)
        cache = dict(zip(z["keys"].tolist(), z["vecs"]))
    todo = [k for k in texts if k not in cache]
    progress(f"exp15 embed: {len(todo)} new texts on {device}")
    if todo:
        name = "BAAI/bge-m3"
        tk = AutoTokenizer.from_pretrained(name)
        m = AutoModel.from_pretrained(name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        for i in range(0, len(todo), 16):
            batch = [texts[k] for k in todo[i:i + 16]]
            with torch.no_grad():
                x = tk(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                v = m(**x).last_hidden_state[:, 0].float()
                v = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
            for k, vec in zip(todo[i:i + 16], v):
                cache[k] = vec
            if i % 320 == 0:
                progress(f"exp15 embed: {i + len(batch)}/{len(todo)}")
    np.savez(EMB, keys=np.array(list(cache), dtype=object), vecs=np.stack(list(cache.values())))


def ranks(qtexts: list[str], docs: dict[str, str], emb: dict) -> dict[str, list[str]]:
    from rank_bm25 import BM25Okapi
    ids = list(docs)
    bm = BM25Okapi([tok(docs[i]) for i in ids])
    out = {}
    per = {"bm25": [], "dense": []}
    for qt in qtexts:
        s_b = bm.get_scores(tok(qt))
        per["bm25"].append([ids[j] for j in np.argsort(-s_b, kind="stable")])
        qv = emb[f"q:{qt}"]
        s_d = np.array([float(qv @ emb[f"d:{docs[i]}"]) for i in ids])
        per["dense"].append([ids[j] for j in np.argsort(-s_d, kind="stable")])

    def rrf(lists):
        sc = {}
        for lst in lists:
            for r, i in enumerate(lst):
                sc[i] = sc.get(i, 0.0) + 1.0 / (60 + r + 1)
        return sorted(sc, key=lambda i: (-sc[i], ids.index(i)))

    for k in ("bm25", "dense"):
        out[k] = per[k][0] if len(qtexts) == 1 else rrf(per[k])  # several generated queries: RRF-combined
    out["hybrid"] = rrf(per["bm25"] + per["dense"])
    return out


def metrics(rank: list[str], target: str, labels: dict[str, str]) -> dict:
    pos = rank.index(target) + 1
    ex = [p for p, l in labels.items() if l == "E"]
    dcg = sum(GAIN[labels[p]] / math.log2(i + 2) for i, p in enumerate(rank[:10]))
    ideal = sorted((GAIN[l] for l in labels.values()), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return {"hit5": int(pos <= 5), "mrr": 1.0 / pos, "rank": pos,
            "recall5_E": len(set(rank[:5]) & set(ex)) / len(ex), "ndcg10": dcg / idcg if idcg else 0.0}


def score(which: str = "original"):
    qs, tg, var, base = load()
    z = np.load(EMB, allow_pickle=True)
    emb = dict(zip(z["keys"].tolist(), z["vecs"]))
    gq = gen_queries()
    rows = []
    for q in qs:
        t = tg[q["query_id"]]
        if t not in var:
            continue
        labels = {p: l for p, l in q["candidates"].items() if p in base}
        qtexts = [q["query"]] if which == "original" else gq.get(q["query_id"])
        if not qtexts:
            continue
        for c in CONDS:
            docs = dict(base)
            docs = {p: base[p] for p in labels}
            docs[t] = var[t][c] if c != "A0" else base[t]
            for method, rank in ranks(qtexts, docs, emb).items():
                rows.append({"query_id": q["query_id"], "split": q["split"], "group": q["group"], "queries": which,
                             "cond": c, "method": method, **metrics(rank, t, labels)})
    df = pd.DataFrame(rows)
    df.to_csv(RUNS / f"exp15_scores_{which}.csv", index=False)
    progress(f"exp15 score ({which}): {df.query_id.nunique()} queries")


def boot(diff: pd.Series, groups: pd.Series, b: int = 10000):
    rnd = random.Random(1213)
    g = {k: diff[groups == k].tolist() for k in groups.unique()}
    keys = list(g)
    ms = []
    for _ in range(b):
        xs = [x for k in (rnd.choice(keys) for _ in keys) for x in g[k]]
        ms.append(sum(xs) / len(xs))
    ms.sort()
    return ms[int(0.025 * b)], ms[int(0.975 * b)]


def passed_queries() -> set[int]:
    """Queries whose target's A1-A4 additions all passed the fact check (pre-registered main analysis)."""
    _, tg, var, _ = load()
    return {q for q, t in tg.items() if t in var and all(var[t][f"{c}_passed"] for c in ("A1", "A2", "A3", "A4"))}


def report(split: str, which: str = "original", subset: str = "passed"):
    df = pd.read_csv(RUNS / f"exp15_scores_{which}.csv")
    df = df[df.split == split]
    if subset == "passed":
        df = df[df.query_id.isin(passed_queries())]
    print(f"=== {which} queries, {split}, {subset} ===")
    out = {}
    for method in ("bm25", "dense", "hybrid"):
        d = df[df.method == method]
        piv = d.pivot_table(index=["query_id", "group"], columns="cond", values="hit5").reset_index()
        means = d.groupby("cond")[["hit5", "mrr", "recall5_E", "ndcg10"]].mean().round(3)
        comp = {}
        for a, b in (("A1", "A0"), ("A2", "A1"), ("A3", "A1"), ("A4", "A1"), ("A2", "A4"), ("A3", "A4")):
            diff = (piv[a] - piv[b]) * 100
            lo, hi = boot(diff, piv["group"])
            comp[f"{a}-{b}"] = {"hit5_pp": round(diff.mean(), 1), "ci95": [round(lo, 1), round(hi, 1)]}
        out[method] = {"means": means.to_dict(orient="index"), "hit5_diffs": comp, "n": int(piv.shape[0])}
        print(f"\n[{which} queries, {split}] {method} (n={piv.shape[0]})\n{means.to_string()}")
        for k, v in comp.items():
            print(f"  {k}: Hit@5 {v['hit5_pp']:+.1f}pp, 95% CI {v['ci95']}")
    (ROOT / f"data/exp15_report_{which}_{split}_{subset}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "embed":
        embed(a[a.index("--device") + 1] if "--device" in a else "cpu")
    elif a[1] == "score":
        score(a[a.index("--queries") + 1] if "--queries" in a else "original")
    else:
        for sub in ("passed", "all"):
            report(a[a.index("--split") + 1], a[a.index("--queries") + 1] if "--queries" in a else "original", sub)
