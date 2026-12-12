"""Experiment 14 (plan note 11): ESCI apparel queries, splits and target products. Run before any variant exists.

    python scripts/esci_select.py

Data: amazon-science/esci-data (Apache-2.0), shopping_queries_dataset_{examples,products}.parquet in
data/external/esci/ (git-ignored). Committed: data/splits.json (ids, split, target product, group) and
data/public_queries.jsonl (query text is part of the public dataset; product text is not redistributed here).

Apparel filter: a query is kept when it contains a garment word (GARMENTS, whole word), none of the
EXCLUDE words (accessories, toys, pets, novelty items...) and at least one wearable attribute word (ATTRS). Candidates: the query's labelled
products in the us locale. Keep queries with >= 10 candidates and >= 2 Exact products whose title also
contains a garment word. Near-duplicate queries (token Jaccard >= 0.6) are dropped, keeping the first by
query_id. Dev = ESCI train split, eval = ESCI test split. Target = one Exact product per query (seed 1213),
never reused across queries.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "data/external/esci"
SEED = 1213
N_DEV, N_EVAL = 20, 80
GARMENTS = ["jacket", "jackets", "coat", "coats", "parka", "blazer", "hoodie", "hoodies", "sweatshirt", "sweater",
            "sweaters", "cardigan", "shirt", "shirts", "t-shirt", "tshirt", "tee", "blouse", "dress", "dresses",
            "skirt", "jeans", "pants", "trousers", "chinos", "leggings", "shorts", "joggers", "vest", "windbreaker",
            "overshirt", "flannel", "polo", "romper", "jumpsuit", "puffer", "fleece"]
EXCLUDE = ["dog", "cat", "pet", "doll", "toy", "costume", "pattern", "hanger", "baby", "toddler", "infant",
           "girls", "boys", "kids", "youth", "patch", "pin", "sticker", "mug", "case", "cover", "bag",
           "phone", "car", "seat", "pillow", "rack", "hook", "wrap", "gift card", "halloween", "cosplay", "bags",
           "protector", "protectors", "stays", "extender", "extenders", "iron", "steamer", "organizer", "box",
           "decal", "frame", "sign", "ornament", "necklace", "earrings", "clown", "funny", "matching family"]
# attribute vocabulary: keep queries that state at least one wearable attribute (fit, material, colour, season,
# gender, occasion, style), so style/meaning information has something to match (plan note 11, experiment 15)
ATTRS = ["men", "mens", "men's", "women", "womens", "women's", "unisex", "black", "white", "blue", "navy", "grey",
         "gray", "green", "red", "pink", "brown", "beige", "khaki", "olive", "cotton", "linen", "wool", "denim",
         "leather", "fleece", "cashmere", "silk", "polyester", "slim", "loose", "relaxed", "oversized", "fitted",
         "long", "short", "sleeve", "sleeveless", "plus", "tall", "petite", "winter", "summer", "spring", "fall",
         "warm", "lightweight", "waterproof", "casual", "formal", "work", "business", "dressy", "vintage", "boho",
         "athletic", "workout", "running", "hiking", "travel", "wedding", "party", "office", "striped", "plaid",
         "floral", "solid", "cropped", "high", "waisted", "zip", "zipper", "pockets", "hooded", "button"]
A = re.compile(r"\b(" + "|".join(map(re.escape, ATTRS)) + r")\b", re.I)
CANON = {"jackets": "jacket", "coats": "coat", "hoodies": "hoodie", "sweaters": "sweater", "shirts": "shirt",
         "t-shirt": "tshirt", "tee": "tshirt", "dresses": "dress", "trousers": "pants", "chinos": "pants",
         "joggers": "pants", "leggings": "pants", "sweatshirt": "hoodie", "puffer": "jacket", "parka": "coat",
         "windbreaker": "jacket", "overshirt": "shirt", "flannel": "shirt", "blouse": "shirt", "polo": "shirt"}
G = re.compile(r"\b(" + "|".join(map(re.escape, GARMENTS)) + r")\b", re.I)
X = re.compile(r"\b(" + "|".join(map(re.escape, EXCLUDE)) + r")\b", re.I)


def toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    e = pd.read_parquet(EXT / "shopping_queries_dataset_examples.parquet")
    e = e[e.product_locale == "us"]
    q = e.drop_duplicates("query_id")[["query_id", "query", "split"]]
    q = q[q["query"].apply(lambda t: bool(G.search(t)) and not X.search(t) and bool(A.search(t)))]
    e = e[e.query_id.isin(q.query_id)]
    p = pd.read_parquet(EXT / "shopping_queries_dataset_products.parquet",
                        columns=["product_id", "product_locale", "product_title"])
    p = p[p.product_locale == "us"].drop_duplicates("product_id").set_index("product_id")["product_title"]
    e = e[e.product_id.isin(p.index)]
    stats = e.groupby("query_id").agg(n=("product_id", "size"), nE=("esci_label", lambda s: (s == "E").sum()))
    q = q.merge(stats, left_on="query_id", right_index=True)
    q = q[(q.n >= 10) & (q.nE >= 2)].sort_values("query_id")
    kept, ktoks = [], []
    for r in q.itertuples():
        t = toks(r.query)
        if any(len(t & k) / len(t | k) >= 0.6 for k in ktoks):
            continue
        kept.append(r)
        ktoks.append(t)
    q = pd.DataFrame(kept)
    rnd = random.Random(SEED)
    used, out = set(), []
    for split, n, name in (("train", N_DEV, "dev"), ("test", N_EVAL, "eval")):
        pool = q[q.split == split].query_id.tolist()
        rnd.shuffle(pool)
        for qid in pool:
            if sum(o["split"] == name for o in out) >= n:
                break
            cand = e[e.query_id == qid]
            exact = sorted(pid for pid in cand[cand.esci_label == "E"].product_id if pid not in used and G.search(p[pid]))
            if not exact:
                continue
            tgt = rnd.choice(exact)
            used.add(tgt)
            qtext = q[q.query_id == qid]["query"].iloc[0]
            out.append({"query_id": int(qid), "query": qtext, "split": name, "esci_split": split,
                        "target_product_id": tgt, "group": CANON.get(G.search(qtext).group(1).lower(), G.search(qtext).group(1).lower()),
                        "n_candidates": int(len(cand)), "n_exact": int((cand.esci_label == "E").sum()),
                        "candidates": {r.product_id: r.esci_label for r in cand.itertuples()}})
    summary = {"source": "amazon-science/esci-data (Apache-2.0), us locale", "seed": SEED,
               "apparel_queries_after_filter": int(len(q)), "dev": sum(o["split"] == "dev" for o in out),
               "eval": sum(o["split"] == "eval" for o in out), "garments": GARMENTS, "exclude": EXCLUDE, "attributes": ATTRS,
               "rules": "candidates >= 10, exact >= 2, near-duplicate Jaccard >= 0.6 dropped, target = random exact "
                        "product with a garment word in its title, no target reused"}
    (ROOT / "data/splits.json").write_text(json.dumps({"summary": summary, "queries": [
        {k: o[k] for k in ("query_id", "split", "esci_split", "target_product_id", "group", "n_candidates", "n_exact")}
        for o in out]}, indent=1), encoding="utf-8")
    (ROOT / "data/public_queries.jsonl").write_text("".join(json.dumps(
        {k: o[k] for k in ("query_id", "query", "split", "group", "candidates")}) + "\n" for o in out), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
