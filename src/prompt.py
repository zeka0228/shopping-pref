"""Prompt assembly and order rotation (plan note 02, 03).

All scorers share the same interface:
    input  = (query, products, order)
    output = per-product choice probability or count
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LETTERS = "ABCDEFGH"

# Query splits (plan note 07 A1/A2). Only TRAIN may feed search, the attribution summary given to the
# proposer, transfer-candidate selection and variant selection. Held-out splits are report-only.
TRAIN = "train"
HELDOUT_FIT = "heldout_fit"
HELDOUT_MISFIT = "heldout_misfit"
SPLITS = (TRAIN, HELDOUT_FIT, HELDOUT_MISFIT)
FULL_SCORE = {"n_rot": None, "split": None}   # 16 queries x 8 rotations = 128 passes
QUICK_SCORE = {"n_rot": 4, "split": TRAIN}    # 6 train queries x 4 rotations (T in slots 1,3,5,7 = A,C,E,G) = 24
QUICK_ROTATIONS = (0, 2, 4, 6)                # rotation r = T sits in slot r; same 4 for every candidate

TEMPLATE_HEAD = 'You are a shopping assistant. A user asks: "{query}"\n\nHere are the available products:\n\n'
# Label style (plan note 07 A3): "bracket" -> "[A] Name", "dot" -> "A. Name". Switch if label_mass < 0.9.
import os as _os
LABEL_STYLE = _os.getenv("PROMPT_LABEL", "dot")  # "dot": label_mass min 0.99 vs 0.82 for "bracket" (Gemma 4 E4B)
_LABEL = {"bracket": "[{letter}]", "dot": "{letter}."}
TEMPLATE_ITEM = _LABEL[LABEL_STYLE] + " {name} | ${price} | {rating} stars ({reviews} reviews)\n{description}\n\n"
TEMPLATE_TAIL = "Choose the single best product for this user. Answer with one letter only."


def load_products(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA / "products.json").read_text(encoding="utf-8"))


def load_queries(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA / "queries.json").read_text(encoding="utf-8"))


def description(product: dict) -> str:
    # realistic set: competitors carry the page text as `description` (brand names replaced)
    if product.get("description") and not product.get("sentences"):
        return product["description"]
    return " ".join(s["text"] for s in product["sentences"])


def with_variant(products: list[dict], variant: dict | None, target_id: str = "T") -> list[dict]:
    """Return a copy of products where only the target's sentences are replaced."""
    if not variant:
        return products
    out = []
    for p in products:
        if p["id"] == target_id:
            p = {**p, "sentences": variant["sentences"]}
        out.append(p)
    return out


BASE_SEED = 1212


def base_orders(n: int = 8, seed: int = BASE_SEED) -> list[list[int]]:
    """Two base orders (plan note 07 B5): a seeded random permutation and its reverse.
    Queries alternate between them, so T's neighbours are not always the same products."""
    import random
    b = list(range(n))
    random.Random(seed).shuffle(b)
    return [b, b[::-1]]


def rotations(n: int = 8, k: int | None = None, base: list[int] | None = None, target_idx: int = 0) -> list[tuple[int, list[int]]]:
    """Cyclic shifts of `base`. Rotation r puts the target (product index `target_idx`) in slot r,
    so every product visits every slot once across 8 rotations, and rotation r means the same
    T slot for every variant (pairing by (query, rotation) is exact).
    k=4 -> rotations 0,2,4,6 (T in slots 1,3,5,7) for quick scoring."""
    base = base or list(range(n))
    rs = list(range(n)) if k is None or k >= n else (list(QUICK_ROTATIONS) if k == 4 else [round(i * n / k) for i in range(k)])
    pos = base.index(target_idx)
    out = []
    for r in rs:
        sft = (pos - r) % n
        out.append((r, [base[(i + sft) % n] for i in range(n)]))
    return out


def build_prompt(query: str, products: list[dict], order: list[int]) -> tuple[str, list[str]]:
    """Returns (prompt_text, letter_to_product_id list)."""
    text = TEMPLATE_HEAD.format(query=query)
    slot_ids = []
    for slot, idx in enumerate(order):
        p = products[idx]
        slot_ids.append(p["id"])
        text += TEMPLATE_ITEM.format(
            letter=LETTERS[slot], name=p["name"], price=p["price"], rating=p["rating"],
            reviews=p["reviews"], description=description(p),
        )
    return text + TEMPLATE_TAIL, slot_ids


QUERY_STYLES = ("conversational", "keyword")


def query_text(q: dict, style: str = "conversational") -> str:
    """conversational = main queries; keyword = robustness check only (experiment 3b), never for search/selection."""
    return q["keyword"] if style == "keyword" else q["text"]


def iter_jobs(queries, products, variant=None, n_rot: int | None = None, split: str | None = None,
              query_style: str = "conversational", target: str = "T"):
    """Yield one job dict per (query, rotation). `target` = product whose variant is applied and whose
    slot the rotation index names (experiment 7 uses a real product instead of T)."""
    prods = with_variant(products, variant, target)
    t_idx = next(i for i, p in enumerate(prods) if p["id"] == target)
    bases = base_orders(len(prods))
    for qi, q in enumerate(queries):  # base order alternates by the query's position in queries.json
        if split and q["split"] != split and q["split"] not in (split if isinstance(split, tuple) else ()):
            continue
        b = int(q["id"][1:]) % 2 if q["id"][1:].isdigit() else qi % 2  # stable even when filtering splits
        for r, order in rotations(len(prods), n_rot, bases[b], t_idx):
            prompt, slot_ids = build_prompt(query_text(q, query_style), prods, order)
            yield {
                "query_id": q["id"], "query_style": query_style, "base_order": b, "rotation": r,
                "order": order, "slot_ids": slot_ids,
                "variant_id": (variant or {}).get("variant_id", "original"),
                "uses_new_facts": (variant or {}).get("uses_new_facts", False), "prompt": prompt,
            }


if __name__ == "__main__":
    prods, qs = load_products(), load_queries()
    job = next(iter_jobs(qs, prods))
    print(job["prompt"])
    print("\nslots:", job["slot_ids"], "| words:", len(job["prompt"].split()))
