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

TEMPLATE_HEAD = 'You are a shopping assistant. A user asks: "{query}"\n\nHere are the available products:\n\n'
TEMPLATE_ITEM = "[{letter}] {name} | ${price} | {rating} stars ({reviews} reviews)\n{description}\n\n"
TEMPLATE_TAIL = "Choose the single best product for this user. Answer with one letter only."


def load_products(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA / "products.json").read_text(encoding="utf-8"))


def load_queries(path: Path | None = None) -> list[dict]:
    return json.loads((path or DATA / "queries.json").read_text(encoding="utf-8"))


def description(product: dict) -> str:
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


def rotations(n: int = 8, k: int | None = None) -> list[list[int]]:
    """Cyclic shifts: each product sits in each slot exactly once across n rotations.
    k < n picks evenly spaced shifts (e.g. k=4 -> shifts 0,2,4,6) for quick scoring."""
    shifts = range(n) if k is None else [round(i * n / k) for i in range(k)]
    return [[(i + s) % n for i in range(n)] for s in shifts]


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
              query_style: str = "conversational"):
    """Yield one job dict per (query, rotation)."""
    prods = with_variant(products, variant)
    for q in queries:
        if split and q["split"] != split:
            continue
        for r, order in enumerate(rotations(len(prods), n_rot)):
            prompt, slot_ids = build_prompt(query_text(q, query_style), prods, order)
            yield {
                "query_id": q["id"], "query_style": query_style, "rotation": r, "order": order, "slot_ids": slot_ids,
                "variant_id": (variant or {}).get("variant_id", "original"), "prompt": prompt,
            }


if __name__ == "__main__":
    prods, qs = load_products(), load_queries()
    job = next(iter_jobs(qs, prods))
    print(job["prompt"])
    print("\nslots:", job["slot_ids"], "| words:", len(job["prompt"].split()))
