"""Shared helpers: config from .env, JSONL logging, aggregation."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

# One setting to swap the local model (plan note 06: start with an ungated model if Gemma is blocked).
# Default: Gemma 4 E4B (not gated). Fallbacks: google/gemma-4-E2B-it, Qwen/Qwen3-4B-Instruct-2507
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "google/gemma-4-E4B-it")
LOAD_4BIT = os.getenv("LOAD_4BIT", "1") == "1"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def append_jsonl(path: Path, rows: list[dict] | dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [rows] if isinstance(rows, dict) else rows
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def train_query_ids() -> set[str]:
    from prompt import TRAIN, load_queries
    return {q["id"] for q in load_queries() if q["split"] == TRAIN}


def train_only(rows: list[dict]) -> list[dict]:
    """Use this for every selection step: search scoring, attribution summary for the proposer,
    transfer-candidate selection, variant selection. Held-out rows are for reporting only."""
    ids = train_query_ids()
    return [r for r in rows if r["query_id"] in ids]


def assert_train_only(rows: list[dict]) -> list[dict]:
    ids = train_query_ids()
    leaked = sorted({r["query_id"] for r in rows} - ids)
    if leaked:
        raise ValueError(f"held-out queries used for selection: {leaked}")
    return rows


def per_product(rows: list[dict]) -> dict[str, float]:
    """Average choice share per product id, over all rows.
    Rows carry either `probs` {product_id: p} (Gemma) or `choice_id` (Nano/cloud)."""
    acc, n = defaultdict(float), 0
    for r in rows:
        if "probs" in r:
            for pid, p in r["probs"].items():
                acc[pid] += p
            n += 1
        elif r.get("choice_id"):
            acc[r["choice_id"]] += 1
            n += 1
    return {k: v / n for k, v in sorted(acc.items())} if n else {}


def per_slot(rows: list[dict]) -> dict[str, float]:
    """Choice share per slot letter (position bias)."""
    acc, n = defaultdict(float), 0
    for r in rows:
        if "slot_probs" in r:
            for letter, p in r["slot_probs"].items():
                acc[letter] += p
            n += 1
        elif r.get("letter"):
            acc[r["letter"]] += 1
            n += 1
    return {k: v / n for k, v in sorted(acc.items())} if n else {}


# ---------- scoring rules (plan note 07 B1/B2/B5, A4) ----------
import math as _math


def logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1 - eps)
    return _math.log(p / (1 - p))


def t_share(row: dict, target: str = "T", topk: int | None = None) -> float:
    """T's choice share in one call. Gemma rows: probability (optionally top-k renormalised, to
    compare with a sampler that truncates to its top k, e.g. Nano). Count rows: 1/0."""
    if "probs" in row:
        probs = row["probs"]
        if topk:
            keep = sorted(probs, key=probs.get, reverse=True)[:topk]
            z = sum(probs[k] for k in keep)
            return probs[target] / z if target in keep else 0.0
        return probs[target]
    return 1.0 if row.get("choice_id") == target else 0.0


def per_query_share(rows: list[dict], target: str = "T", topk: int | None = None) -> dict[str, float]:
    """Rotation-averaged T share per query."""
    acc: dict[str, list[float]] = {}
    for r in rows:
        acc.setdefault(r["query_id"], []).append(t_share(r, target, topk))
    return {q: sum(v) / len(v) for q, v in sorted(acc.items())}


def log_odds_score(rows: list[dict], target: str = "T") -> float:
    """Mean over queries of logit(rotation-averaged p). Never average per-cell log-odds (07 B5)."""
    pq = per_query_share(rows, target)
    return sum(logit(p) for p in pq.values()) / len(pq)


def paired_lift(variant_rows: list[dict], original_rows: list[dict], target: str = "T",
                topk: int | None = None) -> dict:
    """Lift = variant - original, paired by (query, base_order, rotation[, rep]) cell (07 B2).
    Returns mean lift (pp as fraction), per-query lifts, cells matched, and the sign-flip test p."""
    key = lambda r: (r["query_id"], r.get("base_order", 0), r["rotation"], r.get("rep", 0))
    orig = {key(r): t_share(r, target, topk) for r in original_rows}
    perq: dict[str, list[float]] = {}
    n = 0
    for r in variant_rows:
        k = key(r)
        if k in orig:
            perq.setdefault(r["query_id"], []).append(t_share(r, target, topk) - orig[k])
            n += 1
    qlift = {q: sum(v) / len(v) for q, v in sorted(perq.items())}
    mean = sum(qlift.values()) / len(qlift) if qlift else float("nan")
    return {"lift": mean, "per_query": qlift, "cells": n, "p_signflip": sign_flip_p(list(qlift.values()))}


def sign_flip_p(xs: list[float]) -> float:
    """Exact two-sided sign-flip (permutation) test on the mean of per-query values."""
    import itertools
    xs = [x for x in xs if x == x]
    if not xs:
        return float("nan")
    obs = abs(sum(xs))
    if len(xs) > 16:  # v3 (24-92 queries): exact enumeration is 2^n; Monte Carlo with 20000 seeded flips
        import numpy as np
        a = np.array(xs)
        s = np.random.default_rng(1213).choice((-1.0, 1.0), size=(20000, len(xs)))
        return float((np.abs(s @ a) >= obs - 1e-12).mean())
    hits = tot = 0
    for signs in itertools.product((1, -1), repeat=len(xs)):
        tot += 1
        hits += abs(sum(s * x for s, x in zip(signs, xs))) >= obs - 1e-12
    return hits / tot


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * _math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def spearman_ci(x: list[float], y: list[float], z: float = 1.96) -> tuple[float, float, float]:
    """Spearman rho with a Fisher-z 95% CI (SE = 1.06/sqrt(n-3))."""
    import pandas as pd
    n = len(x)
    rho = pd.Series(x).rank().corr(pd.Series(y).rank())
    if n < 4 or abs(rho) >= 1:
        return rho, float("nan"), float("nan")
    zr, se = _math.atanh(rho), 1.06 / _math.sqrt(n - 3)
    return rho, _math.tanh(zr - z * se), _math.tanh(zr + z * se)


def progress(msg: str) -> None:
    """One line to runs/progress.log (shown in the experiments window, scripts/watch.ps1)."""
    import datetime
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / "progress.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now():%H:%M:%S}  {msg}\n")
    print(msg, flush=True)
