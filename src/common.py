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
