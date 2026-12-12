"""Thin wrapper for the proposer / judge LLM (Claude, structured JSON output) with usage accounting.

The key comes from ANTHROPIC_API_KEY in .env (never printed or logged).
"""
from __future__ import annotations

import json
import os

import anthropic

from common import ROOT  # noqa: F401  (loads .env)

MODEL = os.getenv("PROPOSER_MODEL", "claude-sonnet-5-5")
PRICE_IN, PRICE_OUT = 2.00 / 1e6, 10.00 / 1e6  # Claude Sonnet 5.5, $ per token
_client = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def new_usage() -> dict:
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


def call_json(system: str, user: str, schema: dict, usage: dict, effort: str = "medium",
              max_tokens: int = 16000) -> dict:
    resp = client().messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    u = resp.usage
    usage["calls"] += 1
    usage["input_tokens"] += u.input_tokens
    usage["output_tokens"] += u.output_tokens
    usage["cost_usd"] += u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"LLM refused: {getattr(resp, 'stop_details', None)}")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("LLM output hit max_tokens")
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)
