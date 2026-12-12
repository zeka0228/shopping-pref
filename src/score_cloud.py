"""Cloud scorer: repeated async API calls, one letter out (plan note 02).

Keys come from .env (OPENAI_API_KEY, GEMINI_API_KEY). Model names also from .env
(CLOUD_OPENAI_MODEL, CLOUD_GEMINI_MODEL) - confirm exact names and prices when you get keys.

Usage:
    python src/score_cloud.py --provider openai --reps 1
    python src/score_cloud.py --provider gemini --variant data/variants/x.json --concurrency 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, append_jsonl, now, per_product  # noqa: E402
from prompt import iter_jobs, load_products, load_queries  # noqa: E402

LETTER_RE = re.compile(r"\b([A-H])\b")


async def call_openai(prompt: str, model: str) -> str:
    from openai import AsyncOpenAI
    client = call_openai.client = getattr(call_openai, "client", None) or AsyncOpenAI()
    # TODO: check whether the chosen model needs max_completion_tokens / reasoning settings
    r = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], max_completion_tokens=16)
    return r.choices[0].message.content or ""


async def call_gemini(prompt: str, model: str) -> str:
    from google import genai
    from google.genai import types
    client = call_gemini.client = getattr(call_gemini, "client", None) or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    # TODO: confirm thinking config for the chosen model; response_schema could force an enum
    r = await client.aio.models.generate_content(
        model=model, contents=prompt, config=types.GenerateContentConfig(max_output_tokens=16))
    return r.text or ""


PROVIDERS = {
    "openai": (call_openai, lambda: os.getenv("CLOUD_OPENAI_MODEL", "gpt-5-mini")),
    "gemini": (call_gemini, lambda: os.getenv("CLOUD_GEMINI_MODEL", "gemini-2.5-flash-lite")),
}


async def run(provider: str, jobs: list[dict], concurrency: int, out: Path):
    fn, model_fn = PROVIDERS[provider]
    model = model_fn()
    sem = asyncio.Semaphore(concurrency)
    rows = []

    async def one(j):
        async with sem:
            t0, raw, err = time.time(), None, None
            for attempt in range(4):
                try:
                    raw = await fn(j["prompt"], model)
                    break
                except Exception as e:  # rate limit / transient
                    err = repr(e)
                    await asyncio.sleep(2 ** attempt)
            m = LETTER_RE.search((raw or "").strip().upper())
            letter = m.group(1) if m else None
            row = {
                "model": f"{provider}:{model}", "time": now(), "query_id": j["query_id"], "query_style": j["query_style"], "base_order": j["base_order"],
                "rotation": j["rotation"], "rep": j["rep"], "order": j["order"], "variant_id": j["variant_id"],
                "raw": raw, "letter": letter,
                "choice_id": j["slot_ids"]["ABCDEFGH".index(letter)] if letter else None,
                "latency_s": round(time.time() - t0, 2), "error": None if raw is not None else err,
            }
            rows.append(row)
            append_jsonl(out, row)

    await asyncio.gather(*(one(j) for j in jobs))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(PROVIDERS), required=True)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()

    variant = json.loads(Path(a.variant).read_text(encoding="utf-8")) if a.variant else None
    jobs = [{**j, "rep": r} for r in range(a.reps)
            for j in iter_jobs(load_queries(), load_products(), variant=variant)]
    vid = (variant or {}).get("variant_id", "original")
    out = RUNS / f"cloud_{a.provider}_{vid}_{time.strftime('%m%d_%H%M')}.jsonl"
    rows = asyncio.run(run(a.provider, jobs, a.concurrency, out))
    print(f"{len(rows)} calls, {sum(1 for r in rows if not r['choice_id'])} unparsed -> {out}")
    for pid, p in sorted(per_product(rows).items(), key=lambda x: -x[1]):
        print(f"  {pid:>3}  {p:.3f}")


if __name__ == "__main__":
    main()
