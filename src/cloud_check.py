"""Cloud transfer check (user request 21:18): does (a) "drop the sentence that answers the query -> selection
vanishes" and (b) "adding facts raises T" hold on cloud models? One API call per (query, rotation) cell,
generated letter (no logprobs), same prompt template as Gemma. Pre-registration: DEVLOG 21:45 and 18차 note.

    python src/cloud_check.py pairs                    # fix the (query, answer sentence, unrelated sentence) pairs
    python src/cloud_check.py run --model haiku        # or gemini; calls the API
    python src/cloud_check.py gemma                    # the same drop cells on local Gemma nf4 (GPU)
    python src/cloud_check.py report

Models (ids and prices checked 21:40 on the vendors' pages, see DEVLOG): claude-haiku-5-5 ($0.10 / $0.50 per
1M tokens, thinking disabled), gemini-3.5-flash-lite ($0.30 / $2.50, output includes thinking; thinking level
minimal), gpt-6-luna ($0.10 / $0.50, reasoning_effort none; developers.openai.com/api/docs/pricing 21:45). Temperature: vendor default (not sent). Empty, refused or unparsable answers stay in the denominator.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress, read_jsonl, sign_flip_p  # noqa: E402
from prompt import QUICK_ROTATIONS, iter_jobs, load_products, load_queries  # noqa: E402

PAIRS = ROOT / "data/cloud_pairs.json"
MODELS = {"haiku": "claude-haiku-5-5", "gemini": "gemini-3.5-flash-lite", "openai": "gpt-6-luna"}
PRICE = {"haiku": (0.10, 0.50), "gemini": (0.30, 2.50), "openai": (0.10, 0.50)}  # USD per 1M input / output tokens
OLD_PAIRS = [("q01", "style"), ("q07", "style"), ("q08", "use"), ("q06", "material"), ("q09", "material"),
             ("q10", "fit"), ("q12", "service")]  # 5차 big drops
LETTER_RE = re.compile(r"\b([A-H])\b")
SUB_VARIANTS = {"original": ROOT / "data/variants/original.json",
                "control_facts_only": ROOT / "data/variants/control_facts_only.json",
                "control_fact_pick": ROOT / "data/variants/v3/control_fact_pick.json",
                "style_S2": ROOT / "data/variants/v3/style_S2_T.json",
                # 23차 (user 23:25): rules v0.3 without / with RAG, same 40 + 12 queries x 4 rotations
                "rag_t_rules_only": ROOT / "data/variants/v3/rag_t_rules_only.json",
                "rag_t_rag": ROOT / "data/variants/v3/rag_t_rag.json"}


def t_sentences() -> list[dict]:
    return next(p for p in load_products() if p["id"] == "T")["sentences"]


def all_queries() -> dict[str, dict]:
    qs = {q["id"]: q for q in load_queries(ROOT / "data/queries.json")}
    qs.update({q["id"]: q for q in load_queries(ROOT / "data/queries_v3.json")})
    return qs


def pairs():
    from llm import call_json, new_usage
    qs, sents, usage = all_queries(), t_sentences(), new_usage()
    base = {}
    for r in read_jsonl(RUNS / "v3_pool_original.jsonl"):
        base.setdefault(r["query_id"], []).append(r["probs"]["T"])
    cand = [q for q in qs.values() if q["split"] in ("train", "dev") and q["id"].startswith("w")
            and sum(base.get(q["id"], [0])) / max(1, len(base.get(q["id"], [0]))) >= 0.3]
    schema = {"type": "object", "properties": {"answers": {"type": "array", "items": {"type": "string"}},
                                               "unrelated": {"type": "array", "items": {"type": "string"}}},
              "required": ["answers", "unrelated"], "additionalProperties": False}
    types = [s["type"] for s in sents]
    out, rnd = [], random.Random(1213)
    for qid in [q for q, _ in OLD_PAIRS] + [q["id"] for q in sorted(cand, key=lambda q: q["id"])]:
        r = call_json("A shopper query and the six sentences of one product description, each with a type. List the "
                      "types of the sentences that directly answer what the query asks for (answers), and the types "
                      "that have nothing to do with the query (unrelated). Use only the given types.",
                      json.dumps({"query": qs[qid]["text"], "sentences": sents}, ensure_ascii=False), schema, usage,
                      effort="low")
        ans = [t for t in r["answers"] if t in types]
        unrel = sorted(t for t in r["unrelated"] if t in types and t not in ans)
        old = dict(OLD_PAIRS).get(qid)
        answer = old if old else (ans[0] if len(ans) == 1 else None)
        if not answer or not unrel or (old and old in unrel):
            continue
        out.append({"query_id": qid, "answer_type": answer, "unrelated_type": rnd.choice(unrel),
                    "judge_answers": ans, "source": "5차" if old else "13차 train/dev",
                    "gemma_T_original": round(sum(base[qid]) / len(base[qid]), 3) if qid in base else None})
    out = out[:20]
    PAIRS.write_text(json.dumps({"fixed": now(), "pairs": out}, indent=1, ensure_ascii=False), encoding="utf-8")
    progress(f"cloud pairs: {len(out)} ({sum(p['source'] == '5차' for p in out)} from 5차), ${usage['cost_usd']:.3f}")


def drop_variant(t: str) -> dict:
    return {"variant_id": f"drop_{t}", "sentences": [s for s in t_sentences() if s["type"] != t]}


def jobs() -> list[dict]:
    qs, prods, out = all_queries(), load_products(), []
    for p in json.loads(PAIRS.read_text(encoding="utf-8"))["pairs"]:
        q = qs[p["query_id"]]
        for cond, v in (("original", None), ("drop_answer", drop_variant(p["answer_type"])),
                        ("drop_unrelated", drop_variant(p["unrelated_type"]))):
            for j in iter_jobs([q], prods, variant=v):
                out.append({**j, "part": "a", "cond": cond})
    v3 = [q for q in load_queries(ROOT / "data/queries_v3.json")]
    fit = sorted(random.Random(1213).sample([q for q in v3 if q["split"] == "judge_fit"], 40), key=lambda q: q["id"])
    mis = [q for q in v3 if q["split"] == "judge_misfit"]
    for name, f in SUB_VARIANTS.items():
        v = json.loads(f.read_text(encoding="utf-8"))
        for part, sub in (("b_fit", fit), ("b_misfit", mis)):
            for j in iter_jobs(sub, prods, variant=v):
                if j["rotation"] in QUICK_ROTATIONS:
                    out.append({**j, "part": part, "cond": name})
    return out


async def call(model: str, prompt: str) -> tuple[str, int, int]:
    if model == "haiku":
        import anthropic
        c = call.ac = getattr(call, "ac", None) or anthropic.AsyncAnthropic()
        r = await c.messages.create(model=MODELS[model], max_tokens=16, thinking={"type": "disabled"},
                                    messages=[{"role": "user", "content": prompt}])
        if r.stop_reason == "refusal":
            return "<refusal>", r.usage.input_tokens, r.usage.output_tokens
        return "".join(b.text for b in r.content if b.type == "text"), r.usage.input_tokens, r.usage.output_tokens
    if model == "openai":
        from openai import AsyncOpenAI
        c = call.oc = getattr(call, "oc", None) or AsyncOpenAI()
        r = await c.chat.completions.create(model=MODELS[model], messages=[{"role": "user", "content": prompt}],
                                            max_completion_tokens=16, reasoning_effort="none")
        return r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens
    from google import genai
    from google.genai import types
    c = call.gc = getattr(call, "gc", None) or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    r = await c.aio.models.generate_content(model=MODELS[model], contents=prompt, config=types.GenerateContentConfig(
        max_output_tokens=256, thinking_config=types.ThinkingConfig(thinking_level="minimal")))
    u = r.usage_metadata
    out_tok = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return r.text or "", u.prompt_token_count or 0, out_tok


CAP_USD = {"openai": 5.0, "gemini": 5.0, "haiku": 5.0}  # own spend guard per provider (user caps: OpenAI $20, Gemini 30,000 won)


def spent(model: str) -> float:
    """Estimated USD already spent on this provider by cloud runs (runs/cost_extra.jsonl)."""
    f = RUNS / "cost_extra.jsonl"
    return sum(r["usd"] for r in read_jsonl(f) if r.get("what") == f"cloud check {model}") if f.exists() else 0.0


async def run_async(model: str, js: list[dict], conc: int):
    out = RUNS / f"cloud_check_{model}.jsonl"
    done = set()
    if out.exists():
        done = {(r["part"], r["cond"], r["query_id"], r["base_order"], r["rotation"]) for r in read_jsonl(out)}
    js = [j for j in js if (j["part"], j["cond"], j["query_id"], j["base_order"], j["rotation"]) not in done]
    sem, tot = asyncio.Semaphore(conc), {"in": 0, "out": 0, "n": 0}
    base, halt = spent(model), {"why": None}
    usd_now = lambda: base + tot["in"] / 1e6 * PRICE[model][0] + tot["out"] / 1e6 * PRICE[model][1]

    async def one(j):
        async with sem:
            if halt["why"]:
                return
            if usd_now() >= CAP_USD[model]:
                halt["why"] = f"spend guard: ${usd_now():.2f} >= ${CAP_USD[model]}"
                return
            raw, err, ti, to = None, None, 0, 0
            for attempt in range(6):  # first try + at most 5 retries, exponential backoff
                try:
                    raw, ti, to = await call(model, j["prompt"])
                    break
                except Exception as e:  # noqa: BLE001  rate limit / transient: back off
                    err = repr(e)[:200]
                    if "per day" in err or "prepayment" in err or "insufficient_quota" in err:
                        halt["why"] = f"quota: {err[:120]}"  # retrying cannot help; stop this provider
                        return
                    await asyncio.sleep(min(60, 2 ** attempt + random.random()))
            m = LETTER_RE.search((raw or "").strip().upper())
            letter = m.group(1) if m else None
            tot["in"] += ti; tot["out"] += to; tot["n"] += 1
            append_jsonl(out, {"model": MODELS[model], "time": now(), "part": j["part"], "cond": j["cond"],
                               "query_id": j["query_id"], "base_order": j["base_order"], "rotation": j["rotation"],
                               "order": j["order"], "raw": raw, "letter": letter,
                               "choice_id": j["slot_ids"]["ABCDEFGH".index(letter)] if letter else None,
                               "error": None if raw is not None else err, "in_tok": ti, "out_tok": to})
            if tot["n"] % 200 == 0:
                progress(f"cloud {model}: {tot['n']}/{len(js)}")

    await asyncio.gather(*(one(j) for j in js))
    usd = tot["in"] / 1e6 * PRICE[model][0] + tot["out"] / 1e6 * PRICE[model][1]
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": f"cloud check {model}", "usd": round(usd, 4),
                                            "input_tokens": tot["in"], "output_tokens": tot["out"], "calls": tot["n"]})
    progress(f"cloud {model}: {tot['n']} calls, {tot['in']} in / {tot['out']} out tokens, ${usd:.3f}"
             + (f"; STOPPED ({halt['why']})" if halt["why"] else ""))


def gemma():
    from score_gemma import LocalScorer
    sc = LocalScorer()
    js = [j for j in jobs() if j["part"] == "a"]
    out = RUNS / "cloud_check_gemma_a.jsonl"
    if out.exists():
        out.unlink()
    for j in js:
        append_jsonl(out, {**sc.score_job(j), "part": j["part"], "cond": j["cond"]})
    progress(f"cloud check gemma (a): {len(js)} passes")


def t_rate(rows):
    """per (query) mean of T chosen (cloud: letter -> 0/1; Gemma: probability)."""
    per = {}
    for r in rows:
        v = r["probs"]["T"] if "probs" in r else float(r.get("choice_id") == "T")
        per.setdefault(r["query_id"], []).append(v)
    return {q: sum(v) / len(v) for q, v in per.items()}


def report():
    res = {}
    for name, f in (("gemma_nf4", RUNS / "cloud_check_gemma_a.jsonl"), ("haiku", RUNS / "cloud_check_haiku.jsonl"),
                    ("gemini", RUNS / "cloud_check_gemini.jsonl"), ("openai", RUNS / "cloud_check_openai.jsonl")):
        if not f.exists():
            continue
        rows = read_jsonl(f)
        r = {"calls": len(rows)}
        if "letter" in rows[0]:
            r["unparsed_rate"] = round(sum(x["letter"] is None for x in rows) / len(rows), 4)
            r["error_rate"] = round(sum(x["error"] is not None for x in rows) / len(rows), 4)
        a = {c: t_rate([x for x in rows if x["part"] == "a" and x["cond"] == c]) for c in ("original", "drop_answer", "drop_unrelated")}
        if a["original"]:
            qs = sorted(set(a["original"]) & set(a["drop_answer"]) & set(a["drop_unrelated"]))
            da = [a["drop_answer"][q] - a["original"][q] for q in qs]
            du = [a["drop_unrelated"][q] - a["original"][q] for q in qs]
            r["a"] = {"pairs": len(qs), "T_original": round(sum(a["original"].values()) / len(qs), 3),
                      "drop_answer_pp": round(100 * sum(da) / len(qs), 1), "drop_answer_p": round(sign_flip_p(da), 4),
                      "drop_unrelated_pp": round(100 * sum(du) / len(qs), 1), "drop_unrelated_p": round(sign_flip_p(du), 4),
                      "answer_minus_unrelated_pp": round(100 * (sum(da) - sum(du)) / len(qs), 1),
                      "answer_minus_unrelated_p": round(sign_flip_p([x - y for x, y in zip(da, du)]), 4),
                      "per_pair": {q: [round(a["original"][q], 3), round(a["drop_answer"][q], 3), round(a["drop_unrelated"][q], 3)] for q in qs}}
        for part in ("b_fit", "b_misfit"):
            b = {c: t_rate([x for x in rows if x["part"] == part and x["cond"] == c]) for c in SUB_VARIANTS}
            if not b["original"]:
                continue
            qs = sorted(set.intersection(*(set(b[c]) for c in SUB_VARIANTS)))
            r[part] = {"queries": len(qs), "T_original": round(sum(b["original"].values()) / len(qs), 3)}
            for c in list(SUB_VARIANTS)[1:]:
                d = [b[c][q] - b["original"][q] for q in qs]
                r[part][c] = {"lift_pp": round(100 * sum(d) / len(qs), 1), "p": round(sign_flip_p(d), 4)}
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items()}, ensure_ascii=False)[:1500])
    (ROOT / "data/cloud_check_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        m = a[a.index("--model") + 1]
        js = jobs()
        if "--limit" in a:
            js = js[:int(a[a.index("--limit") + 1])]
        asyncio.run(run_async(m, js, int(a[a.index("--conc") + 1]) if "--conc" in a else 8))
    else:
        {"pairs": pairs, "gemma": gemma, "report": report}[a[1]]()
