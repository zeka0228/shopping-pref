"""31차 추론 단서 실험 (user request 2026-12-12 22:54 KST, thread "확인하고 싶은 점 검토").

Question: when the sentence that answers the query is gone, do flagship cloud models still pick T if the page
keeps a fact from which the answer can be inferred (a "cue"), or do they only react to the stated answer?

Conditions per pair (T's six sentences; competitors unchanged), 8 rotations, one call per cell:
    original        T as is
    drop_answer     answer sentence removed                         (19차 condition, re-measured on these models)
    drop_unrelated  an unrelated sentence removed                   (19차 condition)
    cue             answer sentence replaced by the cue sentence    (new; data/cue_pairs.json, 9 pairs)
    neutral         answer sentence replaced by an unrelated fact   (new; same slot, similar length)
The first three run on all 12 fixed 19차 pairs; cue and neutral on the 9 pairs that have a cue.

    python src/cue_check.py validate              # blind judge (Opus 5.5): cue must not state the answer, must allow inference
    python src/cue_check.py run --model opus      # or carbon / luna; --limit N for a smoke test; --conc 4
    python src/cue_check.py report
    add "--set v2" to any command for 32차 (data/cue_pairs_v2.json: 12 pairs, both cues and pair types in that file)

Models (user: "universal, not the cheap ones"; prices from the vendor pages, 2026-12-12 23:10 KST, see DEVLOG):
claude-opus-5-5 ($4 / $20, thinking cannot be disabled -> effort low), gemini-4-carbon ($4 / $20 incl. thinking,
thinking level low), gpt-6-luna ($0.10 / $0.50, reasoning_effort low; user 23:01: not Astra, the OpenAI model used before). Same prompt template and letter parsing as
cloud_check.py. Empty, refused or unparsable answers stay in the denominator. Does not modify cloud_check.py.
Pre-registration: DEVLOG "23:30 사전 등록 — 31차" and the 31차 note.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress, read_jsonl, sign_flip_p  # noqa: E402
from prompt import iter_jobs, load_products  # noqa: E402
from cloud_check import PAIRS, all_queries, t_sentences  # noqa: E402

CUES = ROOT / "data/cue_pairs.json"
VALID = ROOT / "data/cue_validation.json"
MODELS = {"opus": "claude-opus-5-5", "carbon": "gemini-4-carbon", "luna": "gpt-6-luna"}
PRICE = {"opus": (4.0, 20.0), "carbon": (4.0, 20.0), "luna": (0.10, 0.50)}  # USD per 1M input / output tokens
CAP_USD = {"opus": 6.0, "carbon": 6.0, "luna": 2.0}  # own spend guard per model (OpenAI is a $6 prepaid balance)
ONLY_LETTER = re.compile(r"^\W*([A-H])\W*$")
LETTER_RE = re.compile(r"\b([A-H])\b")
CONDS = ("original", "drop_answer", "drop_unrelated", "cue", "neutral")
TAG = "cue"  # file prefix; "--set v2" (32차) switches to data/cue_pairs_v2.json and cue2_* outputs


def use_v2():
    global CUES, VALID, TAG
    CUES, VALID, TAG = ROOT / "data/cue_pairs_v2.json", ROOT / "data/cue2_validation.json", "cue2"


def cue_data() -> dict:
    return json.loads(CUES.read_text(encoding="utf-8"))


def variant(cond: str, pair: dict, cue: dict | None, neutral: str) -> dict | None:
    sents = t_sentences()
    if cond == "original":
        return None
    if cond == "drop_answer":
        return {"variant_id": "drop_answer", "sentences": [s for s in sents if s["type"] != pair["answer_type"]]}
    if cond == "drop_unrelated":
        return {"variant_id": "drop_unrelated", "sentences": [s for s in sents if s["type"] != pair["unrelated_type"]]}
    text = cue["cue"] if cond == "cue" else neutral
    return {"variant_id": cond, "sentences": [({"type": s["type"], "text": text} if s["type"] == pair["answer_type"] else s)
                                              for s in sents]}


def jobs() -> list[dict]:
    qs, prods, cd = all_queries(), load_products(), cue_data()
    cues = {c["query_id"]: c for c in cd["pairs"]}
    out = []
    base = cd["pairs"] if TAG == "cue2" else json.loads(PAIRS.read_text(encoding="utf-8"))["pairs"]
    for p in base:
        for cond in CONDS:
            if cond in ("cue", "neutral") and p["query_id"] not in cues:
                continue
            v = variant(cond, p, cues.get(p["query_id"]), cd["neutral"])
            for j in iter_jobs([qs[p["query_id"]]], prods, variant=v):
                out.append({**j, "cond": cond})
    return out


def validate():
    """Blind check of the fixed cue / neutral sentences before any model run (exclusion rule in the 31차 note)."""
    from llm import call_json, new_usage
    import llm
    llm.MODEL, llm.PRICE_IN, llm.PRICE_OUT = "claude-opus-5-5", 4.0 / 1e6, 20.0 / 1e6
    qs, cd, usage, out = all_queries(), cue_data(), new_usage(), []
    schema = {"type": "object", "properties": {
        "states_answer": {"type": "boolean"}, "inferable": {"type": "integer"}, "reason": {"type": "string"}},
        "required": ["states_answer", "inferable", "reason"], "additionalProperties": False}
    sysmsg = ("You judge one sentence from a jacket's product description against one shopper query. "
              "states_answer: true if the sentence itself explicitly states the property the query asks about "
              "(the same property named in plain words or an exact synonym), false if a reader would need to infer it. "
              "inferable: 1-5, how reasonable it is for a careful shopper to infer from this sentence alone that the "
              "jacket satisfies what the query asks (1 = no basis, 3 = plausible guess, 5 = near certain).")
    for c in cd["pairs"]:
        row = {"query_id": c["query_id"]}
        for kind, text in (("cue", c["cue"]), ("neutral", cd["neutral"])):
            r = call_json(sysmsg, json.dumps({"query": qs[c["query_id"]]["text"], "sentence": text}), schema, usage,
                          effort="low", max_tokens=2000)
            row[kind] = r
        row["keep"] = (not row["cue"]["states_answer"]) and row["cue"]["inferable"] >= 3 \
            and (not row["neutral"]["states_answer"]) and row["neutral"]["inferable"] <= 2
        out.append(row)
        print(c["query_id"], "keep" if row["keep"] else "DROP", row["cue"], row["neutral"]["inferable"])
    VALID.write_text(json.dumps({"time": now(), "judge": "claude-opus-5-5 effort low", "rows": out,
                                 "usd": round(usage["cost_usd"], 4)}, indent=1, ensure_ascii=False), encoding="utf-8")
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": f"{TAG} validate", "usd": round(usage["cost_usd"], 4)})
    progress(f"cue validate: keep {sum(r['keep'] for r in out)}/{len(out)}, ${usage['cost_usd']:.3f}")


def parse(raw: str | None) -> str | None:
    s = (raw or "").strip().upper()
    m = ONLY_LETTER.match(s) or LETTER_RE.search(s)
    return m.group(1) if m else None


async def call(model: str, prompt: str) -> tuple[str, int, int]:
    if model == "opus":
        import anthropic
        c = call.ac = getattr(call, "ac", None) or anthropic.AsyncAnthropic()
        r = await c.messages.create(model=MODELS[model], max_tokens=4000, output_config={"effort": "low"},
                                    messages=[{"role": "user", "content": prompt}])
        if r.stop_reason == "refusal":
            return "<refusal>", r.usage.input_tokens, r.usage.output_tokens
        return "".join(b.text for b in r.content if b.type == "text"), r.usage.input_tokens, r.usage.output_tokens
    if model == "luna":
        from openai import AsyncOpenAI
        c = call.oc = getattr(call, "oc", None) or AsyncOpenAI()
        r = await c.chat.completions.create(model=MODELS[model], messages=[{"role": "user", "content": prompt}],
                                            max_completion_tokens=4000, reasoning_effort="low")
        return r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens
    from google import genai
    from google.genai import types
    c = call.gc = getattr(call, "gc", None) or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    r = await c.aio.models.generate_content(model=MODELS[model], contents=prompt, config=types.GenerateContentConfig(
        max_output_tokens=4000, thinking_config=types.ThinkingConfig(thinking_level="low")))
    u = r.usage_metadata
    out_tok = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return r.text or "", u.prompt_token_count or 0, out_tok


def spent(model: str) -> float:
    f = RUNS / "cost_extra.jsonl"
    return sum(r["usd"] for r in read_jsonl(f) if r.get("what") == f"{TAG} check {model}") if f.exists() else 0.0


async def run_async(model: str, js: list[dict], conc: int):
    out = RUNS / f"{TAG}_check_{model}.jsonl"
    key = lambda r: (r["cond"], r["query_id"], r["base_order"], r["rotation"])  # noqa: E731
    done = {key(r) for r in read_jsonl(out)} if out.exists() else set()
    js = [j for j in js if key(j) not in done]
    # primary conditions first, so a spend-guard stop loses only the 19차 replication cells (drop_unrelated)
    js.sort(key=lambda j: (j["cond"] == "drop_unrelated", CONDS.index(j["cond"])))
    sem, tot, halt, base = asyncio.Semaphore(conc), {"in": 0, "out": 0, "n": 0}, {"why": None}, spent(model)
    usd_now = lambda: base + tot["in"] / 1e6 * PRICE[model][0] + tot["out"] / 1e6 * PRICE[model][1]  # noqa: E731

    async def one(j):
        async with sem:
            if halt["why"]:
                return
            if usd_now() >= CAP_USD[model]:
                halt["why"] = f"spend guard: ${usd_now():.2f} >= ${CAP_USD[model]}"
                return
            raw, err, ti, to = None, None, 0, 0
            for attempt in range(6):
                try:
                    raw, ti, to = await call(model, j["prompt"])
                    break
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:200]
                    if "per day" in err or "prepayment" in err or "insufficient_quota" in err:
                        halt["why"] = f"quota: {err[:120]}"
                        return
                    await asyncio.sleep(min(60, 2 ** attempt + random.random()))
            letter = parse(raw)
            tot["in"] += ti; tot["out"] += to; tot["n"] += 1
            append_jsonl(out, {"model": MODELS[model], "time": now(), "cond": j["cond"], "query_id": j["query_id"],
                               "base_order": j["base_order"], "rotation": j["rotation"], "order": j["order"],
                               "raw": raw, "letter": letter,
                               "choice_id": j["slot_ids"]["ABCDEFGH".index(letter)] if letter else None,
                               "error": None if raw is not None else err, "in_tok": ti, "out_tok": to})
            if tot["n"] % 100 == 0:
                progress(f"cue {model}: {tot['n']}/{len(js)}")

    await asyncio.gather(*(one(j) for j in js))
    usd = tot["in"] / 1e6 * PRICE[model][0] + tot["out"] / 1e6 * PRICE[model][1]
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": f"{TAG} check {model}", "usd": round(usd, 4),
                                            "input_tokens": tot["in"], "output_tokens": tot["out"], "calls": tot["n"]})
    progress(f"cue {model}: {tot['n']} calls, {tot['in']} in / {tot['out']} out, ${usd:.3f}"
             + (f"; STOPPED ({halt['why']})" if halt["why"] else ""))


def rate(rows, cond):
    per = {}
    for r in rows:
        if r["cond"] == cond:
            per.setdefault(r["query_id"], []).append(float(r["choice_id"] == "T"))
    return {q: sum(v) / len(v) for q, v in per.items()}


def stat(d: list[float]) -> dict:
    return {"pp": round(100 * sum(d) / len(d), 1), "p": round(sign_flip_p(d), 4), "n": len(d)} if d else {}


def report():
    keep = None
    if VALID.exists():
        keep = {r["query_id"] for r in json.loads(VALID.read_text(encoding="utf-8"))["rows"] if r["keep"]}
    res = {"kept_cue_pairs": sorted(keep) if keep is not None else "not validated"}
    for name in MODELS:
        f = RUNS / f"{TAG}_check_{name}.jsonl"
        if not f.exists():
            continue
        rows = read_jsonl(f)
        t = {c: rate(rows, c) for c in CONDS}
        all12 = sorted(set(t["original"]) & set(t["drop_answer"]) & set(t["drop_unrelated"]))
        cq = sorted(set(t["cue"]) & set(t["neutral"]) & set(t["drop_answer"]) & set(t["original"])
                    & (keep if keep is not None else set(t["cue"])))
        if TAG == "cue2":  # 32차 rule (fixed 23:40 before any 32차 call): a pair counts for a model only if that
            cq = [q for q in cq if t["original"][q] >= 0.25]  # model picks original T >= .25 (something to lose)
        if TAG == "cue2" and len(cq) < 5:
            r_short = True
        else:
            r_short = False
        r = {"calls": len(rows), "unparsed_rate": round(sum(x["letter"] is None for x in rows) / len(rows), 4),
             "error_rate": round(sum(x["error"] is not None for x in rows) / len(rows), 4),
             "T_original_12": round(sum(t["original"][q] for q in all12) / max(1, len(all12)), 3),
             "drop_answer_12": stat([t["drop_answer"][q] - t["original"][q] for q in all12]),
             "drop_unrelated_12": stat([t["drop_unrelated"][q] - t["original"][q] for q in all12]),
             "answer_minus_unrelated_12": stat([t["drop_answer"][q] - t["drop_unrelated"][q] for q in all12])}
        if cq:
            gap = [t["original"][q] - t["drop_answer"][q] for q in cq]
            r["cue_pairs"] = {
                "n": len(cq), "T": {c: round(sum(t[c][q] for q in cq) / len(cq), 3) for c in CONDS if c != "drop_unrelated"},
                "cue_minus_drop": stat([t["cue"][q] - t["drop_answer"][q] for q in cq]),        # primary
                "cue_minus_neutral": stat([t["cue"][q] - t["neutral"][q] for q in cq]),         # secondary
                "neutral_minus_drop": stat([t["neutral"][q] - t["drop_answer"][q] for q in cq]),
                "original_minus_cue": stat([t["original"][q] - t["cue"][q] for q in cq]),
                "recovery_share": round(sum(t["cue"][q] - t["drop_answer"][q] for q in cq) / sum(gap), 3) if sum(gap) > 0 else None,
                "per_pair": {q: {c: round(t[c][q], 3) for c in ("original", "drop_answer", "neutral", "cue")} for q in cq}}
            p = r["cue_pairs"]
            if r_short:
                verdict = f"uninterpretable (only {len(cq)} pairs with original T >= .25)"
            elif r["drop_answer_12"]["pp"] > -20:
                verdict = "uninterpretable (drop_answer did not replicate: > -20pp)"
            elif p["cue_minus_drop"]["pp"] >= 20 and p["cue_minus_drop"]["p"] < 0.05 and p["cue_minus_neutral"]["pp"] >= 10:
                verdict = "connects (cue recovers selection)"
            elif p["cue_minus_drop"]["pp"] < 10:
                verdict = "does not connect (cue recovers < 10pp)"
            else:
                verdict = "inconclusive"
            r["verdict"] = verdict
        res[name] = r
        if TAG == "cue2" and cq:
            res.setdefault("_pooled_units", []).extend(
                {"model": name, "q": q, "original_minus_cue": t["original"][q] - t["cue"][q]} for q in cq)
        print(name, json.dumps(r, ensure_ascii=False)[:1800])
    if TAG == "cue2":  # 32차 service hypothesis, fixed 23:35 before any 32차 result was seen
        units = res.pop("_pooled_units", [])
        d = [u["original_minus_cue"] for u in units]
        s1 = stat(d)
        s1_ok = bool(d) and s1["pp"] >= 10 and s1["p"] < 0.05
        v = {m: res[m].get("verdict", "") for m in MODELS if m in res}
        s2_ok = any(x.startswith("connects") for x in v.values()) and any(x.startswith("does not") for x in v.values())
        per_model_gap = {m: res[m]["cue_pairs"]["original_minus_cue"]["pp"] for m in MODELS
                         if m in res and "cue_pairs" in res[m] and not res[m].get("verdict", "").startswith("uninterpretable")}
        stable = bool(per_model_gap) and all(g < 10 for g in per_model_gap.values()) and not s1_ok
        res["service_hypothesis"] = {
            "S1_explicit_beats_cue_pooled": {**s1, "units": len(d), "met": s1_ok},
            "S2_models_disagree": {"verdicts": v, "met": s2_ok},
            "inference_unreliable": s1_ok or s2_ok,
            "inference_stable": stable,
            "per_model_original_minus_cue_pp": per_model_gap}
        print("service", json.dumps(res["service_hypothesis"], ensure_ascii=False))
    (ROOT / f"data/{TAG}_check_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv
    if "--set" in a and a[a.index("--set") + 1] == "v2":
        use_v2()
    if a[1] == "run":
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        m = a[a.index("--model") + 1]
        js = jobs()
        if "--limit" in a:
            js = random.Random(31).sample(js, int(a[a.index("--limit") + 1]))
        asyncio.run(run_async(m, js, int(a[a.index("--conc") + 1]) if "--conc" in a else 4))
    else:
        {"validate": validate, "report": report}[a[1]]()
