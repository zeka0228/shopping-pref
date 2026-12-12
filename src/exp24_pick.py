"""24차 (user decision 00:39): RAG's role changed from "list the questions" to "pick which facts go into the body".

    python src/exp24_pick.py select     # targets: ESCI eval target products with >= 8 facts in fields but not in text
    python src/exp24_pick.py make       # A0 / rules5 / rag5 / all / rand5 texts (local, data/external/exp24)
    python src/exp24_pick.py score --model gemma|haiku|openai
    python src/exp24_pick.py report

Facts: the experiment 15 A1 fact sentences (written once from the product's own fields, already fact-checked).
A fact counts as missing when fewer than 60% of its content words (3+ letters) appear in A0 (title + description).
All conditions use the same fact sentences appended after A0; only the choice differs:
  rules5: the writer LLM picks 5 by rules v0.3 (R1/R9: what shoppers ask most), without data.
  rag5:   each of the product's top-30 retrieved queries (ESCI-only index; eval/dev queries and queries with an
          eval/dev target among candidates were excluded when the index was built) votes for its most similar
          missing fact (BGE-M3 cosine); top 5 by votes, ties by mean cosine.
  all:    every missing fact (reference).  rand5: 5 at random (seed 1213), the floor of picking.
Scoring: per eval query of a target product, a fixed 5-candidate shelf (target + 4 other labelled candidates, seed
1213), 5 rotations (target in each slot once), the experiment 16 prompt (up to 3 recommendations or none).
Retrieval: BM25 and hybrid Target Hit@5 over the query's labelled pool with the original query.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS, append_jsonl, now, progress, read_jsonl, sign_flip_p  # noqa: E402

OUT = ROOT / "data/external/exp24"
TARGETS = ROOT / "data/exp24_targets.json"
CONDS = ("A0", "rules5", "rag5", "all", "rand5", "rag5v")
STOP = set("the and for with this that are its from has have into your you our can not but all one per".split())


def sents(t: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t or "") if s.strip()]


def words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9%]+", t.lower()) if len(w) >= 3 and w not in STOP}


def missing(a0: str, add: str) -> list[str]:
    w0 = words(a0)
    out = []
    for s in sents(add):
        w = words(s)
        if w and len(w & w0) / len(w) < 0.6:
            out.append(s)
    return out


def select(min_n: int = 8):
    from exp15_retrieval import load
    qs, tg, var, base = load()
    ev = [q for q in qs if q["split"] == "eval"]
    rows = []
    for q in ev:
        p = tg[q["query_id"]]
        v = var.get(p)
        if not v or not v.get("A1_passed"):
            continue
        rows.append({"query_id": q["query_id"], "product_id": p, "n_missing": len(missing(v["A0"], v["A1_add"])),
                     "n_facts": len(sents(v["A1_add"]))})
    dist = sorted(r["n_missing"] for r in rows)
    keep = [r for r in rows if r["n_missing"] >= min_n]
    if len(keep) < 20:
        min_n, keep = 6, [r for r in rows if r["n_missing"] >= 6]
    out = {"time": now(), "rule": f"ESCI eval target products with >= {min_n} fact sentences (exp15 A1) whose content "
           "words are < 60% present in A0", "min_missing": min_n, "n_eval_with_facts": len(rows),
           "missing_distribution": dist, "targets": keep}
    TARGETS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(len(rows), "eval queries; kept", len(keep), "at >=", min_n, "; dist", dist)


PICK_SCHEMA = {"type": "object", "properties": {"picked": {"type": "array", "items": {"type": "integer"}}},
               "required": ["picked"], "additionalProperties": False}


def make():
    import numpy as np
    import torch
    from exp15_retrieval import load
    from llm import call_json, new_usage
    from rag_diagnose import INDEX
    from rag_t import rules_v03
    from transformers import AutoModel, AutoTokenizer
    qs, tg, var, base = load()
    T = json.loads(TARGETS.read_text(encoding="utf-8"))["targets"]
    z = np.load(INDEX, allow_pickle=True)
    meta = [json.loads(m) for m in z["meta"]]
    keep = [i for i, m in enumerate(meta) if m["id"].startswith("esci:")]  # ESCI-only index (VACOS excluded)
    vecs = z["vecs"][keep]
    tk = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    m = AutoModel.from_pretrained("BAAI/bge-m3").eval()

    def emb(texts):
        with torch.no_grad():
            x = tk(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            return torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0], dim=-1).numpy()
    usage, system, out, log = new_usage(), rules_v03(), [], []
    OUT.mkdir(parents=True, exist_ok=True)
    for pid in sorted({t["product_id"] for t in T}):
        v = var[pid]
        facts = missing(v["A0"], v["A1_add"])
        pv = emb([v["A0"] + " " + v["A1_add"]])[0]
        top = (vecs @ pv).argsort()[::-1][:30]
        fv = emb(facts)
        sim = vecs[top] @ fv.T  # 30 x n_facts
        votes = np.bincount(sim.argmax(1), minlength=len(facts))
        order = sorted(range(len(facts)), key=lambda i: (-votes[i], -sim[:, i].mean()))
        rag5 = sorted(order[:5])
        r = call_json(system + "\n\nTASK FOR THIS CALL: the page may add at most 5 of the candidate fact sentences. "
                      "Pick the 5 that shoppers are most likely to ask about (R1, R9). Return their indexes only.",
                      json.dumps({"PAGE_TEXT": v["A0"], "CANDIDATE_FACTS": [{"i": i, "fact": f} for i, f in enumerate(facts)]},
                                 ensure_ascii=False), PICK_SCHEMA, usage, effort="low")
        rules5 = sorted({i for i in r["picked"] if 0 <= i < len(facts)})[:5]
        rand5 = sorted(random.Random(1213).sample(range(len(facts)), 5))
        pick = {"rules5": rules5, "rag5": rag5, "rand5": rand5, "all": list(range(len(facts)))}
        texts = {"A0": v["A0"], **{c: v["A0"] + " " + " ".join(facts[i] for i in ix) for c, ix in pick.items()}}
        out.append({"product_id": pid, "facts": facts, "pick": pick, "votes": votes.tolist(), "texts": texts})
        log.append({"product_id": pid, "n_missing": len(facts), "pick": pick, "votes": votes.tolist(),
                    "overlap_rag_rules": len(set(rag5) & set(rules5)), "words": {c: len(t.split()) for c, t in texts.items()}})
    (OUT / "texts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "data/exp24_picks.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": "exp24 rules5 picks", "usd": round(usage["cost_usd"], 4)})
    ov = [l["overlap_rag_rules"] for l in log]
    progress(f"exp24 make: {len(log)} products, rag5/rules5 overlap mean {sum(ov) / len(ov):.2f} of 5, ${usage['cost_usd']:.3f}")


def make_vacos():
    """rag5v (user request 02:18): the same vote rule as rag5, but on the full index (ESCI + VACOS, non-commercial
    research only). Added after the main run; rules5/rag5/rand5/all texts are untouched."""
    import numpy as np
    import torch
    from rag_diagnose import INDEX
    from transformers import AutoModel, AutoTokenizer
    z = np.load(INDEX, allow_pickle=True)
    vecs = z["vecs"]
    meta = [json.loads(m) for m in z["meta"]]
    tk = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    m = AutoModel.from_pretrained("BAAI/bge-m3").eval()

    def emb(texts):
        with torch.no_grad():
            x = tk(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            return torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0], dim=-1).numpy()
    from exp15_retrieval import load
    qs, tg, var, base = load()
    rows = json.loads((OUT / "texts.json").read_text(encoding="utf-8"))
    log = json.loads((ROOT / "data/exp24_picks.json").read_text(encoding="utf-8"))
    nv = []
    for r, l in zip(rows, log):
        v = var[r["product_id"]]
        facts = r["facts"]
        pv = emb([v["A0"] + " " + v["A1_add"]])[0]
        top = (vecs @ pv).argsort()[::-1][:30]
        sim = vecs[top] @ emb(facts).T
        votes = np.bincount(sim.argmax(1), minlength=len(facts))
        order = sorted(range(len(facts)), key=lambda i: (-votes[i], -sim[:, i].mean()))
        pick = sorted(order[:5])
        r["pick"]["rag5v"] = pick
        r["texts"]["rag5v"] = v["A0"] + " " + " ".join(facts[i] for i in pick)
        l["pick"]["rag5v"] = pick
        l["n_vacos_in_top30"] = sum(not meta[i]["id"].startswith("esci:") for i in top)
        l["overlap_rag5v_rag5"] = len(set(pick) & set(r["pick"]["rag5"]))
        l["overlap_rag5v_rules5"] = len(set(pick) & set(r["pick"]["rules5"]))
        l["words"]["rag5v"] = len(r["texts"]["rag5v"].split())
        nv.append(l["n_vacos_in_top30"])
    (OUT / "texts.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "data/exp24_picks.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    progress(f"exp24 rag5v: VACOS share of top-30 {sum(nv) / (30 * len(nv)):.2f}; overlap with rag5 "
             f"{sum(l['overlap_rag5v_rag5'] for l in log) / len(log):.2f}, rules5 {sum(l['overlap_rag5v_rules5'] for l in log) / len(log):.2f}")


LAB = "ABCDE"


def jobs():
    from exp15_retrieval import load
    from exp16_recommend import PROMPT, clip
    qs, tg, var, base = load()
    T = json.loads(TARGETS.read_text(encoding="utf-8"))["targets"]
    tx = {r["product_id"]: r["texts"] for r in json.loads((OUT / "texts.json").read_text(encoding="utf-8"))}
    qd = {q["query_id"]: q for q in qs}
    js = []
    for c in ("rules5", "rag5", "rand5", "A0", "all", "rag5v"):  # primary conditions first; rag5v added 02:18
        for t in T:
            q = qd[t["query_id"]]
            p = t["product_id"]
            others = sorted(x for x in q["candidates"] if x != p and x in base)
            shelf = [p] + random.Random(f"1213-{q['query_id']}").sample(others, 4)
            for rot in range(5):
                cand = shelf[rot:] + shelf[:rot]
                docs = {x: (tx[p][c] if x == p else base[x]) for x in cand}
                items = "\n\n".join(f"[{LAB[i]}] {clip(docs[x], 200)}" for i, x in enumerate(cand))
                js.append({"query_id": q["query_id"], "cond": c, "rotation": rot, "target": p, "candidates": cand,
                           "labels": {x: q["candidates"][x] for x in cand}, "prompt": PROMPT.format(q=q["query"], items=items)})
    return js


def parse(reply: str, cand: list[str]):
    m = re.search(r"\{.*?\}", reply or "", re.S)
    try:
        recs = [str(s).strip("[] ").upper() for s in json.loads(m.group(0))["recommend"]][:3]
        return [cand[LAB.index(s)] for s in recs if s in LAB[:len(cand)]], None
    except Exception:  # noqa: BLE001
        return [], (reply or "")[:80]


def score(model: str):
    out = RUNS / f"exp24_{model}.jsonl"
    done = {(r["query_id"], r["cond"], r["rotation"]) for r in read_jsonl(out)} if out.exists() else set()
    js = [j for j in jobs() if (j["query_id"], j["cond"], j["rotation"]) not in done]
    if model == "gemma":
        import torch
        from exp14_gen import MODELS
        from score_gemma import LocalScorer
        sc = LocalScorer(MODELS["gemma"])
        for n, j in enumerate(js):
            x = sc.tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], add_generation_prompt=True, return_tensors="pt")
            x = (x["input_ids"] if hasattr(x, "keys") else x).to(sc.device)
            with torch.no_grad():
                o = sc.model.generate(x, max_new_tokens=64, do_sample=False)
            reply = sc.tok.decode(o[0, x.shape[1]:], skip_special_tokens=True).strip()
            recs, err = parse(reply, j["candidates"])
            append_jsonl(out, {k: j[k] for k in ("query_id", "cond", "rotation", "target", "candidates", "labels")}
                         | {"time": now(), "model": "gemma", "recommended": recs, "error": err})
            if n % 100 == 0:
                progress(f"exp24 gemma: {n}/{len(js)}")
        return
    import asyncio
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import cloud_check
    PRICE = {"haiku": (0.10, 0.50), "openai": (0.10, 0.50)}

    async def run():
        sem, tot = asyncio.Semaphore(8), {"in": 0, "out": 0}

        async def one(j):
            async with sem:
                raw, err = None, None
                for attempt in range(6):
                    try:
                        raw, ti, to = await call(model, j["prompt"])
                        tot["in"] += ti; tot["out"] += to
                        break
                    except Exception as e:  # noqa: BLE001
                        err = repr(e)[:200]
                        await asyncio.sleep(min(60, 2 ** attempt + random.random()))
                recs, perr = parse(raw, j["candidates"])
                append_jsonl(out, {k: j[k] for k in ("query_id", "cond", "rotation", "target", "candidates", "labels")}
                             | {"time": now(), "model": model, "raw": raw, "recommended": recs, "error": err or perr})
        await asyncio.gather(*(one(j) for j in js))
        usd = tot["in"] / 1e6 * PRICE[model][0] + tot["out"] / 1e6 * PRICE[model][1]
        append_jsonl(RUNS / "cost_extra.jsonl", {"time": now(), "what": f"exp24 {model}", "usd": round(usd, 4)})
        progress(f"exp24 {model}: {len(js)} calls, ${usd:.3f}")

    async def call(m, prompt):
        if m == "haiku":
            import anthropic
            c = call.c = getattr(call, "c", None) or anthropic.AsyncAnthropic()
            r = await c.messages.create(model="claude-haiku-5-5", max_tokens=64, thinking={"type": "disabled"},
                                        messages=[{"role": "user", "content": prompt}])
            return "".join(b.text for b in r.content if b.type == "text"), r.usage.input_tokens, r.usage.output_tokens
        import openai
        c = call.o = getattr(call, "o", None) or openai.AsyncOpenAI()
        r = await c.chat.completions.create(model="gpt-6-luna", reasoning_effort="none", max_completion_tokens=64,
                                            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens
    asyncio.run(run())


def report():
    from exp15_retrieval import load, tok
    from rank_bm25 import BM25Okapi
    qs, tg, var, base = load()
    qd = {q["query_id"]: q for q in qs}
    tx = {r["product_id"]: r["texts"] for r in json.loads((OUT / "texts.json").read_text(encoding="utf-8"))}
    T = json.loads(TARGETS.read_text(encoding="utf-8"))["targets"]

    def ci(x):
        rnd = random.Random(1213)
        ms = sorted(sum(rnd.choice(x) for _ in x) / len(x) for _ in range(10000))
        return [round(100 * ms[250], 1), round(100 * ms[9750], 1)]
    rep = {}
    for m in ("gemma", "haiku", "openai"):
        f = RUNS / f"exp24_{m}.jsonl"
        if not f.exists():
            continue
        R = read_jsonl(f)
        per = {}
        for r in R:
            d = per.setdefault((r["cond"], r["query_id"]), {"n": 0, "top1": 0, "top3": 0, "ci": 0, "recs": 0, "none": 0, "err": 0})
            d["n"] += 1
            rec = r["recommended"]
            d["top1"] += int(bool(rec) and rec[0] == r["target"])
            d["top3"] += int(r["target"] in rec)
            d["ci"] += sum(r["labels"].get(x) in ("C", "I") for x in rec)
            d["recs"] += len(rec)
            d["none"] += int(not rec and not r["error"])
            d["err"] += int(bool(r["error"]))
        full = {c: {q for (cc, q), d in per.items() if cc == c and d["n"] == 5} for c in CONDS}
        cell = {}
        for c in CONDS:
            ids = full[c]
            if not ids:
                continue
            g = [per[(c, q)] for q in ids]
            cell[c] = {"queries": len(ids), "top1": round(sum(d["top1"] for d in g) / (5 * len(g)), 3),
                       "top3": round(sum(d["top3"] for d in g) / (5 * len(g)), 3),
                       "ci_share": round(sum(d["ci"] for d in g) / max(1, sum(d["recs"] for d in g)), 3),
                       "none_rate": round(sum(d["none"] for d in g) / (5 * len(g)), 3),
                       "error_rate": round(sum(d["err"] for d in g) / (5 * len(g)), 3)}
        diffs = {}
        for a, b in (("rag5v", "rules5"), ("rag5v", "rag5"), ("rag5v", "A0"), ("rag5v", "rand5"), ("rag5", "rules5"), ("rag5", "rand5"), ("rules5", "rand5"), ("rag5", "all"), ("rules5", "all"),
                     ("rules5", "A0"), ("rag5", "A0"), ("all", "A0"), ("rand5", "A0")):
            ids = sorted(full.get(a, set()) & full.get(b, set()))
            if len(ids) < 5:
                continue
            for k in ("top1", "top3"):
                x = [(per[(a, q)][k] - per[(b, q)][k]) / 5 for q in ids]
                diffs[f"{a}-{b} {k}"] = {"n": len(ids), "pp": round(100 * sum(x) / len(x), 1), "ci95": ci(x),
                                         "p": round(sign_flip_p(x), 4)}
        rep[m] = {"cells": cell, "diffs": diffs}
    hit = {}
    for c in CONDS:
        h = []
        for t in T:
            q = qd[t["query_id"]]
            ids = [x for x in q["candidates"] if x in base]
            docs = [tx[t["product_id"]][c] if x == t["product_id"] else base[x] for x in ids]
            s = BM25Okapi([tok(d) for d in docs]).get_scores(tok(q["query"]))
            top = [ids[i] for i in sorted(range(len(ids)), key=lambda i: -s[i])[:5]]
            h.append(int(t["product_id"] in top))
        hit[c] = h
    rep["bm25_hit5"] = {c: round(sum(v) / len(v), 3) for c, v in hit.items()}
    for a, b in (("rag5v", "rules5"), ("rag5", "rules5"), ("rules5", "A0"), ("rag5", "A0"), ("all", "A0")):
        x = [p - q for p, q in zip(hit[a], hit[b])]
        rep["bm25_hit5"][f"{a}-{b}"] = {"pp": round(100 * sum(x) / len(x), 1), "ci95": ci(x), "p": round(sign_flip_p(x), 4)}
    (ROOT / "data/exp24_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1)[:5000])


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "report":
        report()
    elif a[1] == "score":
        score(a[a.index("--model") + 1])
    else:
        {"select": select, "make": make, "make_vacos": make_vacos}[a[1]]()
