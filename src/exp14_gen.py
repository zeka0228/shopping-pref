"""Experiment 14 step 3 (plan note 11): local models write search queries through a search_web(query) tool.

    python src/exp14_gen.py --model gemma     # google/gemma-4-E4B-it, nf4
    python src/exp14_gen.py --model qwen      # Qwen/Qwen3-4B-Instruct-2507, nf4

Tool protocol: prompted JSON in plain text (the model replies {"search": "..."} or {"done": true}); this is not
the checkpoint's native function-calling format, and is recorded as such. search_web returns the top 5 of a BM25
index over the query's labelled candidates in their A0 text (title + description). At most 3 searches.
Generated queries are saved to runs/search_trace.jsonl and reused by every experiment 15 condition.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, append_jsonl, now, progress  # noqa: E402

MODELS = {"gemma": "google/gemma-4-E4B-it", "qwen": "Qwen/Qwen3-4B-Instruct-2507"}
SYSTEM = ("You help a shopper find products. You have one tool, search_web(query), which searches an online store "
          "and returns the top 5 product titles. To call it, reply with exactly one line of JSON: "
          "{\"search\": \"<query>\"}. You may search at most 3 times. When you have searched enough, reply with "
          "exactly {\"done\": true}. Reply with JSON only.")


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def parse(text: str):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def main():
    from rank_bm25 import BM25Okapi
    import torch
    from exp15_retrieval import load
    from score_gemma import LocalScorer
    tag = sys.argv[sys.argv.index("--model") + 1]
    name = MODELS[tag]
    source = sys.argv[sys.argv.index("--source") + 1] if "--source" in sys.argv else "esci"
    if source == "esci":
        qs, tg, var, base = load()
    else:  # VACOS human texts (non-commercial research only); store index = the 8 products of the fake-T shelf
        from prompt import description, load_products
        prods = load_products()
        base = {p["id"]: f"{p['name']}. {description(p)}" for p in prods}
        qs = [{"query_id": q["id"], "query": q["text"], "split": "vacos", "candidates": {p: "" for p in base}}
              for q in json.loads((Path(__file__).resolve().parent.parent / "data/external/vacos/vacos_queries.json")
                                  .read_text(encoding="utf-8"))]
    sc = LocalScorer(name)
    model, tk = sc.model, sc.tok
    out = RUNS / ("search_trace.jsonl" if source == "esci" else "search_trace_vacos.jsonl")
    done = {(json.loads(l)["query_id"], json.loads(l)["model_tag"]) for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    for q in qs:
        if (q["query_id"], tag) in done:
            continue
        ids = [p for p in q["candidates"] if p in base]
        bm = BM25Okapi([tok(base[p]) for p in ids])
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["query"]}]
        gen, errors, t0 = [], [], time.time()
        for _turn in range(4):
            kw = {"enable_thinking": False} if "qwen" in name.lower() else {}
            ids_in = tk.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", **kw)
            ids_in = (ids_in["input_ids"] if hasattr(ids_in, "keys") else ids_in).to(sc.device)
            with torch.no_grad():
                o = model.generate(ids_in, max_new_tokens=60, do_sample=False)
            reply = tk.decode(o[0, ids_in.shape[1]:], skip_special_tokens=True).strip()
            msgs.append({"role": "assistant", "content": reply})
            j = parse(reply)
            if not j:
                errors.append(f"unparsed: {reply[:80]}")
                break
            if j.get("done") or "search" not in j:
                break
            if len(gen) >= 3:
                errors.append("more than 3 searches requested")
                break
            s = str(j["search"]).strip()
            gen.append(s)
            sc_ = bm.get_scores(tok(s))
            top = [ids[i] for i in sorted(range(len(ids)), key=lambda i: -sc_[i])[:5]]
            res = "\n".join(f"{k + 1}. {base[p][:120]}" for k, p in enumerate(top))
            msgs.append({"role": "user", "content": f"search_web results:\n{res}"})
        qt = set(tok(q["query"]))
        kept = qt & set(t for s in gen for t in tok(s))
        append_jsonl(out, {"time": now(), "query_id": q["query_id"], "query": q["query"] if source == "esci" else None, "source": "ESCI" if source == "esci" else "VACOS_NLQ",
                           "language": "en", "split": q["split"], "model_tag": tag, "model": name, "precision": sc.quant,
                           "protocol": "prompted JSON tool call (not native function calling)",
                           "generated_queries": gen, "n_searches": len(gen),
                           "query_token_coverage": round(len(kept) / len(qt), 3) if qt else None,
                           "tool_errors": errors, "seconds": round(time.time() - t0, 1)})
    progress(f"exp14 gen {tag}: done")


if __name__ == "__main__":
    main()
