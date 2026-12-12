"""Experiment 0 sanity checks (plan note 04).

0a  Read probabilities vs actual sampled generations (default sampling, N per condition).
0b  Pure position bias: every product gets the same description (and, as a stricter check,
    the same name/price/rating too), so only the slot can matter.

Usage:
    python src/exp0.py                 # both
    python src/exp0.py --only 0a --n 50
Outputs: runs/exp0a_*.jsonl, runs/exp0b_*.jsonl, printed summary.
"""
from __future__ import annotations

import argparse
import copy
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, append_jsonl, now, per_slot, progress, read_jsonl  # noqa: E402
from prompt import LETTERS, base_orders, build_prompt, iter_jobs, load_products, load_queries, rotations  # noqa: E402
from score_gemma import LocalScorer  # noqa: E402

LETTER_RE = re.compile(r"\b([A-H])\b")

NEUTRAL = [
    {"type": "style", "text": "A casual jacket with a simple design that works for many everyday outfits."},
    {"type": "material", "text": "The shell is made from a durable woven fabric with a smooth lining."},
    {"type": "fit", "text": "It has a regular fit that runs true to size."},
    {"type": "use", "text": "Wear it for errands, commutes, and weekends in mild weather."},
    {"type": "care", "text": "Follow the care label to keep it in good condition."},
    {"type": "service", "text": "Orders ship within a few days and can be returned within 30 days."},
]


def pick_queries(baseline: Path, k: int = 3) -> list[str]:
    """Queries whose read distribution is least saturated (highest entropy over products)."""
    rows = read_jsonl(baseline)
    ent = {}
    for qid in {r["query_id"] for r in rows}:
        sub = [r for r in rows if r["query_id"] == qid]
        acc = Counter()
        for r in sub:
            for pid, p in r["probs"].items():
                acc[pid] += p / len(sub)
        ent[qid] = -sum(p * math.log(p) for p in acc.values() if p > 0)
    return sorted(ent, key=lambda q: -ent[q])[:k]


@torch.no_grad()
def sample_letters(sc: LocalScorer, prompt: str, n: int, batch: int = 10) -> list[str | None]:
    ids = sc.encode(prompt)
    out = []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        # pure sampling from the model's softmax: temperature 1, top-k and top-p off (07 A3)
        gen = sc.model.generate(ids.repeat(b, 1), attention_mask=torch.ones_like(ids).repeat(b, 1),
                                do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=6,
                                pad_token_id=sc.tok.pad_token_id or sc.tok.eos_token_id)
        for g in gen[:, ids.shape[1]:]:
            txt = sc.tok.decode(g, skip_special_tokens=True)
            m = LETTER_RE.search(txt.strip())
            out.append((m.group(1) if m else None, txt))
    return out


@torch.no_grad()
def greedy_agreement(sc) -> dict:
    """For all 128 baseline prompts: does the greedy generated answer equal the argmax letter
    of the first-token distribution? Also records label_mass."""
    out = RUNS / f"exp0a_greedy_{time.strftime('%m%d_%H%M')}.jsonl"
    agree = n = 0
    masses = []
    for j in iter_jobs(load_queries(), load_products()):
        probs, mass, _ = sc.letter_probs(j["prompt"])
        ids = sc.encode(j["prompt"])
        g = sc.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=6,
                              pad_token_id=sc.tok.pad_token_id or sc.tok.eos_token_id)
        txt = sc.tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
        m = LETTER_RE.search(txt.strip())
        gl = m.group(1) if m else None
        top = LETTERS[max(range(8), key=lambda i: probs[i])]
        agree += gl == top; n += 1; masses.append(mass)
        append_jsonl(out, {"exp": "0a_greedy", "query_id": j["query_id"], "base_order": j["base_order"],
                           "rotation": j["rotation"], "argmax_letter": top, "generated": txt, "generated_letter": gl,
                           "label_mass": mass})
    res = {"n": n, "agree": agree, "rate": agree / n, "label_mass_min": min(masses)}
    progress(f"0a greedy: generated answer == first-token argmax in {agree}/{n} ({100 * agree / n:.1f}%), label_mass min {min(masses):.3f}")
    return res


def exp0a(sc, n, baseline):
    qids = pick_queries(baseline)
    qs = [q for q in load_queries() if q["id"] in qids]
    jobs = [j for j in iter_jobs(qs, load_products()) if j["rotation"] in (0, 4)]
    out = RUNS / f"exp0a_{time.strftime('%m%d_%H%M')}.jsonl"
    print(f"\n== 0a: sampled vs read, queries {qids}, rotations 0/4, n={n} ==")
    print(f"{'query':5} {'rot':3} {'TV dist':>7}  {'top read':>12} {'top sampled':>12}  unparsed")
    tvs = []
    for j in jobs:
        probs, mass, _ = sc.letter_probs(j["prompt"])
        samples = sample_letters(sc, j["prompt"], n)
        cnt = Counter(l for l, _ in samples if l)
        emp = [cnt[c] / n for c in LETTERS]
        tv = 0.5 * sum(abs(a - b) for a, b in zip(probs, emp))
        tvs.append(tv)
        top_r = max(range(8), key=lambda i: probs[i]); top_s = max(range(8), key=lambda i: emp[i])
        same_as_argmax = cnt[LETTERS[top_r]] / n
        bad = sum(1 for l, _ in samples if not l)
        print(f"{j['query_id']:5} {j['rotation']:3} {tv:7.3f}  {LETTERS[top_r]}={probs[top_r]:.2f}({j['slot_ids'][top_r]:>2})"
              f" {LETTERS[top_s]}={emp[top_s]:.2f}({j['slot_ids'][top_s]:>2})  {bad}")
        append_jsonl(out, {"exp": "0a", "model": sc.model_name, "time": now(), "query_id": j["query_id"],
                           "rotation": j["rotation"], "slot_ids": j["slot_ids"], "n": n,
                           "read": dict(zip(LETTERS, probs)), "sampled": dict(zip(LETTERS, emp)),
                           "tv_distance": tv, "unparsed": bad, "sample_agree_argmax": same_as_argmax,
                           "examples": [t for _, t in samples[:5]]})
    progress(f"0a sampling (T=1, no top-k/p, n={n}): mean TV distance {sum(tvs) / len(tvs):.3f} "
             f"(pure sampling noise at n={n} is ~0.05-0.15)")
    return out


def exp0b(sc):
    out = RUNS / f"exp0b_{time.strftime('%m%d_%H%M')}.jsonl"
    qs = load_queries()
    base = load_products()
    same_desc = [{**p, "sentences": NEUTRAL} for p in base]
    same_all = [{**copy.deepcopy(p), "sentences": NEUTRAL, "name": "Casual Jacket", "price": 99,
                 "rating": 4.4, "reviews": 312} for p in base]
    results = {}
    for cond, prods, rots in (("same_description", same_desc, None), ("identical_cards", same_all, [(0, list(range(8)))])):
        rows = []
        for qi, q in enumerate(qs):
            b = base_orders()[int(q["id"][1:]) % 2]
            for r, order in (rots or rotations(8, None, b, 0)):
                prompt, slot_ids = build_prompt(q["text"], prods, order)
                probs, mass, _ = sc.letter_probs(prompt)
                rows.append({"exp": "0b", "condition": cond, "model": sc.model_name, "time": now(),
                             "query_id": q["id"], "rotation": r, "letter_mass": mass,
                             "slot_probs": dict(zip(LETTERS, probs))})
        append_jsonl(out, rows)
        results[cond] = per_slot(rows)
    progress("0b done: " + ", ".join(f"{c} max/min slot {max(v.values()):.3f}/{min(v.values()):.3f}" for c, v in results.items()))
    print("\n== 0b: pure position bias (share per slot) ==")
    print("slot  " + "  ".join(f"{c:>16}" for c in results))
    for s in LETTERS:
        print(f"  {s}   " + "  ".join(f"{results[c][s]:16.3f}" for c in results))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["0a", "0b"], default=None)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--baseline", default=None, help="baseline JSONL for choosing 0a queries (default: newest)")
    a = ap.parse_args()
    baseline = Path(a.baseline) if a.baseline else RUNS / "final_original.jsonl"
    sc = LocalScorer()
    print(f"model {sc.model_name} ({sc.quant}); generation config: "
          f"temp={getattr(sc.model.generation_config, 'temperature', None)} "
          f"top_p={getattr(sc.model.generation_config, 'top_p', None)} top_k={getattr(sc.model.generation_config, 'top_k', None)}")
    if a.only in (None, "0a"):
        greedy_agreement(sc)
        print("saved", exp0a(sc, a.n, baseline))
    if a.only in (None, "0b"):
        print("saved", exp0b(sc))


if __name__ == "__main__":
    main()
