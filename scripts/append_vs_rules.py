"""Post-hoc (not pre-registered): 'facts only' (13/19차 control_facts_only: 2 sentences appended, +18 words) vs rules v0.3 page (23차 rules_only),
paired on the same cells per model. Gemma: judge_fit 85 x 8 (+ misfit 12). Cloud and Qwen: 40 judge_fit x 4 rotations
(seed 1213) + 12 misfit. Writes data/append_vs_rules.json and figures/6_append_vs_rules.png."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import RUNS, read_jsonl, sign_flip_p  # noqa: E402
from judge_v3 import judge_queries  # noqa: E402

qs = judge_queries()
FIT = {q["id"] for q in qs if q["split"] == "judge_fit"}
MIS = {q["id"] for q in qs if q["split"] == "judge_misfit"}


def per_cell(rows, cond=None):
    out = {}
    for r in rows:
        if cond and r.get("cond") != cond:
            continue
        if cond and r.get("part") not in ("b_fit", "b_misfit"):
            continue
        v = r["probs"]["T"] if "probs" in r else float(r.get("choice_id") == "T")
        out[(r["query_id"], r.get("base_order", 0), r["rotation"])] = v
    return out


def comp(a, b, ids):
    keys = sorted(set(a) & set(b))
    perq = {}
    for k in keys:
        if k[0] in ids:
            perq.setdefault(k[0], []).append(a[k] - b[k])
    x = [sum(v) / len(v) for v in perq.values()]
    rnd = random.Random(1213)
    ms = sorted(sum(rnd.choice(x) for _ in x) / len(x) for _ in range(10000))
    return {"queries": len(x), "cells": sum(len(v) for v in perq.values()), "pp": round(100 * sum(x) / len(x), 1),
            "ci95": [round(100 * ms[250], 1), round(100 * ms[9750], 1)], "p": round(sign_flip_p(x), 4)}


def base_lift(c, o, ids):
    return comp(c, o, ids)["pp"]


res = {}
o = per_cell(read_jsonl(RUNS / "v3_pool_original.jsonl"))
fo = per_cell(read_jsonl(RUNS / "judge_v3_control_facts_only.jsonl"))
ru = per_cell(read_jsonl(RUNS / "rag_t_judge_rules_only.jsonl"))
res["Gemma 4 E4B"] = {k: {"all_facts": base_lift(fo, o, ids), "rules_v03": base_lift(ru, o, ids), "rules_minus_all": comp(ru, fo, ids)}
                      for k, ids in (("fit", FIT), ("misfit", MIS))}
for name, f in (("Claude Haiku 5.5", "haiku"), ("Gemini 3.5 Flash-Lite", "gemini"), ("GPT-6 luna", "openai")):
    rows = read_jsonl(RUNS / f"cloud_check_{f}.jsonl")
    o, fo, ru = (per_cell(rows, c) for c in ("original", "control_facts_only", "rag_t_rules_only"))
    res[name] = {k: {"all_facts": base_lift(fo, o, ids), "rules_v03": base_lift(ru, o, ids), "rules_minus_all": comp(ru, fo, ids)}
                 for k, ids in (("fit", FIT), ("misfit", MIS))}
o = per_cell(read_jsonl(RUNS / "rag_t_qwen_original.jsonl"))
fo = per_cell(read_jsonl(RUNS / "rag_t_qwen_facts_only.jsonl"))  # re-scored 00:45 on the 23차 cells
ru = per_cell(read_jsonl(RUNS / "rag_t_qwen_rules_only.jsonl"))
res["Qwen3-4B"] = {k: {"all_facts": base_lift(fo, o, ids), "rules_v03": base_lift(ru, o, ids), "rules_minus_all": comp(ru, fo, ids)}
                   for k, ids in (("fit", FIT), ("misfit", MIS))}
(ROOT / "data/append_vs_rules.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
for m, r in res.items():
    print(m, r["fit"], "| misfit", r["misfit"]["all_facts"], r["misfit"]["rules_v03"])

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
ms = list(res)
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
xs = range(len(ms))
w = 0.38
a = [res[m]["fit"]["all_facts"] for m in ms]
b = [res[m]["fit"]["rules_v03"] for m in ms]
ax.bar([x - w / 2 for x in xs], a, w, color="#b5b5b5", label="사실만 추가: 끝에 2문장 (13·19차 대조군, +18단어)")
ax.bar([x + w / 2 for x in xs], b, w, color="#257de0", label="규칙 v0.3: 묻는 사실을 한 문장씩 (23차, +54단어)")
for x, m, v in zip(xs, ms, b):
    d = res[m]["fit"]["rules_minus_all"]
    ax.text(x + w / 2, v + 1, f"{v:+.1f}", ha="center", fontsize=8)
    ax.text(x - w / 2, a[x] + (1 if a[x] >= 0 else -3), f"{a[x]:+.1f}", ha="center", fontsize=8, color="#555")
    ax.text(x, -20, f"차이 {d['pp']:+.1f}\n[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]", ha="center", fontsize=7.5)
ax.axhline(0, color="#333", lw=0.8)
ax.set_xticks(list(xs), ms, fontsize=8.5)
ax.set_ylim(-24, 40)
ax.set_ylabel("원본 대비 T 선택률 변화 (%p, 맞는 질의)")
ax.set_title("끝에 덧붙이기 대 규칙판 (같은 사실표, 같은 칸 짝지음, 사후 비교)", fontsize=11)
ax.legend(fontsize=8, frameon=False, loc="upper right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "figures/6_append_vs_rules.png")
