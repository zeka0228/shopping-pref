"""Compare a Nano run (one sampled letter per call) with Gemma's read-off probabilities.

Gemma's probabilities are turned into the share Gemma *would* give under Nano's own sampling
settings (temperature t, top-k k): p_i^(1/t) over the k most likely letters, renormalised.

    python src/compare_nano.py runs/nano_original_*.jsonl [--gemma runs/final_original.jsonl]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, read_jsonl, wilson  # noqa: E402
from prompt import load_queries  # noqa: E402


def sampled_share(probs: dict, target: str, k: int | None, t: float) -> float:
    items = sorted(probs.items(), key=lambda x: -x[1])[: (k or len(probs))]
    w = {pid: math.exp(math.log(max(p, 1e-12)) / max(t, 1e-6)) for pid, p in items}
    z = sum(w.values())
    return w.get(target, 0.0) / z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nano")
    ap.add_argument("--gemma", default=str(RUNS / "final_original.jsonl"))
    a = ap.parse_args()
    nano = read_jsonl(Path(sorted(glob.glob(a.nano))[-1]))
    gem = read_jsonl(Path(a.gemma))
    info = next((r["model_info"] for r in nano if r.get("model_info")), {}) or {}
    sess = info.get("session", info)
    prm = info.get("params") or {}
    k = sess.get("topK") or prm.get("defaultTopK")
    t = sess.get("temperature") or prm.get("defaultTemperature") or 1.0
    print("Nano model info:", json.dumps(info)[:400])
    print(f"sampling used for the Gemma conversion: top_k={k}, temperature={t}")
    n = len(nano)
    bad = sum(1 for r in nano if r.get("choice_id") is None)
    err = sum(1 for r in nano if r.get("error"))
    print(f"calls {n}, empty/malformed {bad} ({100 * bad / n:.1f}%), errors {err}")
    splits = {q["id"]: q["split"] for q in load_queries()}
    gcell = {(r["query_id"], r["base_order"], r["rotation"]): r for r in gem}
    out = {}
    for s in ("train", "heldout_fit", "heldout_misfit"):
        rows = [r for r in nano if splits.get(r["query_id"]) == s]
        hits = sum(r.get("choice_id") == "T" for r in rows)
        g_raw = [gcell[(r["query_id"], r["base_order"], r["rotation"])]["probs"]["T"] for r in rows]
        g_smp = [sampled_share(gcell[(r["query_id"], r["base_order"], r["rotation"])]["probs"], "T", k, t) for r in rows]
        lo, hi = wilson(hits, len(rows))
        out[s] = dict(n=len(rows), nano=hits / len(rows), ci=(lo, hi), gemma=sum(g_raw) / len(g_raw),
                      gemma_as_nano=sum(g_smp) / len(g_smp))
        print(f"{s:15} n={len(rows):3}  Nano T {hits / len(rows):.3f} [{lo:.2f},{hi:.2f}]  "
              f"Gemma {out[s]['gemma']:.3f}  Gemma under Nano sampling {out[s]['gemma_as_nano']:.3f}")
    byq = {}
    for r in nano:
        byq.setdefault(r["query_id"], []).append(r.get("choice_id"))
    print("\nper query (Nano picks):")
    for q in sorted(byq):
        c = {}
        for x in byq[q]:
            c[x] = c.get(x, 0) + 1
        print(" ", q, " ".join(f"{kk}:{v}" for kk, v in sorted(c.items(), key=lambda x: -x[1])))
    return out


if __name__ == "__main__":
    main()
