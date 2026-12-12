"""Quantization check: is the 4-bit (bitsandbytes nf4) Gemma a fair stand-in for the original bf16 model?

Loads google/gemma-4-E4B-it in bf16 (no quantization). The per-layer embedding and audio/vision towers stay
in CPU RAM as in the 4-bit setup; decoder layers that do not fit in GPU_GIB of VRAM go to CPU RAM too
(accelerate offload, slow but exact). Scores the same prompts as the 4-bit runs and compares cell by cell.

    python src/quant_check.py score data/variants/original.json data/variants/search/s2/s2_g5_c6.json ...
    python src/quant_check.py compare           # bf16 files vs the 4-bit files with the same variant
Output: runs/bf16_<variant>.jsonl
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["LOAD_4BIT"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import score_gemma  # noqa: E402
from common import RUNS, append_jsonl, paired_lift, per_query_share, progress, read_jsonl, spearman_ci  # noqa: E402
from prompt import iter_jobs, load_products, load_queries  # noqa: E402

GPU_GIB = float(os.getenv("GPU_GIB", "5.5"))
QPATH = Path(os.getenv("QUERIES", "data/queries.json"))


class Bf16Scorer(score_gemma.LocalScorer):
    @staticmethod
    def _device_map(model_name, cpu_mods) -> dict:
        """Leaf-module map as in the nf4 setup (cpu_mods on CPU, rest on GPU), then move whole text decoder
        layers, last first, to CPU until the GPU part (bf16 weights) fits in GPU_GIB."""
        import re
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
        dm = score_gemma.LocalScorer._device_map(model_name, cpu_mods)
        with init_empty_weights():
            meta = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_name))
        size = {n: sum(p.numel() for p in m.parameters(recurse=False)) * 2 for n, m in meta.named_modules()}
        gpu = lambda: sum(size.get(k, 0) for k, v in dm.items() if v == 0) / 2**30
        layer_re = re.compile(r"^(.*language_model.*\.layers\.(\d+))\.")
        layers = sorted({(int(m.group(2)), m.group(1)) for k in dm if (m := layer_re.match(k + "."))}, reverse=True)
        moved = []
        for _, prefix in layers:
            if gpu() <= GPU_GIB:
                break
            for k in dm:
                if k == prefix or k.startswith(prefix + "."):
                    dm[k] = "cpu"
            moved.append(prefix.rsplit(".", 1)[-1])
        print(f"[info] bf16: GPU weights {gpu():.2f} GiB; decoder layers on CPU: {sorted(map(int, moved))}", file=sys.stderr)
        return dm


def score(files):
    sc = Bf16Scorer(load_4bit=False)
    assert sc.quant == "bf16"
    prods, qs = load_products(), load_queries(QPATH)
    for f in files:
        v = json.loads(Path(f).read_text(encoding="utf-8"))
        out = RUNS / f"bf16_{v['variant_id']}.jsonl"
        if out.exists():
            out.unlink()
        t = time.time()
        rows = []
        for j in iter_jobs(qs, prods, variant=v):
            r = sc.score_job(j)
            r["quant"] = "bf16"
            rows.append(r)
            if len(rows) % 16 == 0:
                progress(f"quant check {v['variant_id']}: {len(rows)} passes, {(time.time() - t) / len(rows):.1f}s each")
        append_jsonl(out, rows)
        progress(f"quant check {v['variant_id']}: {len(rows)} passes in {time.time() - t:.0f}s -> {out.name}")


def compare():
    key = lambda r: (r["query_id"], r["base_order"], r["rotation"])
    res = {}
    for f in sorted(RUNS.glob("bf16_*.jsonl")):
        vid = f.stem[5:]
        q4f = RUNS / ("final3_" + vid + ".jsonl")
        if not q4f.exists():
            continue
        b, q = read_jsonl(f), {key(r): r for r in read_jsonl(q4f)}
        pairs = [(r, q[key(r)]) for r in b if key(r) in q]
        d = [abs(x["probs"]["T"] - y["probs"]["T"]) for x, y in pairs]
        top = [max(x["probs"], key=x["probs"].get) == max(y["probs"], key=y["probs"].get) for x, y in pairs]
        pb, pq_ = per_query_share([x for x, _ in pairs]), per_query_share([y for _, y in pairs])
        qs = sorted(pb)
        rho = spearman_ci([pb[k] for k in qs], [pq_[k] for k in qs])
        res[vid] = {"cells": len(pairs), "T_abs_diff_mean": sum(d) / len(d), "T_abs_diff_max": max(d),
                    "top1_agree": sum(top) / len(top), "spearman_query_T": float(rho[0]),
                    "label_mass_min_bf16": min(x["label_mass"] for x, _ in pairs),
                    "T_share_bf16": sum(pb.values()) / len(pb), "T_share_nf4": sum(pq_.values()) / len(pq_),
                    "rows_bf16": [x for x, _ in pairs], "rows_nf4": [y for _, y in pairs]}
    if "original" in res:
        for vid, r in res.items():
            if vid == "original":
                continue
            ob, on = res["original"]["rows_bf16"], res["original"]["rows_nf4"]
            r["lift_bf16"] = paired_lift(r["rows_bf16"], ob)["lift"]
            r["lift_nf4"] = paired_lift(r["rows_nf4"], on)["lift"]
    for vid, r in res.items():
        print(vid, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("rows")})
    return res


if __name__ == "__main__":
    {"score": lambda: score(sys.argv[2:]), "compare": compare}[sys.argv[1]]()
