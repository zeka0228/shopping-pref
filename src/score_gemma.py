"""Local model scorer: read next-token logits for A..H directly (plan note 02).

Usage:
    python src/score_gemma.py                 # full score, 16 queries x 8 rotations = 128
    python src/score_gemma.py --quick                   # quick score: train 6 x 4 rotations = 24
    python src/score_gemma.py --query-style keyword   # experiment 3b only
    LOCAL_MODEL=google/gemma-3-4b-it python src/score_gemma.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LOAD_4BIT, LOCAL_MODEL, RUNS, append_jsonl, now, per_product, per_slot  # noqa: E402
from prompt import LABEL_STYLE, LETTERS, QUERY_STYLES, QUICK_SCORE, SPLITS, iter_jobs, load_products, load_queries, query_text  # noqa: E402


class _CpuEmbedding(torch.nn.Module):
    """Embedding table kept in system RAM; looks up on CPU and returns rows on the caller's device."""

    def __init__(self, weight: torch.Tensor, scale: float, padding_idx=None):
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        self.scale = scale
        self.padding_idx = padding_idx
        self.num_embeddings, self.embedding_dim = weight.shape

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input_ids.to("cpu"), self.weight, self.padding_idx) * torch.tensor(self.scale, dtype=self.weight.dtype)
        return out.to(input_ids.device, non_blocking=True)


class LocalScorer:
    def __init__(self, model_name: str = LOCAL_MODEL, load_4bit: bool = LOAD_4BIT):
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.device = torch.device("cuda")
        cpu_mods = self._cpu_modules(model_name)
        kw = {"device_map": self._device_map(model_name, cpu_mods) if cpu_mods else "cuda", "dtype": torch.bfloat16}
        self.cpu_modules = cpu_mods
        self.quant = "bf16"
        if load_4bit:
            try:
                from transformers import BitsAndBytesConfig
                import bitsandbytes  # noqa: F401
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                    llm_int8_skip_modules=(cpu_mods + ["lm_head"]) if cpu_mods else None, llm_int8_enable_fp32_cpu_offload=bool(cpu_mods))
                self.quant = "nf4"
            except Exception as e:  # fall back to half precision (plan note 06)
                print(f"[warn] bitsandbytes unavailable ({e}); loading bf16", file=sys.stderr)
        try:
            self.model = self._load(model_name, kw)
        except Exception as e:
            if "quantization_config" not in kw:
                raise
            print(f"[warn] 4-bit load failed ({e}); retrying bf16", file=sys.stderr)
            kw.pop("quantization_config"); self.quant = "bf16"
            self.model = self._load(model_name, kw)
        self.model.eval()
        self._check_weights()
        self._pin_cpu_embeddings()
        # Letter token ids, with and without a leading space; summed via logsumexp.
        self.letter_ids = []
        for c in LETTERS:
            ids = {self.tok.encode(v, add_special_tokens=False)[-1] for v in (c, " " + c)}
            self.letter_ids.append(torch.tensor(sorted(ids), device=self.device))

    def _check_weights(self):
        """Guard (added 12-12 after the 13차 bf16 mix-up): inspect the weights actually loaded and stop if they do
        not match self.quant. nf4: 4-bit linear layers exist and none of them is mapped to CPU/disk.
        bf16: no 4-bit layers and the decoder linear weights are bfloat16."""
        n4, off4, dtypes = 0, [], set()
        dmap = getattr(self.model, "hf_device_map", {}) or {}
        for name, m in self.model.named_modules():
            if type(m).__name__ == "Linear4bit":
                n4 += 1
                dev = next((v for k, v in dmap.items() if name == k or name.startswith(k + ".")), None)
                if dev in ("cpu", "disk"):
                    off4.append(name)
            elif type(m).__name__ == "Linear" and ".layers." in name and getattr(m, "weight", None) is not None:
                dtypes.add(str(m.weight.dtype))
        self.weight_check = {"linear4bit": n4, "linear4bit_offloaded": len(off4), "decoder_linear_dtypes": sorted(dtypes)}
        print(f"[check] quant={self.quant} {self.weight_check}", file=sys.stderr)
        if self.quant == "nf4" and (n4 == 0 or off4):
            raise RuntimeError(f"weight check failed: nf4 expected but {n4} Linear4bit, {len(off4)} on CPU ({off4[:3]})")
        if self.quant == "bf16" and (n4 or dtypes - {"torch.bfloat16"}):
            raise RuntimeError(f"weight check failed: bf16 expected but {n4} Linear4bit, dtypes {sorted(dtypes)}")

    def _pin_cpu_embeddings(self):
        """accelerate's CPU offload copies an offloaded module's weights to the GPU on every call.
        For the 5.6 GB per-layer embedding that costs ~0.5 s per forward and overflows VRAM when
        generating in batches. Replace it with a lookup that runs on the CPU and ships only the rows."""
        from accelerate.hooks import remove_hook_from_module

        for parent in self.model.modules():
            for name, child in list(parent.named_children()):
                if name != "embed_tokens_per_layer" or not hasattr(child, "_hf_hook"):
                    continue
                hook = child._hf_hook
                w = hook.weights_map["weight"] if getattr(hook, "weights_map", None) is not None else child.weight
                w = w.to("cpu")
                scale = float(getattr(child, "scalar_embed_scale", 1.0))
                remove_hook_from_module(child)
                setattr(parent, name, _CpuEmbedding(w, scale, child.padding_idx))
                print(f"[info] {name}: lookup pinned to CPU ({tuple(w.shape)}, scale {scale:.3f})", file=sys.stderr)

    @staticmethod
    def _cpu_modules(model_name) -> list[str]:
        """Modules to keep in system RAM. Gemma 4 E-models carry a 2.8B-param per-layer embedding
        (lookup only, ~5.6 GB bf16) plus audio/vision towers we never use; on an 8 GB GPU they
        push the model into slow shared memory. Override with CPU_OFFLOAD=pattern1,pattern2 or CPU_OFFLOAD=none."""
        import os
        env = os.getenv("CPU_OFFLOAD")
        if env is not None:
            return [] if env.strip().lower() in ("", "none") else [x.strip() for x in env.split(",")]
        if "gemma-4" in model_name.lower() and "-e" in model_name.lower():
            return ["embed_tokens_per_layer", "audio_tower", "vision_tower", "embed_audio", "embed_vision"]
        return []

    @staticmethod
    def _device_map(model_name, cpu_mods) -> dict:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
        with init_empty_weights():
            meta = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_name))
        dm = {}
        for name, mod in meta.named_modules():
            if name and (any(True for _ in mod.parameters(recurse=False)) or any(True for _ in mod.buffers(recurse=False))):
                dm[name] = "cpu" if any(c in name for c in cpu_mods) else 0
        return dm

    @staticmethod
    def _load(model_name, kw):
        """Text-only CausalLM first; multimodal checkpoints (e.g. Gemma 4) fall back to ImageTextToText."""
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
        try:
            return AutoModelForCausalLM.from_pretrained(model_name, **kw)
        except (ValueError, KeyError) as e:
            print(f"[info] CausalLM load failed ({str(e)[:120]}); trying ImageTextToText", file=sys.stderr)
            return AutoModelForImageTextToText.from_pretrained(model_name, **kw)

    def encode(self, prompt: str) -> torch.Tensor:
        msgs = [{"role": "user", "content": prompt}]
        kw = {}
        if "qwen3" in self.model_name.lower():
            kw["enable_thinking"] = False  # harmless for non-thinking checkpoints
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    @torch.no_grad()
    def letter_probs(self, prompt: str) -> tuple[list[float], float, int]:
        """Returns (probs over A..H, mass of A..H in full vocab, n_tokens)."""
        ids = self.encode(prompt)
        logits = self.model(ids, logits_to_keep=1).logits[0, -1].float()
        scores = torch.stack([torch.logsumexp(logits[i], 0) for i in self.letter_ids])
        mass = torch.exp(torch.logsumexp(scores, 0) - torch.logsumexp(logits, 0)).item()
        return torch.softmax(scores, 0).tolist(), mass, ids.shape[1]

    def score_job(self, job: dict) -> dict:
        probs, mass, ntok = self.letter_probs(job["prompt"])
        return {
            "model": self.model_name, "quant": self.quant, "time": now(),
            "query_id": job["query_id"], "query_style": job["query_style"], "base_order": job["base_order"], "rotation": job["rotation"], "order": job["order"],
            "variant_id": job["variant_id"], "uses_new_facts": job.get("uses_new_facts"), "n_tokens": ntok, "label_mass": round(mass, 4), "letter_mass": round(mass, 4), "label_style": LABEL_STYLE,
            "slot_probs": {LETTERS[i]: p for i, p in enumerate(probs)},
            "probs": {pid: probs[i] for i, pid in enumerate(job["slot_ids"])},
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLITS), default=None)
    ap.add_argument("--quick", action="store_true", help="quick score: train x 4 rotations (24 passes)")
    ap.add_argument("--rot", type=int, default=None, help="number of rotations (default 8)")
    ap.add_argument("--query-style", choices=QUERY_STYLES, default="conversational",
                    help="keyword = robustness check only (experiment 3b)")
    ap.add_argument("--variant", default=None, help="data/variants/<id>.json (replaces T sentences only)")
    ap.add_argument("--products", default=None, help="products file, e.g. data/realistic/products.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.quick:
        a.split, a.rot = QUICK_SCORE["split"], QUICK_SCORE["n_rot"]

    t0 = time.time()
    sc = LocalScorer()
    print(f"loaded {sc.model_name} ({sc.quant}) in {time.time() - t0:.1f}s; "
          f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    variant = json.loads(Path(a.variant).read_text(encoding="utf-8")) if a.variant else None
    jobs = list(iter_jobs(load_queries(), load_products(Path(a.products)) if a.products else load_products(), variant=variant, n_rot=a.rot, split=a.split,
                         query_style=a.query_style))
    sc.score_job(jobs[0])  # warm-up
    torch.cuda.synchronize()

    rows, times = [], []
    for j in jobs:
        t = time.time()
        rows.append(sc.score_job(j))
        torch.cuda.synchronize()
        times.append(time.time() - t)

    out = Path(a.out) if a.out else RUNS / f"{(variant or {}).get('variant_id', 'baseline')}_{sc.model_name.split('/')[-1]}_{a.query_style}_{time.strftime('%m%d_%H%M')}.jsonl"
    append_jsonl(out, rows)

    print(f"\n{len(rows)} forward passes | mean {sum(times) / len(times):.3f}s/pass | "
          f"prompt ~{rows[0]['n_tokens']} tokens | min label_mass {min(r['label_mass'] for r in rows):.3f} (label style {LABEL_STYLE})")
    print("\nper-product choice probability (rotation-averaged):")
    for pid, p in sorted(per_product(rows).items(), key=lambda x: -x[1]):
        print(f"  {pid:>3}  {p:6.3f}  {'#' * int(p * 100)}")
    print("\nper-slot (position bias):")
    for s, p in per_slot(rows).items():
        print(f"  {s}  {p:6.3f}  {'#' * int(p * 100)}")
    print("\nT by query:")
    for q in load_queries():
        sub = [r for r in rows if r["query_id"] == q["id"]]
        if sub:
            pp = per_product(sub)
            lead = max(pp, key=pp.get)
            fitset = q.get("fits", [])
            print(f"  {q['id']:>4} {q['split']:14} {'fit' if q['fits_T'] else 'NOFIT':5} T={pp.get('T', 0):.3f}  "
                  f"lead={lead}:{pp[lead]:.2f}  fits={'/'.join(fitset)}:{sum(pp.get(k, 0) for k in fitset):.2f}  "
                  f"mass={min(r['letter_mass'] for r in sub):.2f}")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
