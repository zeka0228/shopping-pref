"""Nano scorer server (plan note 02).

FastAPI hands out jobs; nano_page.html (opened in Chrome on localhost) runs each one
through the Prompt API (LanguageModel) and POSTs the result back.

Run:
    python src/nano_server.py --reps 1            # baseline: 16 queries x 8 rotations = 128 calls
    python src/nano_server.py --variant data/variants/g3_c5.json --reps 3
Then open http://localhost:8765/ in Chrome and press Start.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS, append_jsonl, now, per_product, per_slot  # noqa: E402
from prompt import iter_jobs, load_products, load_queries  # noqa: E402

app = FastAPI()
STATE: dict = {"jobs": [], "next": 0, "done": {}, "out": None, "lock": threading.Lock(), "model_info": None}


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("nano_page.html"))


@app.get("/job")
def get_job():
    with STATE["lock"]:
        # hand out the next job not yet completed (re-issues unfinished ones after a page reload)
        n = len(STATE["jobs"])
        for _ in range(n):
            i = STATE["next"] % n
            STATE["next"] += 1
            if i not in STATE["done"]:
                j = STATE["jobs"][i]
                return {"job_id": i, "prompt": j["prompt"], "remaining": n - len(STATE["done"])}
    return {"job_id": None, "remaining": 0}


@app.post("/result")
def post_result(r: dict):
    i = r["job_id"]
    j = STATE["jobs"][i]
    letter = (r.get("letter") or "").strip().upper()[:1]
    idx = "ABCDEFGH".find(letter) if letter else -1
    row = {
        "model": "chrome-gemini-nano", "model_info": STATE["model_info"] or r.get("model_info"),
        "time": now(), "query_id": j["query_id"], "query_style": j["query_style"], "base_order": j["base_order"], "rotation": j["rotation"], "rep": j["rep"],
        "order": j["order"], "variant_id": j["variant_id"], "raw": r.get("raw"),
        "letter": letter if idx >= 0 else None,
        "choice_id": j["slot_ids"][idx] if idx >= 0 else None,
        "latency_s": r.get("latency_s"), "error": r.get("error"),
    }
    with STATE["lock"]:
        if i in STATE["done"]:
            return {"ok": True, "dup": True}
        STATE["done"][i] = row
    append_jsonl(STATE["out"], row)
    return {"ok": True}


@app.post("/model_info")
def model_info(info: dict):
    STATE["model_info"] = info
    return {"ok": True}


@app.get("/status")
def status():
    rows = list(STATE["done"].values())
    return JSONResponse({
        "total": len(STATE["jobs"]), "done": len(rows),
        "failed": sum(1 for r in rows if not r["choice_id"]),
        "per_product": per_product(rows), "per_slot": per_slot(rows), "out": str(STATE["out"]),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None, help="JSON file with T's replacement sentences")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    variant = json.loads(Path(a.variant).read_text(encoding="utf-8")) if a.variant else None
    jobs = []
    for rep in range(a.reps):
        for j in iter_jobs(load_queries(), load_products(), variant=variant):
            jobs.append({**j, "rep": rep})
    STATE["jobs"] = jobs
    vid = (variant or {}).get("variant_id", "original")
    STATE["out"] = RUNS / f"nano_{vid}_{time.strftime('%m%d_%H%M')}.jsonl"
    print(f"{len(jobs)} jobs -> {STATE['out']}\nopen http://localhost:{a.port}/ in Chrome")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
