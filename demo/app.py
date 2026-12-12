"""Missing-fact diagnosis demo server.

    python demo/app.py                 # http://localhost:8800  (keys from .env, RAG index on CPU, no GPU)
    DEMO_MOCK=1 python demo/app.py     # canned outputs, no keys / index needed (screen test)

Storage (user decision 2026-12-12 22:49 KST): everything stays on this PC in demo/storage/demo.db
(git-ignored SQLite: sessions and every step's JSON), behind the Store interface in store.py. Nothing is uploaded anywhere except the model calls.
"""
from __future__ import annotations

import json
import re
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract as X  # noqa: E402
import pipeline as P  # noqa: E402
from store import LocalStore  # noqa: E402

DEMO = Path(__file__).resolve().parent
STORE = LocalStore(DEMO / "storage/demo.db")  # demo: SQLite on this PC; see store.py for the production swap
SAMPLES = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (DEMO / "samples").glob("*.json") if not p.stem.endswith("_shelf")}
# demo-only preset shelves, keyed by the source file name they belong to
SHELVES = {"corrie_spec_sheet.pdf": json.loads((DEMO / "samples/corrie_shelf.json").read_text(encoding="utf-8"))}
STEPS = ("questions", "diagnose", "answers", "generate", "measure")
_progress: dict[str, dict] = {}
PRE = DEMO / "storage/precomputed"  # user decision 2026-12-13 02:48: show pre-measured simulation numbers in the talk
PIN_DELAY = float(os.environ.get("DEMO_PIN_DELAY", "2"))  # user 04:30: stored answers of the demo cases appear after ~2 s

# progress stages shown on screen while a step runs (user 04:31); the live path reports where it really is
STAGES = {
    "questions": ["실제 손님 질의 색인에서 비슷한 질의 찾기", "질의를 손님이 묻는 속성으로 묶기"],
    "diagnose": ["페이지 진단·판매자 확인 질문 만들기", "놓칠 위험 계산 (동시에 진행)"],
    "generate": ["답한 사실로 문장 만들기", "사실 검사 (사실표 밖의 말이 있는지)", "개선 후 놓칠 위험 계산"],
}
_stage: dict[str, dict] = {}


def set_stage(sid: str, step: str, i, done: list[int] | None = None):
    """i: the running stage, or a list of stages running at the same time."""
    st = _stage.setdefault(sid, {})
    if st.get("step") != step:
        st.clear(); st.update(step=step, labels=STAGES[step], done=[])
    st["at"] = i if isinstance(i, list) else [i]
    if done is not None:
        st["done"] = sorted(set(st["done"]) | set(done))


def pinned_step(s: dict, step: str) -> dict | None:
    """Stored answer of a demo case for this step (questions / diagnose / generate), or None for any other input."""
    f = PRE / f"{case_key(s)}.steps.json"
    if s["sample"] or not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8")).get(step)


def replay(sid: str, step: str, r: dict) -> dict:
    n = len(STAGES[step])
    if step == "diagnose":  # live path runs both at once
        set_stage(sid, step, [0, 1]); time.sleep(PIN_DELAY / 2)
        set_stage(sid, step, 1, [0]); time.sleep(PIN_DELAY / 2)
    else:
        for i in range(n):  # walk the same stages as the live path, ~PIN_DELAY in total
            set_stage(sid, step, i, list(range(i)))
            time.sleep(PIN_DELAY / n)
    set_stage(sid, step, n, list(range(n)))
    return {**r, "pinned_steps": True}


def case_key(s: dict) -> str:
    if s["sample"]:
        return s["sample"]
    src = (s["steps"].get("source") or {}).get("source", "") or s["name"]
    return re.sub(r"[^\w.-]+", "_", src.split("?")[0].rstrip("/").rsplit("/", 1)[-1] or src)[-80:]

app = FastAPI(title="빠진 사실 진단 데모")


def load(sid: str) -> dict:
    s = STORE.get_session(sid)
    if not s:
        raise HTTPException(404, "session not found")
    return s


def save_step(sid: str, step: str, data: dict):
    STORE.save_step(sid, step, data)


def need(s: dict, step: str) -> dict:
    if step not in s["steps"]:
        raise HTTPException(409, f"run '{step}' first")
    return s["steps"][step]


class NewSession(BaseModel):
    name: str
    page_text: str
    fact_sheet: dict | None = None
    sample: str | None = None
    source: dict | None = None


class ExtractReq(BaseModel):
    url: str | None = None
    pdf_b64: str | None = None
    pdf_name: str | None = None


class Answers(BaseModel):
    answers: list[dict]


@app.get("/api/status")
def status():
    return {"mock": P.MOCK, "index": P.INDEX.kind, "index_ready": P.INDEX.ready, "index_note": P.INDEX.err,
            "models": P.MEASURE_MODELS, "measure_queries": P.MEASURE_N, "k": P.K, "samples": list(SAMPLES)}


@app.get("/api/samples/{name}")
def sample(name: str):
    if name not in SAMPLES:
        raise HTTPException(404)
    s = SAMPLES[name]
    return {k: s[k] for k in ("id", "name", "category", "page_text", "fact_sheet", "note")}


@app.get("/api/evidence")
def evidence():
    return P.evidence()


@app.get("/api/sessions")
def sessions():
    return STORE.list_sessions()


@app.post("/api/sessions")
def new_session(body: NewSession):
    if not body.page_text.strip():
        raise HTTPException(400, "page text is empty")
    sid = STORE.create_session(body.name.strip(), body.page_text.strip(), body.fact_sheet or {},
                               body.sample if body.sample in SAMPLES else None)
    if body.source:
        STORE.save_step(sid, "source", body.source)
    return load(sid)


@app.post("/api/extract")
def run_extract(body: ExtractReq):
    if not (body.url or body.pdf_b64):
        raise HTTPException(400, "url or pdf")
    try:
        r = X.run(body.url.strip() if body.url else None, body.pdf_b64, body.pdf_name or "upload.pdf", P.MOCK)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"{type(e).__name__}: {str(e)[:300]}") from e
    P.log_cost("extract", r.pop("_usage"))
    return r


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    s = load(sid)
    s["progress"] = _progress.get(sid)
    return s


def _product(s: dict) -> dict:
    return {"name": s["name"], "page_text": s["page_text"], "fact_sheet": s["fact_sheet"]}


def _guard(fn, *a):
    try:
        return fn(*a)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001  shown on screen, logged by the caller
        raise HTTPException(502, f"{type(e).__name__}: {str(e)[:300]}") from e


@app.post("/api/sessions/{sid}/questions")
def run_questions(sid: str):
    s = load(sid)
    pre = pinned_step(s, "questions")
    if pre:
        r = replay(sid, "questions", pre)
    else:
        r = _guard(P.questions, _product(s), lambda i: set_stage(sid, "questions", i, list(range(i))))
        set_stage(sid, "questions", 2, [0, 1])
    save_step(sid, "questions", r)
    return r


@app.post("/api/sessions/{sid}/diagnose")
def run_diagnose(sid: str):
    s = load(sid)
    pre = pinned_step(s, "diagnose")
    if pre:
        r = replay(sid, "diagnose", pre)
    else:
        qs = need(s, "questions")
        set_stage(sid, "diagnose", [0, 1])
        # user 04:31: the risk call does not depend on the diagnosis, so both run at the same time (same results, less wait)
        with ThreadPoolExecutor(2) as ex:
            fd = ex.submit(_guard, P.diagnose, _product(s), qs)
            fr = ex.submit(_guard, P.risk, s["page_text"], qs)  # before: shopper questions the page cannot answer
            r = fd.result()
            set_stage(sid, "diagnose", 1, [0])
            r["risk"] = fr.result()
        set_stage(sid, "diagnose", 2, [0, 1])
    save_step(sid, "diagnose", r)
    return r


@app.post("/api/sessions/{sid}/auto_answer")
def run_auto(sid: str):
    s = load(sid)
    if not s["sample"]:
        raise HTTPException(400, "auto answer is only for the sample product")
    chk = need(s, "diagnose")["seller_checklist"]
    return {"answers": _guard(P.auto_answer, chk, SAMPLES[s["sample"]]["seller_knowledge"])}


@app.post("/api/sessions/{sid}/generate")
def run_generate(sid: str, body: Answers):
    s = load(sid)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    answers = [{**a, "answered_at": stamp} for a in body.answers]
    save_step(sid, "answers", {"answers": answers})
    pre = pinned_step(s, "generate")
    if pre:
        r = replay(sid, "generate", pre)
    else:
        r = _guard(P.generate, _product(s), need(s, "questions"), answers, lambda i: set_stage(sid, "generate", i, list(range(i))))
        set_stage(sid, "generate", 2, [0, 1])  # risk after needs the new page, so it cannot run alongside
        r["risk_after"] = _guard(P.risk, r["page_after"], need(s, "questions"))
        set_stage(sid, "generate", 3, [0, 1, 2])
    save_step(sid, "generate", r)
    return r


@app.post("/api/sessions/{sid}/pin")
def pin(sid: str):
    """Store this session's simulation as the pre-measured result for its case (shown instantly in the talk)."""
    s = load(sid)
    m = need(s, "measure")
    PRE.mkdir(parents=True, exist_ok=True)
    key = case_key(s)
    (PRE / f"{key}.json").write_text(json.dumps({**m, "pinned_from_session": sid, "page_after": s["steps"]["generate"]["page_after"]},
                                                ensure_ascii=False), encoding="utf-8")
    return {"pinned": key}


@app.post("/api/sessions/{sid}/pin_steps")
def pin_steps(sid: str):
    """Store this session's questions / diagnose / answers / generate as the stored answers of its demo case."""
    s = load(sid)
    if s["sample"]:
        raise HTTPException(400, "only for the demo cases (PDF / link)")
    st = {k: need(s, k) for k in ("questions", "diagnose", "generate")}
    st.update(answers=s["steps"].get("answers"), pinned_from_session=sid, pinned_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    PRE.mkdir(parents=True, exist_ok=True)
    key = case_key(s)
    (PRE / f"{key}.steps.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    return {"pinned": key}


@app.get("/api/sessions/{sid}/stage")
def get_stage(sid: str):
    return _stage.get(sid) or {}


@app.post("/api/sessions/{sid}/measure")
def run_measure(sid: str, fresh: bool = False):
    s = load(sid)
    g = need(s, "generate")
    pre = PRE / f"{case_key(s)}.json"
    if pre.exists() and not fresh:  # pre-measured numbers: no model calls during the talk
        m = json.loads(pre.read_text(encoding="utf-8"))
        save_step(sid, "measure", {**m, "precomputed": True,
                                   "same_page_after": m.get("page_after") == g["page_after"]})
        _progress[sid] = {"state": "done", "done": {}, "total": None, "error": None}
        return {"started": False, "precomputed": True}
    qs = need(s, "questions")
    shelf = None
    if s["sample"] != "T":  # demo-only shelf: preset for a known sample document, else generated once and stored
        src = (s["steps"].get("source") or {}).get("source", "")
        preset = next((p for k, p in SHELVES.items() if src.endswith(k)), None)
        shelf = s["steps"].get("shelf") or preset or _guard(P.build_shelf, s["name"], g["fact_sheet"], qs)
        save_step(sid, "shelf", shelf)
    if (_progress.get(sid) or {}).get("state") == "running":
        return {"started": False, "progress": _progress[sid]}
    _progress[sid] = {"state": "running", "done": {}, "total": None, "error": None}

    def cb(model, n, total):
        _progress[sid]["done"][model] = n
        _progress[sid]["total"] = total

    def work():
        try:
            r = P.measure(g["page_before"], g["page_after"], cb, name=s["name"], qs=qs, sample=s["sample"] == "T", shelf=shelf)
            save_step(sid, "measure", r)
            _progress[sid]["state"] = "done"
        except Exception as e:  # noqa: BLE001
            _progress[sid].update(state="error", error=f"{type(e).__name__}: {str(e)[:300]}")

    threading.Thread(target=work, daemon=True).start()
    return {"started": True, "progress": _progress[sid]}


app.mount("/static", StaticFiles(directory=DEMO / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(DEMO / "static/index.html")


if __name__ == "__main__":
    import uvicorn
    threading.Thread(target=P.INDEX.load, daemon=True).start()  # load the query encoder in the background (CPU)
    uvicorn.run(app, host=os.getenv("DEMO_HOST", "127.0.0.1"), port=int(os.getenv("DEMO_PORT", "8800")))
