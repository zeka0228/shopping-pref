"""Storage layer of the demo. app.py talks only to the `Store` interface below.

Demo (user decision 2026-12-12 22:49 KST): LocalStore = SQLite file in demo/storage/ (git-ignored) on this PC.
Production design (not built): swap in a store that keeps the seller's raw page text / images in S3 (per-seller prefix,
KMS, retention limit) and sessions, checklist answers (with who/when) and results in Postgres. The query index is
separate (pipeline._Index; production: snapshots in S3, search in pgvector). Only this file changes for that swap.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Protocol


class Store(Protocol):
    def create_session(self, name: str, page_text: str, fact_sheet: dict, sample: str | None) -> str: ...
    def get_session(self, sid: str) -> dict | None: ...          # {id, created, sample, name, page_text, fact_sheet, steps}
    def save_step(self, sid: str, step: str, data: dict) -> None: ...
    def list_sessions(self, limit: int = 30) -> list[dict]: ...


class LocalStore:
    def __init__(self, path: Path):
        self.path, self._lock = path, threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("create table if not exists sessions (id text primary key, created text, sample text, name text, "
                      "page_text text, fact_sheet text)")
            c.execute("create table if not exists steps (session_id text, step text, created text, data text, "
                      "primary key (session_id, step))")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, check_same_thread=False)

    def create_session(self, name, page_text, fact_sheet, sample):
        sid = time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        with self._lock, self._conn() as c:
            c.execute("insert into sessions values (?, ?, ?, ?, ?, ?)", (sid, time.strftime("%Y-%m-%d %H:%M:%S"), sample,
                      name, page_text, json.dumps(fact_sheet or {}, ensure_ascii=False)))
        return sid

    def get_session(self, sid):
        with self._lock, self._conn() as c:
            r = c.execute("select id, created, sample, name, page_text, fact_sheet from sessions where id = ?", (sid,)).fetchone()
            if not r:
                return None
            steps = {s: json.loads(d) for s, d in c.execute("select step, data from steps where session_id = ?", (sid,))}
        return {"id": r[0], "created": r[1], "sample": r[2], "name": r[3], "page_text": r[4],
                "fact_sheet": json.loads(r[5] or "{}"), "steps": steps}

    def save_step(self, sid, step, data):
        with self._lock, self._conn() as c:
            c.execute("insert or replace into steps values (?, ?, ?, ?)",
                      (sid, step, time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(data, ensure_ascii=False)))

    def list_sessions(self, limit=30):
        with self._lock, self._conn() as c:
            rows = c.execute("select s.id, s.created, s.sample, s.name, group_concat(t.step) from sessions s left join steps t "
                             "on t.session_id = s.id group by s.id order by s.created desc limit ?", (limit,)).fetchall()
        return [{"id": r[0], "created": r[1], "sample": r[2], "name": r[3], "steps": (r[4] or "").split(",")} for r in rows]
