"""Experiment 14: Korean WildChat-1M user turns with clothing purchase intent (plan note 11).

Reads Korean conversations through the Hugging Face datasets-server filter API (no download of the shards),
keeps first user turns that mention clothing and a buying/recommendation intent, removes obvious personal data
and duplicates. Raw text stays in data/external/wildchat/ (git-ignored); only hashes and counts are committed.

    python scripts/wildchat_ko.py
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/external/wildchat"
API = "https://datasets-server.huggingface.co/filter"
CLOTHES = re.compile(r"옷|코디|자켓|재킷|점퍼|패딩|코트|셔츠|니트|바지|청바지|슬랙스|원피스|치마|스커트|후드|맨투맨|가디건|블레이저|정장|트렌치|신발|운동화|스니커즈|패션")
INTENT = re.compile(r"추천|사려|살까|사고 싶|구매|고르|골라|뭐 입|무엇을 입|입을까|어울리")
PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"), (re.compile(r"01[0-9][- ]?\d{3,4}[- ]?\d{4}"), "<phone>"),
       (re.compile(r"https?://\S+"), "<url>")]


def page(offset: int, length: int = 100) -> dict:
    q = urllib.parse.urlencode({"dataset": "allenai/WildChat-1M", "config": "default", "split": "train",
                                "where": "\"language\"='Korean'", "offset": offset, "length": length})
    for i in range(4):
        try:
            return json.loads(urllib.request.urlopen(f"{API}?{q}", timeout=60).read())
        except Exception:  # noqa: BLE001
            time.sleep(2 ** i)
    raise RuntimeError(f"datasets-server failed at offset {offset}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    first = page(0, 1)
    total = first["num_rows_total"]
    seen, keep, scanned = set(), [], 0
    for off in range(0, total, 100):
        for row in page(off)["rows"]:
            r = row["row"]
            scanned += 1
            turns = [t for t in r["conversation"] if t["role"] == "user"]
            if not turns:
                continue
            text = turns[0]["content"].strip()
            if len(text) > 400 or not CLOTHES.search(text) or not INTENT.search(text):
                continue
            for pat, rep in PII:
                text = pat.sub(rep, text)
            key = re.sub(r"\s+", " ", text)[:80]
            if key in seen:
                continue
            seen.add(key)
            keep.append({"conversation_hash": r["conversation_hash"], "text": text, "language": "ko",
                         "source": "allenai/WildChat-1M (ODC-BY)"})
    (OUT / "wildchat_ko_clothing.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in keep),
                                                     encoding="utf-8")
    summary = {"korean_conversations": total, "scanned": scanned, "clothing_purchase_first_turns": len(keep),
               "filter": {"clothes": CLOTHES.pattern, "intent": INTENT.pattern, "max_chars": 400},
               "hashes": [k["conversation_hash"] for k in keep]}
    (ROOT / "data/wildchat_ko_ids.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "hashes"})


if __name__ == "__main__":
    main()
