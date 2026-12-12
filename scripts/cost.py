"""Cumulative API cost (estimate): manual entries in runs/cost_extra.jsonl + every search run's usage
(data/variants/search/*/state.json). Writes runs/cost_total.json; prints one line for the watcher.
Report rule: tell the owner each time the total crosses a $10 step (10, 20, 30 ...)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
extra = [json.loads(l) for l in (ROOT / "runs/cost_extra.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
runs = {}
for st in sorted((ROOT / "data/variants/search").glob("*/state.json")):
    runs[st.parent.name] = json.loads(st.read_text(encoding="utf-8"))["usage"]["cost_usd"]
total = sum(e["usd"] for e in extra) + sum(runs.values())
out = {"total_usd": round(total, 4), "search_runs": runs, "other": round(sum(e["usd"] for e in extra), 4),
       "next_report_at": (int(total // 10) + 1) * 10}
(ROOT / "runs/cost_total.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"API cost (est.) ${total:.2f} | next report at ${out['next_report_at']}")
