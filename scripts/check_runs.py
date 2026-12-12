"""Automatic run checks: register finished result files in MLflow, then flag anomalies.

    python scripts/check_runs.py            # backfill + check, prints findings, appends runs/checks.log
Each finding is also set as an MLflow tag `check` on the run (ok / warn: ... ).
Shown in the experiments window (scripts/watch.ps1).
"""
from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mlflow  # noqa: E402
from tracking import TRACKING_URI, backfill  # noqa: E402

LOG = ROOT / "runs" / "checks.log"
SUCCESS_LIFT, SUCCESS_SAME_DIR = 0.05, 5


def check_run(exp: str, r) -> list[tuple[str, str]]:
    m, t, p = r.data.metrics, r.data.tags, r.data.params
    out = []
    if t.get("status") == "superseded":
        return out  # old data, never compared with current runs
    lm = m.get("label_mass_min")
    if lm is not None and lm < 0.9:
        out.append(("경고", f"label_mass 최소 {lm:.3f} < 0.9 (모델이 글자로 답하지 않는 칸 있음)"))
    if m.get("unknown_query_frac", 0) > 0:
        out.append(("오류", "현재 질의 목록에 없는 질의 id 포함 (옛 데이터 혼입 의심)"))
    if p.get("products_hash") not in (None, "historical") and exp != "exp3c_realistic":
        cur = (ROOT / "data/products.json")
        import hashlib
        h = hashlib.sha1(cur.read_bytes()).hexdigest()[:10]
        if p["products_hash"] != h:
            out.append(("이슈", f"상품 파일이 바뀐 뒤 잰 실행 아님 (run {p['products_hash']} ≠ 현재 {h})"))
    n = m.get("n_calls")
    if n is not None and exp in ("baseline", "exp2_attribution", "exp3c_realistic") and n != 128:
        out.append(("오류", f"호출 수 {int(n)} ≠ 128 (중단되었거나 일부만 기록)"))
    tr, ho = m.get("lift_train"), m.get("lift_heldout_fit")
    if exp == "exp2_attribution" and p.get("attr_target", t.get("source_file", "")[5:7].rstrip("_")) != "T":
        tr = ho = None  # competitor ablations change T only as a side effect; not a T result
    if tr is not None and ho is not None and tr - ho > 0.15:
        out.append(("이슈", f"과적합 신호: 탐색용 질의 {100*tr:+.1f}pp vs 테스트용 질의 {100*ho:+.1f}pp"))
    if ho is not None and ho >= SUCCESS_LIFT and m.get("lift_p_heldout_fit", 1) < 0.2:
        out.append(("성과", f"테스트용 질의 향상 {100*ho:+.1f}pp (p={m['lift_p_heldout_fit']:.2f}); 6개 중 같은 방향 개수는 보고서에서 확인"))
    if exp == "baseline" and r.data.tags.get("mlflow.runName") == "original":
        for s in ("train", "heldout_fit"):
            v = m.get(f"T_share_{s}")
            if v is not None and not 0.05 <= v <= 0.5:
                out.append(("경고", f"기준선 T {s} 평균 {v:.3f}가 5~50% 밖"))
    return out


def main():
    added = backfill()
    mlflow.set_tracking_uri(TRACKING_URI)
    client = mlflow.MlflowClient()
    lines = []
    for e in mlflow.search_experiments():
        for r in mlflow.search_runs([e.experiment_id], output_format="list"):
            found = check_run(e.name, r)
            new = "ok" if not found else "; ".join(f"{k}: {v}" for k, v in found)[:4900]
            if r.data.tags.get("check") == new:
                continue  # unchanged finding: not logged again
            client.set_tag(r.info.run_id, "check", new)
            for k, v in found:
                lines.append(f"[{k}] {e.name}/{r.data.tags.get('mlflow.runName')}: {v}")
    stamp = f"{datetime.datetime.now():%H:%M:%S}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{stamp}  check: {added} new runs, {len(lines)} findings\n")
        for ln in lines:
            f.write(f"{stamp}  {ln}\n")
    print(f"{added} new runs registered; {len(lines)} findings")
    for ln in lines:
        print(" ", ln)


if __name__ == "__main__":
    main()
