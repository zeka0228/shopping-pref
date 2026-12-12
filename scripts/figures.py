"""Talk figures (numbers copied from the N차 notes / data reports; see each function's source line).

    python scripts/figures.py   -> figures/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, ORANGE, GRAY, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def finish(ax, fig, name, title, sub, xlabel="선택률 변화 (%p, 원본 대비)"):
    ax.axvline(0, color=AXIS, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    fig.suptitle(title, x=0.02, ha="left", fontsize=14, color=INK, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def label(ax, y, v, txt=None, color=INK):
    ax.text(v + (1 if v >= 0 else -1), y, txt or f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right",
            fontsize=10, color=color)


def missing_answer():
    # 19차 (Haiku, Gemini, GPT, Gemma re-measure), 20차 (Qwen); same 12 fixed pairs x 8 rotations
    m = [("Gemma 4 E4B (로컬)", -60.7, -4.4), ("GPT-6 luna", -52.1, -5.2), ("Gemini 3.5 Flash-Lite", -45.8, -4.2),
         ("Qwen3-4B (로컬)", -33.9, -2.4), ("Claude Haiku 5.5", -32.3, 3.1)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (n, a, u) in enumerate(m):
        y = len(m) - 1 - i
        ax.barh(y + 0.18, a, 0.34, color=BLUE, edgecolor="white", linewidth=2)
        ax.barh(y - 0.18, u, 0.34, color=GRAY, edgecolor="white", linewidth=2)
        label(ax, y + 0.18, a)
        label(ax, y - 0.18, u, color=INK2)
    ax.set_yticks(range(len(m)), [x[0] for x in reversed(m)])
    ax.set_xlim(-75, 15)
    ax.legend(handles=[Patch(color=BLUE, label="질의가 묻는 답 문장 하나 빼기"), Patch(color=GRAY, label="무관한 문장 하나 빼기")],
              loc="lower left", frameon=False, fontsize=9)
    finish(ax, fig, "1_missing_answer_5models", "답 문장 하나가 빠지면 다섯 모델 모두에서 선택이 사라진다",
           "고정 12쌍 × 8회전, 사전 등록. 답 빼기 대 무관 빼기 차이 p ≤ .002 (모든 모델)")


def facts_added():
    # 13차 Gemma (40-query subset, qwen_shelf_report), 19차 cloud, 19차 Qwen; same 40 judge_fit x 4 rotations
    m = [("Claude Haiku 5.5", 20.0), ("Gemma 4 E4B (로컬)", 18.4), ("GPT-6 luna", 16.2),
         ("Gemini 3.5 Flash-Lite", 10.0), ("Qwen3-4B (로컬)", -13.0)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (n, v) in enumerate(m):
        y = len(m) - 1 - i
        ax.barh(y, v, 0.55, color=BLUE if v > 0 else ORANGE, edgecolor="white", linewidth=2)
        label(ax, y, v)
    ax.set_yticks(range(len(m)), [x[0] for x in reversed(m)])
    ax.set_xlim(-20, 28)
    finish(ax, fig, "2_facts_added_5models", "빠진 사실을 평서문으로 더하면 다섯 중 넷에서 오른다",
           "판정 세트 맞는 질의 40개 × 4회전. Qwen만 반대 방향(원인 진단은 20차, 추가 검증 필요)")


def styles():
    # 13차, Gemma nf4, 85 judge_fit queries, Holm-corrected p
    m = [("S1 스펙 나열", 0.0, ".99"), ("S2 일상 어휘로 풀어 쓰기", -14.8, ".0001 미만"),
         ("S3 상황 서술", -4.0, ".002"), ("S4 혜택 2인칭", -5.7, ".0001 미만"), ("S5 단문", 2.5, ".018"),
         ("(비교) 사실만 추가", 17.8, ".0001 미만")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (n, v, p) in enumerate(m):
        y = len(m) - 1 - i
        ax.barh(y, v, 0.55, color=GRAY if n.startswith("(비교)") else (ORANGE if v < 0 else BLUE),
                edgecolor="white", linewidth=2)
        ax.text(max(v, 0) + 1, y, f"{v:+.1f}  (p {p})", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(m)), [x[0] for x in reversed(m)])
    ax.set_xlim(-24, 30)
    finish(ax, fig, "3_styles", "같은 사실을 문체만 바꾸면 오르지 않고, 쉬운 말로 풀면 떨어진다",
           "13차, Gemma 4비트, 맞는 질의 85개 × 8회전, Holm 보정 p (사실만 추가는 비교용)")


def search_rounds():
    # 8차, 10차, 13차: best searched wording vs facts-only control on the held-out (test) queries
    r = [("탐색 1차 (8차)", -0.7, 3.8), ("탐색 2차 (10차)", -6.7, 4.5), ("탐색 3차 (13차, 사전 등록)", 2.5, 17.8)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (n, s, f) in enumerate(r):
        y = len(r) - 1 - i
        ax.barh(y + 0.18, s, 0.34, color=ORANGE, edgecolor="white", linewidth=2)
        ax.barh(y - 0.18, f, 0.34, color=BLUE, edgecolor="white", linewidth=2)
        label(ax, y + 0.18, s)
        label(ax, y - 0.18, f)
    ax.set_yticks(range(len(r)), [x[0] for x in reversed(r)])
    ax.set_xlim(-12, 24)
    ax.legend(handles=[Patch(color=ORANGE, label="LLM이 찾은 최고 문구"), Patch(color=BLUE, label="사실만 추가 (대조군)")],
              loc="upper right", frameon=False, fontsize=9)
    finish(ax, fig, "4_search_rounds", "문구 탐색은 세 번 모두 판정에서 실패했고, 사실 추가가 이겼다",
           "탐색에 쓰지 않은 판정용 질의에서의 선택률 변화 (Gemma 4비트)")


def retrieval():
    # 15차 (exp15), ESCI eval, 67 queries passing the fact check, Hit@5 difference with 95% cluster bootstrap CI
    rows = [("원 질의 · BM25: 사실 추가 (A1-A0)", 6.0, 2.2, 9.5), ("원 질의 · BM25: + 스타일 문장 (A2-A1)", -1.5, -7.8, 2.8),
            ("원 질의 · 혼합: 사실 추가 (A1-A0)", 1.5, -5.3, 8.0), ("원 질의 · 혼합: + 스타일 문장 (A2-A1)", -1.5, -5.5, 0.0),
            ("생성 검색어 · 혼합: 사실 추가 (A1-A0)", -10.4, -17.4, -3.6), ("생성 검색어 · 혼합: + 스타일 문장 (A2-A1)", -3.0, -7.6, 0.0)]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for i, (n, v, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        c = BLUE if lo > 0 else (ORANGE if hi < 0 else GRAY)
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(v, y, "o", color=c, ms=8, mec="white", mew=2)
        ax.text(hi + 0.8, y, f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [x[0] for x in reversed(rows)])
    ax.set_xlim(-20, 18)
    finish(ax, fig, "5_retrieval_entry", "검색 후보 진입: 사실 추가는 BM25에서만 돕고, 생성 검색어에서는 오히려 손해",
           "15차, ESCI 평가 질의 67개, Hit@5 차이 (%p)와 95% 군집 부트스트랩 구간", "Hit@5 차이 (%p)")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (missing_answer, facts_added, styles, search_rounds, retrieval):
        f()
    print(sorted(p.name for p in OUT.glob("*.png")))
