"""Independent re-check of 23·24·25차 (RAG) statistics. Read-only, local, no API calls.

    python scripts/verify_rag.py [repo_root]     # needs runs/exp24_*.jsonl, runs/rag_t_judge_*.jsonl,
                                                 # data/external/exp24/{texts.json,labels_haiku.jsonl}
Prints paired tests (percentile/BCa bootstrap, t, sign-flip, Wilcoxon), hit-rate McNemar, discordant-subgroup
contrast, query fixed-effects regression, variance comparison, MDE. Seeds fixed.
"""
import collections, json, sys
from math import comb
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
T = json.loads((ROOT / "data/exp24_targets.json").read_text(encoding="utf-8"))["targets"]
tx = {r["product_id"]: r for r in json.loads((ROOT / "data/external/exp24/texts.json").read_text(encoding="utf-8"))}
lab = {json.loads(l)["query_id"]: json.loads(l) for l in (ROOT / "data/external/exp24/labels_haiku.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
MODELS = ("gemma", "haiku", "openai")
per = {}
for m in MODELS:
    for l in (ROOT / f"runs/exp24_{m}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l); rec = r["recommended"]
        per.setdefault((m, r["cond"], r["query_id"]), []).append(int(bool(rec) and rec[0] == r["target"]))
Q = [t["query_id"] for t in T]


def d(m, a, b):
    return np.array([(sum(per[(m, a, q)]) - sum(per[(m, b, q)])) / 5 for q in Q])


def boot(x, B=10000, seed=1213):
    rng = np.random.default_rng(seed)
    return np.percentile(x[rng.integers(0, len(x), (B, len(x)))].mean(1), [2.5, 97.5])


def bca(x):
    r = stats.bootstrap((x,), np.mean, n_resamples=10000, method="BCa", random_state=1213).confidence_interval
    return np.array([r.low, r.high])


def sflip(x, B=200000, seed=7):
    s = np.random.default_rng(seed).choice((-1, 1), (B, len(x)))
    return float((np.abs(s @ x) >= abs(x.sum()) - 1e-12).mean())


pp = lambda v: np.round(100 * np.asarray(v), 1).tolist()
print("== 24차 paired comparisons (per query, top-1 over 5 rotations) ==")
for m in MODELS:
    for a, b in (("rag5", "rules5"), ("rag5", "rand5"), ("rules5", "rand5"), ("all", "rag5"), ("all", "rules5"),
                 ("rag5", "A0"), ("rules5", "A0"), ("all", "A0"), ("rand5", "A0")):
        x = d(m, a, b)
        print(f"{m:6s} {a}-{b}: {100*x.mean():+.1f}pp pct{pp(boot(x))} BCa{pp(bca(x))} t p={stats.ttest_1samp(x,0).pvalue:.3f} "
              f"signflip p={sflip(x):.3f} wilcoxon p={stats.wilcoxon(x).pvalue:.3f} (+{(x>0).sum()} -{(x<0).sum()} 0:{(x==0).sum()})")
for a, b in (("rag5", "rules5"), ("all", "rag5"), ("all", "A0")):
    x = sum(d(m, a, b) for m in MODELS) / 3
    print(f"3-model mean {a}-{b}: {100*x.mean():+.1f} pct{pp(boot(x))} signflip p={sflip(x):.3f}")
x = d("gemma", "rag5", "rules5")
sd = x.std(ddof=1)
print(f"MDE80 (z) {100*2.8*sd/np.sqrt(50):.1f}pp, MDE90 {100*(1.96+1.2816)*sd/np.sqrt(50):.1f}pp, n for +3.6 {(2.8*sd/x.mean())**2:.0f}")

print("== 25차 ==")
rows = []
for t in T:
    q = t["query_id"]; r = tx[t["product_id"]]; ans = set(lab[q].get("answering_facts") or [])
    row = {"q": q, "nm": len(r["facts"]), "nans": len(ans)}
    for c in ("rules5", "rag5", "rand5", "all"):
        row["hit_" + c] = int(bool(ans & set(r["pick"][c])))
        row["w_" + c] = len(r["texts"][c].split()) - len(r["texts"]["A0"].split())
    rows.append(row)
R = {r["q"]: r for r in rows}
ex = [r for r in rows if r["nans"]]
da = [r["q"] for r in rows if r["hit_rag5"] and not r["hit_rules5"]]
db = [r["q"] for r in rows if r["hit_rules5"] and not r["hit_rag5"]]
print(f"answerable {len(ex)}: hits rag5 {sum(r['hit_rag5'] for r in ex)} rules5 {sum(r['hit_rules5'] for r in ex)} "
      f"rand5 {sum(r['hit_rand5'] for r in ex)}; McNemar exact p={stats.binomtest(len(db), len(da)+len(db), .5).pvalue:.4f}; "
      f"expected hit of a truly random 5 = {np.mean([1-comb(r['nm']-r['nans'],5)/comb(r['nm'],5) for r in ex]):.3f}")
for m in MODELS:
    x = d(m, "rag5", "rules5")
    xa = np.array([v for q, v in zip(Q, x) if q in da]); xs = np.array([v for q, v in zip(Q, x) if q not in da + db])
    rng = np.random.default_rng(1)
    D = [rng.choice(xa, len(xa)).mean() - rng.choice(xs, len(xs)).mean() for _ in range(10000)]
    print(f"{m}: discordant n={len(xa)} mean {100*xa.mean():+.1f} pct{pp(boot(xa))} signflip p={sflip(xa):.3f} nonzero={int((xa!=0).sum())}; "
          f"same n={len(xs)} {100*xs.mean():+.1f}; interaction {100*(xa.mean()-xs.mean()):+.1f} {pp(np.percentile(D,[2.5,97.5]))}")
for m in MODELS:
    X, y, g = [], [], []
    for i, q in enumerate(Q):
        for c in ("rules5", "rag5", "rand5", "all"):
            X.append([R[q]["w_" + c] / 10, R[q]["hit_" + c]]); y.append((sum(per[(m, c, q)]) - sum(per[(m, "A0", q)])) / 5); g.append(i)
    X, y, g = np.array(X, float), np.array(y), np.array(g)

    def fe(X, y, g):
        Xd, yd = X.copy(), y.copy()
        for k in np.unique(g):
            s = g == k; Xd[s] -= X[s].mean(0); yd[s] -= y[s].mean()
        return np.linalg.lstsq(Xd, yd, rcond=None)[0]
    rng = np.random.default_rng(1213); B = []
    for _ in range(2000):
        idx = rng.integers(0, 50, 50); s = np.concatenate([np.where(g == k)[0] for k in idx])
        B.append(fe(X[s], y[s], np.repeat(np.arange(50), 4)))
    B = np.array(B); b = fe(X, y, g)
    print(f"{m} query-FE: per 10 words {100*b[0]:+.2f} {pp(np.percentile(B[:,0],[2.5,97.5]))}; hit {100*b[1]:+.1f} {pp(np.percentile(B[:,1],[2.5,97.5]))}")
for m in MODELS:
    w, bt = [], []
    for q in Q:
        cm = [np.mean(per[(m, c, q)]) for c in ("A0", "rules5", "rag5", "rand5", "all")]
        w += [np.var(per[(m, c, q)]) for c in ("A0", "rules5", "rag5", "rand5", "all")]; bt.append(np.var(cm))
    print(f"{m}: single-rotation var {np.mean(w):.4f}, var of 5-rotation mean {np.mean(w)/5:.4f}, between-condition var {np.mean(bt):.4f}")
P = json.loads((ROOT / "data/exp24_picks.json").read_text(encoding="utf-8"))
print("rand5 index patterns:", collections.Counter(tuple(p["pick"]["rand5"]) for p in P).most_common(3),
      "| index 0 in rand5:", sum(0 in p["pick"]["rand5"] for p in P), "rag5:", sum(0 in p["pick"]["rag5"] for p in P))

print("== 23차 (Gemma judge, mean P(T) over 8 rotations) ==")
def load(f):
    dd = collections.defaultdict(list)
    for l in (ROOT / f"runs/{f}").read_text(encoding="utf-8").splitlines():
        r = json.loads(l); dd[r["query_id"]].append(r["probs"]["T"])
    return {k: np.mean(v) for k, v in dd.items()}
a, b = load("rag_t_judge_rag.jsonl"), load("rag_t_judge_rules_only.jsonl")
q3 = {q["id"]: q for q in json.loads((ROOT / "data/queries_v3.json").read_text(encoding="utf-8"))}
for name, S in (("fit", [q for q in a if q3.get(q, {}).get("fits_T")]), ("misfit", [q for q in a if q in q3 and not q3[q]["fits_T"]])):
    x = np.array([a[q] - b[q] for q in S])
    print(f"{name} n={len(x)} rag-rules {100*x.mean():+.2f} pct{pp(boot(x))} signflip p={sflip(x):.3f} MDE80 {100*2.8*x.std(ddof=1)/np.sqrt(len(x)):.1f}")
