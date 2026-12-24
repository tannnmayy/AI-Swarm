# How often would another word be chosen? Four ways to turn a random number into a token.
import numpy as np, glob, sys
AGAIN = "reread" in sys.argv
name = lambda c: c.replace("/", "-").replace(" ", "_")
def load(c):
    z = [np.load(f) for f in sorted(glob.glob(f"{'again' if AGAIN else 'chain'}_[0-9]_{name(c)}.npz"))]
    return {k: np.concatenate([x[k] for x in z]) for k in ("ids", "vals", "nll", "kl", "q")}
def cut(ids, v, T, topk, topp, minp):
    w = np.exp((v[:topk].astype(np.float64) - float(v[0])) / T); n = len(w)
    if topp: c = np.cumsum(w); n = int(np.searchsorted(c, topp * c[-1])) + 1; n = min(n, len(w))
    if minp: n = max(1, int((w[:n] >= minp).sum()))
    return ids[:n], w[:n] / w[:n].sum()
def miss_walk(a, pa, b, pb):      # the first interval of [0,1) that holds u decides
    A, B = np.minimum(np.cumsum(pa), 1.0), np.minimum(np.cumsum(pb), 1.0); A[-1] = B[-1] = 1.0
    e = np.unique(np.concatenate([[0.0], A, B])); mid = (e[1:] + e[:-1]) / 2
    return float(((a[np.minimum(np.searchsorted(A, mid), len(a) - 1)] != b[np.minimum(np.searchsorted(B, mid), len(b) - 1)]) * (e[1:] - e[:-1])).sum())
def four(x, y):
    (a, pa), (b, pb) = x, y
    r = [miss_walk(a, pa, b, pb)]
    oa, ob = np.argsort(a), np.argsort(b); r.append(miss_walk(a[oa], pa[oa], b[ob], pb[ob]))
    ids = np.union1d(a, b); p = np.zeros(len(ids)); q = np.zeros(len(ids)); p[np.searchsorted(ids, a)] = pa; q[np.searchsorted(ids, b)] = pb
    both = (p > 0) & (q > 0); same = sum(1 / np.maximum(p / p[i], q / q[i]).sum() for i in np.where(both)[0])
    r.append(max(0.0, 1 - same)); r.append(0.5 * np.abs(p - q).sum()); return r
SET = {"0.7 / top-p 0.8": (0.7, 20, 0.8, 0), "0.6 / top-p 0.95": (0.6, 20, 0.95, 0), "1.0 / top-p 0.95": (1.0, 20, 0.95, 0), "0.7 / min-p 0.05": (0.7, 20, 0, 0.05), "0.7 / top-k 20 only": (0.7, 20, 0, 0)}
PAIRS = [("same chip, cut moved, rounded", "cut14", "cut10"), ("other sums, exact", "exact", "exact/other"), ("other sums, same cut, rounded", "cut14", "cut14/other"), ("other sums, cut moved, rounded", "cut14", "cut10/other"),
         ("other sums, rounded after every layer", "every", "every/other"), ("8-bit prompt, cut moved, rounded", "8bit cut14", "8bit cut10"), ("8-bit prompt to ordinary, other sums, exact", "8bit", "8bit/other")]
if AGAIN: PAIRS = [("cut moved, rounded (also on the way back)", "r cut14", "r cut10"), ("other sums, same cut, rounded both ways", "r cut14", "r cut14/other"),
  ("8-bit: all read again, same cut, exact", "8bit", "reread"), ("8-bit: all read again, same cut, rounded", "r 8bit cut14", "r reread cut14"), ("8-bit: all read again, cut moved, rounded", "r 8bit cut14", "r reread cut10")]
C = {c: load(c) for c in sorted({x for p in PAIRS for x in p[1:]} | (set() if AGAIN else {"exact", "every", "cut14"}))}
ONE = C["8bit" if AGAIN else "exact"]
rng = np.random.default_rng(1); keep = {}
def ci(v, q):
    u = np.unique(q); s = np.array([v[q == k].sum() for k in u]); n = np.array([(q == k).sum() for k in u]); d = rng.integers(0, len(u), (4000, len(u))); r = np.sort(s[d].sum(1) / n[d].sum(1)) * 1e6
    return f"{1e6 * v.mean():8.1f} ({r[100]:.0f} to {r[3899]:.0f})"
for sname, (T, k, tp, mp) in SET.items():
    print(f"\n=== {sname}: changed tokens per million, by how a random number becomes a token   [{len(ONE['q'])} positions, {len(np.unique(ONE['q']))} answers]")
    print(f"{'':46s}{'best first (ours now)':>28s}{'by token number':>28s}{'Gumbel per token':>28s}{'least possible':>28s}")
    for label, a, b in PAIRS:
        A, B = C[a], C[b]; v = np.array([four(cut(A["ids"][i], A["vals"][i], T, k, tp, mp), cut(B["ids"][i], B["vals"][i], T, k, tp, mp)) for i in range(len(A["q"]))]); keep[(sname, label)] = v
        print(f"{label:46s}" + "".join(f"{ci(v[:, j], A['q']):>28s}" for j in range(4)))
print("\n=== greedy: positions where the best token itself changed, and the largest score difference")
for label, a, b in PAIRS:
    A, B = C[a], C[b]; g = (A["ids"][:, 0] != B["ids"][:, 0]).sum(); d = 0
    for i in range(len(A["q"])):
        ia = {t: x for t, x in zip(A["ids"][i, :20], A["vals"][i, :20])}; d = max(d, max(abs(ia[t] - x) for t, x in zip(B["ids"][i, :20], B["vals"][i, :20]) if t in ia))
    print(f"{label:46s} {g} of {len(A['q'])}   {d:.2g}")
if not AGAIN:
    print("\n=== what rounding costs in quality: mean -log p of the written token, and mean divergence from unrounded")
    for c in ("exact", "cut14", "every"): print(f"{c:8s} {C[c]['nll'].mean():.6f}   {C[c]['kl'].mean() if c != 'exact' else 0:.3g}")
