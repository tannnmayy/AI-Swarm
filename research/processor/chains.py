# The same answers through differently arranged chains, every position fed the original tokens.
# A chain is a rule per layer: (order of summation, 8-bit prompt input, rounded after this layer?)
# Another order of summation stands for another make of chip: it changes the last bits only.
import sys; sys.dont_write_bytecode = True
from qwen3 import *
import sys
part, parts = int(sys.argv[1]), int(sys.argv[2])
S = [s for i, s in enumerate(json.load(open("answers.json"))) if i % parts == part]
S = [s for s in S if len(s["ids"]) - s["P"] > 45]
CUT, NEW, LEAVE = 14, 10, 40
plain = lambda o, r: (lambda i: (o, 0, (i + 1) in r))
every = set(range(1, L))
CH = {
  "exact": plain(0, ()), "cut14": plain(0, {CUT}), "cut10": plain(0, {NEW}), "every": plain(0, every),
  "exact/other": plain(1, ()), "cut14/other": lambda i: (0 if i < CUT else 1, 0, i + 1 == CUT), "cut10/other": lambda i: (0 if i < NEW else 1, 0, i + 1 == NEW),
  "every/other": lambda i: (0 if i < CUT else 1, 0, True if i + 1 < L else False),
  "8bit": lambda i: (0, 1, False), "8bit cut14": lambda i: (0, 1, i + 1 == CUT), "8bit cut10": lambda i: (0, 1, i + 1 == NEW),
  "8bit/other": lambda i: (0, 1, False) if i < CUT else (1, 0, False),
}
emb = tensor("token_embd.weight"); t0 = time.time()
state = [{(): emb[s["ids"]].copy()} for s in S]; del emb
geo = [(rope(np.arange(len(s["ids"]))), np.triu(np.full((len(s["ids"]),) * 2, -np.inf, np.float32), 1)) for s in S]
key = {c: () for c in CH}
for i, W in ahead(4):      # chains that have done the same so far share the work
    todo = {}
    for c, rule in CH.items(): todo.setdefault((key[c], rule(i)), []).append(c)
    for si, s in enumerate(S):
        new = {}; half = {}
        for (k, (o, q8, r)), cs in todo.items():
            if (k, o, q8) not in half: half[(k, o, q8)] = run(state[si][k], W, geo[si][0], geo[si][1], o, s["P"] if q8 and s["P"] >= 48 else 0)
            x = half[(k, o, q8)]; new[k + ((o, q8, r),)] = f16(x) if r else x
        state[si] = new
    for c, rule in CH.items(): key[c] = key[c] + (rule(i),)
    if i % 7 == 6: print("layer", i + 1, round(time.time() - t0), "s", flush=True)
FN = tensor("output_norm.weight"); HEAD = tensor("token_embd.weight"); out = {"meta": [{"P": s["P"], "text": s["text"], "n": len(s["ids"])} for s in S]}
rec = {}
for c in CH:
    ids, vals, kl, top1 = [], [], [], []
    for si, s in enumerate(S):
        a, b = s["P"] + LEAVE - 1, len(s["ids"]) - 1       # the scores that choose tokens P+LEAVE ... end
        l = rms(state[si][key[c]][a:b], FN) @ HEAD.T
        t = np.argpartition(-l, 64, axis=-1)[:, :64]; v = np.take_along_axis(l, t, -1); o = np.argsort(-v, -1, kind="stable")
        ids.append(np.take_along_axis(t, o, -1)); vals.append(np.take_along_axis(v, o, -1))
        lp = l - l.max(-1, keepdims=True); lp = (lp - np.log(np.exp(lp.astype(np.float64)).sum(-1, keepdims=True))).astype(np.float64)
        nxt = np.asarray(s["ids"][a + 1:b + 1]); kl.append(-lp[np.arange(len(nxt)), nxt])
        if c == "exact": rec[si] = lp.astype(np.float32)
        else: base = rec[si].astype(np.float64); top1.append((np.exp(base) * (base - lp)).sum(-1))
    out[c] = 1
    np.savez(f"chain_{part}_{c.replace('/', '-').replace(' ', '_')}.npz", ids=np.concatenate(ids), vals=np.concatenate(vals), nll=np.concatenate(kl), kl=np.concatenate(top1) if top1 else np.zeros(1), q=np.concatenate([np.full(len(x), si * parts + part) for si, x in enumerate(ids)]))
    print(c, round(time.time() - t0), "s", flush=True)
json.dump(out["meta"], open(f"meta_{part}.json", "w"))
