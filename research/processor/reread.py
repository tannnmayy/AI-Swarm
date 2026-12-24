# Recovery the usual way: prompt and words so far are read again in one go, with 8-bit prompt kernels.
# "r" chains round to 16 bits at the cut and on the way back to the host, as a room on slow links does.
# A chain is a rule per layer: (order of summation, 8-bit prompt input, rounded after this layer?)
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")   # the same bits need the same number of threads
import sys; sys.dont_write_bytecode = True
from qwen3 import *
E = M["tensors"]["token_embd.weight"]; SL = 151936 // 8
def rows(ids):
    b = np.stack([np.asarray(F[E[2] + int(i) * D // 32 * 34: E[2] + (int(i) + 1) * D // 32 * 34]) for i in ids]).reshape(len(ids), -1, 34)
    s = np.frombuffer(b[..., :2].tobytes(), np.float16).astype(np.float32).reshape(len(ids), -1, 1)
    return (b[..., 2:].view(np.int8).astype(np.float32) * s).reshape(len(ids), D)
def head_slice(k):
    b = np.asarray(F[E[2] + k * SL * D // 32 * 34: E[2] + (k + 1) * SL * D // 32 * 34]).reshape(-1, 34)
    return (b[:, 2:].view(np.int8).astype(np.float32) * np.frombuffer(b[:, :2].tobytes(), np.float16).astype(np.float32)[:, None]).reshape(SL, D)
import sys
part, parts = int(sys.argv[1]), int(sys.argv[2])
S = [s for i, s in enumerate(json.load(open("answers.json"))) if i % parts == part]
S = [s for s in S if len(s["ids"]) - s["P"] > 45]
CUT, NEW, LEAVE = 14, 10, 40
plain = lambda o, r: (lambda i: (o, 0, (i + 1) in r))
every = set(range(1, L))
Q = {0: 0, 1: 0, 2: LEAVE}       # 8-bit input: 1 = the prompt, 2 = the prompt and the words written before the loss
CH = {
  "r cut14": plain(0, {CUT}), "r cut10": plain(0, {NEW}), "r cut14/other": lambda i: (0 if i < CUT else 1, 0, i + 1 == CUT),
  "r 8bit cut14": lambda i: (0, 1, i + 1 == CUT), "r reread cut10": lambda i: (0, 2, i + 1 == NEW), "r reread cut14": lambda i: (0, 2, i + 1 == CUT),
  "8bit": lambda i: (0, 1, False), "reread": lambda i: (0, 2, False),
}
t0 = time.time()
state = [{(): rows(s["ids"])} for s in S]
geo = [(rope(np.arange(len(s["ids"]))), np.triu(np.full((len(s["ids"]),) * 2, -np.inf, np.float32), 1)) for s in S]
key = {c: () for c in CH}
for i, W in ahead(4):
    PACK.clear(); todo = {}
    for c, rule in CH.items(): todo.setdefault((key[c], rule(i)), []).append(c)
    for si, s in enumerate(S):
        new = {}; half = {}
        for (k, (o, q8, r)), cs in todo.items():
            if (k, o, q8) not in half: half[(k, o, q8)] = run(state[si][k], W, geo[si][0], geo[si][1], o, (s["P"] + Q[q8]) if q8 and s["P"] + Q[q8] >= 48 else 0)
            x = half[(k, o, q8)]; new[k + ((o, q8, r),)] = f16(x) if r else x
        state[si] = new
    for c, rule in CH.items(): key[c] = key[c] + (rule(i),)
    if i % 7 == 6: print("layer", i + 1, round(time.time() - t0), "s", flush=True)
FN = tensor("output_norm.weight"); out = {"meta": [{"P": s["P"], "text": s["text"], "n": len(s["ids"])} for s in S]}
parts_ = {c: [[] for _ in S] for c in CH}
H_ = {c: [rms((f16 if c[:2] == "r " else np.asarray)(state[si][key[c]][s["P"] + LEAVE - 1:len(s["ids"]) - 1]), FN) for si, s in enumerate(S)] for c in CH}
for k in range(8):
    W = head_slice(k).T
    for c in CH:
        for si in range(len(S)):
            l = H_[c][si] @ W; t = np.argpartition(-l, 64, axis=-1)[:, :64]; parts_[c][si].append((t + k * SL, np.take_along_axis(l, t, -1)))
for c in CH:
    ids, vals = [], []
    for si in range(len(S)):
        t = np.concatenate([x[0] for x in parts_[c][si]], 1); v = np.concatenate([x[1] for x in parts_[c][si]], 1); o = np.argsort(-v, -1, kind="stable")[:, :64]
        ids.append(np.take_along_axis(t, o, -1)); vals.append(np.take_along_axis(v, o, -1))
    np.savez(f"again_{part}_{c.replace('/', '-').replace(' ', '_')}.npz", ids=np.concatenate(ids), vals=np.concatenate(vals), nll=np.zeros(1), kl=np.zeros(1), q=np.concatenate([np.full(len(x), si * parts + part) for si, x in enumerate(ids)]))
print("done", round(time.time() - t0), "s", flush=True)
json.dump(out["meta"], open(f"again_meta_{part}.json", "w"))
