# The original answers: 32 questions at once, 160 tokens each, temperature 0.7, top-p 0.8, top-k 20.
import sys; sys.dont_write_bytecode = True
from qwen3 import *
J = json.load(open("prompts.json")); P = [p["ids"] for p in J["prompts"]]; B = len(P); G = 160
lens = np.array([len(p) for p in P]); TM = int(lens.max()) + G
E = None; t0 = time.time()
Kc = np.zeros((L, B, KH, TM, HD), np.float16); Vc = np.zeros((L, B, KH, TM, HD), np.float16)   # half size: only the text matters here
emb = M["tensors"]["token_embd.weight"]
def embed(ids):
    b = np.stack([np.asarray(F[emb[2] + i * D // 32 * 34: emb[2] + (i + 1) * D // 32 * 34]) for i in ids]).reshape(len(ids), -1, 34)
    s = np.frombuffer(b[..., :2].tobytes(), np.float16).astype(np.float32).reshape(len(ids), -1, 1)
    return (b[..., 2:].view(np.int8).astype(np.float32) * s).reshape(len(ids), D)
HEAD = tensor("token_embd.weight"); FN = tensor("output_norm.weight")
last = np.zeros((B, D), np.float32)
xs = [embed(p) for p in P]
for i, W in ahead():
    for b in range(B):
        x = xs[b]; T = len(x); cs = rope(np.arange(T)); mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
        h = rms(x, W["attn_norm"])
        k = turn(rms((h @ W["attn_k"].T).reshape(T, KH, HD), W["attn_k_norm"]), cs[0][:, None], cs[1][:, None]).transpose(1, 0, 2)
        Kc[i, b, :, :T] = k; Vc[i, b, :, :T] = (h @ W["attn_v"].T).reshape(T, KH, HD).transpose(1, 0, 2)
        xs[b] = run(x, W, cs, mask, 0, 0)
last = np.stack([x[-1] for x in xs]); print("prompts read", round(time.time() - t0), "s", flush=True)
seqs = [list(p) for p in P]; done = np.zeros(B, bool)
def pick(l, b, pos):
    top = np.argpartition(-l, 20)[:20]; top = top[np.argsort(-l[top], kind="stable")]
    p = np.exp((l[top] - l[top[0]]) / 0.7); c = np.cumsum(p) / p.sum(); n = int(np.searchsorted(c, 0.8)) + 1
    p = p[:n] / p[:n].sum(); u = np.random.default_rng([1000 + b, pos]).random()
    return int(top[min(n - 1, int(np.searchsorted(np.cumsum(p), u, side="right")))])
for g in range(G):
    logits = rms(last, FN) @ HEAD.T
    for b in range(B):
        if done[b]: continue
        t = pick(logits[b], b, len(seqs[b]))
        if t == J["end"]: done[b] = True
        else: seqs[b].append(t)
    if g == G - 1 or done.all(): break
    act = np.where(~done)[0]; pos = np.array([len(seqs[b]) - 1 for b in act]); x = embed([seqs[b][-1] for b in act]); c, s = rope(pos); n = len(act); TT = int(pos.max()) + 1
    for i, W in ahead():
        h = rms(x, W["attn_norm"])
        q = turn(rms((h @ W["attn_q"].T).reshape(n, H, HD), W["attn_q_norm"]), c[:, None], s[:, None])
        k = turn(rms((h @ W["attn_k"].T).reshape(n, KH, HD), W["attn_k_norm"]), c[:, None], s[:, None]); v = (h @ W["attn_v"].T).reshape(n, KH, HD)
        o = np.empty((n, H * HD), np.float32)
        for j, b in enumerate(act):
            Kc[i, b, :, pos[j]] = k[j]; Vc[i, b, :, pos[j]] = v[j]
            K = Kc[i, b, :, :pos[j] + 1].astype(np.float32); V = Vc[i, b, :, :pos[j] + 1].astype(np.float32)
            a = np.einsum("khd,ktd->kht", q[j].reshape(KH, 2, HD), K) / np.sqrt(np.float32(HD)); a -= a.max(-1, keepdims=True); np.exp(a, out=a); a /= a.sum(-1, keepdims=True)
            o[j] = np.einsum("kht,ktd->khd", a, V).reshape(-1)
        x = x + o @ W["attn_output"].T
        h = rms(x, W["ffn_norm"]); x = x + (silu(h @ W["ffn_gate"].T) * (h @ W["ffn_up"].T)) @ W["ffn_down"].T
    last[act] = x
    if g % 40 == 0: print("token", g, round(time.time() - t0), "s", flush=True)
json.dump([{"P": int(lens[b]), "text": J["prompts"][b]["text"], "ids": seqs[b]} for b in range(B)], open("answers.json", "w"))
print("written", [len(s) - int(l) for s, l in zip(seqs, lens)], round(time.time() - t0), "s")
