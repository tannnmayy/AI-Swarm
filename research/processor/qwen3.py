# Qwen3 0.6B Q8_0 on the processor, one layer in memory at a time.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
import numpy as np, json, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "models", "")
M = json.load(open(ROOT + "manifests/qwen3-0.6b.json"))
F = np.memmap(ROOT + "qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf", dtype=np.uint8, mode="r")
m = M["meta"]
L, D, H, KH, HD, EPS = m["qwen3.block_count"], 1024, 16, 8, 128, m["qwen3.attention.layer_norm_rms_epsilon"]
THETA = float(m["qwen3.rope.freq_base"])
PACK = {}
def packed(name):        # numbers and scales apart, once
    if name not in PACK:
        t, shape, off, n = M["tensors"][name]
        b = np.asarray(F[off:off + n]).reshape(-1, 34)
        PACK[name] = (b[:, 2:].copy().view(np.int8), np.frombuffer(b[:, :2].tobytes(), np.float16).astype(np.float32)[:, None])
    return PACK[name]
def tensor(name):
    t, shape, off, n = M["tensors"][name]
    if t == 0: return np.frombuffer(np.asarray(F[off:off + n]).tobytes(), np.float32).reshape(shape).copy()
    q, s = packed(name)
    return np.multiply(q, s, dtype=np.float32).reshape(shape)
NAMES = ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"]
def layer(i): return {n: tensor(f"blk.{i}.{n}.weight") for n in NAMES}
def ahead(n=5):   # layers in order, a few unpacked in advance
    with ThreadPoolExecutor(6) as pool:
        q = []; k = 0
        for i in range(L):
            while k < L and len(q) < n: q.append(pool.submit(layer, k)); k += 1
            yield i, q.pop(0).result()
def rms(x, w): return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True, dtype=np.float32) + np.float32(EPS))) * w
FREQ = THETA ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)
def rope(p):
    a = np.asarray(p, np.float64)[..., None] * FREQ
    return np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
def turn(v, c, s):
    h = HD // 2; a, b = v[..., :h], v[..., h:]
    return np.concatenate([a * c - b * s, a * s + b * c], -1)
def f16(x): return x.astype(np.float16).astype(np.float32)
def mul(x, W, order):    # the same product, summed in one of two orders (two "makes of chip")
    if order == 0: return x @ W.T
    k = W.shape[1] // 2
    return x[..., :k] @ W[:, :k].T + x[..., k:] @ W[:, k:].T
def int8(x, P):          # what the 8-bit prompt kernels do to their input, per 32 values, prompt only
    y = x.copy(); b = y[:P].reshape(P, -1, 32)
    d = np.abs(b).max(-1, keepdims=True) / np.float32(127); d[d == 0] = 1
    y[:P] = (np.rint(b / d) * d).reshape(P, -1)
    return y
silu = lambda x: x / (1 + np.exp(-np.maximum(x, -80)))
def run(x, W, cs, mask, order, P8):   # one whole sequence through one layer: x [T, D]
    T = len(x); q8 = (lambda h: int8(h, P8)) if P8 else (lambda h: h)
    h = q8(rms(x, W["attn_norm"]))
    q = turn(rms(mul(h, W["attn_q"], order).reshape(T, H, HD), W["attn_q_norm"]), cs[0][:, None], cs[1][:, None]).transpose(1, 0, 2)
    k = turn(rms(mul(h, W["attn_k"], order).reshape(T, KH, HD), W["attn_k_norm"]), cs[0][:, None], cs[1][:, None]).transpose(1, 0, 2)
    v = mul(h, W["attn_v"], order).reshape(T, KH, HD).transpose(1, 0, 2)
    k, v = np.repeat(k, H // KH, 0), np.repeat(v, H // KH, 0)
    s = (q @ k.transpose(0, 2, 1)) * np.float32(1 / np.sqrt(HD)); s += mask
    s -= s.max(-1, keepdims=True); np.exp(s, out=s); s /= s.sum(-1, keepdims=True)
    x = x + mul(q8((s @ v).transpose(1, 0, 2).reshape(T, H * HD)), W["attn_output"], order)
    h = q8(rms(x, W["ffn_norm"]))
    return x + mul(q8(silu(mul(h, W["ffn_gate"], order)) * mul(h, W["ffn_up"], order)), W["ffn_down"], order)
