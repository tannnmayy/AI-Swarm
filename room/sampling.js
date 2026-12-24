// Choosing the next token from the host's logits.
//
// Greedy decoding is what the room has always done, and it stays the meaning of
// temperature 0 -- bit for bit the same argmax, so every recorded golden still
// holds. It is not what instruction-tuned models are meant to be decoded with:
// Qwen3's model card asks for temperature / top-p / top-k sampling and warns that
// greedy decoding in thinking mode can fall into endless repetition.
//
// The constraint particular to a swarm is recovery. A device leaving mid-answer
// is followed by a replay and a retry of the same position, and "recovered equals
// uninterrupted" has to keep holding with sampling switched on. So the random
// number for a position is not drawn from a stream that advances per call; it is a
// hash of (conversation seed, position). Whoever computes position p -- the first
// time, after a replay, or on a future successor host that knows the seed -- draws
// the same number, and, given the same logits, the same token.
//
// Order of operations follows the common samplers (Hugging Face, vLLM): penalty,
// temperature, top-k, top-p, then min-p.
//
// Scores come in two forms. An engine without GPU ranking hands over every logit. The
// hybrid engine ranks on the GPU and hands over the 64 best, { ids, vals }, best first:
// reading back 512 bytes instead of a megabyte per token is worth several milliseconds
// a lap. For any top-k up to 20 the 64 best are all that matters, and what matters more
// is that every path uses them -- a plain step, a checked guess and a replay must all
// draw from the same list.

// Logits further than DELTA * temperature below the best one carry a relative
// weight under e^-20 (about 2e-9). With top-k off they are dropped before sorting,
// which is what keeps a 151,936-entry vocabulary from needing a full sort.
const DELTA = 20;

export const GREEDY = Object.freeze({ temperature: 0 });

// ---------------------------------------------------------------- randomness

// "lowbias32" (Chris Wellons' hash prospector): a 32-bit bijection with strong
// avalanche, so consecutive positions give unrelated outputs.
function mix32(x) {
  x = x >>> 0;
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15; x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

// A uniform number in [0, 1) for this (seed, position), with 53 bits of resolution.
// Pure: no state, so it does not matter how many times or in what order it is asked.
export function uniformAt(seed, pos) {
  const a = mix32(mix32(seed) ^ (pos >>> 0));
  const b = mix32(a ^ 0x9e3779b9);
  return ((a >>> 5) * 67108864 + (b >>> 6)) / 9007199254740992;
}

export function newSeed() {
  const c = globalThis.crypto;
  if (c?.getRandomValues) return c.getRandomValues(new Uint32Array(1))[0];
  return (Math.random() * 2 ** 32) >>> 0;
}

// ---------------------------------------------------------------- selection

// First index of the largest finite value; NaN and -Infinity never win. The same
// tie rule as engine/cpu.mjs's argmax (the first maximum wins), so temperature 0
// reproduces the room's historical greedy output exactly.
function argmax(l) {
  let best = -1, mx = -Infinity;
  for (let i = 0; i < l.length; i++) if (l[i] > mx) { mx = l[i]; best = i; }
  return best < 0 ? 0 : best;
}

// The n largest entries, best first, ties to the lower index. One pass with a small
// sorted buffer: for top-k 20 over 151,936 logits almost every entry is rejected by
// a single comparison against the buffer's smallest.
function topN(l, n) {
  const idx = new Int32Array(n), val = new Float64Array(n);
  let c = 0;
  for (let i = 0; i < l.length; i++) {
    const v = l[i];
    if (!(v > -Infinity)) continue;                 // NaN, -Infinity
    if (c === n && !(v > val[n - 1])) continue;
    let j = c < n ? c++ : n - 1;
    while (j > 0 && v > val[j - 1]) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
    val[j] = v; idx[j] = i;
  }
  return Array.from(idx.subarray(0, c));
}

// Every entry within DELTA * T of the best, best first, ties to the lower index.
function nearTop(l, mx, T) {
  const floor = mx - DELTA * T;
  const out = [];
  for (let i = 0; i < l.length; i++) if (l[i] >= floor) out.push(i);
  out.sort((a, b) => (l[b] - l[a]) || (a - b));
  return out;
}

// ---------------------------------------------------------------- the distribution

// The truncated, renormalised distribution a draw is made from: candidate ids best
// first, with their probabilities. Exposed on its own so tests can check exactly
// which tokens survive each filter.
//
//   params: { temperature, topK, topP, minP, presencePenalty }
//   seen:   tokens already produced in this answer, for the presence penalty
export function nucleus(logits, params = {}, { seen = null } = {}) {
  const T = +params.temperature || 0;
  const pp = +params.presencePenalty || 0;
  if (logits.ids) return fromRanked(logits, params, T, pp, seen);
  let l = logits;
  if (pp && seen?.size) {
    l = Float32Array.from(logits);                 // never write to the caller's logits
    for (const id of seen) if (id >= 0 && id < l.length) l[id] -= pp;
  }
  const best = argmax(l);
  if (!(T > 0) || !Number.isFinite(l[best])) return { ids: [best], probs: [1], greedy: true };

  const topK = params.topK > 0 ? Math.floor(params.topK) : 0;
  const cand = topK ? topN(l, Math.min(topK, l.length)) : nearTop(l, l[best], T);
  if (!cand.length) return { ids: [best], probs: [1], greedy: true };

  const mx = l[cand[0]];
  return truncate(cand, cand.map((id) => Math.exp((l[id] - mx) / T)), params);
}

// The same, starting from the best few instead of from everything.
function fromRanked({ ids, vals, bad }, params, T, pp, seen) {
  if (bad || !ids.length) throw new Error("the scores for the next token are not finite");
  let cand = Array.from(ids, (id, j) => ({ id, v: vals[j] }));
  if (pp && seen?.size) {
    for (const c of cand) if (seen.has(c.id)) c.v -= pp;
    cand.sort((a, b) => (b.v - a.v) || (a.id - b.id));
  }
  if (!(T > 0)) return { ids: [cand[0].id], probs: [1], greedy: true };
  const mx = cand[0].v, topK = params.topK > 0 ? Math.floor(params.topK) : 0;
  cand = topK ? cand.slice(0, topK) : cand.filter((c) => c.v >= mx - DELTA * T);
  return truncate(cand.map((c) => c.id), cand.map((c) => Math.exp((c.v - mx) / T)), params);
}

// top-p, then min-p, over candidates sorted best first with their relative weights.
function truncate(cand, w, params) {
  let keep = w.length;

  const topP = +params.topP;
  if (topP > 0 && topP < 1) {
    const total = w.reduce((s, x) => s + x, 0);
    let acc = 0, j = 0;
    while (j < keep) { acc += w[j++]; if (acc >= topP * total) break; }
    keep = Math.max(1, j);
  }

  const minP = +params.minP;
  if (minP > 0) {
    const cut = minP * w[0];                       // w[0] is the most likely token
    while (keep > 1 && w[keep - 1] < cut) keep--;
  }

  const ids = cand.slice(0, keep);
  let sum = 0;
  for (let j = 0; j < keep; j++) sum += w[j];
  const probs = w.slice(0, keep).map((x) => x / sum);
  return { ids, probs, greedy: false };
}

// The next token. Deterministic in (logits, params, seed, pos, seen).
export function sampleToken(logits, params = {}, { seed = 0, pos = 0, seen = null } = {}) {
  const { ids, probs, greedy } = nucleus(logits, params, { seen });
  if (greedy || ids.length === 1) return ids[0];
  const u = uniformAt(seed, pos);
  let acc = 0;
  for (let j = 0; j < ids.length; j++) { acc += probs[j]; if (u < acc) return ids[j]; }
  return ids[ids.length - 1];                      // u within rounding of 1
}

// Short human label, for the room's stats line and log.
export function describeSampling(params = {}) {
  if (!(+params.temperature > 0)) return "greedy";
  const bits = [`temperature ${params.temperature}`];
  if (+params.topP > 0 && +params.topP < 1) bits.push(`top-p ${params.topP}`);
  if (params.topK > 0) bits.push(`top-k ${params.topK}`);
  if (+params.minP > 0) bits.push(`min-p ${params.minP}`);
  if (+params.presencePenalty) bits.push(`presence ${params.presencePenalty}`);
  return bits.join(" · ");
}
