// Guessing ahead, and knowing when it is worth it.
//
// A token costs one trip round every device, and on a real network most of that trip is
// waiting. A trip that carries four tokens takes barely longer than one that carries a
// single one. So the room guesses the next few, sends them round together, and keeps the
// ones the model would have chosen anyway. The check is exact: the text is the same with
// guessing on or off (tests/chain.test.mjs), only the time differs.
//
// Guesses come from two places:
//   the text itself     people and models repeat themselves: a name, a quoted line, code
//                       being changed. What followed the same words last time is free.
//   the draft block     a small extra layer in the Qwen3.5 files, trained to say what the
//                       model is about to say.
//
// Whether guessing helps depends on the network, the chips and the text, so nothing here
// is assumed. The room learns two things separately: how long a step takes at each depth,
// which hardly varies, and how often each guess in a row turns out right, which every
// step with guesses in it says something about. Together they give the speed of every
// depth, including ones it has not tried.

// ctx: the tokens so far, ending with the one about to be fed. Returns up to k tokens that
// followed the most recent earlier occurrence of its last few tokens.
export function lookAhead(ctx, k, { longest = 5, shortest = 3, window = 16384 } = {}) {
  const L = ctx.length, floor = Math.max(0, L - window);
  if (k < 1 || L <= shortest) return [];
  const last = ctx[L - 1], prev = ctx[L - 2];
  let bestAt = -1, bestLen = 0;
  for (let i = L - 2; i >= floor + 1; i--) {
    if (ctx[i] !== last || ctx[i - 1] !== prev) continue;
    let n = 2;
    while (n < longest && i - n >= floor && ctx[i - n] === ctx[L - 1 - n]) n++;
    if (n > bestLen) { bestLen = n; bestAt = i; if (n >= longest) break; }     // the nearest of the longest
  }
  if (bestLen < shortest) return [];
  return ctx.slice(bestAt + 1, Math.min(L, bestAt + 1 + k));
}

const DEPTHS = [3, 5, 7];
const EXPLORE_EVERY = 24;
const FADE = 0.97;                     // how fast an old hit or miss is forgotten, per step

export class Guesser {
  constructor({ canDraft = false, solo = true, enabled = true } = {}) {
    this.arms = canDraft && enabled ? (solo ? [0, 2, 3] : [0, ...DEPTHS]) : [0];
    this.solo = solo; this.enabled = enabled;
    this.seen = new Map(); this.times = new Map();      // depth -> how often; its last few durations
    this.hits = []; this.tries = [];                    // of the first guess in a row, the second, ...
    this.n = 0;
    this.stats = { guessed: 0, right: 0, copied: 0, laps: 0, tokens: 0 };
  }

  // How many tokens to guess this time; 0 is a plain step.
  depth() {
    if (this.arms.length === 1) return 0;
    this.n++;
    const count = (k) => this.seen.get(k) || 0, [plain, first] = this.arms;
    // One look at a plain step and one at the shallowest guess, each twice: the first step
    // of a kind also compiles kernels and fills caches, and its time is thrown away.
    if (count(plain) < 2) return plain;
    if (count(first) < 3) return first;
    const best = this.best();
    if (count(best) < 2) return best;                   // looks best on paper: find out
    if (this.n % EXPLORE_EVERY) return best;
    // Look again at the ones next to it. The network, the chips and the text all change.
    const i = this.arms.indexOf(best), near = [this.arms[i + 1], this.arms[i - 1]].filter((k) => k !== undefined);
    return near[(this.n / EXPLORE_EVERY) % near.length | 0];
  }

  // How long a step at this depth takes, in ms. One that was never tried is read off the
  // line through the two nearest that were.
  time(k) {
    const own = this.times.get(k);
    if (own?.length) return own.slice().sort((a, b) => a - b)[(own.length - 1) >> 1];
    const known = this.arms.filter((a) => this.times.get(a)?.length).sort((a, b) => Math.abs(a - k) - Math.abs(b - k)).slice(0, 2);
    if (known.length < 2) return null;
    const [a, b] = known, slope = (this.time(a) - this.time(b)) / (a - b);
    return Math.max(this.time(a) * 0.5, this.time(a) + slope * (k - a));
  }
  // How many tokens a step at this depth is expected to give: the one that is certain and
  // each guess that can only count if all before it were right.
  tokens(k) {
    let sum = 1, all = 1, last = 0.5;
    for (let i = 0; i < k; i++) {
      // a guess nobody has got to yet is taken to do as well as the one before it
      if ((this.tries[i] || 0) > 0.5) last = (this.hits[i] + last) / (this.tries[i] + 1);
      all *= last; sum += all;
    }
    return sum;
  }
  speedOf(k) { const t = this.time(k); return t ? this.tokens(k) / t : 0; }
  get speed() { return new Map(this.arms.map((k) => [k, this.speedOf(k)]).filter(([, v]) => v)); }
  best() { let b = this.arms[0]; for (const k of this.arms) if (this.speedOf(k) > this.speedOf(b)) b = k; return b; }

  // depth: what depth() said; tokens: how many it produced; ms: how long the step took.
  note(depth, tokens, ms) {
    const c = this.seen.get(depth) || 0, right = tokens - 1;
    this.seen.set(depth, c + 1);
    this.stats.laps++; this.stats.tokens += tokens;
    if (depth) {
      this.stats.guessed += depth; this.stats.right += right;
      for (let i = 0; i < Math.max(this.tries.length, depth); i++) {
        this.tries[i] = (this.tries[i] || 0) * FADE; this.hits[i] = (this.hits[i] || 0) * FADE;
        if (i < depth && i <= right) { this.tries[i]++; if (i < right) this.hits[i]++; }
      }
    }
    if (c === 0) return;
    const own = this.times.get(depth) || [];
    own.push(ms); if (own.length > 5) own.shift();
    this.times.set(depth, own);
  }
  noteCopy(offered, tokens) { this.stats.laps++; this.stats.tokens += tokens; this.stats.guessed += offered; this.stats.right += tokens - 1; this.stats.copied += tokens - 1; }

  // Whether keeping the draft block's own memory up to date still pays for itself. On a
  // fast single chip guessing can lose every time it is tried; then stop trying.
  get worthIt() {
    if (this.arms.length === 1) return false;
    const plain = this.speedOf(0), k = this.arms.slice(1).reduce((a, b) => (this.speedOf(b) > this.speedOf(a) ? b : a));
    if (plain && (this.tries[0] || 0) > (this.solo ? 4 : 6) && this.speedOf(k) < 0.8 * plain) this.arms = [0];
    return this.arms.length > 1;
  }
}
