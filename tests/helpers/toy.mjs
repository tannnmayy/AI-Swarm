// A model small enough to run a thousand times a second and strict enough to notice
// anything done wrong.
//
// It has the same moving parts as the real hybrid models: most layers keep a running
// summary that depends on every token and its order, every fourth keeps a row per token
// and looks back over all of them. The arithmetic is exact integers, so "the same" means
// equal and one frame lost, repeated, reordered, undone too far or run on stale state
// changes every number after it.
//
// It also has the real models' most awkward property. The kernels that read a prompt
// round differently from the ones that write single tokens, and which one a position went
// through depends on how the prompt was cut. runPrompt() reproduces that: whole groups of
// four get a slightly different result. A replay that cuts the prompt differently is
// caught, exactly as it would silently change an answer on a GPU.

const M = 65521, D = 8;
const sum = (x) => { let s = 0; for (const v of x) s += v; return s; };
export const TOY_HIDDEN = D;

export class ToyText {
  constructor() {
    this.specials = new Map([["<|im_start|>", 300], ["<|im_end|>", 301], ["<think>", 302], ["</think>", 303]]);
    this.control = new Set(this.specials.values());
  }
  encode(t) { return Array.from(new TextEncoder().encode(t)); }
  special(n) { return this.specials.get(n); }
  has(n) { return this.specials.has(n); }
  decoder() { const d = new TextDecoder(); return { push: (id) => (id < 256 ? d.decode(Uint8Array.of(id), { stream: true }) : ""), end: () => d.decode() }; }
  decode(ids) { const d = this.decoder(); return ids.map((i) => d.push(i)).join("") + d.end(); }
}

export class ToyEngine {
  // oracle(pos): what the draft block guesses for that position (tests decide how good it is)
  constructor({ layerRange, hasEmbed = false, hasHead = false, maxSeq = 4096, layers = 24, oracle = null, delay = 0, answerLength = 40, onRun = null }) {
    [this.lo, this.hi] = layerRange;
    Object.assign(this, { hasEmbed, hasHead, maxSeq, layers, oracle, delay, answerLength, onRun });
    this.kind = "toy"; this.hidden = D; this.vocab = 304; this.bytesLoaded = 1;
    this.device = {};
    this.marks = new Map(); this.draftRows = new Map(); this.runs = 0; this.disposed = false;
    this.reset();
  }
  get layerCount() { return this.hi - this.lo; }
  get promptWidth() { return 32; } get verifyWidth() { return 16; } get maxDrafts() { return 15; }
  get canDraft() { return this.hasHead && !!this.oracle; }
  reset() { this.sums = new Array(this.hi).fill(1); this.rows = Array.from({ length: this.hi }, () => []); this.pos = 0; this.marks.clear(); this.x = null; }
  async _work(n) {
    if (this.disposed) throw new Error("toy engine used after dispose");
    this.runs++; this.onRun?.(this, n);
    if (this.delay) await new Promise((r) => setTimeout(r, this.delay)); else await null;
    if (this.disposed) throw new Error("toy engine used after dispose");
  }

  _layers(x0, pos, flavour) {
    const x = Float64Array.from(x0);
    if (pos !== undefined && pos + 1 > this.maxSeq) throw new Error("position past the window");
    for (let i = this.lo; i < this.hi; i++) {
      if ((i + 1) % 4 === 0) {
        const rows = this.rows[i];
        if (pos > rows.length) throw new Error(`layer ${i}: position ${pos} with only ${rows.length} rows: a frame went missing`);
        // Looking back over every row, folded as it is written: [this row, all up to here].
        // Rows only ever follow the ones before them, so the fold is what a full look back
        // would give, without making a long test quadratic.
        const row = (sum(x) * 17 + pos + flavour) % M, h = ((pos ? rows[pos - 1][1] : 7) * 131 + row) % M;
        rows[pos] = [row, h];
        for (let k = 0; k < D; k++) x[k] = (x[k] + h * (k + 3)) % M;
      } else {
        this.sums[i] = (this.sums[i] * 31 + sum(x) + i * 7 + pos + flavour) % M;
        for (let k = 0; k < D; k++) x[k] = (x[k] * 3 + this.sums[i] * (k + 1) + i) % M;
      }
    }
    return Float32Array.from(x);
  }
  _embed(id) { return Float32Array.from({ length: D }, (_, k) => ((id + 1) * (k * 53 + 11)) % M); }
  _input(src, c) { return src instanceof Float32Array ? src.subarray(c * D, (c + 1) * D) : this._embed(src[c]); }

  async embedRun(id, pos) { await this._work(1); this.x = this._layers(this._embed(id), pos, 0); this.pos = pos + 1; return this.x.slice(); }
  async runHidden(x, pos) { await this._work(1); this.x = this._layers(x, pos, 0); this.pos = pos + 1; return this.x.slice(); }
  async runPrompt(src, pos) {
    const n = src instanceof Float32Array ? src.length / D : src.length, out = new Float32Array(n * D), whole = Math.floor(n / 4) * 4;
    await this._work(n);
    for (let c = 0; c < n; c++) out.set(this._layers(this._input(src, c), pos + c, c < whole ? 1 : 0), c * D);
    this.x = out.slice((n - 1) * D); this.pos = pos + n;
    return out;
  }
  async runVerify(src, pos, part = null) {
    const n = src instanceof Float32Array ? src.length / D : src.length, out = new Float32Array(n * D);
    if (n > 16) throw new Error("verify runs are at most 16 wide");
    await this._work(n);
    this.undo = { pos, after: [] };
    for (let c = 0; c < n; c++) { out.set(this._layers(this._input(src, c), pos + c, 0), c * D); this.undo.after.push(this.sums.slice()); }
    this.x = out.slice((n - 1) * D); this.pos = pos + n;
    return out;
  }
  undoTo(keep) {
    if (!this.undo || keep < 1 || keep > this.undo.after.length) throw new Error("nothing to undo to " + keep);
    this.sums = this.undo.after[keep - 1].slice(); this.pos = this.undo.pos + keep;
  }
  mark(slot, pos = this.pos) { this.marks.set(slot, { pos, sums: this.sums.slice(), x: this.x?.slice() }); }
  rewind(slot) {
    const m = this.marks.get(slot);
    if (!m) throw new Error("no saved point " + slot);
    this.sums = m.sums.slice(); this.pos = m.pos; this.x = m.x?.slice();
    for (const [s, q] of [...this.marks]) if (q.pos > m.pos) this.marks.delete(s);
    // rows past the point are stale: make sure nobody reads them
    for (const r of this.rows) if (r.length > m.pos) r.length = m.pos;
    return m.pos;
  }
  forget(slot) { this.marks.delete(slot); }

  // 64 candidates, best first. The answer ends when the hash says so.
  _scores(x) {
    let h = 5; for (const v of x) h = (h * 257 + v) % M;
    const ids = [], used = new Set();
    const add = (id) => { if (!used.has(id)) { used.add(id); ids.push(id); } };
    if (h % this.answerLength === 0) add(301);
    if (h % 29 === 0) add(303);
    for (let j = 0; j < 60; j++) add(j % 9 === 5 ? 32 : 97 + (h * (j + 1) + j * j * 31) % 26);
    return { ids: Uint32Array.from(ids), vals: Float32Array.from(ids, (_, j) => 12 - j * 0.35), bad: 0 };
  }
  async topFromHidden(x) { if (!this.hasHead) throw new Error("no head here"); await null; return this._scores(x); }
  async stepAlone(id, pos) { return this._scores(await this.embedRun(id, pos)); }
  // like the real one: a long call is cut into runs of this engine's own width
  async promptAlone(ids, pos) { this.calls = (this.calls || 0) + 1; for (let i = 0; i < ids.length; i += this.promptWidth) await this.runPrompt(ids.slice(i, i + this.promptWidth), pos + i); }

  // the draft block's own memory: which token was paired with which position's hidden state
  fillDrafts(h, ids, at, pos, n) { for (let c = 0; c < n && ids[at + c + 1] !== undefined; c++) this.draftRows.set(pos + c + 1, ids[at + c + 1]); }
  async noteNext(id, pos) { this.draftRows.set(pos, id); }
  setHidden(h) { this.x = h.slice(); }
  async guess(next, pick, depth, chain = {}) {
    const pos = this.pos;
    return this._check(next, pick, Array.from({ length: depth }, (_, k) => this.oracle(pos + 1 + k)), chain);
  }
  async guessWith(next, pick, drafts, chain = {}) { return this._check(next, pick, drafts, chain); }
  async _check(next, pick, drafts, { runTrunk = null, onReject = null }) {
    const pos = this.pos, tokens = [next, ...drafts], K = drafts.length;
    const h = runTrunk ? await runTrunk(tokens, pos) : await this.runVerify(tokens, pos), out = [];
    let a = 0;
    for (let k = 0; k <= K; k++) { const t = pick(this._scores(h.subarray(k * D, (k + 1) * D))); out.push(t); if (k < K && t === drafts[k]) a++; else break; }
    if (a < K) { this.undoTo(a + 1); if (onReject) await onReject(a); }
    this.pos = pos + a + 1; this.x = h.slice(a * D, (a + 1) * D);
    return out;
  }
  dispose() { this.disposed = true; }
  // everything this device would compute the next token from
  fingerprint(upTo) { return JSON.stringify([this.sums.slice(this.lo), this.rows.slice(this.lo).map((r) => r.slice(0, upTo))]); }
}
