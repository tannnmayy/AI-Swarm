// The chain: hidden states going round the devices that hold the model.
//
//   host      embed, run my layers ──► worker ──► worker ──┐
//     ▲                                                    │
//     └── scores for the next token ◄── final hidden ◄─────┘
//
// Chain is the host's half, Stage a worker's. Between them they know three ways round:
//
//   prompt   Runs of known tokens. Several runs are under way at once: while a worker is
//            on the first, the host is already on the third. Every device is busy, so a
//            long prompt costs roughly what the slowest device alone would take.
//   step     One token, one lap. The next one depends on it, so nothing overlaps.
//   verify   A few guessed tokens in one lap, run so that each gets exactly the numbers
//            it would have got alone. The right ones are kept, the rest taken back.
//
// Everything a device must do to its memory (forget, take back, return to a saved point,
// save one) is an order written on the next frame, so it happens at the same place in
// the conversation on every device. No order is ever sent on its own.

import { packWire, packReturn, unpackWire, looksBad } from "./wire.js";

// Something in the chain stopped working. The conversation itself is intact on the host:
// room.js plans again and replays it (see `replay`).
export class ChainError extends Error {
  constructor(message, who = null) { super(message); this.name = "ChainError"; this.who = who; }
}

// Prompt runs under way at once. Enough to keep a handful of devices busy; more would only
// queue on the slowest one and delay the moment a Stop is felt.
const WINDOW = 4;
// The backstop for a device that answers its pings but not its work: a hung driver.
const STUCK_MS = 45000, STUCK_PER_TOKEN_MS = 400;
// One device alone reads fastest when it is handed several runs in one go. How many is
// decided by time, because nothing can be stopped or reported in between.
const STRETCH_MS = 1500, STRETCH_RUNS = 8;

const lastOf = (h, D) => h.slice(h.length - D);

// ---------------------------------------------------------------- the host's half
export class Chain {
  // workers: device ids in layer order after the host. send(id, frame) -> false when the
  // link is gone. frameWidth: tokens per prompt run, the same for every device.
  constructor({ engine, workers = [], deal = 1, enc = "f32", send, frameWidth = null, onFlow = null, onLap = null, onRun = null }) {
    this.engine = engine;
    this.workers = workers;
    this.deal = deal & 0xffff;
    this.enc = enc;
    this.send = send;
    this.width = frameWidth || engine.promptWidth;
    this.onFlow = onFlow; this.onLap = onLap; this.onRun = onRun;
    this.waiting = new Map();                  // lap number -> { resolve, reject, ... }
    this.lap = 0;
    this.orders = {};
    this.hidden = null;                        // the final hidden state of the last position
    this.dead = null;
    this.drafts = true;                        // keep the draft block's memory filled
    this._watch = setInterval(() => this._stuck(), 2000);
  }
  get solo() { return this.workers.length === 0; }

  // ------------------------------------------------ orders
  reset() { this.engine.reset(); this.hidden = null; this.orders = { reset: true }; }
  // To a saved point. Whatever was still to be taken back is part of what is abandoned.
  rewind(slot, hidden = null) {
    this.engine.rewind(slot);
    this.hidden = hidden;
    if (!this.solo) this.orders = { ...(this.orders.reset ? { reset: true } : {}), rewind: slot };
  }

  // ------------------------------------------------ laps
  _check() { if (this.dead) throw this.dead; }
  _lap(t, pos, n, h, { all = false, mark = null } = {}) {
    this._check();
    if (looksBad(h)) throw new Error(`the numbers this device produced at position ${pos} are not finite`);
    const lap = (this.lap = (this.lap % 0xffff) + 1), t0 = performance.now();
    const orders = this.orders;
    this.orders = {};
    const p = new Promise((resolve, reject) => this.waiting.set(lap, { resolve, reject, t0, n, pos, t }));
    p.catch(() => {});                         // several are awaited later than they may fail
    const data = packWire(h, this.enc);
    if (!this.send(this.workers[0], { t, pos, n, deal: this.deal, lap, all, mark, ...orders, data })) {
      this.fail(new ChainError("the link to the next device is gone", this.workers[0]));
    }
    this.onFlow?.({ to: this.workers[0], bytes: data.byteLength, n, kind: t });
    return p;
  }
  // The last device's answer.
  answer(from, f) {
    if (f.deal !== this.deal) return;
    const w = this.waiting.get(f.lap);
    if (!w || from !== this.workers.at(-1)) return;
    this.waiting.delete(f.lap);
    const ms = performance.now() - w.t0;
    this.onFlow?.({ from, bytes: f.data.byteLength, n: w.n, kind: "return" });
    this.onLap?.({ ms, n: w.n, kind: w.t });
    const h = unpackWire(f.data, f.enc, f.n);
    if (looksBad(h)) { w.reject(new ChainError("a device in the chain returned numbers that are not finite", from)); return; }
    this.heard = performance.now();
    w.resolve(h);
  }
  // One lost lap means the devices no longer agree on where the conversation is, so they
  // all fail and the chain is over. The room builds another.
  fail(err) {
    if (this.dead) return;
    this.dead = err instanceof Error ? err : new ChainError(String(err));
    for (const w of this.waiting.values()) w.reject(this.dead);
    this.waiting.clear();
  }
  _stuck() {
    if (!this.waiting.size) return;
    const w = this.waiting.values().next().value, since = Math.max(w.t0, this.heard || 0);
    if (performance.now() - since > STUCK_MS + STUCK_PER_TOKEN_MS * w.n) this.fail(new ChainError("the chain did not answer in time"));
  }
  close() { clearInterval(this._watch); this.fail(new ChainError("the chain was replaced")); }

  // ------------------------------------------------ runs of known tokens
  //
  // items: [{ t: "prompt" | "verify", at, n, mark? }] over `ids`; at 0 is position `pos`.
  // Resolves to how many tokens went in, which is fewer than asked for only when stopped.
  async _pump(ids, pos, items, { onProgress = null, aborted = null } = {}) {
    const E = this.engine, D = E.hidden, back = [], fill = this.drafts && E.canDraft;
    let done = 0, perRun = Infinity;
    const land = async () => {
      const f = back.shift(), h = await f.lap;
      // Between two of the host's own runs, never during one: both use the same buffers.
      if (fill) E.fillDrafts(h, ids, f.at, pos + f.at, f.n);
      this.hidden = lastOf(h, D);
      done = f.at + f.n;
      onProgress?.(done, ids.length);
    };
    for (let k = 0; k < items.length; k++) {
      let it = items[k];
      if (aborted?.()) break;
      this._check();
      if (this.solo && it.t === "prompt" && E.promptAlone) {
        // The engine cuts a long call into runs of its own width, so whole runs of exactly
        // that width can go in together and are computed as if they had come one by one.
        let n = it.n, last = it;
        for (let runs = 1; runs < STRETCH_RUNS && !last.mark && last.n === E.promptWidth && (runs + 1) * perRun < STRETCH_MS; runs++) {
          const next = items[k + 1];
          if (next?.t !== "prompt" || next.at !== last.at + last.n) break;
          n += next.n; last = next; k++;
        }
        it = { ...last, at: it.at, n };
      }
      const part = ids.slice(it.at, it.at + it.n), at = pos + it.at;
      if (this.solo) {
        if (it.t === "prompt" && E.promptAlone) {
          const t0 = performance.now();
          await E.promptAlone(part, at);
          perRun = Math.max(1, (performance.now() - t0) * this.width / it.n);
          // the draft block pairs each position with the token after it; for a run's last
          // position that token is in the next run
          const after = ids[it.at + it.n];
          if (fill && after !== undefined) await E.noteNext(after, at + it.n);
        } else { const h = it.t === "prompt" ? await E.runPrompt(part, at) : await E.runVerify(part, at); this.hidden = lastOf(h, D); }
        if (it.mark) E.mark(it.mark, at + it.n);
        done = it.at + it.n;
        onProgress?.(done, ids.length);
        continue;
      }
      const h = it.t === "prompt" ? await E.runPrompt(part, at) : await E.runVerify(part, at);
      if (it.mark) E.mark(it.mark, at + it.n);
      const f = { at: it.at, n: it.n, landed: false, lap: this._lap(it.t, at, it.n, h, { all: fill, mark: it.mark }) };
      f.lap.then(() => { f.landed = true; }, () => { f.landed = true; });
      back.push(f);
      while (back.length && (back.length >= WINDOW || back[0].landed)) await land();
    }
    while (back.length) await land();
    return done;
  }

  // Feed tokens nobody has seen yet. Returns { fed, scores, frames }: scores for the token
  // after the last one (unless not wanted, or stopped early), and how the run was cut,
  // which is what a replay needs to repeat it exactly.
  async prompt(ids, pos, { mark = null, need = true, onProgress = null, aborted = null } = {}) {
    const E = this.engine, items = [], frames = [];
    // A device that holds the whole model gets its scores by running the last token on the
    // single-token path, so that token is not part of a run.
    const alone = this.solo && E.stepAlone && need, n = ids.length - (alone ? 1 : 0);
    for (let at = 0; at < n; at += this.width) items.push({ t: "prompt", at, n: Math.min(this.width, n - at) });
    if (items.length && !alone) items.at(-1).mark = mark;
    const fed = await this._pump(ids, pos, items, { onProgress, aborted });
    for (const it of items) if (it.at + it.n <= fed) frames.push([pos + it.at, pos + it.at + it.n]);
    if (fed < n) return { fed, scores: null, frames };
    if (alone) {
      const scores = await E.stepAlone(ids[n], pos + n);
      if (mark) E.mark(mark, pos + n + 1);
      onProgress?.(ids.length, ids.length);
      return { fed: ids.length, scores, frames };
    }
    return { fed, scores: need ? await E.topFromHidden(this.hidden) : null, frames };
  }

  // Rebuild every device's memory of a conversation, with the arithmetic it was first
  // built with. Runs are repeated as the same runs. Tokens that were written one at a time
  // go in as verify runs, sixteen to a lap: same numbers, a fraction of the time.
  async replay(ids, frames, marks = [], { onProgress = null } = {}) {
    const items = [], step = this.engine.verifyWidth, at = new Map(marks.map((m) => [m.pos, m.slot]));
    const singles = (from, to) => {
      while (from < to) {
        // a saved point may sit between two of them
        let n = Math.min(step, to - from);
        for (let k = 1; k < n; k++) if (at.has(from + k)) { n = k; break; }
        items.push({ t: "verify", at: from, n, mark: at.get(from + n) ?? null });
        from += n;
      }
    };
    let p = 0;
    for (const [s, e] of frames) { singles(p, s); items.push({ t: "prompt", at: s, n: e - s, mark: at.get(e) ?? null }); p = e; }
    singles(p, ids.length);
    this.reset();
    if (items.length) await this._pump(ids, 0, items, { onProgress });
  }

  // ------------------------------------------------ one token
  async step(id, pos) {
    const E = this.engine;
    this._check();
    if (E.canDraft && this.drafts) { if (this.hidden) E.setHidden(this.hidden); await E.noteNext(id, pos); }
    if (this.solo && E.stepAlone) { this.hidden = null; return E.stepAlone(id, pos); }
    const t0 = performance.now();
    let h = await E.embedRun(id, pos);
    if (!this.solo) {
      this.onRun?.({ ms: performance.now() - t0, n: 1, kind: "step" });
      h = await this._lap("step", pos, 1, h);
    }
    this.hidden = h;
    return E.topFromHidden(h);
  }

  // ------------------------------------------------ guessed tokens
  //
  // `next` is chosen but not yet fed; it belongs at `pos`. The result starts with the
  // token after it. All but the last of what comes back have been fed.
  _trunk() {
    if (this.solo) return {};
    return {
      preTrunk: true,                          // the engine may run the host's layers with the guesses
      runTrunk: async (tokens, pos, ready = null) => {
        const h = ready?.hs || await this.engine.runVerify(tokens, pos);
        return this._lap("verify", pos, tokens.length, h, { all: true });
      },
      onReject: async (k) => { this.orders = { ...this.orders, undo: k + 1 }; },
    };
  }
  async guess(next, pos, pick, depth) {
    this._check();
    if (!this.solo && this.hidden) this.engine.setHidden(this.hidden);
    this.engine.pos = pos;
    this.hidden = null;                        // the engine keeps it from here on
    return this.engine.guess(next, pick, depth, this._trunk());
  }
  async guessWith(next, pos, pick, drafts) {
    this._check();
    if (!this.solo && this.hidden) this.engine.setHidden(this.hidden);
    this.engine.pos = pos;
    this.hidden = null;
    return this.engine.guessWith(next, pick, drafts, this._trunk());
  }
}

// ---------------------------------------------------------------- a worker's half
export class Stage {
  constructor({ engine, deal, next = null, host, enc, send, onRun = null, onFlow = null, onFail = null }) {
    this.engine = engine; this.deal = deal & 0xffff; this.next = next; this.host = host; this.enc = enc;
    this.send = send; this.onRun = onRun; this.onFlow = onFlow; this.onFail = onFail;
    // Strictly one after another: frames arrive while the GPU is still on the last one,
    // and the running summaries depend on the order they are applied in.
    this.tail = Promise.resolve();
    this.closed = false; this.depth = 0;
  }
  push(from, f) {
    if (this.closed || f.deal !== this.deal || f.t === "ret") return;
    this.depth++;
    this.tail = this.tail.then(() => (this.closed ? null : this._run(from, f)))
      .catch((e) => { this.closed = true; this.onFail?.(e); })
      .finally(() => { this.depth--; });
  }
  async _run(from, f) {
    const E = this.engine, D = E.hidden, x = unpackWire(f.data, f.enc);
    if (x.length !== f.n * D) throw new Error(`a frame of ${x.length} numbers for ${f.n} positions of ${D}`);
    if (looksBad(x)) throw new Error("the numbers that arrived are not finite");
    this.onFlow?.({ from, bytes: f.data.byteLength, n: f.n, kind: f.t });
    if (f.reset) E.reset();
    if (f.undo != null) E.undoTo(f.undo);
    if (f.rewind) E.rewind(f.rewind);
    const t0 = performance.now();
    const out = f.t === "step" ? await E.runHidden(x, f.pos) : f.t === "prompt" ? await E.runPrompt(x, f.pos) : await E.runVerify(x, f.pos);
    if (f.mark) E.mark(f.mark, f.pos + f.n);
    if (this.closed) return;
    this.onRun?.({ ms: performance.now() - t0, n: f.n, kind: f.t });
    const same = { pos: f.pos, deal: this.deal, lap: f.lap };
    const ok = this.next
      ? this.send(this.next, { ...same, t: f.t, n: f.n, all: f.all, reset: f.reset, undo: f.undo, rewind: f.rewind, mark: f.mark, data: packWire(out, this.enc) })
      : this.send(this.host, { ...same, t: "ret", n: f.all ? f.n : 1, ...(f.all && f.t === "prompt" ? packReturn(out, f.n, this.enc) : { data: packWire(f.all || f.n === 1 ? out : out.subarray((f.n - 1) * D), this.enc) }) });
    if (!ok) throw new Error("the link to the next device is gone");
    this.onFlow?.({ to: this.next || this.host, bytes: out.byteLength, n: f.n, kind: this.next ? f.t : "return" });
  }
  // Waits for the frame being computed, so the engine is not pulled out from under it.
  async close() { this.closed = true; await this.tail; }
}
