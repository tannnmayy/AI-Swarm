// The host's work: taking questions, writing answers, keeping the conversation going.
//
// Everything here runs on one device, the one holding the word table and the output head.
// It speaks to the rest of the chain only through room/chain.js, and it assumes that any
// call into the chain can fail because a device has left. When one does, the room mends
// the chain and replays the conversation (Room.heal), and the work carries on from the
// token it had reached. Nothing already shown is ever taken back or changed.

import { ChainError } from "./chain.js";
import { Conversation, SYSTEM_SLOT } from "./conversation.js";
import { Guesser, lookAhead } from "./guess.js";
import { sampleToken, describeSampling } from "./sampling.js";

// Below this many free positions a turn is refused rather than started. An answer that
// has to stop after a dozen tokens is not an answer.
const MIN_ANSWER = 256;
// Positions kept clear at the end of the window: a guess run writes a few tokens past the
// one it keeps.
const TAIL = 24;

// The same words asked again should not get the same answer again, and still be exactly
// repeatable: the retry number is folded into the seed.
const reseed = (seed, retry) => (retry ? (Math.imul(seed ^ (retry * 0x9e3779b9), 0x7feb352d) >>> 0) : seed);

export class Host {
  constructor({ room, text, descriptor, saved = null }) {
    this.room = room;
    this.text = text;
    this.descriptor = descriptor;
    this.convo = new Conversation({ text, thinking: !!descriptor.thinking, opensThinking: descriptor.engineKind === "hybrid-gguf" });
    if (saved) this.convo.restore(saved);
    this.chain = null;
    this.guesser = null;
    this.current = null;              // the answer being written
    this.tail = Promise.resolve();    // one thing at a time, in the order it was asked for
    this.queued = 0;
  }

  get busy() { return this.queued > 0; }
  get window() { return this.room.engine?.maxSeq || this.room.ctx || 0; }
  context() {
    const limit = Math.max(0, this.window - TAIL), used = this.convo.pos;
    return { used, limit, frac: limit ? Math.min(1, used / limit) : 0, turns: this.convo.turns.length, dropped: this.convo.dropped };
  }

  _do(fn) {
    this.queued++;
    const p = this.tail.then(fn).finally(() => { this.queued--; });
    this.tail = p.catch(() => {});
    return p;
  }

  // Called with every new arrangement of the chain.
  attach(chain) {
    this.chain = chain;
    this.guesser = new Guesser({ canDraft: this.room.engine.canDraft, solo: chain.solo,
      // Checking guesses runs several words at once. Where experts have to be fetched that
      // means several times the fetching, which costs more than guessing can win.
      enabled: this.room.settings.guessAhead && !this.room.spill?.length });
    chain.drafts = this.guesser.arms.length > 1;
  }
  // Bring a fresh chain to where the conversation is.
  async replay(onProgress) {
    const c = this.convo;
    if (!c.fed.length) { this.chain.reset(); return; }
    await this.chain.replay(c.fed, c.frames, c.marks, { onProgress });
    // the hidden states kept with saved points were computed by the old arrangement
    for (const m of c.marks) if (m.pos === c.fed.length) m.hidden = this.chain.hidden;
  }

  // Run something that needs the chain, mending it as often as devices leave.
  async _steady(fn) {
    for (;;) {
      try { return await fn(this.chain); }
      catch (e) {
        if (!(e instanceof ChainError) && !this.chain?.dead) throw e;
        if (!(await this.room.heal(e))) throw e;
      }
    }
  }

  // ---------------------------------------------------------------- moving the memories
  // Make every device's memory hold exactly `ids`, keeping what it can. Returns scores for
  // the next token when wanted, or null when stopped on the way.
  async _hold(ids, { mark = null, need = false, onProgress = null, aborted = null } = {}) {
    const c = this.convo;
    for (;;) {
      if (!c.planMove(ids, need).feed.length) return true;
      const got = await this._steady(async (chain) => {
        const m = c.planMove(ids, need);                   // healing may have changed what is held
        if (m.reset) { chain.reset(); c.wentTo(0); }
        else if (m.rewind) { chain.rewind(m.rewind.slot, m.rewind.hidden); c.wentTo(m.rewind.pos); }
        const from = c.pos, feed = ids.slice(from);
        // stop at the saved point: a mark can only be made where a run ends
        const cut = mark !== null && mark > from ? mark - from : feed.length;
        const first = from === 0 && cut > c.systemIds().length ? c.systemIds().length : null;
        const n = first ?? cut, part = feed.slice(0, n), last = n === feed.length;
        const slot = first ? SYSTEM_SLOT : from + n === mark ? c.nextSlot() : null;
        const r = await chain.prompt(part, from, {
          mark: slot, need: need && last, aborted,
          onProgress: onProgress && ((d) => onProgress(from + d, ids.length)),
        });
        c.tookIn(part.slice(0, r.fed), r.frames);
        if (slot && r.fed === n) c.marked(from + n, chain.hidden, slot);
        return { scores: r.scores, stopped: r.fed < n, last };
      });
      if (got.stopped) return null;
      if (got.last) return need ? got.scores : true;
    }
  }

  // ---------------------------------------------------------------- questions
  ask(text, { by = "you", think = false, files = [] } = {}) {
    return this._do(async () => {
      this.convo.addUser(text, by, files);
      this.room.chatChanged();
      await this._write({ think });
    });
  }
  // Another answer to the last question.
  regenerate({ think = false } = {}) {
    return this._do(async () => {
      const c = this.convo, i = c.turns.map((t) => t.role).lastIndexOf("user");
      if (i < 0) return;
      const retry = (c.turns[i].retry = (c.turns[i].retry || 0) + 1);
      c.cutFrom(i + 1);
      this.room.chatChanged();
      await this._write({ think, retry });
    });
  }
  // Change a question and carry on from there.
  edit(id, text, { think = false } = {}) {
    return this._do(async () => {
      const c = this.convo, i = c.turns.findIndex((t) => t.id === id && t.role === "user");
      if (i < 0) return;
      const { by, files } = c.turns[i];
      c.cutFrom(i);
      c.addUser(text, by, files);
      this.room.chatChanged();
      await this._write({ think });
    });
  }
  stop() { if (this.current) this.current.stop = true; }
  clear() {
    this.stop();
    return this._do(async () => {
      this.convo.clear();
      if (this.chain && !this.chain.dead) this.chain.reset();
      this.room.chatChanged();
    });
  }

  // ---------------------------------------------------------------- one answer
  async _write({ think, retry = 0 }) {
    const c = this.convo, room = this.room, T = this.text, now = () => performance.now();
    think = think && c.thinking;
    const sampling = room.samplingFor(think), seed = reseed(room.seed, retry);
    const limit = this.window - TAIL;
    const letGo = c.fit(limit, Math.max(MIN_ANSWER, Math.min(2048, limit >> 2)));
    if (letGo) room.toast(`The conversation outgrew its window. The oldest ${letGo} messages are no longer in the model's memory.`, "info");
    const q = c.question(think);
    if (q.ids.length + MIN_ANSWER > limit) {
      c.turns.pop();
      room.chatChanged();
      const en = (n) => n.toLocaleString("en");
      room.toast(`That needs about ${en(q.ids.length + MIN_ANSWER)} tokens and this room's window holds ${en(limit)}. Load the model with a longer window, or send less at once.`, "error");
      return;
    }

    const turn = c.addAnswer(), a = (this.current = { turn, stop: false });
    const read = c.reader(think), written = [], seen = new Set();
    turn.stats = { tokens: 0, promptTokens: 0, promptMs: 0, ms: 0, tps: 0, guessed: 0 };
    room.setPhase("answering");
    room.chatChanged();

    // The draw for a position depends on the seed, the position and the scores, nothing
    // else. -1 stands for "the answer ends here": it matches no guess, so a run of
    // guesses can never be accepted past the end of the answer.
    let at = 0;
    const draw = (scores) => {
      const id = sampleToken(scores, sampling, { seed, pos: at++, seen });
      if (id === c.END) return -1;
      seen.add(id);
      return id;
    };
    // Lets the engine rank on the GPU and hand over only the best few (room/sampling.js).
    draw.gpu = { kind: "topk", k: 64, temp: 1 };

    let why = "eos";
    try {
      const t0 = now(), held = c.planMove(q.ids, true).from;
      turn.stats.promptTokens = q.ids.length - held;
      let scores = await this._hold(q.ids, {
        mark: q.mark, need: true, aborted: () => a.stop,
        onProgress: (d) => room.progress({ kind: "reading", done: Math.max(0, d - held), total: q.ids.length - held }),
      });
      turn.stats.promptMs = Math.round(now() - t0);
      room.progress(null);
      if (scores === null) why = "stopped";
      else {
        at = c.pos;
        const cap = Math.min(this.descriptor.maxTokensDefault || 1024, limit - c.pos);
        let next = draw(scores), whole = false;
        scores = null;
        const tWrite = now();
        // ids: tokens to show; the first `guessed` of them were guesses that proved right
        const emit = (ids, how, guessed) => {
          const parts = [];
          ids.forEach((id, i) => {
            written.push(id);
            const p = read.push(id);
            if (!p) return;
            if (p.kind === "thinking") turn.thinking += p.text; else turn.text += p.text;
            parts.push({ ...p, guessed: i < guessed ? how : 0 });
          });
          turn.stats.tokens = written.length;
          turn.stats.ms = Math.round(now() - tWrite);
          turn.stats.tps = +(written.length / Math.max(0.001, (now() - tWrite) / 1000)).toFixed(1);
          if (parts.length) room.wrote(turn, parts);
        };
        if (next >= 0) emit([next], 0, 0);
        while (next >= 0) {
          if (a.stop) { why = "stopped"; break; }
          const left = Math.min(cap - written.length, limit - c.pos);
          if (left < 1) { why = c.pos >= limit - 1 ? "window" : "length"; break; }
          const got = await this._steady(async (chain) => {
            const g = this.guesser, pos = c.pos, t = now();
            at = pos + 1;
            const copy = g.enabled && left > 2 && this.room.engine.guessWith
              ? lookAhead(c.fed.concat(next), Math.min(left - 1, whole ? this.room.engine.maxDrafts || 7 : Math.min(7, this.room.engine.maxDrafts || 7))) : [];
            if (copy.length >= 2) {
              const ids = await chain.guessWith(next, pos, draw, copy);
              g.noteCopy(copy.length, ids.length);
              whole = ids.length === copy.length + 1;      // a copy in progress: take longer runs
              return { ids, how: 2 };
            }
            whole = false;
            const depth = Math.min(g.depth(), left - 1);
            const ids = depth > 0 ? await chain.guess(next, pos, draw, depth) : [draw(await chain.step(next, pos))];
            g.note(depth > 0 ? depth : 0, ids.length, now() - t);
            chain.drafts = g.worthIt;
            return { ids, how: 1 };
          });
          // everything but the last of them is in the memories now
          c.tookIn([next, ...got.ids.slice(0, -1)]);
          next = got.ids.at(-1);
          turn.stats.guessed += got.ids.length - 1;           // all but the last were guesses that held
          const shown = next < 0 ? got.ids.slice(0, -1) : got.ids;
          if (shown.length) emit(shown, got.how, got.ids.length - 1);
        }
        const end = read.end();
        if (end) { if (end.kind === "thinking") turn.thinking += end.text; else turn.text += end.text; }
      }
    } catch (e) {
      why = "failed";
      room.log("error", e.message);
      room.toast(e.message, "error");
    }

    turn.stopped = why === "eos" ? null : why;
    turn.stats.sampling = describeSampling(sampling); turn.stats.seed = seed;
    const rethink = c.finish(turn, written, think);
    this.current = null;
    room.answered(turn);
    // Tidy up while the person reads: go back to before the thought and take in only the
    // answer. If this fails the next question simply does it.
    if (rethink && why !== "failed") {
      const ids = c.render().slice(0, -c.CLOSE.length);
      await this._hold(ids).catch((e) => room.log("info", "tidying up: " + e.message));
      room.changed();
    }
  }
}
