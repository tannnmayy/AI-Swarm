// The conversation: what was said, as text for people and as tokens for the model.
//
// The devices' memories hold one run of tokens. The conversation holds turns. This file
// keeps the two in step. Every change -- a new question, an edited one, an answer
// written again, an old part dropped -- is expressed the same way: "this is the run of
// tokens the memories should hold now". planMove() then finds the longest part that is
// already there and says where to go back to and what to feed.
//
// Two properties of these models shape it:
//
//   - They are trained to see earlier answers without the thinking that led to them. So
//     when an answer is finished, the room returns to the point just before it and feeds
//     back only what was said. The thinking costs its tokens once, not in every later
//     turn, which is most of what makes a long conversation fit.
//   - A memory can only return to points that were saved (see mark() in engine/hybrid.mjs),
//     so one is saved in front of every answer.

export const SYSTEM = "You are a helpful assistant.";

let uid = 0;
const newId = () => `t${Date.now().toString(36)}${(++uid).toString(36)}`;

const commonPrefix = (a, b) => {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return i;
  return n;
};

// Saved points live in numbered slots on every device. Slot 1 keeps the system prompt;
// the rest go round, newest replacing oldest.
const SYSTEM_SLOT = 1, FIRST_SLOT = 2, SLOTS = 4;
export const SAVED_POINTS = SLOTS + 1;           // what each device sets memory aside for

export class Conversation {
  // text: engine/text.mjs. thinking: the model can think first. opensThinking: its
  // template writes the opening <think> itself (Qwen3.5) instead of leaving it to the
  // model (Qwen3).
  constructor({ text, system = SYSTEM, thinking = false, opensThinking = false }) {
    this.text = text; this.system = system; this.thinking = thinking; this.opensThinking = opensThinking;
    this.turns = [];             // { id, role, by, text, ids?, thinking?, keep?, stats?, stopped? }
    this.dropped = 0;            // turns that no longer fit in the window
    // what every device's memory holds right now
    this.fed = [];
    this.frames = [];            // [start, end) of every run fed through the prompt kernels
    this.marks = [];             // { slot, pos, hidden }, oldest first
    this._slot = 0;
    const T = text, sp = (n) => T.special(n);
    this.START = sp("<|im_start|>"); this.END = sp("<|im_end|>");
    this.NL = T.encode("\n");
    this.ASSISTANT = [this.START, ...T.encode("assistant\n")];
    this.CLOSE = [this.END, ...this.NL];
    this.THINK = T.has("<think>") ? sp("<think>") : null;
    this.UNTHINK = T.has("</think>") ? sp("</think>") : null;
  }

  get pos() { return this.fed.length; }

  // ------------------------------------------------ as tokens
  systemIds() { return [this.START, ...this.text.encode("system\n" + this.system), ...this.CLOSE]; }
  // Documents come first and the question last: that is where a model expects it, and it
  // keeps the question next to the answer however long the document is.
  _user(t) {
    if (t.ids) return t.ids;
    const docs = (t.files || []).map((f) => `<document name="${f.name.replace(/["\n<>]/g, " ")}">\n${f.text ?? "(Its text was on a device that has left.)"}\n</document>\n\n`).join("");
    // concat, not spread: a long document has more tokens than a call takes arguments
    return (t.ids = [this.START].concat(this.text.encode("user\n" + docs + t.text), this.CLOSE));
  }
  // What precedes an answer after "assistant\n". Without thinking, the template shows the
  // model an empty thought so that it goes straight to answering.
  opener(think) {
    if (!this.thinking || this.THINK === null) return [];
    if (think) return this.opensThinking ? [this.THINK, ...this.NL] : [];
    return [this.THINK, ...this.text.encode("\n\n"), this.UNTHINK, ...this.text.encode("\n\n")];
  }
  // Everything said so far, from the first turn that still fits, optionally up to a turn.
  render(upTo = this.turns.length) {
    let out = this.systemIds();
    for (let i = this.dropped; i < upTo; i++) {
      const t = this.turns[i];
      if (t.role === "user") out = out.concat(this._user(t));
      else out = out.concat(this.ASSISTANT, t.keep || [], t.ids, this.CLOSE);
    }
    return out;
  }
  // The run of tokens that asks the model for its next answer. The saved point goes at
  // `mark`, right after "assistant\n" and before anything that depends on thinking.
  question(think) {
    const ids = [...this.render(), ...this.ASSISTANT], open = this.opener(think);
    return { ids: [...ids, ...open], mark: ids.length, open };
  }

  // ------------------------------------------------ turns
  // files: [{ name, text }], documents that belong to the question
  addUser(text, by, files = []) {
    const t = { id: newId(), role: "user", by, text, ...(files.length ? { files } : {}) };
    this.turns.push(t);
    return t;
  }
  addAnswer() {
    const t = { id: newId(), role: "assistant", by: null, text: "", thinking: "", ids: [], streaming: true, stats: null };
    this.turns.push(t);
    return t;
  }
  // Drop turn i and everything after it.
  cutFrom(i) { this.turns.length = Math.max(0, i); this.dropped = Math.min(this.dropped, this.turns.length); }

  // An answer is finished: keep what was said and forget how it was arrived at.
  // written: the token ids of the whole answer. Returns true when the memories now hold
  // something the conversation no longer contains.
  finish(turn, written, think) {
    const open = this.opener(think);
    let ids = written;
    const cut = this.UNTHINK === null ? -1 : written.lastIndexOf(this.UNTHINK);
    const thought = think && this.thinking;
    if (thought) ids = cut >= 0 ? written.slice(cut + 1) : [];
    // the blank line between a thought and its answer belongs to neither
    let k = 0;
    if (thought) while (k < ids.length && !this.text.decode([ids[k]]).trim()) k++;
    turn.ids = ids.slice(k);
    turn.keep = thought ? null : open;
    turn.streaming = false;
    return thought;
  }

  // ------------------------------------------------ the window
  //
  // Make room for `need` more tokens by letting go of the oldest turns, whole exchanges at
  // a time and well past the minimum, so that it happens once in a long while instead of
  // on every question. Returns how many turns were let go.
  fit(limit, need) {
    const before = this.dropped, size = () => this.render().length + this.ASSISTANT.length + need;
    if (size() <= limit) return 0;
    const target = Math.floor(limit * 0.6);
    while (this.dropped < this.turns.length - 1 && size() > target) {
      this.dropped++;
      while (this.dropped < this.turns.length - 1 && this.turns[this.dropped].role !== "user") this.dropped++;
    }
    return this.dropped - before;
  }

  // ------------------------------------------------ moving the memories
  //
  // What to do so that they hold `ids`: { rewind: mark | null, reset, feed: [...], from }.
  // again: at least the last token has to be fed even if it is already there, because
  // someone is about to read the scores that come out after it.
  planMove(ids, again = false) {
    const same = Math.min(commonPrefix(this.fed, ids), again ? ids.length - 1 : Infinity);
    if (same === this.fed.length) return { rewind: null, reset: false, from: same, feed: ids.slice(same) };
    let best = null;
    for (const m of this.marks) if (m.pos <= same && (!best || m.pos > best.pos)) best = m;
    return best ? { rewind: best, reset: false, from: best.pos, feed: ids.slice(best.pos) } : { rewind: null, reset: true, from: 0, feed: ids };
  }
  // The bookkeeping that goes with each thing done to the memories.
  wentTo(pos) {
    this.fed.length = pos;
    this.frames = this.frames.filter(([, e]) => e <= pos);
    this.marks = this.marks.filter((m) => m.pos <= pos);
  }
  // concat, not push(...ids): a long prompt has more tokens than a call takes arguments
  tookIn(ids, frames = []) { this.fed = this.fed.concat(ids); this.frames.push(...frames); }
  nextSlot() { return FIRST_SLOT + this._slot % SLOTS; }
  marked(pos, hidden, slot) {
    if (slot !== SYSTEM_SLOT) this._slot++;
    this.marks = this.marks.filter((m) => m.slot !== slot && m.pos !== pos);
    this.marks.push({ slot, pos, hidden });
  }
  clear() { this.turns = []; this.dropped = 0; this.fed = []; this.frames = []; this.marks = []; this._slot = 0; }

  // ------------------------------------------------ as text
  // Splits an answer into thought and speech as it is written.
  reader(think) {
    const T = this.text, dec = T.decoder();
    let inside = think && this.thinking && this.opensThinking, started = false;
    return {
      push: (id) => {
        if (id === this.THINK) { inside = true; return null; }
        if (id === this.UNTHINK) { inside = false; started = false; return null; }
        let s = dec.push(id);
        if (!s) return null;
        if (!started) { s = s.replace(/^\s+/, ""); if (!s) return null; started = true; }     // no leading blank lines
        return { kind: inside ? "thinking" : "answer", text: s };
      },
      end: () => { const s = dec.end(); return s ? { kind: inside ? "thinking" : "answer", text: s } : null; },
    };
  }

  // What a device that arrives later is shown, and what survives a reload of the host.
  save() {
    return { system: this.system, dropped: this.dropped, turns: this.turns.map(({ id, role, by, text, files, thinking, ids, keep, stats, stopped, streaming }) => ({ id, role, by, text, files, thinking, ids: role === "assistant" ? ids : undefined, keep, stats, stopped: streaming ? "failed" : stopped })) };
  }
  restore(s) {
    this.clear(); this.system = s.system || this.system; this.dropped = s.dropped || 0; this.turns = (s.turns || []).map((t) => ({ ...t, streaming: false }));
    for (const t of this.turns) if (t.role === "assistant") {
      // cut off while it was being written: what was said is known only as text
      if (!t.ids?.length && t.text) t.ids = this.text.encode(t.text);
      t.ids ||= []; t.keep ||= t.thinking ? null : this.opener(false);
    }
  }
}

export { SYSTEM_SLOT };
