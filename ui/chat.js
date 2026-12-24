// The conversation: turns, a live answer, the thinking that came before it, and a
// scroll position that belongs to the reader.
//
// state().chat is the truth and arrives at most once a frame; "token" events fill the
// gaps between two states. The page therefore never decides what was said, it only
// catches up, and a device that joins halfway sees the same conversation as the rest.

import { LiveMarkdown } from "./markdown.js";
import { count, element, html, patch, plural, rate, seconds } from "./dom.js";
import { icon } from "./icons.js";

const ENDED = {
  stopped: "Stopped here.",
  window: "The window ran out here. Start a new chat, or load the model with a longer window.",
  length: "This answer reached its length limit. Ask it to continue and it will.",
  failed: "The room stopped before this was finished. Try again picks it up.",
};

// How long until a long question has been read. Every token looks back over all before it,
// so reading slows down as it goes: time grows with the square of the length as well as
// with the length. Two points of the way so far give both parts.
export function timeLeft(marks, total) {
  const [n, t] = marks.at(-1) || [0, 0], half = marks.reduce((a, m) => (Math.abs(m[0] - n / 2) < Math.abs(a[0] - n / 2) ? m : a), [Infinity, 0]);
  if (marks.length < 4 || !(half[0] > 0) || half[0] >= n) return null;
  const b = Math.max(0, (t / n - half[1] / half[0]) / (n - half[0])), a = Math.max(0, t / n - b * n);
  return a * total + b * total * total - t;
}

// about 3,000 characters on a printed page
const pages = (chars) => (chars < 4500 ? count(chars) + " characters" : plural(Math.round(chars / 3000), "page"));

export class Chat {
  constructor({ scroller, list, jump, say, actions }) {
    Object.assign(this, { scroller, list, jump, say, actions });
    this.views = new Map();
    this.marking = true;
    this.stick = true;
    this.dirty = new Set();

    // Follow the answer only while the reader is at the end of it. The moment they
    // scroll up to read something, the page holds still.
    scroller.addEventListener("scroll", () => {
      const far = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
      this.stick = far < 60;
      this.jump.hidden = far < 240 || !this.views.size;
    }, { passive: true });
    jump.addEventListener("click", () => this.toEnd(true));
    list.addEventListener("click", (e) => this.click(e));
    list.addEventListener("keydown", (e) => {
      if (!e.target.matches(".edit textarea")) return;
      if (e.key === "Escape") { e.stopPropagation(); this.edit(null); }
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); this.saveEdit(e.target.closest(".turn").dataset.key); }
    });
    new ResizeObserver(() => { if (this.stick) this.toEnd(); }).observe(list);
  }

  toEnd(smooth = false) { this.scroller.scrollTo({ top: this.scroller.scrollHeight, behavior: smooth ? "smooth" : "auto" }); }

  // ------------------------------------------------------------ state in
  sync(state) {
    this.state = state;
    const me = state.devices.find((d) => d.self), seen = new Set();
    const busy = state.chat.some((t) => t.streaming);
    let after = null;
    state.chat.forEach((t, i) => {
      seen.add(t.id);
      let v = this.views.get(t.id);
      if (!v) { v = t.role === "user" ? this.makeQuestion(t) : this.makeAnswer(t); this.views.set(t.id, v); if (t.role === "user" && t.by === me?.name) this.stick = true; }
      if (after ? after.nextSibling !== v.el : this.list.firstChild !== v.el) this.list.insertBefore(v.el, after ? after.nextSibling : this.list.firstChild);
      after = v.el;
      const forgotten = i < (state.context?.dropped || 0);
      v.el.classList.toggle("forgotten", forgotten);
      v.el.classList.toggle("edge", forgotten && i === state.context.dropped - 1);
      // a finished turn that has not changed costs nothing, however long the chat is
      const same = [t.streaming, t.stopped, !!t.stats, i === state.chat.length - 1, busy, state.phase, t.thinking?.length].join();
      if (!t.streaming && v.same === same && v.src === t.text) return;
      v.same = same; v.src = t.text;
      if (t.role === "user") this.drawQuestion(v, t, me, busy); else this.drawAnswer(v, t, i === state.chat.length - 1, busy);
    });
    for (const [id, v] of this.views) if (!seen.has(id)) { v.answer?.destroy(); v.thought?.destroy(); v.el.remove(); this.views.delete(id); }
    if (!this.views.size) this.jump.hidden = true;
  }

  token({ turn, kind, text, guessed }) {
    const v = this.views.get(turn);
    if (!v || !v.answer) return;
    const p = kind === "thinking" ? v.t : v.a;
    if (guessed) { const last = p.spans.at(-1); if (last && last[1] === p.text.length) last[1] += text.length; else p.spans.push([p.text.length, p.text.length + text.length]); }
    p.text += text;
    if (kind === "thinking") v.t0 ??= performance.now(); else if (v.t0 && !v.t1) v.t1 = performance.now();
    this.stir(v);
  }

  stir(v) {
    this.dirty.add(v);
    this.raf ||= requestAnimationFrame(() => { this.raf = 0; for (const x of this.dirty) this.paint(x); this.dirty.clear(); if (this.stick) this.toEnd(); });
  }

  // ------------------------------------------------------------ a question
  makeQuestion() {
    const el = element(html`<article class="turn you"><div class="who"></div><div class="bubble"></div><div class="turn-foot"></div></article>`);
    return { el };
  }
  drawQuestion(v, t, me, busy) {
    v.el.dataset.key = t.id;
    v.text = t.text ?? "";
    const mine = !t.by || t.by === me?.name || t.by === "you";
    v.el.children[0].textContent = mine ? "You" : t.by;
    if (this.editing !== t.id && v.drawn !== v.text) {
      v.drawn = v.text;
      const b = v.el.children[1];
      b.className = "bubble"; b.textContent = v.text;
      if (t.files?.length) b.prepend(element(html`<div class="docs">${t.files.map((f) => html`<span class="doc">${icon("file", 16)}<span class="trunc" title="${f.name}">${f.name}</span><small class="num">${pages(f.chars)}</small></span>`)}</div>`));
    }
    if (this.editing !== t.id) patch(v.el.children[2], html`<button type="button" class="mini" data-act="copy">${icon("copy", 16)}Copy</button>${busy || !this.actions.canAsk() ? "" : html`<button type="button" class="mini" data-act="edit">${icon("edit", 16)}Edit</button>`}`);
  }

  // ------------------------------------------------------------ an answer
  makeAnswer(t) {
    const el = element(html`<article class="turn bot"><div class="who"></div>
      <details class="thought" hidden><summary><span class="thought-k"></span>${icon("down", 16)}</summary><div class="thought-body"></div></details>
      <div class="peek" hidden aria-hidden="true"><div></div></div>
      <div class="answer" aria-live="off"></div><div class="waiting" hidden><i></i><i></i><i></i><span>Reading the question</span></div><div class="turn-note" hidden></div><div class="turn-foot"></div></article>`);
    const q = (s) => el.querySelector(s);
    const v = { el, who: q(".who"), box: q(".thought"), boxK: q(".thought-k"), peek: q(".peek"), body: q(".answer"), wait: q(".waiting"), waitText: q(".waiting span"), note: q(".turn-note"), foot: q(".turn-foot"),
      a: { text: "", spans: [] }, t: { text: "", spans: [] }, answer: new LiveMarkdown(q(".answer")), thought: new LiveMarkdown(q(".thought-body")) };
    v.box.addEventListener("toggle", () => { v.peek.hidden = v.box.open || !v.live || !!v.a.text; if (v.box.open) this.paint(v); });
    v.who.textContent = t.by || "";
    return v;
  }
  drawAnswer(v, t, last, busy) {
    v.el.dataset.key = t.id;
    v.who.textContent = t.by || this.state.model?.label || "";
    v.a.text = t.text || ""; v.t.text = t.thinking || "";
    if (t.spans) v.a.spans = t.spans;
    const was = v.live;
    v.live = !!t.streaming;
    if (was && !v.live) { v.t1 ??= performance.now(); this.say(t.stopped === "stopped" ? "Answer stopped." : "Answer finished."); }
    v.note.hidden = !t.stopped || !ENDED[t.stopped];
    v.note.textContent = ENDED[t.stopped] || "";
    const s = t.stats, bits = [];
    if (s) {
      if (s.tps) bits.push(`${rate(s.tps)} tokens a second`);
      bits.push(`${count(s.tokens)} tokens`);
      if (s.promptMs) bits.push(`question read in ${seconds(s.promptMs)}`);
      if (s.guessed && s.guessed >= 0.05 * s.tokens) bits.push(`${Math.round((100 * s.guessed) / s.tokens)}% of them guessed ahead`);
    }
    patch(v.foot, v.live ? "" : html`<button type="button" class="mini" data-act="copy">${icon("copy", 16)}Copy</button>
      ${last && !busy && this.actions.canAsk() ? html`<button type="button" class="mini" data-act="again">${icon("again", 16)}Try again</button>` : ""}
      ${bits.length ? html`<span class="turn-stats">${bits.join(" · ")}</span>` : ""}`);
    v.stats = s;
    this.stir(v);
  }

  // A short question is read before anyone could look at a number. A document is not.
  drawReading(v) {
    const r = this.state.reading, long = r?.total > 1500, now = performance.now();
    if (!long) { v.waitText.textContent = "Reading the question"; v.marks = null; return; }
    if (!v.marks || r.done < (v.marks.at(-1)?.[0] ?? 0)) { v.marks = []; v.readFrom = now; }
    if (r.done > (v.marks.at(-1)?.[0] ?? 0)) v.marks.push([r.done, now - v.readFrom]);
    const left = timeLeft(v.marks, r.total);
    v.waitText.textContent = `Read ${count(r.done)} of ${count(r.total)} tokens${left > 2500 ? `, about ${seconds(Math.max(1000, Math.round(left / 5000) * 5000 || 3000))} left` : ""}`;
  }

  paint(v) {
    if (!v.answer) return;
    const marks = this.marking ? v.a.spans : [];
    if (v.a.text || v.answer.shown.length) v.answer.set(v.a.text, { streaming: v.live, spans: marks });
    v.body.classList.toggle("live", v.live && !!v.a.text);
    v.wait.hidden = !(v.live && !v.a.text && !v.t.text);
    if (!v.wait.hidden) this.drawReading(v);
    const thinking = v.t.text.trim() !== "";
    v.box.hidden = !thinking;
    if (!thinking) { v.peek.hidden = true; return; }
    const now = v.live && !v.a.text, ms = (v.t1 ?? performance.now()) - v.t0;
    v.boxK.textContent = now ? "Thinking" : v.t0 ? `Thought for ${seconds(Math.max(1000, ms))}` : "Thought it through first";
    v.box.classList.toggle("live", now);
    v.peek.hidden = !now || v.box.open;
    if (!v.peek.hidden) v.peek.firstChild.textContent = v.t.text.slice(-420).replace(/^\S*\s/, "").replace(/\s*\n\s*/g, " ");
    if (v.box.open) v.thought.set(v.t.text, { streaming: now, spans: this.marking ? v.t.spans : [] });
  }

  setMarking(on) {
    this.marking = on;
    for (const v of this.views.values()) if (v.answer) { for (const m of [v.answer, v.thought]) { for (const b of m.shown) { m.unmark(b); b.ranges = null; b.key = ""; } } this.stir(v); }
  }

  // ------------------------------------------------------------ buttons
  async click(e) {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    const turn = b.closest(".turn"), id = turn?.dataset.key, v = this.views.get(id);
    const done = (ok) => { const t = b.innerHTML; b.textContent = ok ? "Copied" : "Copy failed"; setTimeout(() => { b.innerHTML = t; }, 1400); };
    switch (b.dataset.act) {
      case "copy-code": return done(await this.actions.copy(b.closest(".md-code").querySelector("code").textContent));
      case "copy": return done(await this.actions.copy(v.text ?? v.a.text));
      case "again": return this.actions.regenerate();
      case "edit": return this.edit(id);
      case "edit-save": return this.saveEdit(id);
      case "edit-cancel": return this.edit(null);
    }
  }
  edit(id) {
    const old = this.editing && this.views.get(this.editing);
    this.editing = id;
    if (old) { old.drawn = null; old.same = null; old.el.classList.remove("editing"); this.sync(this.state); old.el.querySelector("[data-act=edit]")?.focus(); }
    if (!id) return;
    const v = this.views.get(id), later = this.state.chat.length - 1 - this.state.chat.findIndex((t) => t.id === id);
    v.el.classList.add("editing");
    v.el.children[1].className = "edit";
    v.el.children[1].innerHTML = String(html`<label class="sr" for="edit-${id}">Edit the question</label><textarea id="edit-${id}" rows="2"></textarea>`);
    const box = v.el.querySelector("textarea");
    box.value = v.text;
    const fit = () => { box.style.height = "auto"; box.style.height = Math.min(360, box.scrollHeight + 2) + "px"; };
    box.addEventListener("input", fit);
    patch(v.el.children[2], html`<span class="turn-stats">${later > 1 ? "Everything after this question is replaced." : "The answer is written again."}</span><button type="button" class="mini" data-act="edit-cancel">Cancel</button><button type="button" class="mini strong" data-act="edit-save">Ask again</button>`);
    fit(); box.focus(); box.setSelectionRange(box.value.length, box.value.length);
  }
  saveEdit(id) {
    const text = this.views.get(id)?.el.querySelector("textarea")?.value.trim();
    if (!text) return;
    this.editing = null;
    this.views.get(id).el.classList.remove("editing");
    this.views.get(id).drawn = this.views.get(id).same = null;
    this.actions.edit(id, text);
  }
}

// The whole conversation as a Markdown file.
export function toMarkdown(state) {
  const me = state.devices.find((d) => d.self);
  const holders = state.devices.filter((d) => d.range).length;
  const head = `# Chat with ${state.model?.label || "the room"}\n\n${new Date().toLocaleString()} · ${holders > 1 ? holders + " devices" : "one device"}\n`;
  return head + state.chat.map((t) => (t.role === "user" ? `\n## ${!t.by || t.by === me?.name ? "You" : t.by}\n\n${(t.files || []).map((f) => `*${f.name}*\n\n`).join("")}${t.text}\n` : `\n## ${t.by || state.model?.label || "Answer"}\n\n${t.text}\n`)).join("");
}
