// The ring: one model, drawn as its layers, coloured by the device holding each.
//
// Layers run clockwise from the top. A layer that looks back over the whole
// conversation is drawn long, one that keeps a fixed-size summary short, so the
// one-in-four rhythm of the Qwen3.5 family is visible rather than explained. A lap
// of the room is a lap of the ring, and that is the whole model of how an answer is
// made: numbers go round, a word comes out at the top.
//
// Room page and landing page use this same class. The room feeds it state() and
// "flow" events; the landing page feeds it an example room.

import { calm, html, patch } from "./dom.js";
import { icon } from "./icons.js";

const TAU = Math.PI * 2;
const GAP = 0.34;                       // the opening at the top, in radians: words go in and out here
const NS = "http://www.w3.org/2000/svg";

// Stable colours: a device keeps its colour for as long as it is in the room, so a
// re-plan reads as layers changing hands and not as everyone changing clothes. The
// host is always colour 0.
export class Colours {
  constructor() { this.of = new Map(); }
  assign(devices) {
    const here = new Set(devices.map((d) => d.id));
    for (const id of [...this.of.keys()]) if (!here.has(id)) this.of.delete(id);
    const host = devices.find((d) => d.isHost);
    for (const [id, n] of this.of) if (n === 0 && id !== host?.id) this.of.delete(id);
    if (host) this.of.set(host.id, 0);
    const inOrder = devices.filter((d) => d.range && !d.isHost).sort((a, b) => a.range[0] - b.range[0]);
    for (const d of [...inOrder, ...devices.filter((x) => !x.range && !x.isHost)]) {
      if (this.of.has(d.id)) continue;
      const taken = new Set(this.of.values());
      let n = 1;
      while (taken.has(n)) n++;
      this.of.set(d.id, n);
    }
    return this;
  }
  index(id) { return this.of.has(id) ? this.of.get(id) % 12 : 11; }
  css(id) { return `var(--d${this.index(id)})`; }
  ink(id) { return this.index(id) === 0 ? "var(--d0-on)" : "var(--d-on)"; }
}

export class SwarmMap {
  // onPick(id): a device badge was pressed. label(d): the second line under its name.
  constructor(root, { onPick = null, label = null, colours = null, compact = false, removable = false } = {}) {
    this.root = root;
    this.onPick = onPick;
    this.label = label;
    this.compact = compact;
    this.removable = removable;
    this.colours = colours || new Colours();
    this.devices = [];
    this.layers = 32;
    this.every = 4;
    this.centre = {};
    this.dots = [];
    this.lapMs = 1400;
    this.busyUntil = 0;
    this.kind = "token";
    root.classList.add("ring");
    root.innerHTML = `<svg class="ring-svg" aria-hidden="true"><g class="ring-links"></g><g class="ring-ticks"></g><g class="ring-dots"></g></svg><div class="ring-badges"></div><div class="ring-centre"></div><div class="ring-spares"></div>`;
    [this.svg, this.badges, this.mid, this.spares] = [".ring-svg", ".ring-badges", ".ring-centre", ".ring-spares"].map((q) => root.querySelector(q));
    [this.gLinks, this.gTicks, this.gDots] = [".ring-links", ".ring-ticks", ".ring-dots"].map((q) => root.querySelector(q));
    this.badges.addEventListener("click", (e) => { const b = e.target.closest("[data-id]"); if (b && this.onPick) this.onPick(b.dataset.id); });
    this.ro = new ResizeObserver(() => this.layout());
    this.ro.observe(root);
  }

  destroy() { this.ro.disconnect(); cancelAnimationFrame(this.raf); this.raf = 0; }

  // devices as in room.state().devices; centre: { big, small, note, tone }
  update({ devices, layers, every, centre, picked } = {}) {
    if (devices) this.devices = devices;
    if (layers) this.layers = layers;
    if (every !== undefined) this.every = every;
    if (centre) this.centre = centre;
    if (picked !== undefined) this.picked = picked;
    this.colours.assign(this.devices);
    this.layout();
  }

  angle(layer) { return -Math.PI / 2 + GAP / 2 + (layer / this.layers) * (TAU - GAP); }

  layout() {
    const w = this.root.clientWidth;
    if (!w) return;
    const holders = this.devices.filter((d) => d.range).sort((a, b) => a.range[0] - b.range[0]);
    const spares = this.devices.filter((d) => !d.range);
    // Before anything is dealt, everyone stands around the empty ring in equal arcs.
    const waiting = !holders.length;
    const shown = waiting ? this.devices : holders;
    const badge = w < 420 ? 34 : 40;
    // room at the sides for a badge and a two-word name under it
    const outer = Math.min(w / 2 - (w < 420 ? 74 : 92), 200);
    const long = Math.max(15, outer * .27), short = long * .56;
    const orbit = outer + badge * .5 + 9;
    const { want, angles } = this.place(shown, waiting);
    // only as tall as the badges and names actually reach
    const names = badge / 2 + 5 + (this.label ? 56 : 36);
    let up = outer + 8, down = outer + 8;
    for (const a of angles) { const y = Math.sin(a) * orbit; if (y < -orbit * .74) up = Math.max(up, -y + names); else down = Math.max(down, y + names); up = Math.max(up, -y + badge / 2 + 4); }
    const h = Math.round(up + down);
    this.stage = { w, h, cx: w / 2, cy: up, outer, long, short, orbit, badge, want, angles };
    this.root.style.setProperty("--ring-h", h + "px");
    this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    this.svg.style.height = h + "px";
    this.drawTicks(holders);
    this.drawBadges(shown, waiting);
    this.drawCentre();
    patch(this.spares, spares.length && !waiting
      ? html`<span class="ring-spares-k">${this.compact ? "Spare" : "Not holding layers"}</span>${spares.map((d) => html`<span class="chip" data-key="${d.id}">${icon(kindOf(d), 16)}<span class="trunc">${d.name}</span></span>`)}` : "");
  }

  // where each badge wants to be, the middle of its own layers, and where it can be
  place(shown, waiting) {
    const n = shown.length;
    const want = shown.map((d, i) => (waiting ? -Math.PI / 2 + GAP / 2 + ((i + .5) / n) * (TAU - GAP) : (this.angle(d.range[0]) + this.angle(d.range[1])) / 2));
    return { want, angles: spread(want, Math.min(.62, (TAU - .1) / Math.max(1, n))) };
  }

  at(angle, r) { const s = this.stage; return [s.cx + Math.cos(angle) * r, s.cy + Math.sin(angle) * r]; }

  drawTicks(holders) {
    const s = this.stage, n = this.layers;
    const step = (TAU - GAP) / n, inner = s.outer - s.long;
    const width = Math.max(2, Math.min(8.5, step * inner * .48));
    const owner = new Array(n).fill(null);
    for (const d of holders) for (let i = d.range[0]; i < d.range[1] && i < n; i++) owner[i] = d;
    while (this.gTicks.children.length < n) this.gTicks.append(document.createElementNS(NS, "line"));
    while (this.gTicks.children.length > n) this.gTicks.lastChild.remove();
    this.ticks = [...this.gTicks.children];
    this.ticks.forEach((t, i) => {
      const a = this.angle(i + .5), back = this.every && (i + 1) % this.every === 0;
      const r1 = back || !this.every ? s.outer : inner + s.short;
      const [x0, y0] = this.at(a, inner), [x1, y1] = this.at(a, r1);
      for (const [k, v] of [["x1", x0], ["y1", y0], ["x2", x1], ["y2", y1]]) t.setAttribute(k, v.toFixed(1));
      t.style.strokeWidth = width.toFixed(1) + "px";
      const d = owner[i];
      // while a device downloads, its layers fill in from the first
      const ready = !d?.load || d.load.stage === "ready" || (i - d.range[0] + .5) / (d.range[1] - d.range[0]) <= (d.load.pct || 0) / 100;
      t.style.stroke = d ? this.colours.css(d.id) : "";
      t.setAttribute("class", "tick" + (d ? (d.away ? " away" : ready ? "" : " coming") : " free"));
    });
  }

  drawBadges(shown, waiting) {
    const s = this.stage, n = shown.length;
    if (!n) { patch(this.badges, ""); this.gLinks.replaceChildren(); return; }
    const { want, angles } = s;
    patch(this.badges, html`${shown.map((d, i) => {
      const [x, y] = this.at(angles[i], s.orbit);
      const above = y < s.cy - s.orbit * .74;
      // The name sits under its badge. Beside the ring that would run into the layers,
      // so there it gets only the width that is free and slides outwards to use it.
      const side = Math.abs(x - s.cx) > s.orbit * .62, dy = Math.abs(y + s.badge * .5 + 18 - s.cy);
      const edge = side && dy < s.outer ? s.w / 2 - Math.sqrt(s.outer ** 2 - dy ** 2) - 7 : s.w;
      const wide = side ? Math.max(58, Math.min(108, edge - 2)) : 116, out = Math.min(x, s.w - x);
      const shift = side ? (Math.max(wide / 2 + 1, Math.min(edge - wide / 2, out)) - out) * (x < s.cx ? 1 : -1) : Math.max(wide / 2 + 1 - x, 0) - Math.max(x + wide / 2 + 1 - s.w, 0);
      const pct = d.load && d.load.stage !== "ready" ? Math.round(d.load.pct || 0) : null;
      const cls = ["ring-badge", above ? "above" : "", d.away ? "away" : "", d.role === "pending" ? "pending" : "", this.picked === d.id ? "picked" : "", pct !== null ? "busy" : ""].filter(Boolean).join(" ");
      const line = this.label ? this.label(d) : "";
      const say = `${d.name}${line ? ", " + line : d.isHost ? ", host" : ""}`;
      return html`<button type="button" class="${cls}" data-key="${d.id}" data-id="${d.id}" aria-label="${say}" aria-pressed="${this.onPick ? String(this.picked === d.id) : null}" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px;--own:${this.colours.css(d.id)};--own-ink:${this.colours.ink(d.id)};--pct:${pct ?? 0};--lw:${Math.round(wide)}px;--ls:${shift.toFixed(1)}px">
        <span class="ring-face">${icon(kindOf(d), s.badge > 36 ? 21 : 18)}</span>
        <span class="ring-name"><b>${d.name}</b>${line ? html`<small>${line}</small>` : ""}</span></button>`;
    })}`);
    this.gLinks.replaceChildren(...shown.map((d, i) => {
      const p = document.createElementNS(NS, "path");
      // only a badge that had to move away from its layers needs a line back to them
      if (waiting || Math.abs(angles[i] - want[i]) < .1) return p;
      const [x0, y0] = this.at(want[i], s.outer + 4), [x1, y1] = this.at(want[i], s.outer + 11), [x2, y2] = this.at(angles[i], s.orbit - s.badge / 2 - 2);
      p.setAttribute("d", `M${x0.toFixed(1)} ${y0.toFixed(1)}Q${x1.toFixed(1)} ${y1.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`);
      p.style.stroke = this.colours.css(d.id);
      if (d.away) p.setAttribute("class", "away");
      return p;
    }));
  }

  drawCentre() {
    const s = this.stage, c = this.centre, r = s.outer - s.long;
    this.mid.style.cssText = `left:${s.cx}px;top:${s.cy}px;width:${Math.round(r * 1.62)}px`;
    this.mid.className = "ring-centre" + (c.tone ? " " + c.tone : "") + (String(c.big || "").length > 7 ? " wordy" : "");
    patch(this.mid, html`${c.big != null ? html`<b data-key="big">${c.big}</b>` : ""}${c.small ? html`<span data-key="small">${c.small}</span>` : ""}${c.note ? html`<em data-key="note">${c.note}</em>` : ""}`);
  }

  // Something crossed between two devices. Real laps can take 40 ms, far too fast to
  // see, so what moves is a slowed picture of them: it runs at the real pace when that
  // is slow enough to follow and never faster than a lap every 0.9 s.
  flow({ kind = "token", n = 1 } = {}) {
    if (kind !== "return") this.kind = kind;
    this.batch = n;
    this.stir();
  }
  // A one-device room has no links to cross; its words keep the ring moving instead.
  pulse() { this.kind = "token"; this.stir(); }
  stir() {
    const now = performance.now();
    this.busyUntil = now + 700;
    if (!this.raf && !calm()) { this.last = now; this.raf = requestAnimationFrame((t) => this.tick(t)); }
  }
  pace(ms) { if (ms > 0) this.lapMs = Math.max(900, Math.min(6000, ms)); }

  tick(now) {
    const dt = Math.min(64, now - (this.last || now));
    this.last = now;
    const busy = now < this.busyUntil;
    // one dot for a word, a short train for guessed words, three big ones for a prompt
    const shape = this.kind === "prompt" ? { lead: [0, .33, .66], r: 6.5 } : this.kind === "verify" ? { lead: [0, .022, .044, .066], r: 4 } : { lead: [0], r: 5.5 };
    if (busy && !this.dots.length) this.dots = shape.lead.map((off) => ({ t: -off, r: shape.r, kind: this.kind }));
    const holders = this.devices.some((d) => d.range);
    for (const d of this.dots) d.t += dt / this.lapMs;
    if (this.dots.length && this.dots.at(-1).t >= 1 || !holders) this.dots = [];
    while (this.gDots.children.length < this.dots.length) this.gDots.append(document.createElementNS(NS, "circle"));
    while (this.gDots.children.length > this.dots.length) this.gDots.lastChild.remove();
    if (this.stage && this.ticks) {
      const s = this.stage, r = s.outer - s.long + s.short * .5, hot = new Set();
      this.dots.forEach((d, i) => {
        const c = this.gDots.children[i], on = d.t >= 0 && d.t < 1;
        c.style.opacity = on ? 1 : 0;
        if (!on) return;
        const [x, y] = this.at(-Math.PI / 2 + GAP / 2 + d.t * (TAU - GAP), r);
        c.setAttribute("cx", x.toFixed(1)); c.setAttribute("cy", y.toFixed(1)); c.setAttribute("r", d.r);
        hot.add(Math.floor(d.t * this.layers));
      });
      this.ticks.forEach((t, i) => t.classList.toggle("hot", hot.has(i)));
    }
    this.raf = busy || this.dots.length ? requestAnimationFrame((t) => this.tick(t)) : 0;
  }
}

export const kindOf = (d) => (d.kind === "phone" ? "phone" : d.kind === "terminal" ? "terminal" : "computer");

// Push angles apart until neighbours are `min` radians away from each other, moving
// each as little as possible. Eight devices with tiny neighbouring shares would
// otherwise stack their badges on top of one another.
export function spread(want, min) {
  const n = want.length;
  if (n < 2) return want.slice();
  const a = want.slice();
  for (let round = 0; round < 60; round++) {
    let moved = 0;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, gap = (j ? a[j] : a[0] + TAU) - a[i];
      if (gap >= min - 1e-4) continue;
      const push = (min - gap) / 2;
      a[i] -= push; a[j] += push;
      moved += push;
    }
    if (moved < 1e-3) break;
  }
  return a;
}
