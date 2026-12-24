// The stage: one model split across three browser tabs, step by step.
//
// Two servers stand above and only ever hand things over: introductions, files. The
// three tabs below do all the work. A lap is drawn as it happens: numbers cross a
// link, then run through the layers of the tab they reached, block by block, then
// cross the next one. Closing a tab moves its layers, the same way a room does it.

import { calm, html, layersText, patch } from "../dom.js";
import { icon } from "../icons.js";

const L = 32, BACK = 4;
const NAMES = ["Host", "Worker A", "Worker B"];
const DEALS = { none: [[0, 12], [12, 22], [22, 32]], 1: [[0, 17], null, [17, 32]], 2: [[0, 18], [18, 32], null] };
const ASK = "Explain what a hash map is.";
// real output of Qwen3.5 4B, cut into its own tokens
const WORDS = ["A", " hash", " map", " is", " a", " data", " structure", " that", " stores", " key", "-value", " pairs", " and", " allows", " for", " efficient", " retrieval", " of", " values", " based", " on", " their", " associated", " keys", "."];
const PER_LAP = [1, 3, 2, 4, 1, 3, 4, 2, 3, 2];

const STEPS = [
  { t: "Open a room", d: "The first tab gets a code and the others follow its link. The signalling server passes along names and connection details. From then on every tab talks straight to every other tab.", c: "room/mesh.js", say: "Room open. Waiting for devices." },
  { t: "Measure each device", d: "Each tab times its graphics chip, measures the trip to every other tab, and reports how much memory its owner is lending.", c: "scheduler/gpu-probe.mjs", say: "Measuring chips, memory and links." },
  { t: "Plan", d: "The fastest chip is filled with layers first, then the next one. That plan is checked against every other arrangement, and a device that would only slow the room down stays free as a spare.", c: "scheduler/plan.js", say: "" },
  { t: "Load", d: "Each tab downloads only its own layers and keeps them for next time. The host also needs the word table and the last step, the one that picks words.", c: "engine/", say: "Every tab fetches its own part of the model file." },
  { t: "Read the question", d: "The question goes round in batches, several of them at once, so no tab stands idle. Every layer takes its notes on the way.", c: "room/chain.js" },
  { t: "Write the answer", d: "One lap gives the next word. The host also guesses a few words ahead and sends them round in the same lap; the ones the model agrees with are kept.", c: "room/generate.js" },
  { t: "Lose a device", d: "Close a tab and its layers move to the others. The host runs the conversation through again so the new holders remember it, and the answer carries on from the same word.", c: "room/room.js" },
];

export function mountStage(root) {
  root.innerHTML = String(html`
    <div class="run-stage">
      <div class="stage" data-stage>
        <svg class="wires" aria-hidden="true"><g></g><g></g></svg>
        <div class="services"><div data-sv="s"><b>Signalling server</b><span>introductions</span></div><div data-sv="w"><b>Weights host</b><span>model files</span></div></div>
        <div class="tabs3">${NAMES.map((n, i) => html`<div class="tab" data-i="${i}">
          <button type="button" class="tab-open" data-pick="${i}" aria-expanded="false"><b>${n}</b><span class="tab-r"></span></button>
          ${i ? html`<button type="button" class="tab-x" data-kill="${i}" aria-label="Close ${n}'s tab" title="Close this tab">${icon("close", 15)}</button>` : ""}
          <div class="blocks" aria-hidden="true">${Array.from({ length: L }, (_, k) => html`<i class="${(k + 1) % BACK ? "" : "back"}"></i>`)}</div>
          <span class="tab-k">Chat memory</span><div class="mem" aria-hidden="true"><i></i></div></div>`)}</div>
      </div>
      <div class="say" data-say role="status" aria-live="off"></div>
      <div class="go"><button type="button" class="btn" data-go="play">${icon("play", 18)}<span>Play<span class="wide-only"> from the start</span></span></button><button type="button" class="btn" data-go="prev">Back</button><button type="button" class="btn" data-go="next">Next</button></div>
    </div>
    <ol class="steps">${STEPS.map((s, i) => html`<li><button type="button" data-step="${i}"><b>${s.t}</b><span>${s.d}</span><code>${s.c}</code></button></li>`)}</ol>`);
  const q = (s) => root.querySelector(s), all = (s) => [...root.querySelectorAll(s)];
  const stage = q("[data-stage]"), svg = q(".wires"), [gLines, gDots] = svg.children, tabs = all(".tab"), say = q("[data-say]"), steps = q(".steps");
  const blocks = tabs.map((t) => [...t.querySelectorAll(".blocks i")]);
  let cur = 5, gone = 0, picked = null, words = 9, lap = 0, playing = 0, dots = [], paths = {}, raf = 0, seen = true;

  // ------------------------------------------------------------ what each step shows
  const ranges = () => (cur < 2 ? [null, null, null] : cur === 6 ? DEALS[gone || 1] : DEALS.none);
  const chain = () => ranges().map((r, i) => (r ? i : -1)).filter((i) => i >= 0);

  function show(i, scroll) {
    cur = (i + STEPS.length) % STEPS.length;
    if (cur !== 6) gone = 0; else gone ||= 1;
    if (cur < 5) words = 0; else if (cur === 5 && words >= WORDS.length) words = 0;
    const r = ranges();
    tabs.forEach((t, n) => {
      const dead = cur === 6 && n === gone;
      t.classList.toggle("dead", dead);
      t.querySelector(".tab-r").textContent = dead ? "gone" : r[n] ? layersText(r[n]) : "no layers yet";
      blocks[n].forEach((b, k) => { b.className = ((k + 1) % BACK ? "" : "back") + (r[n] && k >= r[n][0] && k < r[n][1] ? (cur === 2 ? " planned" : " own") : ""); });
      t.querySelector(".mem i").style.width = (cur >= 4 && r[n] ? (cur === 4 ? 22 : 34 + words * 1.1) : 0) + "%";
      t.querySelector(".tab-open").setAttribute("aria-expanded", String(picked === n));
      t.classList.toggle("picked", picked === n);
      const x = t.querySelector(".tab-x"); if (x) x.hidden = dead;
    });
    all("[data-step]").forEach((b, n) => (n === cur ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current")));
    if (scroll && steps.scrollWidth > steps.clientWidth + 4) { const li = steps.children[cur]; steps.scrollTo({ left: li.offsetLeft - (steps.clientWidth - li.clientWidth) / 2, behavior: calm() ? "auto" : "smooth" }); }
    q("[data-go=prev]").disabled = cur === 0;
    tell(); wire();
  }

  function tell() {
    if (picked !== null) {
      const n = picked, r = ranges()[n], dead = cur === 6 && n === gone;
      const back = r ? Array.from({ length: r[1] - r[0] }, (_, k) => r[0] + k).filter((k) => (k + 1) % BACK === 0) : [];
      const what = dead ? html`<b>${NAMES[n]}</b> is closed. Its layers, and what they remembered, went with it.`
        : !r ? html`<b>${NAMES[n]}</b> holds nothing yet. It is connected to the other tabs and waiting.`
        : html`<b>${NAMES[n]}</b> holds ${layersText(r)}: ${r[1] - r[0] - back.length} that keep short notes and ${back.length} that look back over the whole chat (${back.map((i) => i + 1).join(", ")}). ${n === 0 ? "It also turns text into numbers, picks every word and keeps the conversation, so it is the one tab the room can't do without." : "It never sees a word, only the 2,560 numbers that pass through."}`;
      patch(say, html`<p>${what}</p>`);
      return;
    }
    const r = ranges();
    patch(say, cur === 2 ? html`<p>Host ${r[0][0]}–${r[0][1] - 1}, worker A ${r[1][0]}–${r[1][1] - 1}, worker B ${r[2][0]}–${r[2][1] - 1}.</p>`
      : cur < 4 ? html`<p>${STEPS[cur].say}</p>`
      : html`${cur === 6 ? html`<p class="news">${NAMES[gone]} closed its tab. ${gone === 1 ? "The host and worker B" : "The host and worker A"} share its layers now.</p>` : ""}<p><span>You</span> ${ASK}</p>${cur > 4 ? html`<p><span>Qwen3.5 4B</span> ${WORDS.slice(0, calm() ? WORDS.length : words).join("")}<i class="cursor"></i></p>` : ""}`);
  }

  // ------------------------------------------------------------ the wires
  const at = (el, fx, fy) => { const a = el.getBoundingClientRect(), b = stage.getBoundingClientRect(); return [a.left - b.left + a.width * fx, a.top - b.top + a.height * fy]; };
  const line = (a, b) => `M${a}L${b}`;
  function wire() {
    const sv = q("[data-sv=s]"), wv = q("[data-sv=w]"), [a, b, c] = tabs, mid = .46;
    const under = (p, r) => { const y = Math.max(p[1], r[1]) + 40; return `M${p}C${p[0]},${y} ${r[0]},${y} ${r}`; };
    const over = (p, r) => { const y = Math.min(p[1], r[1]) - 38; return `M${p}C${p[0] + 24},${y} ${r[0] - 24},${y} ${r}`; };
    const hop = (from, to) => (to - from === 1 ? line(at(tabs[from], 1, mid), at(tabs[to], 0, mid)) : over(at(tabs[from], .8, 0), at(tabs[to], .2, 0)));
    const ch = chain(), ring = ch.slice(1).map((n, k) => hop(ch[k], n)).concat(ch.length > 1 ? under(at(tabs[ch.at(-1)], .5, 1), at(tabs[ch[0]], .5, 1)) : []);
    const s = [a, b, c].map((t, i) => line(at(sv, .25 + .25 * i, 1), at(t, .3, 0))), w = [a, b, c].map((t, i) => line(at(wv, .25 + .25 * i, 1), at(t, .7, 0)));
    const mesh = [hop(0, 1), hop(1, 2), under(at(c, .5, 1), at(a, .5, 1))], ctl = [hop(0, 1), over(at(a, .8, 0), at(c, .2, 0))];
    const on = { 0: s, 1: mesh, 2: ctl, 3: w }[cur] || ring;
    const draw = (list, cls) => list.map((d) => `<path d="${d}" class="${cls}"/>`).join("");
    gLines.innerHTML = draw(s, cur === 0 ? "on" : "") + draw(w, cur === 3 ? "on" : "") + (cur === 0 ? draw(mesh, "dash") : "") + (cur && cur !== 3 ? draw(on, "on") : "");
    paths = { on: on.map(measure), both: cur < 2 };
    start();
  }
  function measure(d) { const p = document.createElementNS("http://www.w3.org/2000/svg", "path"); p.setAttribute("d", d); return { p, len: p.getTotalLength() }; }

  // ------------------------------------------------------------ the dots
  // A lap: through the host's layers, over a link, through the next tab's, and home.
  const PER_LAYER = 42, LINK = 420;
  const track = () => { const r = ranges(), ch = chain(), t = []; ch.forEach((n, k) => { t.push({ tab: n, ms: (r[n][1] - r[n][0]) * PER_LAYER, r: r[n] }); if (ch.length > 1) t.push({ link: k, ms: LINK }); }); return t; };
  function start() {
    dots = cur < 4 ? paths.on.map((_, i) => ({ path: i, t: -i * 220, r: 7 }))
      : cur === 4 ? [0, 1, 2].map((i) => ({ t: -i * 620, r: 10 })) : [{ t: 0, r: 7 }];
    tabs.forEach((_, n) => blocks[n].forEach((b) => b.classList.remove("hot")));
    if (calm()) { frame(null); return; }
    cancelAnimationFrame(raf);
    let last = 0;
    const step = (now) => { const dt = Math.min(48, now - (last || now)); last = now; if (seen) { for (const d of dots) d.t += dt; frame(now); } raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
  }
  function frame() {
    const list = [], hot = new Set();
    if (cur < 4) for (const d of dots) {
      const p = paths.on[d.path]; if (!p) continue;
      const dur = 1700, u = calm() ? .5 : ((((d.t / dur) % (paths.both ? 2 : 1)) + 2) % (paths.both ? 2 : 1)), k = u > 1 ? 2 - u : u, pt = p.p.getPointAtLength(p.len * k);
      list.push([pt.x, pt.y, d.r, d.t < 0 ? 0 : 1]);
    } else {
      const tr = track(), total = tr.reduce((s, x) => s + x.ms, 0);
      for (const d of dots) {
        if (d.t < 0) continue;
        if (d.t >= total) { d.t -= total; if (d === dots[0]) finished(); }
        let t = calm() ? total * .55 : d.t, seg = tr[0];
        for (const x of tr) { seg = x; if (t < x.ms) break; t -= x.ms; }
        const u = Math.min(1, t / seg.ms);
        if (seg.link !== undefined) { const p = paths.on[seg.link]; if (p) { const pt = p.p.getPointAtLength(p.len * u); const n = cur === 5 ? burst() : 1; for (let k = 0; k < n; k++) { const back = p.p.getPointAtLength(Math.max(0, p.len * u - k * 13)); list.push([k ? back.x : pt.x, k ? back.y : pt.y, k ? 4.5 : d.r, k && p.len * u < k * 13 ? 0 : 1]); } } }
        else { const k = Math.min(seg.r[1] - 1, seg.r[0] + Math.floor(u * (seg.r[1] - seg.r[0]))); hot.add(seg.tab * 100 + k); if (cur === 4) hot.add(seg.tab * 100 + k - 1); }
      }
    }
    while (gDots.children.length < list.length) gDots.append(document.createElementNS("http://www.w3.org/2000/svg", "circle"));
    [...gDots.children].forEach((c, i) => { const v = list[i]; c.style.opacity = v ? v[3] : 0; if (v) { c.setAttribute("cx", v[0]); c.setAttribute("cy", v[1]); c.setAttribute("r", v[2]); } });
    tabs.forEach((_, n) => blocks[n].forEach((b, k) => b.classList.toggle("hot", hot.has(n * 100 + k))));
  }
  const burst = () => PER_LAP[lap % PER_LAP.length];
  function finished() {
    if (cur < 5) return;
    words = words >= WORDS.length ? 0 : Math.min(WORDS.length, words + burst());
    lap++;
    if (picked === null) tell();
    tabs.forEach((t, n) => { if (ranges()[n]) t.querySelector(".mem i").style.width = Math.min(96, 34 + words * 1.1) + "%"; });
  }

  // ------------------------------------------------------------ controls
  const stop = () => { clearInterval(playing); playing = 0; patch(q("[data-go=play]"), html`${icon("play", 18)}<span>Play<span class="wide-only"> from the start</span></span>`); };
  root.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.step) { stop(); picked = null; show(+b.dataset.step); }
    else if (b.dataset.kill) { stop(); picked = null; gone = +b.dataset.kill; words ||= 9; const g = gone; cur = 6; gone = g; show(6, true); }
    else if (b.dataset.pick) { picked = picked === +b.dataset.pick ? null : +b.dataset.pick; show(cur); }
    else if (b.dataset.go === "next") { stop(); picked = null; show(cur + 1, true); }
    else if (b.dataset.go === "prev") { stop(); picked = null; show(Math.max(0, cur - 1), true); }
    else if (b.dataset.go === "play") {
      if (playing) return stop();
      picked = null; words = 0; show(0, true);
      patch(b, html`${icon("pause", 18)}<span>Pause</span>`);
      playing = setInterval(() => { if (cur === STEPS.length - 1) stop(); else show(cur + 1, true); }, 5600);
    }
  });
  steps.addEventListener("keydown", (e) => { const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (!d) return; e.preventDefault(); stop(); picked = null; show(cur + d, true); steps.children[cur].firstElementChild.focus({ preventScroll: true }); });
  new ResizeObserver(() => wire()).observe(stage);
  new IntersectionObserver((es) => { seen = es[0].isIntersecting; }).observe(stage);
  show(5);
  return { show, pick: (n) => { picked = n; show(cur); }, kill: (n) => { gone = n; show(6, true); }, get step() { return cur; } };
}
