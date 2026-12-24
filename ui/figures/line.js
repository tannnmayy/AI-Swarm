// The model as a line of layers, with two cuts the reader can drag anywhere.
// The point it makes: the line can be cut at any gap, because the same small packet
// crosses every one of them.

import { html, layersText } from "../dom.js";

const L = 32, BACK = 4, NAMES = ["Host", "Worker A", "Worker B"], cap = (s) => s[0].toUpperCase() + s.slice(1);

export function mountLine(root) {
  let cuts = [12, 22];
  root.innerHTML = String(html`
    <div class="line-end"><div class="bx"><b>The sky is</b></div><span class="arr"></span>
      <div class="bx nums"><span class="num">760</span><span class="num">12515</span><span class="num">369</span><small>tokens</small></div><span class="arr"></span>
      <div class="bx tint"><b>Word table</b><small>2,560 numbers for each token</small></div><span class="arr"></span></div>
    <div class="line-mid"><div class="bars32" aria-hidden="true">${Array.from({ length: L }, (_, i) => html`<i class="${(i + 1) % BACK ? "" : "back"}"></i>`)}</div>
      ${[0, 1].map((k) => html`<button type="button" class="cut" role="slider" data-k="${k}" aria-label="Cut between ${NAMES[k]} and ${NAMES[k + 1]}" aria-valuemin="1" aria-valuemax="31"><span>2,560 numbers</span></button>`)}
      <div class="line-who">${NAMES.map((n, i) => html`<span data-w="${i}"><b>${n}</b><small></small></span>`)}</div></div>
    <div class="line-end"><span class="arr"></span><div class="bx tint"><b>Last step</b><small>scores 248,320 possible tokens</small></div><span class="arr"></span><div class="bx blue"><b>blue</b></div></div>
    <div class="line-loop"><span>add it to the text and go round again</span></div>`);
  const mid = root.querySelector(".line-mid"), bars = [...root.querySelectorAll(".bars32 i")], handles = [...root.querySelectorAll(".cut")], who = [...root.querySelectorAll("[data-w]")];

  function draw() {
    const edges = [0, ...cuts, L];
    bars.forEach((b, i) => { b.dataset.o = i < cuts[0] ? 0 : i < cuts[1] ? 1 : 2; });
    handles.forEach((h, k) => {
      h.style.left = (100 * cuts[k]) / L + "%";
      h.setAttribute("aria-valuenow", cuts[k]);
      h.setAttribute("aria-valuetext", `after layer ${cuts[k]}`);
      // two labels side by side need room: the second drops out when the cuts are close
      h.classList.toggle("bare", k === 1 && cuts[1] - cuts[0] < 8);
    });
    who.forEach((w, i) => {
      const a = edges[i], b = edges[i + 1];
      w.style.left = (100 * (a + b)) / 2 / L + "%";
      w.lastElementChild.textContent = b - a > 2 ? cap(layersText([a, b])) : `${a + 1}${b - a > 1 ? "–" + b : ""}`;
      w.classList.toggle("tight", b - a < 5);
    });
  }
  const put = (k, v) => { const lo = k ? cuts[0] + 1 : 1, hi = k ? L - 1 : cuts[1] - 1; cuts[k] = Math.max(lo, Math.min(hi, v)); draw(); };
  const from = (e) => { const r = mid.getBoundingClientRect(); return Math.round(((e.clientX - r.left) / r.width) * L); };
  mid.addEventListener("pointerdown", (e) => {
    const h = e.target.closest(".cut"), v = from(e);
    const k = h ? +h.dataset.k : Math.abs(v - cuts[0]) <= Math.abs(v - cuts[1]) ? 0 : 1;
    if (!h && !e.target.closest(".bars32")) return;
    e.preventDefault(); handles[k].focus({ preventScroll: true });
    if (!h) put(k, v);
    const move = (x) => put(k, from(x)), up = () => { removeEventListener("pointermove", move); removeEventListener("pointerup", up); removeEventListener("pointercancel", up); };
    addEventListener("pointermove", move); addEventListener("pointerup", up); addEventListener("pointercancel", up);
  });
  mid.addEventListener("keydown", (e) => { const h = e.target.closest(".cut"), d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, PageUp: 4, PageDown: -4 }[e.key]; if (h && d) { e.preventDefault(); put(+h.dataset.k, cuts[+h.dataset.k] + d); } });
  draw();
}
