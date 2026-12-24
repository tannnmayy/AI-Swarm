// The planner, small enough to play with. The same rule as scheduler/plan.js on
// uniform layers: try every group of devices and every host, fill the fastest chip
// first, keep the arrangement with the least time per word.
//
// Sizes come from the model files. For the 35B, a word reads 8 of 256 experts, which
// is why it needs so much memory and still answers quickly.

import { bytes, html, patch } from "../dom.js";

const GB = 2 ** 30, MB = 2 ** 20;
// layer: memory for one layer's weights; read: what one word reads of it; head: the last step on the host
const MODELS = {
  "Qwen3.5 4B": { L: 32, layer: 64.9 * MB, read: 64.9 * MB, head: 644 * MB, back: 4096, notes: 2 * MB },
  "Qwen3.5 9B": { L: 32, layer: 124.8 * MB, read: 124.8 * MB, head: 1031 * MB, back: 4096, notes: 2 * MB },
  "Qwen3.6 35B": { L: 40, layer: 475 * MB, read: 41 * MB, head: 515 * MB, back: 2048, notes: 2 * MB },
};
const DEVICES = [["Gaming laptop", 71, 5], ["Work laptop", 40, 5], ["Old desktop", 30, 6], ["Phone", 14, 1.5]];
const speed = (v) => 5 * 67.2 ** (v / 100);                 // 5 to 336 GB/s
const SPEEDS = [[8, "a phone"], [22, "a tablet"], [45, "a built-in chip"], [80, "an old graphics card"], [180, "a laptop graphics card"], [1e9, "a desktop graphics card"]];

export function solve(m, ctx, devs, rtt) {
  const need = m.layer + (m.back * ctx + 3 * m.notes) / 4;
  const cap = (d, host) => Math.max(0, Math.floor((d.bytes - (host ? m.head : 0) - 150 * MB) / need));
  let best = null;
  for (let mask = 1; mask < 1 << devs.length; mask++) {
    const set = devs.filter((_, i) => (mask >> i) & 1);
    for (const host of set) {
      const chain = [host, ...set.filter((d) => d !== host).sort((a, b) => b.gbs - a.gbs)], caps = chain.map((d, i) => cap(d, !i));
      if (caps.some((c) => c < 1) || caps.reduce((a, b) => a + b, 0) < m.L) continue;
      const n = chain.map(() => 1); let left = m.L - n.length;
      if (left < 0) continue;
      for (const i of chain.map((_, i) => i).sort((a, b) => chain[b].gbs - chain[a].gbs)) { const add = Math.min(left, caps[i] - 1); n[i] += add; left -= add; }
      const work = chain.reduce((t, d, i) => t + (n[i] * m.read) / (d.gbs * 1e6), 0), hops = chain.length < 2 ? 0 : (chain.length * rtt) / 2, head = m.head / (host.gbs * 1e6), total = work + hops + head;
      if (!best || total < best.total - 1e-9) best = { chain, n, work, hops, head, total };
    }
  }
  return { best, total: m.L * need + m.head, cap };
}

export function mountPlanner(root) {
  root.innerHTML = String(html`<div class="ctl">
      <div class="ctl-row"><label>Model<select class="input" id="pl-m">${Object.keys(MODELS).map((k) => html`<option>${k}</option>`)}</select></label><label>Window<select class="input" id="pl-c"><option value="8192">8K tokens</option><option value="32768" selected>32K tokens</option><option value="131072">128K tokens</option></select></label></div>
      ${DEVICES.map(([n, v, g], i) => html`<fieldset style="--own:var(--d${i})"><legend><i></i>${n}</legend>
        <label for="pl-s${i}">Speed<output id="pl-so${i}"></output></label><input type="range" id="pl-s${i}" min="0" max="100" value="${v}">
        <label for="pl-g${i}">Memory lent<output id="pl-go${i}"></output></label><input type="range" id="pl-g${i}" min="0" max="16" step="0.5" value="${g}"></fieldset>`)}
      <div class="ctl-one"><label for="pl-r">Trip between devices and back<output id="pl-ro"></output></label><input type="range" id="pl-r" min="1" max="120" value="8"></div></div>
    <div class="plan-out" aria-live="polite"></div>`);
  const $ = (id) => root.querySelector("#" + id), outEl = root.lastElementChild;
  $("pl-m").selectedIndex = 1;
  const round = (x) => (x < 10 ? x.toFixed(1) : String(Math.round(x)));
  function draw() {
    const name = $("pl-m").value, m = MODELS[name], rtt = +$("pl-r").value;
    for (const i of root.querySelectorAll("input")) i.style.setProperty("--at", (100 * (i.value - i.min)) / (i.max - i.min) + "%");
    const devs = DEVICES.map(([n], i) => {
      const gbs = speed(+$("pl-s" + i).value), g = +$("pl-g" + i).value;
      $("pl-so" + i).textContent = SPEEDS.find(([lim]) => gbs < lim)[1]; $("pl-go" + i).textContent = g ? g + " GB" : "none";
      return { name: n, i, gbs, bytes: g * GB };
    });
    $("pl-ro").textContent = rtt + " ms";
    const { best: b, total, cap } = solve(m, +$("pl-c").value, devs, rtt), have = devs.reduce((t, d) => t + d.bytes, 0);
    if (!b) {
      patch(outEl, html`<h3 data-key="h">It does not fit yet</h3><p data-key="p">${total > have ? `${name} with this window needs about ${bytes(total)}, and these devices lend ${bytes(have)}.` : "There is enough memory in total, but it does not divide into whole layers with one device able to hold the last step as well."} Lend more, shorten the window, or pick a smaller model.</p>`);
      return;
    }
    const out = devs.filter((d) => !b.chain.includes(d)), pc = (x) => ((100 * x) / b.total).toFixed(1) + "%";
    patch(outEl, html`<h3 data-key="h">${b.chain.length === 1 ? `${b.chain[0].name} runs it alone` : `${b.chain[0].name} hosts and ${b.chain.length} devices share the layers`}</h3>
      <div class="chainbar" data-key="c">${b.chain.map((d, i) => html`<div data-key="${d.name}" style="flex-grow:${b.n[i]};--own:var(--d${d.i});--own-ink:var(${d.i ? "--d-on" : "--d0-on"})"><b>${b.n[i]}</b><span>${d.name}</span></div>`)}</div>
      <p class="small soft" data-key="cap">Layers held, in order. The fastest chip takes as many as it has memory for, then the next.</p>
      <div class="timebar" data-key="t" aria-hidden="true"><i style="width:${pc(b.work)}"></i><i style="width:${pc(b.head)}"></i><i style="width:${pc(b.hops)}"></i></div>
      <ul class="timekey" data-key="k"><li><b>${round(b.work)} ms</b>through all the layers</li><li><b>${round(b.head)} ms</b>picking the word</li><li><b>${round(b.hops)} ms</b>${b.chain.length > 1 ? `${b.chain.length} trips` : "no trips at all"}</li></ul>
      <p data-key="o">${out.length ? html`<b>Spare: ${out.map((d) => d.name).join(", ")}.</b> ${out.every((d) => cap(d, false) < 1) ? "Not enough memory lent for even one layer." : "The others already hold every layer, and one more trip per word would cost more than it saves."}` : "Every device is needed: without any one of them the model would not fit, or would run slower."}</p>`);
  }
  root.addEventListener("input", draw);
  draw();
}
