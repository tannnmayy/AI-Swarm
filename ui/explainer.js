// "How it works", inside the room, told with the room's own devices.
//
// The landing page has the full explainer; this is the short one for the side column.
// Its first figure is not an illustration: it is the path a word takes right now,
// through these people's laptops, in this order.

import { bytes, html, kilo, layersText, patch, plural } from "./dom.js";
import { mountGuess } from "./figures/guess.js";
import { SEES } from "./figures/parts.js";
import { Colours } from "./swarm-map.js";
import { rhythm, strip } from "./panels.js";

let root = null, colours = null;

export function mountCompact(el) {
  if (root === el) return;
  root = el;
  colours = new Colours();
  el.classList.add("how");
  el.innerHTML = `<section class="part"><h3>The way of a word</h3><p data-lead></p><div class="way"></div></section>
    <section class="part"><h3>Two kinds of layer</h3><div class="two-kinds"></div></section>
    <section class="part"><h3>Guessing ahead</h3><p>A lap costs the same trips however much it carries. So the host guesses a few words, sends them along, and the room keeps the ones it agrees with.</p><div class="fig" data-guess></div></section>
    <section class="part"><h3>If a device leaves</h3><p>Its layers move to the others, and the host runs the conversation through again so their memory of it is real. The answer then carries on from the same word. The host is the one device the room can't do without: it holds the conversation and picks every word.</p></section>
    <section class="part"><h3>Who can see what</h3><ul class="sees">${SEES.map(([who, sees, never]) => String(html`<li><b>${who}</b>${sees}. <em>${/^Nothing/.test(never) ? never : `Never: ${never[0].toLowerCase()}${never.slice(1)}`}.</em></li>`)).join("")}</ul></section>
    <section class="part"><p><a href="./#run" target="_blank" rel="noopener">The full explanation, with a model you can take apart</a></p></section>`;
  mountGuess(el.querySelector("[data-guess]"), { small: true });
}

export function updateCompact(s) {
  if (!root || !s) return;
  colours.assign(s.devices);
  const L = s.model?.layers || 0, every = rhythm(s.model), chain = s.devices.filter((d) => d.range).sort((a, b) => a.range[0] - b.range[0]);
  root.querySelector("[data-lead]").textContent = !chain.length
    ? "Once the room starts, this shows the path a word takes through your own devices."
    : chain.length === 1 ? `${chain[0].name} holds all ${L} layers, so a word never leaves it.`
    : `Every word of an answer makes this lap once: ${plural(L, "layer")} on ${plural(chain.length, "device")}.`;
  patch(root.querySelector(".way"), html`${chain.map((d, i) => {
    const back = every ? Array.from({ length: d.range[1] - d.range[0] }, (_, k) => d.range[0] + k + 1).filter((k) => k % every === 0).length : 0, next = chain[i + 1];
    return html`<div class="way-dev" data-key="${d.id}" style="--own:${colours.css(d.id)}"><div class="way-top"><span class="trunc">${d.name}</span><span>${layersText(d.range)}</span></div>${strip(d.range, L, every, colours.css(d.id), null)}
      <p>${i ? (every === 1 ? "Sees only numbers, never a word." : `${plural(d.range[1] - d.range[0] - back, "layer")} of notes, ${back} looking back. Sees only numbers.`) : "Host: turns text into numbers, runs its own layers, and at the end picks the word."}</p></div>
      ${chain.length > 1 ? html`<div class="way-link" data-key="l${d.id}"><i></i><span>${s.model?.hidden ? `${s.model.hidden.toLocaleString("en-US")} numbers` : "numbers"}${next ? "" : `, home to ${chain[0].name}`}</span></div>` : ""}`;
  })}`);
  const win = s.plan ? s.context.window : 0;
  patch(root.querySelector(".two-kinds"), every === 1 ? html`<div data-key="b"><span class="four"><i class="back on"></i><i class="back on"></i><i class="back on"></i><i class="back on"></i></span><span>In this older model every layer looks back over everything said, so a long chat takes four times the memory it does in the Qwen3.5 family.</span></div>` : html`<div data-key="a"><span class="four"><i class="on"></i><i class="on"></i><i class="on"></i><i class="back"></i></span><span>Three of every four layers keep one page of notes, corrected as the chat goes on. It never grows.</span></div>
    <div data-key="b"><span class="four"><i></i><i></i><i></i><i class="back on"></i></span><span>Every fourth looks back over everything said. That is what the window is for${win ? `: ${kilo(win)} tokens here, shared out over ${chain.length > 1 ? "the devices" : "this device"}` : ""}.</span></div>
    ${s.devices.some((d) => d.usedBytes) ? html`<p data-key="c" class="small soft">This room holds ${bytes(s.devices.reduce((a, d) => a + (d.usedBytes || 0), 0))} of model and memory in all.</p>` : ""}`);
}
