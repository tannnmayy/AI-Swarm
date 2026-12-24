// Guessing ahead, as a race: the same sentence, the same trips round the room, with
// and without guesses riding along. One press is one lap in both lanes.

import { calm, html, patch, plural } from "../dom.js";
import { icon } from "../icons.js";

const T = ["Sun", "light", " looks", " white", ",", " but", " it", " is", " a", " mix", " of", " every", " colour", " of", " the", " rainbow", "."];
// what the host guessed on each lap; whatever matches T from the left is kept
const G = [["light", " is", " made"], [" white", ",", " but"], [" is", " not", " one"], [" mix", " of", " all"], [" colour", " of", " the"], [".", " It", " also"]];
const NEEDED = T.length - 1;

export function mountGuess(root, { small = false } = {}) {
  let lap = 0, playing = 0;
  root.innerHTML = `<div class="lanes"></div><div class="go dark-go"><button type="button" class="btn primary" data-g="next"></button><button type="button" class="btn" data-g="play"></button><button type="button" class="btn" data-g="reset">Start over</button></div>`;
  const lanes = root.firstElementChild, [bNext, bPlay, bReset] = root.querySelectorAll("button");
  if (small) for (const b of [bNext, bPlay, bReset]) b.classList.add("small");

  // the guessing lane after `n` laps: how many words it has, and what the last lap carried
  function run(n) {
    let have = 1, last = null; const guessed = new Set();
    for (let i = 0; i < n && have < T.length; i++) {
      const sent = T[have - 1], g = G[i]; let ok = 0;
      while (ok < g.length && g[ok] === T[have + ok]) { guessed.add(have + ok); ok++; }
      const own = T[have + ok] ?? null;
      last = { sent, g, ok, own };
      have = Math.min(T.length, have + ok + (own ? 1 : 0));
    }
    return { have, guessed, last };
  }
  const lapsWith = G.length;
  const words = (n, guessed) => html`${T.map((w, i) => html`<span class="${i < n ? (guessed?.has(i) ? "in g" : "in") : ""}">${w}</span>`)}`;

  function draw() {
    const b = run(lap), plain = Math.min(T.length, 1 + lap), doneB = b.have >= T.length, doneA = plain >= T.length;
    const usedB = Math.min(lap, lapsWith), usedA = Math.min(lap, NEEDED);
    const chip = (w, cls, say) => html`<span class="gchip ${cls}">${w.trim() || w}${say ? html`<span class="sr"> (${say})</span>` : ""}</span>`;
    const l = b.last;
    patch(lanes, html`
      <div class="lane" data-key="with"><div class="lane-k"><b>With guesses</b><span class="num">${plural(usedB, "lap")}${doneB ? ", done" : ""}</span></div>
        <p class="lane-text">${words(b.have, b.guessed)}</p>
        <div class="packet">${l && lap <= lapsWith ? html`<span class="packet-k">${lap === 0 ? "" : `Lap ${usedB} carried`}</span>${chip(l.sent, "sent", "the last word")}${l.g.map((w, i) => chip(w, i < l.ok ? "ok" : "no", i < l.ok ? "kept" : "dropped"))}${l.own ? html`<span class="packet-k">and the model added</span>${chip(l.own, "own", "")}` : ""}` : html`<span class="packet-k">${doneB ? "Finished. The other lane is still going round." : "Each lap carries the last word and three guesses at what follows."}</span>`}</div></div>
      <div class="lane" data-key="without"><div class="lane-k"><b>Without</b><span class="num">${plural(usedA, "lap")}${doneA ? ", done" : ""}</span></div>
        <p class="lane-text">${words(plain)}</p></div>`);
    patch(bNext, html`${doneA ? "Both finished" : lap ? "Next lap" : "Send the first lap"}`);
    bNext.disabled = doneA;
    patch(bPlay, playing ? html`${icon("pause", 17)}Pause` : html`${icon("play", 17)}Run`);
    bPlay.disabled = doneA && !playing;
    bReset.disabled = lap === 0;
  }
  const stop = () => { clearInterval(playing); playing = 0; };
  root.addEventListener("click", (e) => {
    const k = e.target.closest("[data-g]")?.dataset.g; if (!k) return;
    if (k === "next") { stop(); lap++; }
    if (k === "reset") { stop(); lap = 0; }
    if (k === "play") { if (playing) stop(); else playing = setInterval(() => { lap++; if (lap >= NEEDED) stop(); draw(); }, calm() ? 1200 : 850); }
    draw();
  });
  draw();
}
