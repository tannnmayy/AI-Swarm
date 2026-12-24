// Inside a layer, and why a long chat is affordable.
//
// Two figures that share one idea: every fourth layer looks back over the whole
// conversation and keeps something for each word of it; the three between keep one
// page of notes that never grows. The sizes are those of Qwen3.5 4B, worked out from
// the shape recorded in its model file (models/manifests/qwen3.5-4b.json):
//   looking back   2 x 1,024 numbers of 2 bytes for each token   = 4 KB a token
//   notes          32 tables of 128 x 128 numbers of 4 bytes     = 2 MB, always

import { bytes, count, html, patch } from "../dom.js";

const LAYERS = 32, BACKS = 8, PER_TOKEN = 4096, NOTES = 2 * 2 ** 20;

// ---------------------------------------------------------------- the two steps of a layer
const box = (x, y, w, h, cls, lines) => `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${h}" rx="8"/>${lines.map((l, i) => `<text class="${cls === "a" ? "w" : ""}${i === 0 && lines.length > 1 && l[0] === "*" ? " h" : ""}" x="${x + w / 2}" y="${y + h / 2 + 5 + (i - (lines.length - 1) / 2) * 17}" text-anchor="middle">${l.replace("*", "")}</text>`).join("")}`;
const arrow = (d) => `<path class="l" d="${d}" marker-end="url(#tip)"/>`;
const plain = (d) => `<path class="l" d="${d}"/>`;

function diagram(kind) {
  const back = kind === "back";
  return `<svg class="d" viewBox="0 0 820 366" role="img" aria-label="${back
    ? "A layer that looks back. Step 1: normalise, make a query, a key and a value, mark the position, compare with every earlier token using the stored keys and values, combine, add to the input. Step 2: normalise, widen from 2,560 to 9,216 numbers and filter, narrow back to 2,560, add to the input."
    : "A layer that keeps notes. Step 1: normalise, make a query, a key and a value, decide how much to write and forget, read and correct one fixed page of notes, combine, add to the input. Step 2 is the same as in the other kind."}">
    <defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>
    <text class="h" x="2" y="20">Step 1: ${back ? "look back" : "check the notes"}</text>
    ${arrow("M2 106H42")}${arrow("M22 106V38H716V90")}
    ${box(44, 82, 92, 48, "b", ["Normalise"])}
    ${plain("M136 106H156M156 70V142M156 70H172M156 106H172M156 142H172")}
    ${box(172, 54, 92, 32, "t", ["Query"])}${box(172, 90, 92, 32, "t", ["Key"])}${box(172, 126, 92, 32, "t", ["Value"])}
    ${back
      ? plain("M264 70H290M264 106H290") + box(290, 54, 88, 68, "b", ["Mark the", "position"]) + arrow("M378 88H408") + arrow("M264 142H408")
      : plain("M264 70H290M264 106H290M264 142H290") + box(290, 54, 88, 104, "t", ["How much", "to write,", "how much", "to forget"]) + arrow("M378 106H408")}
    ${box(410, 54, 150, 104, "b", back ? ["*Attention", "compare with every", "earlier token"] : ["*Read and correct", "what the notes say", "about this word"])}
    ${box(410, 196, 150, 52, "a", back ? ["*Every token kept", "4 KB for each one"] : ["*One page of notes", "2 MB, always"])}
    ${arrow("M462 160V194")}${arrow("M508 194V160")}<text class="s" x="452" y="182" text-anchor="end">${back ? "add one" : "update"}</text><text class="s" x="518" y="182">read</text>
    ${arrow("M560 106H590")}${box(592, 82, 92, 48, "t", ["Combine"])}${arrow("M684 106H700")}<circle class="b" cx="716" cy="106" r="14"/><text x="716" y="111" text-anchor="middle">+</text>${arrow("M730 106H762")}<text x="770" y="111">step 2</text>
    <text class="h" x="2" y="288">Step 2: work on it</text>
    ${arrow("M2 334H42")}${arrow("M22 334V300H558V318")}
    ${box(44, 310, 92, 48, "b", ["Normalise"])}${arrow("M136 334H166")}${box(168, 306, 176, 56, "t", ["Widen and filter", "2,560 → 9,216 numbers"])}${arrow("M344 334H374")}${box(376, 306, 140, 56, "t", ["Narrow", "back to 2,560"])}${arrow("M516 334H542")}
    <circle class="b" cx="558" cy="334" r="14"/><text x="558" y="339" text-anchor="middle">+</text>${arrow("M572 334H604")}<text x="614" y="339">the next layer, or the next tab</text></svg>`;
}

// The same two steps, top to bottom, for a phone held upright.
function upright(kind) {
  const back = kind === "back";
  return `<svg class="d tall" viewBox="0 0 360 716" role="img" aria-label="${back ? "A layer that looks back, drawn top to bottom: normalise, make a query, a key and a value, compare with every earlier token kept, combine, add to the input; then normalise, widen, narrow, add to the input." : "A layer that keeps notes, drawn top to bottom: normalise, make a query, a key and a value, decide how much to write and forget, read and correct one page of notes, combine, add to the input; then normalise, widen, narrow, add to the input."}">
    <defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>
    <text class="h" x="0" y="16">Step 1: ${back ? "look back" : "check the notes"}</text>
    ${arrow("M150 28V52")}${arrow("M150 38H12V396H90")}
    ${box(94, 54, 112, 38, "b", ["Normalise"])}
    ${plain("M150 92V106M66 106H234M66 106V118M150 106V118M234 106V118")}
    ${box(28, 118, 76, 34, "t", ["Query"])}${box(112, 118, 76, 34, "t", ["Key"])}${box(196, 118, 76, 34, "t", ["Value"])}
    ${back
      ? plain("M66 152V168M150 152V168") + box(28, 168, 160, 36, "b", ["Mark the position"]) + arrow("M108 204V226") + arrow("M234 152V214H168V226")
      : plain("M66 152V168M150 152V168M234 152V168") + box(28, 168, 244, 36, "t", ["How much to write and forget"]) + arrow("M108 204V226")}
    ${box(28, 228, 160, 84, "b", back ? ["*Attention", "compare with every", "earlier token"] : ["*Read and correct", "what the notes say", "about this word"])}
    ${box(240, 236, 118, 68, "a", back ? ["*Every token", "kept: 4 KB each"] : ["*One page of", "notes: 2 MB"])}
    ${arrow("M190 258H238")}${arrow("M240 284H192")}
    ${arrow("M108 312V334")}${box(52, 336, 112, 36, "t", ["Combine"])}${plain("M108 372V382")}
    <circle class="b" cx="108" cy="396" r="14"/><text x="108" y="401" text-anchor="middle">+</text>${arrow("M108 410V452")}
    <text class="h" x="126" y="436">Step 2: work on it</text>
    ${arrow("M108 446H12V646H90")}
    ${box(52, 456, 112, 38, "b", ["Normalise"])}${arrow("M108 494V512")}${box(22, 514, 220, 50, "t", ["Widen and filter", "2,560 → 9,216 numbers"])}${arrow("M108 564V582")}${box(52, 584, 150, 36, "t", ["Narrow to 2,560"])}${plain("M108 620V632")}
    <circle class="b" cx="108" cy="646" r="14"/><text x="108" y="651" text-anchor="middle">+</text>${arrow("M108 660V690")}<text x="0" y="710">the next layer, or the next tab</text></svg>`;
}

export function mountLayer(root) {
  let kind = "back", tall = false;
  root.innerHTML = `<div class="kinds" role="radiogroup" aria-label="Kind of layer"></div><div class="scrollx" tabindex="0" role="region" aria-label="Diagram of one layer"></div>`;
  const [pick, fig] = root.children;
  const bars = (on) => html`<span class="four" aria-hidden="true">${[0, 0, 0, 1].map((b) => html`<i class="${b ? "back" : ""} ${(b === 1) === (on === "back") ? "on" : ""}"></i>`)}</span>`;
  const draw = () => {
    patch(pick, html`${[["notes", "Three of every four keep notes", "One page, corrected as the chat goes on. It never gets bigger."], ["back", "Every fourth looks back", "It keeps something for every word said, and compares with all of them."]].map(([k, t, d]) => html`<button type="button" role="radio" class="kind" data-key="${k}" data-kind="${k}" aria-checked="${String(k === kind)}" tabindex="${k === kind ? 0 : -1}">${bars(k)}<span><b>${t}</b><small>${d}</small></span></button>`)}`);
    const want = kind + tall;
    if (fig.dataset.shown !== want) { fig.dataset.shown = want; fig.innerHTML = tall ? upright(kind) : diagram(kind); }
  };
  const set = (k) => { kind = k; draw(); };
  pick.addEventListener("click", (e) => { const b = e.target.closest("[data-kind]"); if (b) set(b.dataset.kind); });
  pick.addEventListener("keydown", (e) => { if (/^Arrow/.test(e.key)) { e.preventDefault(); set(kind === "back" ? "notes" : "back"); pick.querySelector('[aria-checked="true"]').focus(); } });
  new ResizeObserver(() => { const t = root.clientWidth < 620; if (t !== tall) { tall = t; draw(); } }).observe(root);
  tall = root.clientWidth < 620;
  draw();
}

// ---------------------------------------------------------------- the length of a chat
// the shelf fills like a page of a diary: down a column, then on to the next
const COLS = 128, ROWS = 16, TOP = 131072;
export function mountMemory(root) {
  root.innerHTML = String(html`
    <div class="mem-top"><label for="chat-len">Length of the chat</label><output for="chat-len"></output></div>
    <input type="range" id="chat-len" min="0" max="7" step="0.25" value="5">
    <div class="mem-two"><figure><canvas class="notes" width="16" height="16" aria-hidden="true"></canvas><figcaption><b>A layer that keeps notes</b><span data-a></span></figcaption></figure>
      <figure><canvas class="shelf" width="${COLS}" height="${ROWS}" aria-hidden="true"></canvas><figcaption><b>A layer that looks back</b><span data-b></span></figcaption></figure></div>
    <div class="mem-bars" role="img"><div><span>All 32 layers, if every one looked back</span><b class="num"></b><i></i></div><div class="hot"><span>All 32 layers, with one in four looking back</span><b class="num"></b><i></i></div></div>`);
  const slider = root.querySelector("input"), out = root.querySelector("output"), notes = root.querySelector(".notes"), shelf = root.querySelector(".shelf"), bars = [...root.querySelectorAll(".mem-bars > div")];
  const colour = (v) => getComputedStyle(root).getPropertyValue(v).trim();
  function draw() {
    const v = +slider.value, tokens = Math.round((1024 * 2 ** v) / 64) * 64;
    slider.style.setProperty("--at", (100 * v) / 7 + "%");
    out.innerHTML = String(html`<b class="num">${count(tokens)}</b> tokens, about ${count(Math.round((tokens * .75) / 100) * 100)} words`);
    slider.setAttribute("aria-valuetext", `${count(tokens)} tokens`);
    // the page of notes: always full, always different, never larger
    const a = notes.getContext("2d");
    a.clearRect(0, 0, 16, 16); a.fillStyle = colour("--ink");
    for (let i = 0; i < 256; i++) { const x = Math.sin(i * 12.9898 + v * (.6 + (i % 7) * .23)) * 43758.5453; a.globalAlpha = .1 + .85 * (x - Math.floor(x)) ** 1.6; a.fillRect(i % 16, i >> 4, 1, 1); }
    const b = shelf.getContext("2d"), n = Math.round(tokens / (TOP / (COLS * ROWS)));
    b.clearRect(0, 0, COLS, ROWS); b.fillStyle = colour("--accent");
    for (let i = 0; i < n; i++) { b.globalAlpha = .62 + .38 * ((i * 7) % 5) / 4; b.fillRect(Math.floor(i / ROWS), i % ROWS, 1, 1); }
    root.querySelector("[data-a]").textContent = `${bytes(NOTES)}, however long the chat is`;
    root.querySelector("[data-b]").textContent = `${bytes(tokens * PER_TOKEN)} so far, ${bytes(PER_TOKEN)} for every token`;
    const all = LAYERS * PER_TOKEN * tokens, ours = BACKS * PER_TOKEN * tokens + (LAYERS - BACKS) * NOTES, top = LAYERS * PER_TOKEN * TOP;
    [[all, 0], [ours, 1]].forEach(([x, i]) => { bars[i].children[1].textContent = bytes(x); bars[i].children[2].style.width = Math.max(.6, (100 * x) / top) + "%"; });
    root.querySelector(".mem-bars").setAttribute("aria-label", `At ${count(tokens)} tokens: ${bytes(all)} if every layer looked back, ${bytes(ours)} with one in four.`);
  }
  slider.addEventListener("input", draw);
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  draw();
}
