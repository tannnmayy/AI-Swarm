// Who does what. Three journeys through the same picture: the servers light up when
// the page opens and when devices meet, and stay dark when a question is asked.

import { html, patch } from "../dom.js";

const B = (x, y, w, h, cls, t, s = "", g = "") => `<g class="node ${g}"><rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${h}" rx="9"/><text class="h ${cls === "a" ? "w" : ""}" x="${x + w / 2}" y="${y + h / 2 + (s ? -4 : 5)}" text-anchor="middle">${t}</text>${s ? `<text class="${cls === "a" ? "w" : ""}" x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle">${s}</text>` : ""}</g>`;
const W = (d, on, label = "", x = 0, y = 0, both = true, anchor = "middle") => `<g class="wire ${on}"><path d="${d}" marker-end="url(#tip2)" ${both ? 'marker-start="url(#tip2)"' : ""}/>${label ? `<text x="${x}" y="${y}" text-anchor="${anchor}">${label}</text>` : ""}</g>`;

const SVG = `<svg class="d parts-svg" viewBox="0 0 960 496" role="img" aria-label="Inside one browser tab: the page passes questions to room.js, which uses the tokenizer and sampling on the host, the scheduler to plan, the engine to run layers on the graphics chip, and the mesh to reach other tabs. Outside: a page host and a weights host supply files, a signalling server and an address helper help tabs find each other. Other tabs connect directly.">
  <defs><marker id="tip2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="context-stroke"/></marker></defs>
  <rect class="frame" x="262" y="8" width="430" height="480" rx="20"/><text class="h" x="477" y="35" text-anchor="middle">One browser tab</text>
  ${W("M150 88H276", "open", "the page", 205, 79, false)}${W("M806 256H678", "open", "its own layers", 748, 246, false)}
  ${W("M150 236H236V408H276", "join", "introductions", 156, 226, true, "start")}${W("M150 434H276", "join", "addresses", 200, 453)}
  ${W("M678 400H804", "ask", "messages", 748, 391)}${W("M678 446H804", "ask", "numbers", 748, 466)}
  ${W("M477 94V130", "ask")}${W("M343 188V214", "ask", "", 0, 0, false)}${W("M488 188V214", "join", "", 0, 0, false)}${W("M616 188V214", "ask open", "", 0, 0, false)}${W("M616 278V304", "ask", "", 0, 0, false)}${W("M419 188V386", "ask join")}
  ${B(280, 50, 394, 42, "b", "room.html, what you see", "", "open ask")}
  ${B(280, 132, 394, 54, "a", "room/", "runs the conversation", "join ask")}
  ${B(280, 216, 126, 138, "b", "", "", "ask")}<g class="node ask"><text class="s" x="343" y="239" text-anchor="middle">host only</text><text class="h" x="343" y="269" text-anchor="middle">tokenizer</text><text x="343" y="287" text-anchor="middle">text to numbers</text><text class="h" x="343" y="318" text-anchor="middle">sampling</text><text x="343" y="336" text-anchor="middle">picks each word</text></g>
  ${B(432, 216, 112, 60, "b", "scheduler/", "makes the plan", "join")}
  ${B(558, 216, 116, 60, "b", "engine/", "runs layers", "open ask")}
  ${B(558, 306, 116, 48, "t", "WebGPU", "graphics chip", "ask")}
  ${B(280, 388, 394, 82, "b", "room/mesh.js, room/wire.js", "direct links to every other tab", "join ask")}
  ${B(6, 60, 142, 56, "srv", "Page host", "static files", "open")}
  ${B(6, 208, 142, 56, "srv", "Signalling server", "names, not words", "join")}
  ${B(6, 406, 142, 56, "srv", "STUN or TURN", "finds a path", "join")}
  ${B(808, 228, 146, 56, "srv", "Weights host", "the model file", "open")}
  ${B(808, 372, 146, 98, "a", "Other tabs", "the same page", "ask join")}</svg>`;

// The same picture for a phone held upright: servers on top, the tab, other tabs below.
const TALL = `<svg class="d parts-svg tall" viewBox="0 0 360 676" role="img" aria-label="Four servers at the top hand over files, introductions and addresses. Below them one browser tab holds the page, the room, the tokenizer and sampling, the engine and the graphics chip, the scheduler, and the mesh. Other tabs connect to it directly at the bottom.">
  <defs><marker id="tip2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="context-stroke"/></marker></defs>
  <rect class="frame" x="40" y="146" width="280" height="430" rx="18"/><text class="h" x="166" y="172" text-anchor="middle">One browser tab</text>
  ${W("M250 118V186", "open", "", 0, 0, false)}${W("M346 58V343H308", "open", "", 0, 0, false)}${W("M12 58V544H52", "join")}${W("M30 118V518H52", "join")}
  ${W("M180 228V250", "ask")}${W("M112 302V318", "ask", "", 0, 0, false)}${W("M248 302V318", "ask open", "", 0, 0, false)}${W("M248 368V384", "ask", "", 0, 0, false)}${W("M180 302V498", "ask join")}${W("M181 463H188", "join", "", 0, 0, false)}
  ${W("M150 562V620", "ask", "messages", 142, 604, true, "end")}${W("M210 562V620", "ask", "numbers", 218, 604, true, "start")}
  ${B(4, 8, 172, 48, "srv", "Signalling server", "names, not words", "join")}${B(184, 8, 172, 48, "srv", "Weights host", "the model file", "open")}
  ${B(26, 68, 150, 48, "srv", "STUN or TURN", "finds a path", "join")}${B(184, 68, 148, 48, "srv", "Page host", "static files", "open")}
  ${B(54, 188, 252, 38, "b", "room.html, what you see", "", "open ask")}
  ${B(54, 252, 252, 48, "a", "room/", "runs the conversation", "join ask")}
  ${B(54, 320, 116, 134, "b", "", "", "ask")}<g class="node ask"><text class="s" x="112" y="342" text-anchor="middle">host only</text><text class="h" x="112" y="370" text-anchor="middle">tokenizer</text><text x="112" y="387" text-anchor="middle">text to numbers</text><text class="h" x="112" y="417" text-anchor="middle">sampling</text><text x="112" y="434" text-anchor="middle">picks each word</text></g>
  ${B(190, 320, 116, 46, "b", "engine/", "runs layers", "open ask")}
  ${B(190, 386, 116, 44, "t", "WebGPU", "graphics chip", "ask")}
  ${B(190, 442, 116, 44, "b", "scheduler/", "makes the plan", "join")}
  ${B(54, 500, 252, 60, "b", "room/mesh.js, room/wire.js", "direct links to every other tab", "join ask")}
  ${B(94, 622, 172, 48, "a", "Other tabs", "the same page", "ask join")}</svg>`;

const TRIPS = [
  ["ask", "Ask a question", "No server lights up. The question becomes numbers on the host, the numbers go round the tabs, and the answer appears on every screen. There is no message a server could have received it in."],
  ["join", "Join the room", "The signalling server passes on names, how much memory each device lends and how to reach it. Once the tabs are connected it could be switched off, and the room would carry on."],
  ["open", "Open the page", "Two ordinary file downloads: the page, and the parts of a public model file that hold this tab's layers. The next time, both come from the copy the browser kept."],
];

export function mountParts(root) {
  let on = "ask", tall = null;
  root.innerHTML = `<div class="trips" role="radiogroup" aria-label="Follow a journey"></div><p class="trip-say" aria-live="polite"></p><div class="scrollx" tabindex="0" role="region" aria-label="Diagram of the parts"></div>`;
  const [pick, say, fig] = root.children;
  const draw = () => {
    const up = root.clientWidth < 620;
    if (up !== tall) { tall = up; fig.innerHTML = up ? TALL : SVG; }
    patch(pick, html`${TRIPS.map(([k, t]) => html`<button type="button" role="radio" data-key="${k}" data-trip="${k}" aria-checked="${String(k === on)}" tabindex="${k === on ? 0 : -1}">${t}</button>`)}`);
    say.textContent = TRIPS.find(([k]) => k === on)[2];
    for (const g of fig.querySelectorAll(".node, .wire")) g.classList.toggle("lit", g.classList.contains(on));
  };
  pick.addEventListener("click", (e) => { const b = e.target.closest("[data-trip]"); if (b) { on = b.dataset.trip; draw(); } });
  pick.addEventListener("keydown", (e) => { const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]; if (!d) return; e.preventDefault(); const i = TRIPS.findIndex(([k]) => k === on); on = TRIPS[(i + d + 3) % 3][0]; draw(); pick.querySelector('[aria-checked="true"]').focus(); });
  new ResizeObserver(() => { if (root.clientWidth < 620 !== tall) draw(); }).observe(root);
  draw();
}

export const SEES = [
  ["Page host", "A normal page visit", "Questions, answers, the numbers between layers"],
  ["Weights host", "Which parts of a public model file were fetched", "Questions, answers, the numbers between layers"],
  ["Signalling server", "The room code, device names, connection details, and what each device offers: chip, speed, memory lent", "Questions, answers, the numbers between layers"],
  ["STUN or TURN", "Network addresses. TURN, when it is set up and no direct path exists, also carries the traffic, still encrypted", "Anything it could read"],
  ["The other devices in the room", "The whole chat, and the numbers handed to them", "Nothing is hidden from them, so share a room only with people you trust"],
];
