// The landing page: the hero's ring and mesh, the join box, and the figures, each
// started only when it comes near the screen.

import { $, calm, html, patch, plural } from "./dom.js";
import { themeButton } from "./theme.js";
import { SwarmMap } from "./swarm-map.js";
import { drift } from "./drift.js";

themeButton($("theme"));
addEventListener("scroll", () => $("nav").classList.toggle("scrolled", scrollY > 8), { passive: true });

$("join").addEventListener("submit", (e) => {
  e.preventDefault();
  const code = $("code").value.toUpperCase().replace(/[^A-Z0-9]/g, "");
  if (code) location.href = "room.html#room=" + code; else $("code").focus();
});

// ---------------------------------------------------------------- the ring in the hero
const MORE = ["Old desktop", "Living-room PC", "Tablet", "Lab PC", "Second phone"];
let room = [{ id: "a", name: "Your laptop", kind: "computer", w: 14, isHost: true }, { id: "b", name: "Office PC", kind: "computer", w: 9 }, { id: "c", name: "A friend’s laptop", kind: "computer", w: 6 }, { id: "d", name: "Your phone", kind: "phone", w: 3 }];
let made = 0;
const WORDS = "One lap of the ring makes one word of the answer and every device does its share of the work .".split(" ");
let word = 0;
const ring = new SwarmMap($("ring"), {
  label: (d) => (d.isHost ? "host" : plural(d.range[1] - d.range[0], "layer")),
  onPick: (id) => {
    const d = room.find((x) => x.id === id);
    if (room.length === 1) return say(`${d.name} is the last one. It would need memory for all 32 layers.`);
    room = room.filter((x) => x.id !== id);
    if (d.isHost) { room[0].isHost = true; }
    deal();
    say(d.isHost ? `${d.name} was the host. In a real room that device holds the conversation, so the others would wait for it.` : `${d.name} left. Its layers moved to the others and the ring closed again.`);
  },
});
const say = (t) => { $("ring-say").textContent = t; };
function deal() {
  const L = 32, sum = room.reduce((s, d) => s + d.w, 0);
  let at = 0;
  room.forEach((d, i) => { const n = i === room.length - 1 ? L - at : Math.max(1, Math.min(L - at - (room.length - 1 - i), Math.round((L * d.w) / sum))); d.range = [at, at + n]; at += n; });
  ring.update({ devices: room, layers: L, every: 4, centre: { big: "One model", small: room.length > 1 ? `on ${plural(room.length, "device")}` : "on one device", note: WORDS[word] } });
  $("ring-add").disabled = room.length >= 7;
}
$("ring-add").addEventListener("click", () => {
  const name = MORE[made++ % MORE.length];
  room.push({ id: "n" + made, name, kind: /phone|Tablet/.test(name) ? "phone" : "computer", w: 5 });
  deal();
  say(`${name} joined and took some layers. More devices mean more memory, so a bigger model or a longer chat.`);
});
deal();
ring.pace(2400);
if (!calm()) {
  let near = true;
  new IntersectionObserver((e) => { near = e[0].isIntersecting; }).observe($("ring"));
  setInterval(() => { if (near && !document.hidden) ring.pulse(); }, 400);
  setInterval(() => { if (!near || document.hidden) return; word = (word + 1) % WORDS.length; ring.update({ centre: { ...ring.centre, note: WORDS[word] } }); }, 2400);
}
drift($("mesh"), $("hero"));

// ---------------------------------------------------------------- the figures
const figures = {
  stage: () => import("./figures/stage.js").then((m) => m.mountStage($("stage"))),
  line: () => import("./figures/line.js").then((m) => m.mountLine($("line"))),
  "layer-fig": () => import("./figures/layer.js").then((m) => m.mountLayer($("layer-fig"))),
  memory: () => import("./figures/layer.js").then((m) => m.mountMemory($("memory"))),
  "guess-fig": () => import("./figures/guess.js").then((m) => m.mountGuess($("guess-fig"))),
  "planner-fig": () => import("./figures/planner.js").then((m) => m.mountPlanner($("planner-fig"))),
  "wire-fig": () => import("./figures/wire.js").then((m) => m.mountWire($("wire-fig"))),
  "parts-fig": () => import("./figures/parts.js").then((m) => { m.mountParts($("parts-fig")); patch($("sees"), html`<div class="hd"><span></span><span>Sees</span><span>Never sees</span></div>${m.SEES.map(([who, a, b]) => html`<div><b>${who}</b><span><i>Sees: </i>${a}</span><span><i>Never sees: </i>${b}</span></div>`)}`); }),
};
const io = new IntersectionObserver((list) => { for (const e of list) if (e.isIntersecting) { io.unobserve(e.target); figures[e.target.id]?.(); } }, { rootMargin: "900px 0px" });
for (const id of Object.keys(figures)) io.observe($(id));
