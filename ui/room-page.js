// The room page: one state object in, the whole page out.
//
// room/room.js (or its stand-in) is loaded only once someone joins, so the page
// itself is on screen immediately, on a phone, over a slow link. Everything below
// draws from room.state(), put in the page's terms by view.js; the only things
// remembered here are the reader's own: which tab is open, what is typed, how a slider
// was left.

import { $, calm, copy, count, html, kilo, patch, plural, rate, remember } from "./dom.js";
import { icon } from "./icons.js";
import { themeButton } from "./theme.js";
import { advise, detectChip, deviceName, onPhone } from "./gpu.js";
import { Colours, SwarmMap } from "./swarm-map.js";
import { Attachments, dropZone } from "./attach.js";
import { Chat, toMarkdown } from "./chat.js";
import { canMark } from "./markdown.js";
import { answersPanel, banner, centre, chipHint, chipLine, deviceCard, invite, lendSlider, loading, logPanel, mayRun, planPanel, rhythm, setup } from "./panels.js";
import { mainView, overall, tidy } from "./view.js";

const GB = 2 ** 30;
const query = new URLSearchParams(location.search), hash = new URLSearchParams(location.hash.slice(1));
const MOCK = query.get("mock") === "1" || hash.has("mock");

let room = null, state = null, chip = null, advice = null, chat = null, map = null, frame = 0, sideAt = 0, sideTimer = 0;
const colours = new Colours();
const ui = {
  tab: "room", view: null, starting: false, trouble: null, lines: [], n: 0, lastWord: "", canMark,
  marking: remember("swarm-marks") !== "0",
  custom: { temperature: .7, topP: .8, topK: 20, presencePenalty: 0, ...JSON.parse(remember("swarm-sampling") || "{}") },
};

// ---------------------------------------------------------------- small things
export function toast(text, tone = "") {
  const t = document.createElement("div");
  const bad = tone === "error" || tone === "bad";
  t.className = "toast " + (bad ? "bad" : "");
  t.textContent = text;
  $("toasts").append(t);
  setTimeout(() => { t.classList.add("off"); setTimeout(() => t.remove(), 400); }, bad || tone === "warn" ? 7000 : 3600);
  while ($("toasts").children.length > 2) $("toasts").firstChild.remove();
}
const say = (text) => { $("said").textContent = text; };
const log = (text, level = "info", at = Date.now()) => { ui.lines.push({ n: ++ui.n, text, level, at }); if (ui.lines.length > 400) ui.lines.splice(0, 100); };

function ask(dialog, fill) {
  // a yes/no question in a <dialog>, resolved with the pressed button's value
  const d = $(dialog);
  if (fill) patch(d.querySelector(".dlg-body"), fill);
  d.returnValue = "";
  d.showModal();
  return new Promise((r) => d.addEventListener("close", () => r(d.returnValue), { once: true }));
}

// ---------------------------------------------------------------- the join screen
const CODE = (v) => v.toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8);
// no O, 0, I or 1: codes get read aloud
const newCode = () => Array.from(crypto.getRandomValues(new Uint8Array(6)), (b) => "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"[b % 32]).join("");
const invited = CODE(hash.get("room") || hash.get("r") || "");
$("name").value = remember("swarm-name") || deviceName();
$("code").value = invited;

// What the owner of this device chose last time, else what the room would suggest.
const kept = +(remember("swarm-lend") || 0);
let lend = kept || (onPhone() ? 1.5 : 3);

function drawJoin() {
  patch($("join-chip"), html`${chipLine(chip)}${chip?.ok ? chipHint(chip.gpu) : ""}`);
  patch($("join-lend"), chip && !chip.ok ? "" : lendSlider("lend-join", lend * GB, advice?.maxBytes || (onPhone() ? 3 : 24) * GB, { note: advice?.why || "Graphics memory for the model's layers. More of it means a bigger model or a longer chat." }));
  const code = CODE($("code").value);
  $("go").firstElementChild.textContent = code ? `Join ${code}` : "Open a new room";
  $("open-row").hidden = !!code;
}
$("code").addEventListener("input", drawJoin);
$("join-form").addEventListener("submit", (e) => { e.preventDefault(); join(); });
detectChip().then(async (c) => {
  chip = c; drawJoin();
  advice = await advise(c.caps);
  if (advice) { lend = Math.min(kept || advice.defaultBytes / GB, advice.maxBytes / GB); drawJoin(); }
});

let joinRing = null;
function decorateJoin() {
  if (!$("join-ring") || joinRing) return;
  joinRing = new SwarmMap($("join-ring"), { compact: true });
  joinRing.update({ layers: 32, every: 4, centre: { big: "One model", small: "four devices" }, devices: [
    { id: "a", name: "Your laptop", kind: "computer", isHost: true, range: [0, 14] }, { id: "b", name: "Office PC", kind: "computer", range: [14, 22] },
    { id: "c", name: "A friend's laptop", kind: "computer", range: [22, 29] }, { id: "d", name: "Your phone", kind: "phone", range: [29, 32] }] });
  joinRing.pace(2600);
  const turn = () => { if (!joinRing) return; joinRing.pulse(); setTimeout(turn, 500); };
  turn();
}

// ---------------------------------------------------------------- joining
async function join() {
  const code = CODE($("code").value), name = $("name").value.trim().slice(0, 40) || deviceName();
  remember("swarm-name", name);
  $("go").disabled = true;
  $("join-status").className = "small soft";
  $("join-status").textContent = "Connecting…";
  try {
    // The stand-in is for a checkout only: its name is put together here so that the static
    // build, which follows every import it can read, leaves it out.
    const { Room, newKey } = MOCK ? await import(["./mock", "room.js"].join("-")) : await import("../room/room.js");
    // Whoever opens a room names it and holds its key; the link carries both to the rest.
    const key = !code ? newKey?.() ?? null : code === invited ? hash.get("k") : null;
    const model = hash.get("model") || undefined, ctx = +hash.get("ctx") || "auto";
    room = new Room({ code: code || newCode(), name, key, model, context: ctx, open: !code && $("open").checked });
    globalThis.__room = room;                       // for support: room.state() in the console
    // a room that makes a newcomer wait is entered before join() returns
    room.on("change", (s) => { state = tidy(s, ui); if ($("work").hidden && !["offline", "joining"].includes(s.phase)) enter(); schedule(); });
    room.on("token", (t) => { chat?.token(t); beat(); if (t.kind === "answer") { const w = t.text.trim(); if (w) ui.lastWord = w; } if (performance.now() - ui.flowAt > 600) map?.pulse(); });
    // a device sees only the traffic through itself; one outside the chain sees none, and
    // the words themselves keep its ring turning (above)
    ui.flowAt = 0;
    room.on("flow", (f) => { ui.flowAt = performance.now(); map?.flow(f); });
    room.on("toast", (t) => { if (t.tone === "error") ui.trouble = t.text; toast(t.text, t.tone); });
    room.on("log", (l) => log(l.text, l.level, l.at));
    await room.join({ pledgeBytes: lend * GB });
    state = tidy(room.state(), ui);
    const link = state.link ? new URL(state.link).hash : "";
    if (link) history.replaceState(null, "", location.pathname + location.search + link);
    document.title = `${state.code} · AI Swarm`;
    if ($("work").hidden) enter();
  } catch (e) {
    console.error(e);
    $("join-status").className = "small bad-text";
    $("join-status").textContent = `Could not join. ${e?.message || e}`;
    log(`could not join: ${e?.message || e}`, "error");
    room?.leave?.();
    room = null; state = null;
  } finally { $("go").disabled = false; }
}

// Taken out of the room, or the room is gone: back to the door, with the reason on it.
function out(why) {
  room = null; state = null; ui.view = null; ui.was = null;
  $("work").hidden = true; $("join").hidden = false;
  document.body.classList.remove("in-room");
  document.body.dataset.main = "join";
  for (const id of ["room-pill", "model-pill"]) $(id).hidden = true;
  document.title = "Room · AI Swarm";
  $("join-status").className = "small"; $("join-status").textContent = why;
  drawJoin(); decorateJoin();
}

// Tokens a second over the last two seconds. The room reports the rate of a finished
// answer; while one is being written, what is arriving is the truth.
const beats = [];
function beat() { const now = performance.now(); beats.push(now); while (beats.length && now - beats[0] > 2000) beats.shift(); }
function liveRate() {
  const now = performance.now(), recent = beats.filter((t) => now - t < 2000);
  return recent.length > 4 ? (recent.length - 1) / ((recent.at(-1) - recent[0]) / 1000) : null;
}

function enter() {
  $("join").hidden = true; $("work").hidden = false;
  document.body.classList.add("in-room");
  joinRing?.destroy(); joinRing = null;
  if (!map) {
    map = new SwarmMap($("map"), { colours, onPick: (id) => { ui.picked = ui.picked === id ? null : id; const el = document.querySelector(`.devs [data-key="${CSS.escape(id)}"]`); el?.scrollIntoView({ block: "nearest", behavior: calm() ? "auto" : "smooth" }); el?.classList.add("flash"); setTimeout(() => el?.classList.remove("flash"), 900); schedule(true); }, label: (d) => (d.away ? "away" : d.load && d.load.stage !== "ready" ? Math.round(d.load.pct) + "%" : d.isHost ? "host" : d.range ? plural(d.range[1] - d.range[0], "layer") : "") });
    chat = new Chat({ scroller: $("scroll"), list: $("turns"), jump: $("jump"), say, actions: { copy, canAsk: () => state?.phase === "ready", regenerate: () => room.regenerate(), edit: (id, text) => room.editTurn(id, text) } });
    chat.setMarking(ui.marking);
  }
  import("./explainer.js").then((m) => m.mountCompact($("how"), () => state)).catch(() => {});
  schedule(true);
}

// ---------------------------------------------------------------- drawing
function schedule(now = false) { if (now) sideAt = 0; frame ||= requestAnimationFrame(() => { frame = 0; draw(); }); }

function draw() {
  const s = state;
  if (!s || $("work").hidden) return;
  if (s.phase === "offline") { out(ui.trouble || "This device is no longer in the room. Join again to come back."); return; }
  colours.assign(s.devices);
  const up = ["ready", "answering"].includes(s.phase), opened = up && ["loading", "failed", "idle"].includes(ui.was);
  if (opened) ui.view = null;                       // the room is running: the chat has the floor
  if (up) ui.trouble = null;
  ui.was = s.phase;
  const main = mainView(s, ui.view);
  document.body.dataset.main = main;
  document.body.dataset.phase = s.phase;
  $("panel").hidden = main === "chat";
  $("scroll").hidden = $("composer").hidden = main !== "chat";
  if (main !== "chat") $("jump").hidden = true;
  else if (opened && !onPhone()) $("ask").focus({ preventScroll: true });
  if (main === "setup") patch($("panel"), setup(s, { starting: ui.starting }));
  else if (main === "loading") patch($("panel"), loading(s, colours));
  else if (main === "lobby") patch($("panel"), html`<div class="setup narrow"><h1>Waiting to be let in</h1><p class="lead">${s.lobbyOwner?.name || (typeof s.lobbyOwner === "string" && s.lobbyOwner) || "The owner"} of room <b class="num">${s.code}</b> has to say yes. That happens on their screen, and this page carries on by itself.</p><p class="soft">Opening the room's link, or scanning its code, lets you straight in.</p></div>`);
  else { chat.sync(s); $("empty").hidden = s.chat.length > 0; }

  patch($("banner"), banner(s));
  clearTimeout(ui.tick);
  if (s.recovery?.stage === "waiting") ui.tick = setTimeout(() => schedule(), 500);
  drawBar(s);
  drawComposer(s);
  const wait = s.phase === "answering" ? 180 : 40, now = performance.now();
  clearTimeout(sideTimer);
  if (now - sideAt >= wait) { sideAt = now; drawSide(s); } else sideTimer = setTimeout(() => { sideAt = performance.now(); if (state) drawSide(state); }, wait - (now - sideAt));
}

const PHASE = { joining: "Connecting", lobby: "Waiting to be let in", idle: "Not started", loading: "Loading", ready: "Ready", answering: "Answering", recovering: "Recovering", waiting: "Waiting for a device", failed: "Stopped", offline: "Offline" };

function drawBar(s) {
  const holders = s.devices.filter((d) => d.range).length;
  $("room-code").textContent = s.code;
  $("room-pill").hidden = false;
  const m = $("model-pill");
  m.hidden = !s.model || !s.plan;
  if (!m.hidden) patch(m, html`<b class="trunc">${s.model.label}</b>${s.context.window ? html`<span class="num">${kilo(s.context.window)}</span>` : ""}`);
  const live = s.phase === "answering" ? liveRate() : null;
  const text = live ? `${rate(live)} tokens a second` : s.phase === "loading" ? `Loading ${Math.round(overall(s))}%` : s.phase === "ready" ? (holders > 1 ? `Ready on ${holders} devices` : "Ready") : PHASE[s.phase] || s.phase;
  const st = $("status");
  st.className = "status " + (s.phase === "failed" ? "bad" : ["recovering", "waiting"].includes(s.phase) ? "warn" : ["ready", "answering"].includes(s.phase) ? "ok" : "");
  if (st.lastElementChild.textContent !== text) st.lastElementChild.textContent = text;
}

function drawComposer(s) {
  const busy = s.phase === "answering", can = s.phase === "ready";
  $("send").hidden = busy; $("stop").hidden = !busy;
  $("send").disabled = !can || (!$("ask").value.trim() && !docs.list.length);
  $("attach").disabled = !can && !busy;
  $("ask").placeholder = can || busy ? "Ask the room something" : ["failed", "idle"].includes(s.phase) ? "This room is not running" : "The room is catching up";
  $("think").checked = !!s.settings.think;
  $("think-wrap").hidden = s.model?.thinking === false;
  const c = s.context, el = $("meter");
  el.hidden = !c?.limit;
  if (el.hidden) return;
  const typed = Math.round($("ask").value.length / 3.8) + docs.tokens, full = Math.min(1, c.used / c.limit), next = Math.min(1, (c.used + typed) / c.limit);
  el.classList.toggle("high", next > .85);
  el.style.setProperty("--used", (100 * full).toFixed(1) + "%");
  el.style.setProperty("--next", (100 * next).toFixed(1) + "%");
  const left = Math.max(0, c.limit - c.used - typed);
  // The oldest turns make room by themselves; what can never fit is a message longer than
  // the whole window.
  ui.tooLong = typed > c.limit * 0.97;
  el.classList.toggle("over", ui.tooLong);
  if (ui.tooLong) { patch(el, html`<span class="warn-text">About <span class="num">${count(typed)}</span> tokens: more than this room's window of <span class="num">${kilo(c.window || c.limit)}</span></span>`); el.title = ""; return; }
  patch(el, html`<span class="meter-bar" aria-hidden="true"><i></i></span><span class="meter-long">${typed > 400 ? html`About <span class="num">${count(typed)}</span> tokens to read, ` : ""}<span class="num">${count(left)}</span> of <span class="num">${count(c.limit)}</span> tokens left</span><span class="meter-short"><span class="num">${left >= 10000 ? Math.round(left / 1000) + "K" : count(left)}</span> left</span>`);
  el.title = `${count(c.used)} tokens of this conversation are in view.`;
}

function drawSide(s) {
  const wide = matchMedia("(min-width: 900px)").matches, shown = wide || document.body.dataset.view !== "chat";
  if (!shown) return;
  const tab = ui.tab;
  document.querySelectorAll("[data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== tab; });
  if (tab === "room") {
    if (s.stats?.lapMs) map.pace(s.stats.lapMs * 12);
    map.update({ devices: s.devices, layers: s.model?.layers || 32, every: rhythm(s.model), centre: centre(s, { tps: s.phase === "answering" ? liveRate() : null, word: ui.lastWord }), picked: ui.picked ?? null });
    const me = s.devices.find((d) => d.self), order = [...s.devices].sort((a, b) => (b.role === "pending") - (a.role === "pending") || !!b.range - !!a.range || (a.range?.[0] ?? 0) - (b.range?.[0] ?? 0));
    patch($("devs"), html`${order.map((d) => deviceCard(d, s, colours))}`);
    patch($("mine"), me && me.canRun !== false ? html`${lendSlider("lend-me", me.pledgeBytes || 0, me.maxPledgeBytes, { label: "What this device lends", note: s.plan ? "A change applies the next time layers are shared out." : "" })}${chipHint(me.gpu)}` : "");
    patch($("invite"), mainView(s, ui.view) === "setup" ? "" : invite(s));
  } else if (tab === "plan") patch($("plan"), planPanel(s));
  else if (tab === "answers") patch($("answers"), html`${answersPanel(s, ui)}${logPanel(ui.lines)}`);
  else if (tab === "how") import("./explainer.js").then((m) => m.updateCompact(state)).catch(() => {});
}

function openTab(tab) {
  const onChat = tab === "chat";
  if (!onChat) ui.tab = tab;
  document.body.dataset.view = onChat ? "chat" : "side";
  document.querySelectorAll("[data-tab]").forEach((b) => {
    const on = b.dataset.tab === tab || (!onChat && b.dataset.tab === ui.tab) || (onChat && b.closest("#side") && b.dataset.tab === ui.tab);
    b.setAttribute(b.getAttribute("role") === "tab" ? "aria-selected" : "aria-current", String(on));
    if (b.getAttribute("role") === "tab") b.tabIndex = on ? 0 : -1;
  });
  schedule(true);
  if (!onChat) $("side-scroll").scrollTop = 0;
}

// ---------------------------------------------------------------- asking
const docs = new Attachments({ box: $("files"), changed: () => { if (state) drawComposer(state); }, say: toast });
dropZone(document.body, { can: () => ["ready", "answering"].includes(state?.phase), show: (on) => $("ask-box").classList.toggle("dropping", on), drop: (files) => { openTab("chat"); docs.add(files); $("ask").focus(); } });
$("ask").addEventListener("paste", (e) => { if (docs.paste(e.clipboardData)) e.preventDefault(); });
$("file-pick").addEventListener("change", (e) => { docs.add(e.target.files).then(() => { e.target.value = ""; }); $("ask").focus(); });

function send() {
  const text = $("ask").value.trim();
  if ((!text && !docs.list.length) || state?.phase !== "ready") return;
  if (ui.tooLong) { toast("That is longer than this room's window. Load the model with a longer window, or send less at once.", "error"); return; }
  $("ask").value = "";
  const files = docs.take();
  grow();
  chat.stick = true;
  room.ask(text, { files });
  if (onPhone()) $("ask").blur();
}
function grow() { const a = $("ask"); a.style.height = "auto"; a.style.height = Math.min(innerHeight * .4, a.scrollHeight) + "px"; if (state) drawComposer(state); }
$("ask").addEventListener("input", grow);
$("ask").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
$("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });

async function newChat() {
  if (!state?.chat.length) return;
  const how = await ask("dlg-new");
  if (how === "save") saveChat();
  if (how === "save" || how === "clear") { room.newChat(); $("ask").focus(); }
}
function saveChat() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([toMarkdown(state)], { type: "text/markdown" }));
  a.download = `ai-swarm-${new Date().toISOString().slice(0, 16).replace(/[T:]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ---------------------------------------------------------------- every button on the page
const settle = {};
const later = (k, fn, ms = 250) => { clearTimeout(settle[k]); settle[k] = setTimeout(fn, ms); };

document.addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act], [data-tab]");
  if (!b || b.disabled) return;
  if (b.dataset.tab) return openTab(b.dataset.tab);
  const id = b.dataset.id;
  switch (b.dataset.act) {
    case "copy-link": toast((await copy(state.link)) ? "Link copied" : state.link); break;
    case "model": room.setModel(id); break;
    case "context": room.setContext(b.dataset.ctx === "auto" ? "auto" : +b.dataset.ctx); break;
    case "start": ui.starting = true; schedule(); ui.view = null; try { await room.start(); } catch (x) { toast(x?.message || String(x), "error"); } ui.starting = false; schedule(); break;
    case "change-model": ui.view = "setup"; if (!matchMedia("(min-width: 900px)").matches) openTab("chat"); schedule(); break;
    case "back-to-chat": ui.view = "chat"; schedule(); break;
    case "forget": room.forgetSaved?.(); break;
    case "remove": room.remove?.(id); break;
    case "approve": room.approve(id); break;
    case "deny": room.deny(id); break;
    case "go-on": room.continueWithout(id || null); break;
    case "drop": room.dropWorker(id); break;
    case "new-chat": newChat(); break;
    case "export": saveChat(); break;
    case "copy-log": toast((await copy(ui.lines.map((l) => `${new Date(l.at).toISOString()} ${l.level} ${l.text}`).join("\n"))) ? "Log copied" : "Could not copy the log", ""); break;
    case "try": $("ask").value = b.dataset.text || b.textContent.trim(); grow(); $("ask").focus(); break;
    case "share": ask("dlg-share", invite(state, { big: true })); break;
    case "keys": ask("dlg-keys"); break;
    case "stop": room.stop(); break;
    case "attach": $("file-pick").click(); break;
    case "detach": docs.remove(id); break;
    case "leave": {
      const others = (state?.devices.length || 1) - 1, host = state?.host === state?.me;
      const go = !state?.range && !others ? "leave" : await ask("dlg-leave", html`<h2>${host && others ? "Close the room?" : "Leave the room?"}</h2><p>${host && others ? "This device is the host: it holds the conversation and picks every word. The others cannot go on without it." : others ? "The room carries on without this device. Its layers move to the others." : "The conversation is on this device only."}</p>`);
      if (go === "leave") { room.leave(); location.href = "./"; }
    }
  }
});

document.addEventListener("input", (e) => {
  const t = e.target, act = t.dataset?.act;
  if (t.type === "range") { t.style.setProperty("--at", (100 * (t.value - t.min)) / (t.max - t.min) + "%"); }
  if (act === "lend") {
    const gb = +t.dataset.stops.split(",")[t.value];
    document.querySelectorAll(`[data-out="${t.id}"]`).forEach((o) => { o.textContent = gb + " GB"; });
    t.setAttribute("aria-valuetext", gb + " gigabytes");
    lend = gb; remember("swarm-lend", String(gb));
    if (room) later("lend", () => room.setPledge(gb * GB));
  }
  if (act === "custom") {
    ui.custom[t.dataset.k] = +t.value;
    document.querySelectorAll(`[data-out="${t.id}"]`).forEach((o) => { o.textContent = t.value; });
    later("custom", () => { remember("swarm-sampling", JSON.stringify(ui.custom)); room.setSampling("custom", { ...ui.custom }); });
  }
});
document.addEventListener("change", (e) => {
  const t = e.target;
  switch (t.dataset?.act) {
    case "think": room.setThink(t.checked); break;
    case "guess": room.setGuessAhead?.(t.checked); break;
    case "exact": room.setExact?.(t.checked); break;
    case "seed": room.setSeed?.(t.value.replace(/\D/g, "") || null); break;
    case "open": remember("swarm-open", t.checked ? "1" : "0"); break;
    case "marks": ui.marking = t.checked; remember("swarm-marks", t.checked ? "1" : "0"); chat.setMarking(t.checked); break;
    case "sampling": room.setSampling(t.value, t.value === "custom" ? { ...ui.custom } : null); break;
    case "strategy": room.setStrategy(t.value); break;
  }
});

// Arrow keys inside a set of options, as a radio group behaves; and between tabs.
document.addEventListener("keydown", (e) => {
  const el = document.activeElement, role = el?.getAttribute?.("role");
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
  if (step && (role === "radio" || role === "tab")) {
    const group = el.closest("[role=radiogroup], [role=tablist]") || el.parentElement;
    // the ones folded away are not options until someone unfolds them
    const all = [...group.querySelectorAll(`[role=${role}]:not(:disabled)`)].filter((x) => x.checkVisibility?.() ?? true), next = all[(all.indexOf(el) + step + all.length) % all.length];
    e.preventDefault(); next.focus(); if (role === "tab") next.click();
    return;
  }
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(el?.tagName || ""), open = document.querySelector("dialog[open]");
  if (open || !room) return;
  if (e.key === "Escape" && state?.phase === "answering") { e.preventDefault(); room.stop(); return; }
  if (e.altKey && !e.ctrlKey && !e.metaKey) {
    if (e.code === "KeyN") { e.preventDefault(); newChat(); }
    if (e.code === "KeyT") { e.preventDefault(); room.setThink(!state.settings.think); toast(state.settings.think ? "Answers straight away" : "Thinks first"); }
    return;
  }
  if (typing || e.ctrlKey || e.metaKey) return;
  if (e.key === "/") { e.preventDefault(); openTab("chat"); $("ask").focus(); }
  if (e.key === "?") { e.preventDefault(); ask("dlg-keys"); }
});

// ---------------------------------------------------------------- go
themeButton($("theme"));
$("open").checked = remember("swarm-open") === "1";
document.querySelectorAll("[data-icon]").forEach((el) => { el.insertAdjacentHTML("afterbegin", String(icon(el.dataset.icon, +el.dataset.size || 20))); });
document.querySelectorAll("dialog").forEach((d) => d.addEventListener("click", (e) => { if (e.target === d) d.close(); }));
drawJoin();
decorateJoin();
// Following a link into a room should not also need a button.
if (invited) join();
