// The parts of the room around the chat, each a function from state to markup.
// Nothing here keeps state of its own or listens to anything: room-page.js patches
// the result in and handles every data-act in one place. `s` is always the output of
// view.js tidy(), never the room's own object.

import { bytes, count, html, kilo, layersText, plural, raw, rate } from "./dom.js";
import { icon } from "./icons.js";
import { betterChipPossible, browserName } from "./gpu.js";
import { kindOf } from "./swarm-map.js";
import { overall } from "./view.js";
import { svg as qrSvg } from "../room/qr.js";

export const STRATEGY = {
  auto: ["Best of all", "Fills the fastest chip first, then checks that against every other arrangement"],
  fastest: ["Fastest chip first", "Fills the fastest chip, then the next one"],
  optimal: ["Exact search", "Tries every group, order and host"],
  compute: ["By speed only", "Shares follow speed; blind to the network"],
  memory: ["By memory lent", "Shares follow memory, the way exo deals layers"],
  even: ["Equal shares", "Everyone gets the same number of layers"],
  solo: ["One device alone", "No network at all, if one device can hold it"],
};

const words = (tokens) => "about " + count(Math.round((tokens * .75) / 500) * 500) + " words";
const cap = (t) => t[0].toUpperCase() + t.slice(1);
const mine = (s) => s.devices.find((d) => d.self);
const on = (v, word = "checked") => raw(v ? word : "");
// How often a layer looks back: every fourth in Qwen3.5 and 3.6, every one in the older dense models.
export const rhythm = (m) => m?.every ?? (/^(qwen3-|smollm)/.test(m?.id || "") ? 1 : 4);
export const mayRun = (s) => { const me = mine(s); return !s.owner || s.owner === me?.id || s.host === me?.id; };
const lending = (s) => s.devices.filter((d) => d.canRun !== false && d.role !== "pending" && !d.away);
const lentBy = (list) => list.reduce((a, d) => a + (d.pledgeBytes || 0), 0);

// ---------------------------------------------------------------- lending memory
// Uneven stops, because the useful step on a phone is a quarter of a gigabyte and on a
// workstation it is eight. The label always has room for the longest of them.
const STOPS = [.25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64];
export const stopsFor = (maxBytes) => { const m = maxBytes ? maxBytes / 2 ** 30 : 24; const s = STOPS.filter((x) => x <= m * 1.001); return s.length > 1 ? s : STOPS.slice(0, 2); };
export function lendSlider(id, valueBytes, maxBytes, { label = "Memory to lend", note = "" } = {}) {
  const stops = stopsFor(maxBytes), gb = valueBytes / 2 ** 30;
  let at = 0; stops.forEach((s, i) => { if (Math.abs(s - gb) < Math.abs(stops[at] - gb)) at = i; });
  return html`<div class="lend"><div class="lend-top"><label class="label" for="${id}">${label}</label><output class="num" for="${id}" data-out="${id}">${stops[at]} GB</output></div>
    <input type="range" id="${id}" data-act="lend" data-stops="${stops.join(",")}" min="0" max="${stops.length - 1}" step="1" value="${at}" style="--at:${(100 * at) / (stops.length - 1)}%" aria-valuetext="${stops[at]} gigabytes">
    ${note ? html`<p class="small soft">${note}</p>` : ""}</div>`;
}

// ---------------------------------------------------------------- the graphics chip
export function chipLine(chip) {
  if (!chip) return html`<p class="chipline"><span class="dot"></span>Looking at this device's graphics chip…</p>`;
  if (!chip.ok) return html`<p class="chipline bad"><span class="dot"></span><span><b>This device can't hold layers.</b> ${chip.why} It can still join and chat.</span></p>`;
  if (chip.caps?.software) return html`<p class="chipline so"><span class="dot"></span><span><b>No graphics chip in use.</b> The browser is imitating one with the processor, which is slow. It can still join and chat.</span></p>`;
  return html`<p class="chipline ${betterChipPossible(chip.gpu) ? "so" : "ok"}"><span class="dot"></span><span>Using <b>${chip.gpu.label}</b>${chip.gpu.integrated === true ? ", the chip built into the processor" : chip.gpu.integrated === false ? ", a graphics card of its own" : ""}.</span></p>`;
}
export function chipHint(gpu) {
  if (!betterChipPossible(gpu)) return "";
  return html`<details class="hint" data-key="chip-hint"><summary>${icon("bulb", 18)}<span>Has this computer got a separate graphics card? The browser isn't using it.</span>${icon("down", 16)}</summary>
    <ol><li>Open <b>Windows Settings › System › Display › Graphics</b>.</li><li>Add <b>${browserName()}</b>, choose <b>Options</b>, then <b>High performance</b>.</li><li>Close every ${browserName()} window and open this page again.</li></ol>
    <p>Running AI Swarm from its folder? <code>npm run gpu</code> opens a window that already uses the fast chip.</p></details>`;
}

// ---------------------------------------------------------------- devices
export function strip(range, layers, every, own, load) {
  const n = layers || 0, out = [];
  for (let i = 0; i < n; i++) {
    const has = range && i >= range[0] && i < range[1];
    const here = has && (!load || load.stage === "ready" || (i - range[0] + .5) / (range[1] - range[0]) <= (load.pct || 0) / 100);
    out.push(`<i class="${has ? (here ? "on" : "on coming") : ""}${every && (i + 1) % every === 0 ? " back" : ""}"></i>`);
  }
  return html`<div class="strip" role="img" aria-label="${range ? `Holds ${layersText(range)} of ${n}` : "Holds no layers"}" style="--n:${n};--own:${own}">${raw(out.join(""))}</div>`;
}

const STAGE = { download: "Downloading", gpu: "Moving to the graphics chip", ready: "Ready" };
export function deviceCard(d, s, colours) {
  const own = colours.css(d.id), L = s.model?.layers || 0, every = rhythm(s.model);
  const working = d.load && d.load.stage !== "ready", ms = d.speed?.msPerLayer;
  const speed = ms ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms a layer${d.speed.source === "measured" ? "" : ", estimated"}` : "";
  const facts = [
    d.range ? cap(layersText(d.range)) : "",
    d.usedBytes && d.range ? `${bytes(d.usedBytes)} of ${bytes(d.pledgeBytes)}` : d.canRun !== false && d.role !== "pending" ? `lends ${bytes(d.pledgeBytes)}` : "",
    speed, d.link?.rttMs != null ? `${Math.round(d.link.rttMs)} ms away${d.link.path === "relay" ? ", through a relay" : ""}` : "",
  ].filter(Boolean).join(" · ");
  const notes = d.away ? "Left. Waiting for it to come back." : d.canRun === false ? `Can chat, can't hold layers: ${d.why || "no usable graphics chip"}.` : facts;
  const canRemove = s.owner && s.owner === mine(s)?.id && !d.self && !d.away && d.role !== "pending";
  return html`<li class="dev ${d.away ? "away" : ""} ${d.role}" data-key="${d.id}" style="--own:${own};--own-ink:${colours.ink(d.id)}">
    <div class="dev-top"><span class="dev-face ${d.range || d.isHost ? "" : "idle"}">${icon(kindOf(d), 20)}</span>
      <div class="dev-id"><b class="trunc" title="${d.name}">${d.name}</b><span class="trunc">${d.gpu?.label || (d.canRun === false ? "No usable graphics chip" : "Graphics chip not reported")}</span></div>
      <span class="tags">${d.self ? html`<span class="tag">You</span>` : ""}${d.isHost ? html`<span class="tag host">Host</span>` : d.role === "standby" ? html`<span class="tag">Spare</span>` : ""}</span>
      ${canRemove ? html`<button type="button" class="icon-btn mini-x" data-act="remove" data-id="${d.id}" aria-label="Take ${d.name} out of the room" title="Take out of the room">${icon("close", 16)}</button>` : ""}</div>
    ${d.role === "pending" ? html`<p class="small">Wants to join this room.</p><div class="dev-ask"><button type="button" class="btn small primary" data-act="approve" data-id="${d.id}">Let in</button><button type="button" class="btn small" data-act="deny" data-id="${d.id}">Turn away</button></div>` : html`
    ${d.range && L ? strip(d.range, L, every, own, d.load) : ""}
    ${working ? html`<div class="dev-load"><div class="bar" role="progressbar" aria-label="Loading on ${d.name}" aria-valuenow="${Math.round(d.load.pct || 0)}" aria-valuemin="0" aria-valuemax="100"><i style="width:${Math.round(d.load.pct || 0)}%"></i></div><span>${STAGE[d.load.stage] || "Loading"}${d.load.stage === "download" && d.load.totalBytes ? html` <span class="num">${bytes(d.load.bytes)}</span> of <span class="num">${bytes(d.load.totalBytes)}</span>${d.load.cached ? ", from this device's own copy" : ""}` : "…"}</span></div>` : ""}
    <p class="dev-facts">${notes}</p>
    ${d.link?.verified === false && /[#&]k=/.test(s.link || "") ? html`<p class="dev-facts">Came in with the code, not the link, so its connection can't be checked.</p>` : ""}
    ${d.quiet ? html`<p class="dev-facts warn-text">Not answering at the moment.</p>` : d.hidden ? html`<p class="dev-facts warn-text">Its tab is in the background, which slows it down.</p>` : ""}`}
  </li>`;
}

// ---------------------------------------------------------------- inviting
let qrFor = "", qrMarkup = "";
function qr(link) {
  if (link !== qrFor) { qrFor = link; try { qrMarkup = qrSvg(link, { scale: 4, margin: 2, dark: "#16171c", light: "#fbfaf5" }); } catch { qrMarkup = ""; } }
  return raw(qrMarkup);
}
const localOnly = (link) => { try { return /^(localhost$|127\.|\[::1\])/.test(new URL(link).hostname); } catch { return false; } };
// a computer on the home network signs its own certificate, and browsers say so
const ownCertificate = (link) => /^https:\/\/(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(link || "");
export function invite(s, { big = false } = {}) {
  if (!s.link) return "";
  return html`<div class="invite ${big ? "big" : ""}">
    <div class="invite-qr" role="img" aria-label="QR code with the link to this room">${qr(s.link)}</div>
    <div class="invite-text"><p>${big ? "Scan this with a phone, or open the link on another computer." : "Scan, or open the link on another device."}</p>
      <button type="button" class="code-btn" data-act="copy-link" title="Copy the link"><span class="num">${s.code}</span>${icon("copy", 18)}<span class="sr">Copy the link to this room</span></button>
      <p class="small soft">${localOnly(s.link) ? html`<span class="warn-text">This address only works on this computer.</span> Open the page at the <b>https</b> address the server printed, then share that.` : ownCertificate(s.link) ? html`For devices on this Wi-Fi. The first time, each one warns that the connection isn't private, because this computer signs its own certificate. Choose <b>Advanced</b>, then <b>Proceed</b>. On an iPhone: <b>Show Details</b>, then <b>visit this website</b>.` : "The link lets a device straight in. Someone who only types the code waits until the owner lets them in."}</p></div></div>`;
}

// ---------------------------------------------------------------- choosing a model
// Every bar is on one scale and the room's memory is one line through all of them,
// so "does it fit" is read off the picture: a bar that crosses the line does not.
export function modelCards(s) {
  const lent = lentBy(lending(s)), list = s.models;
  if (!list.length) return html`<div class="models waiting-models"><p class="soft">Working out what these devices can run together…</p></div>`;
  const top = Math.max(lent * 1.12, ...list.map((m) => m.needBytes || 0), 1);
  const card = (m) => {
    const off = m.status === "planned", picked = m.id === s.pick;
    const speed = m.tps ? `, about ${rate(m.tps)} tokens a second` : "";
    return html`<button type="button" role="radio" class="model ${picked ? "on" : ""} ${m.fits ? "" : "short"}" data-key="${m.id}" data-act="model" data-id="${m.id}" aria-checked="${String(picked)}" tabindex="${picked || (!s.pick && m === list[0]) ? 0 : -1}" ${on(off, "disabled")}>
      <span class="radio" aria-hidden="true"></span>
      <span class="model-text"><span class="model-top"><b>${m.label}</b>${m.recommended ? html`<span class="tag best">Best fit here</span>` : ""}</span>
        <span class="model-blurb">${m.blurb || ""}</span></span>
      <span class="need"><span class="need-bar"><i style="width:${((100 * (m.needBytes || 0)) / top).toFixed(2)}%"></i></span>
        <span class="need-text">${off ? m.why || "Not available yet" : m.fits ? `Needs ${bytes(m.needBytes)}${m.spill ? ", part of it in the computers' own memory" : ""}${speed}` : m.shortBytes ? `Needs ${bytes(m.needBytes)}: ${bytes(m.shortBytes)} short` : cap(m.why || "does not fit these devices")}</span></span></button>`;
  };
  // What a room should run today first; the older ones stay a click away.
  const now = list.filter((m) => m.shelf !== "earlier"), before = list.filter((m) => m.shelf === "earlier");
  return html`<div class="models" role="radiogroup" aria-label="Model" style="--line-at:${((100 * lent) / top).toFixed(2)}%">${now.map(card)}${before.length ? html`<details class="models-more" data-key="earlier" ${on(before.some((m) => m.id === s.pick), "open")}><summary>${icon("down", 18)}<span>Earlier models</span><span class="need" aria-hidden="true"></span></summary>${before.map(card)}</details>` : ""}<p class="models-key" aria-hidden="true"><span></span><span></span><span class="need"><em><b class="num">${bytes(lent)}</b> lent</em></span></p></div>`;
}

export function contextChoice(s) {
  const c = s.context, auto = c.choice === "auto" || c.choice == null;
  const row = (value, picked, title, note, off) => html`<button type="button" role="radio" class="ctx ${picked ? "on" : ""}" data-key="ctx-${value}" data-act="context" data-ctx="${value}" aria-checked="${String(picked)}" tabindex="${picked ? 0 : -1}" ${on(off, "disabled")}><b>${title}</b><span>${note}</span></button>`;
  return html`<div class="ctxs" role="radiogroup" aria-label="How much of the conversation it can keep in view">
    ${row("auto", auto, "Automatic", auto && c.window ? `${kilo(c.window)} here: the longest at full speed` : "The longest this room holds at full speed")}
    ${c.options.map((o) => row(o.ctx, !auto && c.choice === o.ctx, kilo(o.ctx), !o.fits ? "Not enough memory" : o.sameSpeed === false ? words(o.ctx) + ", slower" : words(o.ctx), !o.fits))}</div>`;
}

export function setup(s, { starting = false } = {}) {
  const running = !!s.plan && s.phase !== "idle", m = s.models.find((x) => x.id === s.pick), able = lending(s);
  const owner = s.devices.find((d) => d.id === s.owner), me = mine(s);
  if (!mayRun(s)) return html`<div class="setup narrow"><h1>${owner ? `${owner.name} is setting up the room` : "Waiting for the room to start"}</h1>
    <p class="lead">Your device is in. When the room starts, it downloads only the layers it is given.</p>
    <div class="card pad">${lendSlider("lend-guest", me?.pledgeBytes || 2 ** 31, me?.maxPledgeBytes, { note: "Lend what you can spare. You get it back the moment you close this page." })}</div>${invite(s)}</div>`;
  const back = running || s.stranded || s.resume;
  return html`<div class="setup">
    <div class="setup-head"><h1>${running ? "Change the model" : "Set up the room"}</h1>${back ? html`<button type="button" class="btn small" data-act="back-to-chat">${running ? "Back to the chat" : "See the chat"}</button>` : ""}</div>
    ${s.resume ? html`<div class="resume" data-key="resume">${icon("chat", 22)}<p><b>Your last chat is still here</b>, ${plural(s.resume.turns, "message")} long. Start the room and it carries on from where it stopped.</p><button type="button" class="btn small" data-act="forget">Forget it</button></div>` : ""}
    ${running ? "" : html`<section class="setup-part" data-key="invite"><h2>Bring in your other devices</h2>${invite(s, { big: true })}</section>`}
    <section class="setup-part" data-key="model"><h2>Pick a model</h2><p class="soft">${able.length === 1 ? "Your device lends" : `These ${able.length} devices lend`} <b class="num ink">${bytes(lentBy(able))}</b>${able.length === 1 ? "" : " between them"}. A bigger model answers better and needs more of it. ${s.auto ? "The room picks the best one that fits; choose another if you like." : html`<button type="button" class="link" data-act="model" data-id="auto">Let the room choose</button>`}</p>${modelCards(s)}</section>
    <section class="setup-part" data-key="ctx"><h2>How much it keeps in view</h2><p class="soft">Everything said so far has to fit in this window. A longer one takes more memory, not more time.</p>${contextChoice(s)}</section>
    <div class="start-bar" data-key="start"><div><b>${m?.label || "Pick a model"}</b><span>${!m ? "Working out what fits…" : !m.fits ? (m.shortBytes ? html`Lend ${bytes(m.shortBytes)} more, or bring another device.` : cap(m.why || "it does not fit these devices") + ".") : `${kilo(s.context.choice === "auto" ? s.context.window || m.ctx || 0 : s.context.choice)} window · ${plural(able.length, "device")} ready`}</span></div>
      <button type="button" class="btn primary" data-act="start" ${on(!m || !m.fits || starting, "disabled")}>${starting ? "Planning…" : running ? "Load this model" : "Start the room"}</button></div></div>`;
}

// ---------------------------------------------------------------- loading
export function loading(s, colours) {
  const parts = s.devices.filter((d) => d.range && d.load);
  const total = parts.reduce((a, d) => a + (d.load.totalBytes || 0), 0), got = parts.reduce((a, d) => a + (d.load.stage === "ready" ? d.load.totalBytes || 0 : d.load.bytes || 0), 0);
  const slow = parts.filter((d) => d.load.stage !== "ready").sort((a, b) => a.load.pct - b.load.pct)[0];
  return html`<div class="setup narrow"><h1>Loading ${s.model?.label || "the model"}</h1>
    <p class="lead">${parts.length > 1 ? "Each device downloads only its own layers." : "This device holds the whole model."} The next start uses the copy each browser keeps.</p>
    ${parts.length ? html`<div class="card pad loads">${parts.map((d) => html`<div class="load" data-key="${d.id}" style="--own:${colours.css(d.id)}"><div class="load-top"><b class="trunc">${d.name}</b><span class="num">${d.load.stage === "ready" ? "Ready" : Math.round(d.load.pct || 0) + "%"}</span></div>
      <div class="bar" role="progressbar" aria-label="${d.name}" aria-valuenow="${Math.round(d.load.pct || 0)}" aria-valuemin="0" aria-valuemax="100"><i style="width:${d.load.stage === "ready" ? 100 : Math.round(d.load.pct || 0)}%"></i></div>
      <span class="small soft">${cap(layersText(d.range))}${s.model?.layers ? ` of ${s.model.layers}` : ""}${d.load.totalBytes ? `, ${bytes(d.load.totalBytes)}` : ""}${d.load.stage === "gpu" ? ", moving to the graphics chip" : d.load.cached ? ", already on this device" : ""}</span></div>`)}</div>` : html`<div class="card pad"><p class="soft">Working out who holds which layers…</p></div>`}
    <p class="small soft">${total ? html`<span class="num">${bytes(got)}</span> of <span class="num">${bytes(total)}</span>. ` : ""}${slow && parts.length > 1 ? `Waiting for ${slow.name}. Slow connections are fine.` : ""}${s.weights?.label ? ` Files come from ${s.weights.label}.` : ""}</p></div>`;
}

// ---------------------------------------------------------------- the plan
export function planPanel(s) {
  const p = s.plan, by = new Map(s.devices.map((d) => [d.id, d])), run = mayRun(s);
  const change = html`<section class="part" data-key="model"><h3>Model and window</h3><div class="kv"><span>${s.model?.label || "None yet"}</span><span class="num">${s.context.window ? kilo(s.context.window) + " window" : ""}</span></div>
    ${run && s.plan && s.phase !== "loading" ? html`<button type="button" class="btn small" data-act="change-model">Change the model or window</button>` : ""}</section>`;
  if (!p) return html`${change}<section class="part" data-key="none"><h3>Who holds what</h3><p class="soft small">The plan is made when the room starts. The fastest graphics chip is filled first, then the next, and a device that would only slow the room down stays free as a spare.</p></section>`;
  const rows = p.compare || [], top = Math.max(...rows.map((r) => r.tokensPerSec || 0), 1e-9);
  const shown = rows.some((r) => r.strategy === p.strategy) ? p.strategy : rows.find((r) => r.relative === 1)?.strategy;
  const workers = p.chain.slice(1).map((id) => by.get(id)).filter((d) => d && !d.away);
  return html`${change}
    <section class="part" data-key="why"><h3>Why these devices</h3><ul class="why">${(p.why || []).map((w) => html`<li>${w}</li>`)}</ul>${p.predictedTps ? html`<p class="soft small">Predicted: about ${rate(p.predictedTps)} tokens a second, before guessing ahead.</p>` : ""}</section>
    ${rows.length ? html`<section class="part" data-key="cmp"><h3>Compared with other ways to share</h3><p class="soft small">Predicted tokens a second for this room.</p>
      <div class="cmp">${rows.map((r) => html`<div class="cmp-row ${r.strategy === shown ? "on" : ""}" data-key="${r.strategy}"><span class="cmp-k">${(STRATEGY[r.strategy] || [r.strategy])[0]}</span><span class="num">${r.tokensPerSec ? rate(r.tokensPerSec) : "Won't fit"}</span><span class="cmp-bar"><i style="width:${r.tokensPerSec ? Math.max(2, (100 * r.tokensPerSec) / top) : 0}%"></i></span></div>`)}</div></section>` : ""}
    ${run ? html`<section class="part" data-key="how"><div class="field"><label for="strategy">How to share the layers</label><select class="input" id="strategy" data-act="strategy">${Object.entries(STRATEGY).map(([k, [t]]) => html`<option value="${k}" ${on(k === s.strategy, "selected")}>${t}</option>`)}</select><p class="small soft">${(STRATEGY[s.strategy] || ["", ""])[1]}. A change applies the next time the model loads.</p></div></section>` : ""}
    ${s.host === mine(s)?.id && workers.length ? html`<section class="part" data-key="drop"><h3>Try losing a device</h3><p class="soft small">Closes the chosen device's page, exactly as if someone walked off with it. The room plans again and finishes the same answer.</p><div class="drop">${workers.map((d) => html`<button type="button" class="btn small danger" data-key="drop-${d.id}" data-act="drop" data-id="${d.id}">Close ${d.name}</button>`)}</div></section>` : ""}
    <section class="part" data-key="from"><h3>What travels, and from where</h3><p class="small soft">${s.weights?.label ? `Model files come from ${s.weights.label}. ` : ""}Each device fetches only the bytes of its own layers and keeps them for next time.${p.chain.length > 1 && s.wire ? ` Between devices, numbers travel ${s.wire === "f16" ? "as 2 bytes each: half the size, slightly rounded, because a link here is slow" : "as 4 bytes each, nothing rounded"}.` : ""}</p></section>`;
}

// ---------------------------------------------------------------- how it answers
export function answersPanel(s, ui) {
  const set = s.settings, mode = set.sampling || "recommended", c = ui.custom, run = mayRun(s);
  const slide = (k, label, min, max, step, note) => html`<div class="lend"><div class="lend-top"><label class="label" for="cs-${k}">${label}</label><output class="num" data-out="cs-${k}">${c[k]}</output></div><input type="range" id="cs-${k}" data-act="custom" data-k="${k}" min="${min}" max="${max}" step="${step}" value="${c[k]}" style="--at:${(100 * (c[k] - min)) / (max - min)}%"><p class="small soft">${note}</p></div>`;
  return html`<section class="part" data-key="you"><h3>Your questions</h3>
      ${s.model?.thinking !== false ? html`<label class="switch"><input type="checkbox" data-act="think" ${on(set.think)}><span>Think first<small>It reasons before it answers. Slower, and better at hard questions.</small></span></label>` : ""}
      ${ui.canMark ? html`<label class="switch"><input type="checkbox" data-act="marks" ${on(ui.marking)}><span>Underline guessed words<small>Words the room guessed ahead and the full model then confirmed.</small></span></label>` : ""}</section>
    ${run ? html`<section class="part" data-key="room"><h3>The room</h3>
      ${"guessAhead" in set ? html`<label class="switch"><input type="checkbox" data-act="guess" ${on(set.guessAhead)}><span>Guess ahead<small>Sends likely next words round together and keeps the ones the model agrees with. The answer is the same either way.</small></span></label>` : ""}
      ${"exact" in set ? html`<label class="switch"><input type="checkbox" data-act="exact" ${on(set.exact)}><span>Never round anything<small>Numbers travel between devices at full length whatever the connection, and every chip uses the same arithmetic. Rooms with different makes of chip already do the second part. Long questions are read more slowly. Applies at the next start.</small></span></label>` : ""}
      <div class="field"><label for="sampling">How each word is picked</label><select class="input" id="sampling" data-act="sampling"><option value="recommended" ${on(mode === "recommended", "selected")}>As the model's makers recommend</option><option value="greedy" ${on(mode === "greedy", "selected")}>Always the likeliest word</option><option value="custom" ${on(mode === "custom", "selected")}>My own settings</option></select></div>
      ${mode === "custom" ? html`<div class="custom" data-key="custom">${slide("temperature", "Temperature", 0, 1.5, .05, "Higher is more varied. 0 always takes the likeliest word.")}${slide("topP", "Top-p", .1, 1, .01, "Keeps the likeliest words that add up to this share.")}${slide("topK", "Top-k", 1, 64, 1, "Never looks past this many candidates.")}${slide("presencePenalty", "Presence penalty", 0, 2, .1, "Discourages words it has already used.")}</div>` : ""}
      ${set.seed != null ? html`<div class="field"><label for="seed">Seed</label><input class="input num" id="seed" data-act="seed" inputmode="numeric" autocomplete="off" placeholder="New for every chat" value="${set.seedFixed ? set.seed : ""}"><p class="small soft">With the same seed, the same questions get the same answers. This chat uses <span class="num">${set.seed}</span>.</p></div>` : ""}</section>` : html`<section class="part" data-key="room"><p class="small soft">The host decides how words are picked for the whole room.</p></section>`}
    <section class="part" data-key="chat"><h3>This conversation</h3><div class="drop"><button type="button" class="btn small" data-act="export" ${on(!s.chat.length, "disabled")}>${icon("save", 18)}Save as Markdown</button><button type="button" class="btn small" data-act="new-chat" ${on(!s.chat.length || !run, "disabled")}>${icon("plus", 18)}New chat</button></div>${run ? "" : html`<p class="small soft">Only the room's owner can clear the chat.</p>`}</section>`;
}

export function logPanel(lines) {
  return html`<details class="part log" data-key="log"><summary><h3>What the room has been doing</h3>${icon("down", 16)}</summary><ol>${lines.slice(-80).reverse().map((l) => html`<li class="${l.level}" data-key="${l.n}"><time class="num">${new Date(l.at).toLocaleTimeString([], { hour12: false })}</time><span>${l.text}</span></li>`)}</ol><button type="button" class="btn small" data-act="copy-log">Copy the log</button></details>`;
}

// ---------------------------------------------------------------- the strip above the chat
export function banner(s) {
  const run = mayRun(s), again = run ? html`<div class="banner-act"><button type="button" class="btn small" data-act="change-model">Set it up again</button></div>` : "";
  if (s.phase === "failed") return html`<div class="banner bad" role="alert" data-key="problem">${icon("warn", 22)}<div><b>${s.problem.title}</b><p>${s.problem.text}</p></div>${again}</div>`;
  if (s.stranded) return html`<div class="banner" role="status" data-key="stranded">${icon("warn", 22)}<div><b>The host left the room</b><p>Waiting a moment in case it comes back. If it doesn't, another device takes over and the conversation carries on.</p></div>${again}</div>`;
  const r = s.recovery;
  if (r) {
    const left = r.until ? Math.max(0, Math.ceil((r.until - Date.now()) / 1000)) : null;
    const text = { waiting: `Waiting for it to come back${left ? `, ${left} s` : ""}. Nothing is lost.`, planning: "Working out who takes its layers.", loading: "Fetching the missing layers.", replaying: `Running the conversation through again so the new holder remembers it${r.detail ? `: ${r.detail}` : ""}.` }[r.stage];
    return html`<div class="banner" role="status" data-key="recovery">${icon("again", 22)}<div><b>${r.name} left${{ waiting: "", planning: ": planning again", loading: ": moving its layers", replaying: ": catching up" }[r.stage]}</b><p>${text}</p>${r.stage === "waiting" ? "" : html`<div class="bar" role="progressbar" aria-label="Recovery" aria-valuenow="${Math.round(r.pct || 0)}" aria-valuemin="0" aria-valuemax="100"><i style="width:${Math.round(r.pct || 0)}%"></i></div>`}</div>
      ${r.stage === "waiting" ? html`<div class="banner-act"><button type="button" class="btn small" data-act="go-on" data-id="${r.deviceId || ""}">Continue without it</button></div>` : ""}</div>`;
  }
  const knocking = s.devices.filter((d) => d.role === "pending");
  if (knocking.length && run) return html`${knocking.map((d) => html`<div class="banner ask" role="alert" data-key="ask-${d.id}">${icon(kindOf(d), 22)}<div><b>${d.name} wants to join</b><p>${d.gpu?.label || "It has no usable graphics chip, so it would only chat."}</p></div><div class="banner-act"><button type="button" class="btn small" data-act="deny" data-id="${d.id}">Turn away</button><button type="button" class="btn small primary" data-act="approve" data-id="${d.id}">Let in</button></div></div>`)}`;
  return "";
}

// ---------------------------------------------------------------- the middle of the ring
export function centre(s, { tps, word }) {
  const holders = s.devices.filter((d) => d.range).length, L = s.model?.layers;
  if (s.phase === "failed") return { big: "Stopped", small: "", tone: "bad" };
  if (s.recovery?.stage === "waiting") { const left = s.recovery.until ? Math.max(0, Math.ceil((s.recovery.until - Date.now()) / 1000)) : null; return { big: left === null ? "Waiting" : left + " s", small: "waiting for", note: s.recovery.name, tone: "warn" }; }
  if (s.recovery) return { big: Math.round(s.recovery.pct || 0) + "%", small: { planning: "planning again", loading: "moving layers", replaying: "catching up" }[s.recovery.stage], tone: "warn" };
  if (s.phase === "loading") return { big: Math.round(overall(s)) + "%", small: "loaded" };
  if (s.phase === "answering") {
    if (tps) return { big: rate(tps), small: "tokens a second", note: word || null };
    const r = s.reading; return r?.total ? { big: Math.round((100 * r.done) / r.total) + "%", small: "of your question read" } : { big: "Reading", small: "your question" };
  }
  if (!s.model) return { big: "Your devices", small: "waiting for a model" };
  if (!s.plan) return { big: s.model.label, small: L ? `${L} layers to share` : "ready to share out" };
  return { big: s.model.label, small: `${plural(holders, "device")}${L ? `, ${L} layers` : ""}` };
}
