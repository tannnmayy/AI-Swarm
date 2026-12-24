// The room: turns a set of connected devices into one model.
//
// One device is the host. It owns the conversation, the tokenizer, the word table, the
// output head and the sampler (room/host.js). The others are workers holding a contiguous
// range of layers. Together they form a chain in layer order, and the last worker sends
// the hidden state back to the host (room/chain.js).
//
// This file is everything around that: who is here, what each device is worth, which
// arrangement of layers to use, loading it, noticing when it breaks, and mending it.
//
// Placement comes from scheduler/plan.js, which decides together which devices are worth
// including at all, in what order, holding which layers, and which one should be host. It
// is given measurements, not guesses: a short GPU probe before anyone holds weights, and
// the real thing timed once they do. When the two disagree enough to matter, the layers
// are moved before the conversation starts.
//
// A page drives the room through state() and a handful of methods, and is told "change"
// when state() would answer differently. Every device renders the same room: what only
// the host knows travels to the others as a status message.

import { Mesh } from "./mesh.js";
import { chooseEncoding } from "./wire.js";
import { Chain, Stage, ChainError } from "./chain.js";
import { Host } from "./host.js";
import { SAVED_POINTS } from "./conversation.js";
import { PROTOCOL, mayReceive, newKey, deviceId } from "./protocol.js";
import { newSeed } from "./sampling.js";
import { keepAwake, release as letSleep } from "./awake.js";
import { loadConfig } from "./config.js";
import { createEngine } from "../engine/factory.mjs";
import { detectCaps, isPhone } from "../engine/device.mjs";
import { Awake } from "../engine/awake.mjs";
import { loadManifest, shapeOf } from "../engine/manifest.mjs";
import { textFromGGUF, textFromJSON } from "../engine/text.mjs";
import { MODELS, getModel, capabilityGap } from "../models/registry.mjs";
import { resolveDelivery, originLabel } from "../models/delivery.mjs";
import { compareAll } from "../scheduler/plan.js";
import { rttLookup, modelSpec, memoryFor, predict } from "../scheduler/cost.js";
import { specFromManifest, roomBytes } from "../scheduler/spec.js";
import { pickContext, LADDER as LADDER_CTX } from "../scheduler/context.js";
import { spillPlan } from "../scheduler/spill.js";
import { probeGpu, speedFromProbe } from "../scheduler/gpu-probe.mjs";
import { measureMacsPerSec, watchPressure } from "../scheduler/probe.js";
import { recallSpeed, rememberSpeed } from "../scheduler/speed-memory.js";
import { suggestPledge, suggestSpare } from "../scheduler/pledge.js";

export { MODELS };

// Best first: what a room should run if it can run anything.
const LADDER = ["qwen3.6-35b", "qwen3.5-9b", "qwen3.5-4b", "qwen3.5-2b", "qwen3.5-0.8b"];
// A model that is better but writes slower than this is not the one to suggest.
const PLEASANT_TPS = 7;
const QUIET_LOAD_MS = 90000;          // no word from a loading device for this long: it stopped
const LONGEST = 6e6;                   // characters in one message: more than any window holds
const SAVE_KEY = "aiswarm-room";
const RESUME_MS = 5 * 60 * 1000;      // a host page back within this long was reloaded, not reopened
const SUCCEED_MS = 12000;             // how long a room waits for a lost host before another device takes over

const store = { get: (k) => { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* full or absent */ } } };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

// The outside world, in one place, so that a room can be exercised without a GPU or a
// network (tests/room.test.mjs).
const IO = {
  createEngine, detectCaps, probeGpu, loadManifest,
  text: (d) => (d.engineKind === "cpu-smollm" ? textFromJSON(d.dir + "/tokenizer.json") : textFromGGUF(d)),
  deliver: async (id, cfg) => resolveDelivery(getModel(id), { prefer: cfg.delivery, carries: cfg.models }),
  config: loadConfig,
  // what this device could keep outside its graphics chip: { ram: bytes, disk: bool }, and
  // how to read experts from that disk (native/join.mjs answers both)
  spare: (caps, kind) => suggestSpare({ caps, kind, deviceMemoryGB: globalThis.navigator?.deviceMemory ?? null }),
  expertReader: () => null,
};

export class Room {
  // key: the secret from the room's link; a device without it has to be let in.
  // context: "auto" for the longest window the room holds at full speed, or a number.
  // open: as the first one in, let anyone who knows the code join without asking.
  constructor({ code, name, key = null, model = "auto", context = "auto", open = false, kind = null, strategy = "auto", mesh = null, id = null, io = {} } = {}) {
    this.io = { ...IO, ...io };
    this.code = String(code || "").toUpperCase();
    this.key = key; this.name = name; this.kind = kind || (isPhone() ? "phone" : "computer");
    this.modelChoice = model; this.contextChoice = context; this.strategy = strategy;
    this.mesh = mesh || new Mesh({ room: this.code, name, key, open, id });
    this.phase = "offline";
    this.settings = { think: false, sampling: "recommended", custom: null, guessAhead: true, exact: false };
    this._fixedSeed = null; this.seed = newSeed();

    this.caps = null; this.probe = null; this.measured = {};       // what this device is worth
    this.pledgeBytes = null; this.maxPledge = null;
    this.specs = new Map();                                        // "id|ctx" -> spec

    this.model = null; this.ctx = 0;                               // what the room runs
    this.hostId = null; this.isHost = false;
    this.dealNo = 0; this.order = []; this.ranges = new Map(); this.lastPlan = null;
    this.engine = null; this.held = null; this.stage = null; this.host = null; this.chain = null;
    this.loads = new Map(); this.failed = new Map(); this.away = new Map(); this.expected = new Set();
    this.chat = [];                                                // the conversation as shown
    this.view = null;                                              // the host's latest status
    this.reading = null; this.laps = [];
    this._h = new Map(); this._early = new Map();
    this._wire();
  }

  // ---------------------------------------------------------------- events
  on(evt, fn) { if (!this._h.has(evt)) this._h.set(evt, new Set()); this._h.get(evt).add(fn); return this; }
  off(evt, fn) { this._h.get(evt)?.delete(fn); return this; }
  _emit(evt, ...a) { for (const fn of this._h.get(evt) || []) { try { fn(...a); } catch (e) { console.error("[room] " + evt, e); } } }
  log(level, text) { this._emit("log", { level, text, at: Date.now() }); }
  toast(text, tone = "info") { this._emit("toast", { text, tone }); if (this.isHost) this.mesh.broadcast({ t: "toast", text, tone }); }
  // Many things change at once; the page needs to hear about it once.
  changed() {
    if (this._pending) return;
    this._pending = true;
    const go = () => { this._pending = false; if (this.isHost || this.isOwner) this._publish(); this._emit("change", this.state()); };
    if (typeof requestAnimationFrame === "function" && typeof document !== "undefined" && document.visibilityState === "visible") requestAnimationFrame(go);
    else setTimeout(go, 16);
  }
  setPhase(p) { if (this.phase !== p) { this.phase = p; this.changed(); } }

  get id() { return this.mesh.id; }
  get peers() { return this.mesh.roster(); }
  get isOwner() { return !!this.mesh.id && this.mesh.ownerId === this.mesh.id; }
  _peer(id) { return this.peers.find((p) => p.id === id); }
  nameOf(id) { return id === this.id ? this.name : this._peer(id)?.name || this.away.get(id)?.name || this.view?.names?.[id] || "a device"; }

  // ---------------------------------------------------------------- joining
  async join({ pledgeBytes = null } = {}) {
    if (!globalThis.crypto?.subtle && typeof location !== "undefined" && location.protocol === "http:" && !/^(localhost|127\.0\.0\.1)$/.test(location.hostname)) {
      throw new Error("open this page over https: browsers only allow graphics and peer connections there");
    }
    this.setPhase("joining");
    const cfg = this.cfg = await this.io.config();
    // On a static deployment the signalling service is on a different host than the pages,
    // and the mesh has no way to guess that.
    if (cfg.signalUrl) this.mesh.url = cfg.signalUrl;
    if (cfg.iceServers) this.mesh.iceServers = cfg.iceServers;
    for (const w of [cfg.warning, cfg.iceWarning]) if (w) this.log("warn", w);

    this.mesh.id ||= deviceId();
    this.caps = await this.io.detectCaps();
    await this._measure();
    const hint = suggestPledge({ caps: this.caps, deviceMemoryGB: globalThis.navigator?.deviceMemory ?? null, kind: this.kind });
    this.maxPledge = hint.maxBytes;
    this.pledgeBytes = Math.min(pledgeBytes ?? hint.defaultBytes, hint.maxBytes);
    this.spare = await this.io.spare(this.caps, this.kind);
    this._announce();

    const r = await this.mesh.connect();
    this.code = r.room; this.name = this.mesh.name;
    this._unwatch = watchPressure((state) => {
      // A phone that starts throttling should be planned around next time, not left to set
      // the pace unnoticed.
      this.pressure = state;
      if (state === "serious" || state === "critical") this._announce();
    });
    this._gossip = setInterval(() => this._announce(), 4000);
    if (typeof document !== "undefined") {
      this._onVis = () => { this._announce(); this.changed(); };
      document.addEventListener("visibilitychange", this._onVis);
      this._onHide = () => this.leave();
      addEventListener("pagehide", this._onHide);
    }
    this.setPhase("idle");
    this._outlookSoon();
    this._offerResume();
    return r;
  }

  // What this device can do, measured rather than assumed. The GPU probe runs small
  // programs of the shape the models use; a number from an earlier session with real
  // layers beats it.
  async _measure() {
    try {
      if (this.caps.webgpu) this.probe = await this.io.probeGpu(null, null);
      else { const { macsPerSec } = await measureMacsPerSec({ budgetMs: 250 }); this.cpuMacs = macsPerSec; }
    } catch (e) { this.log("warn", "could not measure this device: " + e.message); }
    for (const id of Object.keys(MODELS)) { const ms = recallSpeed(this.caps, id); if (ms) this.measured[id] = ms; }
  }

  // A link was measured. The others plan with it too, so they should not have to wait for
  // the next round of gossip.
  _announceSoon() { this._soon ||= setTimeout(() => { this._soon = null; if (this.phase !== "offline") this._announce(); }, 250); }
  _announce() {
    const rtts = {}, mbps = {};
    for (const p of this.peers) { if (p.rtt != null) rtts[p.id] = p.rtt; if (p.mbps != null) mbps[p.id] = p.mbps; }
    const c = this.caps || {};
    this.mesh.setMeta({
      v: PROTOCOL, kind: this.kind,
      gpu: c.webgpu ? { label: c.label, vendor: c.vendor, arch: c.architecture, integrated: c.integrated } : null,
      caps: { webgpu: !!c.webgpu, shaderF16: !!c.shaderF16, bind: c.maxStorageBufferBindingSize || null },
      pledge: this.pledgeBytes, maxPledge: this.maxPledge, spare: this.spare ? { ram: this.spare.ram || 0, disk: !!this.spare.disk } : null, probe: this.probe, cpuMacs: this.cpuMacs || null, measured: this.measured,
      ram: globalThis.navigator?.deviceMemory || null, pressure: this.pressure || null,
      hidden: typeof document !== "undefined" && document.visibilityState === "hidden",
      rtts, mbps,
    });
  }

  leave() {
    clearInterval(this._gossip); clearTimeout(this._soon); clearTimeout(this._heir);
    this._unwatch?.();
    if (this._onVis) document.removeEventListener("visibilitychange", this._onVis);
    if (this._onHide) removeEventListener("pagehide", this._onHide);
    this.chain?.close(); this.stage?.close();
    this._loading?.abort(new Error("left the room"));
    this.mesh.close();
    this._letGo();
    letSleep();
    this.setPhase("offline");
  }

  // ---------------------------------------------------------------- what the room could run
  async _spec(id, ctx) {
    const key = id + "|" + ctx;
    if (this.specs.has(key)) return this.specs.get(key);
    const d = getModel(id);
    let s;
    if (d.engineKind === "cpu-smollm") {
      const dir = d.sources.mirror.dir, res = await fetch(dir + "/manifest.json");
      if (!res.ok) throw new Error("this deployment does not carry " + d.label);
      s = modelSpec(await res.json(), { precision: "f32", maxSeq: ctx });
    } else s = specFromManifest(await this.io.loadManifest(id), { ctx, marks: SAVED_POINTS, label: d.label, drafter: d.draft !== false });
    this.specs.set(key, s);
    return s;
  }

  // Everyone who could take part, as the planner wants them.
  _devices(id, spec) {
    const d = getModel(id), out = [];
    const add = (devId, name, m) => {
      if (m.v !== PROTOCOL || capabilityGap(d, m.caps || {})) return;
      if (this.failed.get(devId)?.has(id)) return;                   // tried and could not
      const speed = d.engineKind === "cpu-smollm" ? (m.cpuMacs ? { msPerLayer: spec.layerMACs / m.cpuMacs * 1000 } : null) : speedFromProbe(m.probe, spec);
      const real = m.measured?.[id];
      if (!speed && !real) return;
      out.push({
        id: devId, name, kind: m.kind || "computer", budgetBytes: m.pledge || 0,
        // a hidden tab is slowed several-fold by its browser
        msPerLayer: (real || speed.msPerLayer) * (m.hidden ? 3 : 1), gbps: speed?.gbps, stageMs: speed?.stageMs,
        ramBytes: m.ram ? m.ram * 2 ** 30 * 0.6 : undefined, maxBindBytes: m.caps?.bind || undefined, spare: m.spare || null,
      });
    };
    add(this.id, this.name, this.mesh.meta);
    for (const p of this.peers) if (p.ready && !p.quiet) add(p.id, p.name, p.meta || {});
    return out;
  }
  _links() {
    const rtt = {}, bw = {};
    const put = (id, m) => { rtt[id] = { ...(m.rtts || {}) }; bw[id] = { ...(m.mbps || {}) }; };
    const own = this.peers.filter((p) => p.ready);
    for (const p of own) put(p.id, p.meta || {});
    put(this.id, { rtts: Object.fromEntries(own.filter((p) => p.rtt != null).map((p) => [p.id, p.rtt])), mbps: Object.fromEntries(own.filter((p) => p.mbps != null).map((p) => [p.id, p.mbps])) });
    // A pair nobody has measured gets the worst link actually seen, not a free one:
    // assuming otherwise is how a plan looks great and runs badly.
    const seen = Object.values(rtt).flatMap((r) => Object.values(r)).filter(Number.isFinite);
    const f = rttLookup(rtt, { fallback: seen.length ? Math.max(...seen) : 25 });
    f.mbps = (a, b) => bw[a]?.[b] ?? bw[b]?.[a] ?? 0;
    return f;
  }

  // A device that has just arrived is an unknown distance away for a second or two, and
  // both the arrangement and the precision on the wire hang on that number. Starting can
  // wait for it, but not for a pair that never manages to connect.
  async _linksMeasured(ms = 3500) {
    const until = Date.now() + ms;
    const missing = () => {
      const all = this.peers.filter((p) => p.ready && !p.quiet && p.meta?.v === PROTOCOL);
      if (all.some((p) => p.known === false)) return true;
      const told = (a, b) => a.meta.mbps?.[b.id] != null && a.meta.rtts?.[b.id] != null;
      return all.some((a, i) => all.slice(i + 1).some((b) => !told(a, b) && !told(b, a)));
    };
    while (missing() && Date.now() < until) await wait(50);
  }

  // The best arrangement for one model: which window, which devices, which layers.
  // host: the device that has to run the conversation, when that is already decided.
  async _solve(id, { context = this.contextChoice, strategy = this.strategy, ladder = null, host = null } = {}) {
    const d = getModel(id), cpu = d.engineKind === "cpu-smollm", base = d.maxSeqDefault || 512;
    const first = await this._spec(id, base), max = first.contextMax || base, asked = typeof context === "number" ? Math.min(context, max) : null;
    ladder ||= cpu ? [base] : LADDER_CTX.filter((c) => c <= max);
    const specs = new Map([[base, first]]);
    for (const c of [...(cpu ? [] : [2048, 4096]), ...ladder, ...(asked ? [asked] : [])]) if (!specs.has(c)) specs.set(c, await this._spec(id, c));
    const devices = this._devices(id, first).map((d) => (host && d.id !== host ? { ...d, canHost: false } : d));
    if (!devices.length) return { ctx: base, spec: first, plan: null, options: [], devices };
    const pick = pickContext((c) => specs.get(c) || first, devices, this._links(), { ladder, strategy, choice: asked || "auto", contextMax: max });
    if (!pick.plan && first.experts) {
      // Not on the graphics chips alone. With experts in some computers' memory, perhaps.
      const windows = asked ? [asked] : [32768, 16384, 8192].filter((c) => specs.has(c));
      const s = spillPlan(await this.io.loadManifest(id), (c) => specs.get(c) || first, devices, this._links(), { windows, strategy });
      if (s) return { ...s, options: pick.options, devices };
    }
    return { ctx: pick.ctx || base, spec: pick.spec || first, plan: pick.plan, options: pick.options, reduced: pick.reduced, devices, spill: [] };
  }

  _outlookSoon() { clearTimeout(this._later); this._later = setTimeout(() => this._outlook().catch((e) => this.log("warn", e.message)), 350); }
  // For each model: does this room hold it, and how fast would it write? Every model is
  // looked at with a short window; only the one about to run gets the whole ladder. The
  // planner is quick, but this runs on every change to the room, on someone's phone.
  async _outlook() {
    if (this.isHost || (this.view && !this.isOwner)) return;
    const facts = JSON.stringify([this.modelChoice, this.contextChoice, this.strategy, [{ id: this.id, meta: this.mesh.meta }, ...this.peers.filter((p) => p.ready)].map(({ id, meta: m, quiet }) => [id, quiet, m.pledge, m.hidden, m.caps, m.measured, m.probe?.gbps, Object.values(m.rtts || {}).map((x) => Math.round(x / 5))])]);
    if (facts === this._facts) return;
    this._facts = facts;
    const out = [], chips = [this.mesh.meta, ...this.peers.filter((p) => p.ready).map((p) => p.meta)].some((m) => m?.caps?.webgpu);
    const rank = (d) => (LADDER.indexOf(d.id) + 1 || (d.shelf ? 99 : 50));
    for (const d of Object.values(MODELS).sort((a, b) => rank(a) - rank(b))) {
      if (this.cfg?.models && !this.cfg.models.includes(d.id) && !d.sources?.upstream) continue;
      // the model that runs on processors is for rooms that have nothing better
      if (!d.capabilityRequirements?.webgpu && chips && d.id !== this.modelChoice) continue;
      const row = { id: d.id, label: d.label, blurb: d.blurb || null, shelf: d.shelf || null, params: d.params || null, status: d.status, fits: false, needBytes: 0, haveBytes: 0, shortBytes: 0, tps: null, contextMax: d.maxSeqDefault, why: null, thinking: !!d.thinking };
      try {
        const s = await this._solve(d.id, { context: d.maxSeqDefault, ladder: [d.maxSeqDefault] });
        await wait(0);                                                // let the page breathe
        row.haveBytes = s.devices.reduce((a, x) => a + x.budgetBytes, 0);
        row.contextMax = s.spec.contextMax || s.spec.maxSeq;
        row.needBytes = Math.round(s.spec.bytesOf ? roomBytes(await this._spec(d.id, d.maxSeqDefault), Math.max(1, s.plan?.chain.length || 1)) : s.spec.layers * (s.spec.layerBytes + s.spec.kvBytesPerLayer) + s.spec.embedBytes);
        row.fits = !!s.plan; row.ctx = s.ctx; row.spill = !!s.spill?.length;
        row.tps = s.plan ? +s.plan.predicted.tokensPerSec.toFixed(1) : null; row.devices = s.plan?.chain.length || 0;
        if (!row.fits) { row.shortBytes = Math.max(0, row.needBytes - row.haveBytes); row.why = capabilityGap(d, this.caps || {}) || (row.shortBytes ? null : "no single device here can hold its largest part"); }
      } catch (e) { row.why = e.message; }
      out.push(row);
    }
    const good = LADDER.map((id) => out.find((r) => r.id === id)).filter((r) => r?.fits);
    const best = good.find((r) => r.tps >= PLEASANT_TPS) || good.at(-1) || out.find((r) => r.fits);
    if (best) best.recommended = true;
    this.outlook = out;
    const mine = out.find((r) => r.id === this._chosenModel());
    if (mine) {
      const s = await this._solve(mine.id);
      Object.assign(mine, { ctx: s.ctx, options: s.options.map(({ ctx, needBytes, fits, sameSpeed }) => ({ ctx, needBytes, fits, sameSpeed })) });
    }
    this.changed();
  }
  _chosenModel() {
    if (this.modelChoice !== "auto") return this.modelChoice;
    return this.outlook?.find((r) => r.recommended)?.id || "qwen3.5-0.8b";
  }

  // ---------------------------------------------------------------- choices
  setPledge(bytes) { this.pledgeBytes = Math.max(0, Math.min(bytes, this.maxPledge ?? bytes)); this._announce(); this._outlookSoon(); this.changed(); }
  setModel(id) { if (id !== "auto") getModel(id); this.modelChoice = id; this._outlookSoon(); this.changed(); }
  setContext(c) { this.contextChoice = c === "auto" ? "auto" : Number(c); this._outlookSoon(); this.changed(); }
  setStrategy(s) { this.strategy = s; this._outlookSoon(); this.changed(); }
  setThink(on) { this.settings.think = !!on; this.changed(); }
  setGuessAhead(on) { this.settings.guessAhead = !!on; if (this.host?.chain) this.host.attach(this.host.chain); this.changed(); }
  // The same kernels on every chip: slower prompts on NVIDIA, and an answer that does not
  // depend on which chip a layer happens to sit on. Takes effect at the next start.
  setExact(on) { this.settings.exact = !!on; this.changed(); }
  setSampling(mode, custom = null) {
    if (!["recommended", "greedy", "custom"].includes(mode)) throw new Error("unknown sampling mode: " + mode);
    this.settings.sampling = mode; this.settings.custom = mode === "custom" ? { ...custom } : null;
    this.changed();
  }
  // A fixed seed makes a conversation reproducible: same model, same prompts, same
  // settings, same tokens. null goes back to a fresh seed per conversation.
  setSeed(seed) { this._fixedSeed = seed == null || seed === "" ? null : Number(seed) >>> 0; this.seed = this._fixedSeed ?? newSeed(); this.changed(); }
  samplingFor(think = this.settings.think) {
    const { sampling, custom } = this.settings;
    if (sampling === "greedy") return { temperature: 0 };
    if (sampling === "custom" && custom) return { ...custom };
    const d = this.model ? getModel(this.model) : null, s = d?.sampling;
    return { ...((!s ? null : d.thinking ? (think ? s.thinking : s.nonThinking) : s.default) || { temperature: 0 }) };
  }

  // ---------------------------------------------------------------- starting
  //
  // Solve, then act on the answer -- including when the answer is "someone else should
  // be host". Whoever pressed Start is not necessarily the right device to run the
  // output head, the largest single piece of work in the model.
  async start() {
    if (!this.isOwner && !this.isHost) { this.toast("Only the room's owner can start it.", "error"); return; }
    if (this._starting) return;
    this._starting = true;
    try {
      await this._linksMeasured();
      if (!this.outlook) await this._outlook();
      const id = this._chosenModel(), s = await this._solve(id);
      this.log("info", `planning ${getModel(id).label} over ${s.devices.map((d) => `${d.name} (${(d.budgetBytes / 2 ** 30).toFixed(1)} GB, ${d.msPerLayer.toFixed(2)} ms a layer)`).join(", ") || "nobody"}${this.peers.filter((p) => !s.devices.some((d) => d.id === p.id)).map((p) => `; without ${p.name}${p.ready ? p.quiet ? ", which is not answering" : "" : ", which is still connecting"}`).join("")}`);
      if (!s.plan) {
        const row = this.outlook?.find((r) => r.id === id), gb = ((row?.shortBytes || 0) / 2 ** 30).toFixed(1);
        this.toast(row?.shortBytes ? `${getModel(id).label} needs about ${gb} GB more. Lend more memory, add a device, or pick a smaller model.` : `This room cannot run ${getModel(id).label}${row?.why ? ": " + row.why : ""}.`, "error");
        return;
      }
      if (s.plan.host !== this.id) {
        this.log("info", `${this.nameOf(s.plan.host)} is the best device to host, handing over`);
        this.hostId = s.plan.host; this.isHost = false;
        this.mesh.broadcast({ t: "host-is", id: s.plan.host });
        this.mesh.send(s.plan.host, { t: "become-host", model: id, context: this.contextChoice, strategy: this.strategy, settings: this.settings, seed: this._fixedSeed, talk: this.host ? null : this._talk() });
        this.setPhase("loading");
        return;
      }
      await this._host(id, s);
    } catch (e) {
      this.log("error", e.message);
      this.toast("The room did not start: " + e.message, "error");
      this.setPhase(this.isHost ? "failed" : "idle");
    } finally { this._starting = false; }
  }

  async _host(id, s) {
    this.isHost = true; this.hostId = this.id;
    this.mesh.broadcast({ t: "host-is", id: this.id });
    if (this.model !== id || !this.host) {
      // This page's own record of the talk is exact. Failing that, what everyone saw of it.
      const saved = this._saved && this._saved.model === id ? this._saved.convo : this.host ? null : this._inherited || this._talk();
      this._inherited = null;
      this.model = id;
      this.descriptor = await this._deliver(id);
      const text = await this.io.text(this.descriptor);
      this.host = new Host({ room: this, text, descriptor: this.descriptor, saved });
      this._saved = null;
    }
    this.enc = null;                                   // chosen for this conversation in _deal
    try { await this._deal(s); }
    catch (e) {
      // A device left or could not load: the same mending as in the middle of an answer.
      if (!(e instanceof ChainError) || !(await this.heal(e))) throw e;
    }
    await this._settleSpeeds();
    await this._refresh();
    this.setPhase("ready");
    this.chatChanged();
  }

  // The conversation as it stands on this screen, for a device that takes it over from a
  // host that is gone. The words are all there; how they were cut into tokens, and the text
  // of documents, went with the host.
  _talk() {
    if (!this.chat.length) return null;
    return { dropped: 0, turns: this.chat.map(({ id, role, by, text, thinking, files, stats, stopped, streaming }) => ({ id, role, by, text, thinking, stats, stopped: streaming ? "failed" : stopped, ...(files ? { files: files.map((f) => ({ name: f.name, text: f.text, chars: f.chars })) } : {}) })) };
  }

  // Where this device gets the file from: a mirror on the same network, or its publisher.
  async _deliver(id) {
    const cfg = this.cfg || await this.io.config();
    const d = await this.io.deliver(id, cfg);
    this.delivery = { origin: d.delivery.origin, label: originLabel(d.delivery.origin) };
    return d;
  }

  // ---------------------------------------------------------------- dealing layers
  //
  // One path for the first start, for moving layers and for every recovery, so there is
  // one place that can be wrong rather than three.
  async _deal({ plan, spec, ctx, spill = [] }) {
    this.setPhase(this.phase === "recovering" || this.phase === "waiting" ? "recovering" : "loading");
    this.chain?.close(); this.chain = null;
    this.dealNo = (this.dealNo || Math.floor(Math.random() * 40000)) % 65000 + 1;
    const deal = this.dealNo, workers = plan.chain.slice(1), rtt = this._links();
    this.lastPlan = plan; this.spec = spec; this.ctx = ctx; this.spill = spill;
    this.order = plan.chain.slice();
    this.ranges = new Map(plan.chain.map((id, i) => [id, plan.ranges[i]]));
    // How numbers are computed and rounded is settled once per conversation. A recovery that
    // changed either would rebuild a slightly different memory.
    if (!this.enc || !this.host.convo.fed.length) {
      const hops = plan.chain.map((a, i) => rtt.mbps(a, plan.chain[(i + 1) % plan.chain.length]));
      this.enc = plan.chain.length < 2 || this.settings.exact ? "f32" : chooseEncoding(spec.hidden, Math.min(...hops) || null);
      this.exact = this.settings.exact || this._mixed() || this.enc === "f16";
      const slow = plan.chain.some((id) => (id === this.id ? this.kind : this._peer(id)?.meta?.kind) === "phone") || Math.min(...hops) < 40;
      this.width = slow && plan.chain.length > 1 ? 128 : 256;
    }
    this.loads = new Map(plan.chain.map((id) => [id, { stage: "download", pct: 0, bytes: 0, totalBytes: 0, cached: false }]));
    this.changed();

    // Armed before dealing: a device that keeps its layers answers almost at once.
    const ready = this._everyone(workers);
    ready.catch(() => {});
    for (const id of workers) this._sendDeal(id);
    for (const id of plan.dropped || []) this.mesh.send(id, { t: "stand-by" });

    await this._take({ deal, model: this.model, ctx, range: plan.ranges[0], hasEmbed: true, hasHead: true, exact: this.exact, spill: spill.includes(this.id) });
    this.loads.set(this.id, { ...this.loads.get(this.id), stage: "ready", pct: 100 });
    this.changed();
    await ready;
    if (this.dealNo !== deal) throw new Error("another arrangement replaced this one");
    this.chain = new Chain({
      engine: this.engine, workers, deal, enc: this.enc, frameWidth: Math.min(this.width, this.engine.promptWidth),
      send: (to, f) => this.mesh.sendFrame(to, f),
      onFlow: (f) => this._flow(f), onLap: (l) => this._lap(l), onRun: (r) => this._ran(r),
    });
    this.host.attach(this.chain);
    this.failures = 0;
  }
  // NVIDIA chips can read prompts with 8-bit arithmetic no other chip here uses. It is
  // faster and rounds differently, which goes unnoticed until a layer read that way is
  // rebuilt on another make of chip: then about one word in 300 changes, against one in
  // 90,000 with the same arithmetic on both (research/drift.mjs). So a room with several
  // makes uses what all of them have. It costs little: in such a room the other chip is
  // usually the one everybody waits for. The 8-bit way also makes ten times as much of a
  // rounded number, so a room whose links are too slow for full numbers avoids it as well.
  _mixed() {
    const makes = new Set([this.mesh.meta, ...this.peers.filter((p) => p.ready).map((p) => p.meta)].filter((m) => m?.caps?.webgpu).map((m) => String(m.gpu?.vendor || "?").toLowerCase()));
    return makes.size > 1 && makes.has("nvidia");
  }
  _sendDeal(id) {
    const i = this.order.indexOf(id);
    return this.mesh.send(id, {
      t: "deal", deal: this.dealNo, model: this.model, ctx: this.ctx, range: this.ranges.get(id), enc: this.enc,
      prev: this.order[i - 1], next: this.order[i + 1] || null, exact: this.exact, spill: this.spill.includes(id),
    });
  }

  // Resolves when every listed device holds its layers. A watchdog on silence, not a
  // deadline: a device on a slow connection takes as long as it takes, one that has said
  // nothing for a while has genuinely stopped.
  _everyone(ids) {
    this._waiting?.reject(new Error("another arrangement replaced this one"));
    if (!ids.length) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const left = new Set(ids), last = new Map(ids.map((id) => [id, Date.now()]));
      const end = (f, v) => { clearInterval(timer); if (this._waiting === w) this._waiting = null; f(v); };
      const timer = setInterval(() => {
        for (const id of left) if (Date.now() - last.get(id) > QUIET_LOAD_MS) end(reject, new ChainError(`${this.nameOf(id)} stopped responding while loading`, id));
      }, 2000);
      const w = this._waiting = {
        heard: (id) => last.set(id, Date.now()),
        done: (id) => { left.delete(id); if (!left.size) end(resolve); },
        lost: (id, why) => { if (left.has(id)) end(reject, new ChainError(why, id)); },
        reject: (e) => end(reject, e),
      };
    });
  }

  // Make this device hold a range of layers, keeping what it already has when that is the
  // same thing. Used by the host for itself and by workers for what they are dealt.
  async _take({ deal, model, ctx, range, hasEmbed = false, hasHead = false, exact = false, spill = false }) {
    const want = JSON.stringify([model, ctx, range, hasEmbed, hasHead, exact, spill]);
    if (this.engine && this.held === want && !this.engine.device?.__lost) { this.engine.reset(); return true; }
    this._loading?.abort(new Error("a newer arrangement arrived"));
    const mine = this._loading = new AbortController();
    // Two sets of layers at once is exactly what a device sized to its limit cannot hold.
    this._letGo();
    const t0 = performance.now(), d = model === this.model && this.descriptor ? this.descriptor : await this._deliver(model);
    this.descriptor = d; this.model = model; this.ctx = ctx;
    keepAwake().catch(() => {});
    let told = 0, read = 0;
    const engine = await this.io.createEngine(d, {
      layerRange: range, hasEmbed, hasHead, maxSeq: ctx, exact, signal: mine.signal,
      offload: spill ? { budgetBytes: this.pledgeBytes, ramBytes: this.spare?.ram || 0, disk: !!this.spare?.disk, reader: this.io.expertReader(d) } : null,
      onProgress: (frac, bytes = 0, totalBytes = 0, stage = "download") => {
        if (!read && (stage === "gpu" || stage === "ready")) read = performance.now();
        const l = { stage: stage === "ready" || stage === "gpu" ? "gpu" : "download", pct: Math.min(99, Math.floor(frac * 100)), bytes, totalBytes, cached: stage === "disk" };
        this.loads.set(this.id, l);
        const now = Date.now();
        if (now - told < 250) return;
        told = now;
        if (!this.isHost && this.hostId) this.mesh.send(this.hostId, { t: "progress", deal, ...l });
        this.changed();
      },
    });
    if (mine.signal.aborted) { engine.dispose?.(); throw mine.signal.reason; }
    this._loading = null;
    this.engine = engine; this.held = want;
    const t1 = performance.now(), s = (ms) => (ms / 1000).toFixed(1);
    await this._time();
    this.log("info", `layers ${range[0] + 1} to ${range[1]} are on this device: ${s((read || t1) - t0)} s to read ${Math.round(engine.bytesLoaded / 2 ** 20)} MB${engine.fromDisk ? " from its own copy" : ""}, ${s(t1 - (read || t1))} s to set up, ${s(performance.now() - t1)} s to time${engine.offloaded ? `; ${engine.where}` : ""}`);
    return false;
  }
  _letGo() { this.awake?.close(); this.awake = null; this.engine?.dispose?.(); this.engine = null; this.held = null; }

  // The probe had to guess from small programs. Now that real layers are here, time them.
  // A graphics chip that was idle runs at a fraction of its speed for the first few hundred
  // milliseconds, so it is kept busy that long and only the end of the run counts.
  async _time() {
    const E = this.engine, x = new Float32Array(E.hidden), runs = [], t = performance.now();
    for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.31) * 0.7;
    // each new position can call for experts that have to be fetched first
    const most = E.offloaded ? 6 : 200;
    for (let i = 0; i < most && (i < 8 || performance.now() - t < 450); i++) {
      const t0 = performance.now();
      await E.runHidden(x, i % 256);
      runs.push(performance.now() - t0);
    }
    E.reset();
    const last = runs.slice(runs.length >> 1).sort((a, b) => a - b);
    this._learn(last, true);
    // A phone's battery and heat are worth more than its clock.
    if (E.device?.queue && this.kind !== "phone") this.awake = new Awake(E.device, { fullMs: last[last.length >> 1] });
  }
  // runs: how long this device's layers took for one token, in ms. Also fed from real
  // answers, which are the only measurement that includes everything else going on.
  _learn(runs, now = false) {
    if (!runs.length || !this.engine) return;
    runs = runs.slice().sort((a, b) => a - b);
    // The lower quartile: other programs and other tabs can only ever make a run slower.
    // What a stage costs besides its layers belongs to the stage, not to each layer.
    const one = runs[runs.length >> 2], n = this.engine.layerCount;
    const ms = Math.max(0.003, one / 10 / n, (one - (this.probe?.stageMs || 0)) / n);
    this.measured = { ...this.measured, [this.model]: +ms.toFixed(4) };
    if (typeof document === "undefined" || !document.hidden) rememberSpeed(this.caps, this.model, ms);
    if (now) this._announce();                         // otherwise it goes out with the next gossip
  }
  _ran(r) {
    const one = r.kind === "step" || (r.kind === "verify" && r.n === 1);
    this.awake?.turn(one ? r.ms : null);
    if (!one) return;
    (this._steps ||= []).push(r.ms);
    if (this._steps.length >= 48) { this._learn(this._steps); this._steps = []; }
  }

  // With real speeds in hand, was the arrangement the right one? Moving layers costs a
  // load, so only for a clear gain, only before anything has been said, and only once.
  async _settleSpeeds() {
    if (this.host.convo.turns.length || this.order.length < 1) return;
    for (const id of this.order) { const m = this._readySpeeds?.get(id); if (m) { const p = this.mesh.peers.get(id); if (p) p.meta = { ...p.meta, measured: { ...p.meta.measured, [this.model]: m } }; } }
    const s = await this._solve(this.model);
    if (!s.plan || s.plan.host !== this.id) return;
    const now = await this._rate(this.order, this.lastPlan);
    if (!now || s.plan.predicted.tokensPerSec < 1.25 * now) return;
    this.toast("Measured speeds differ from the first estimate. Moving layers for a faster room.", "info");
    await this._deal(s);
  }
  // The numbers shown next to the plan, brought up to date with what was measured since.
  async _refresh() {
    const p = this.lastPlan, now = p && this.isHost ? await this._predict(this.order, p) : null;
    if (!now || this.lastPlan !== p) return;
    this.lastPlan = { ...p, predicted: now };
    this._cmp = null;
    this.changed();
  }
  // What the current arrangement would be predicted to do with today's numbers.
  async _rate(order, plan) { return (await this._predict(order, plan))?.tokensPerSec ?? null; }
  async _predict(order, plan) {
    const by = new Map(this._devices(this.model, this.spec).map((d) => [d.id, d]));
    if (!order.every((id) => by.has(id))) return null;
    return predict(this.spec, { chain: order, counts: plan.counts }, by, this._links());
  }

  // ---------------------------------------------------------------- mending
  //
  // A device leaving is normal behaviour, not an outage. Wait a moment in case it is only
  // a page being reloaded, then plan again over who is here, move the orphaned layers,
  // replay the conversation and carry on from the same token.
  //
  // The property that matters is not "it does not crash" -- it is that the answer is
  // unchanged. A room that survives a failure by quietly producing different text has not
  // recovered; it has started a different conversation without saying so.
  heal(err) { return (this._healing ||= this._mend(err).finally(() => { this._healing = null; })); }

  async _mend(err) {
    if (!this.isHost || this.phase === "offline") return false;
    const back = this.phase === "answering" ? "answering" : "ready", t0 = performance.now();
    this.log("warn", err.message);
    this.chain?.close();
    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        this.setPhase("recovering");
        const s = await this._regroup(err);
        if (!s) { this.setPhase("failed"); this.toast("The devices that are left cannot hold the model between them. Add one, or start again with a smaller model.", "error"); return false; }
        await this._deal(s);
        const total = this.host.convo.fed.length;
        await this.host.replay((done) => this.progress({ kind: "catching up", done, total }));
        this.progress(null);
        this.away.clear(); this.expected.clear();
        this.log("info", `the room is back after ${((performance.now() - t0) / 1000).toFixed(1)} s with ${this.order.length} device${this.order.length > 1 ? "s" : ""}`);
        this.setPhase(back);
        return true;
      } catch (e) {
        if (!(e instanceof ChainError) && !this.chain?.dead && !/arrangement/.test(e.message)) { this.setPhase("failed"); this.toast(e.message, "error"); return false; }
        err = e;                                    // someone else left meanwhile: once more
      }
    }
    this.setPhase("failed");
    return false;
  }

  async _regroup(err) {
    // A device that is here but cannot do its part is planned around, not waited for.
    if (err.who && this._peer(err.who)?.ready && err.why === "cannot-load") this._cannot(err.who);
    const missing = () => this.order.filter((id) => id !== this.id && !this._peer(id)?.ready);
    const gone = missing();
    if (!gone.length && this.lastPlan) {
      // Everyone is here and the chain still broke. Once may be bad luck; a second time in
      // a row is that device.
      this.failures = (this.failures || 0) + 1;
      if (this.failures > 1 && err.who && err.who !== this.id) this._cannot(err.who);
      else return { plan: this.lastPlan, spec: this.spec, ctx: this.ctx, spill: this.spill };
    }
    const grace = this._grace(gone);
    if (gone.length && grace) {
      const until = Date.now() + grace;
      for (const id of gone) this.away.set(id, { since: Date.now(), until, name: this.away.get(id)?.name || this.nameOf(id), range: this.ranges.get(id) });
      this.setPhase("waiting");
      while (Date.now() < until && !this._impatient && missing().length) await wait(120);
      this._impatient = false;
      this.setPhase("recovering");
      if (!missing().length) return { plan: this.lastPlan, spec: this.spec, ctx: this.ctx, spill: this.spill };
    }
    // The window is part of the conversation. Keep it if any arrangement can, and only
    // shrink it when the alternative is stopping.
    for (const context of [this.ctx, "auto"]) {
      const s = await this._solve(this.model, { context });
      if (!s.plan) continue;
      if (s.plan.host === this.id) return s;
      // The planner would rather someone else hosted. Mid-conversation the answer is no:
      // the conversation lives here. Ask it again with the other candidates ruled out.
      const own = await this._solve(this.model, { context, host: this.id });
      if (own.plan) return own;
    }
    return null;
  }
  // How long to wait for a device before giving its layers away. Someone reloading a page
  // is back in seconds with everything on disk; moving a gigabyte of layers takes longer.
  _grace(gone) {
    if (gone.every((id) => this.expected.has(id))) return 0;
    const bytes = gone.reduce((s, id) => { const [a, b] = this.ranges.get(id) || [0, 0]; for (let i = a; i < b; i++) s += this.spec.bytesOf?.[i] ?? this.spec.layerBytes; return s; }, 0);
    return Math.max(4000, Math.min(25000, bytes / 60e3));
  }
  continueWithout(id) { if (this.isHost) { if (id) this.expected.add(id); this._impatient = true; } else this.mesh.send(this.hostId, { t: "go-on", id: id || null }); }
  _cannot(id) { if (!this.failed.has(id)) this.failed.set(id, new Set()); this.failed.get(id).add(this.model); }

  // Ask a device to walk out, so a failure can be shown on cue. It takes the same path an
  // unplanned one takes; there is no gentler version for rehearsals.
  dropWorker(id = null) {
    if (!this.isHost || this.order.length < 2) return null;
    const victim = id || this.order.at(-1);
    this.expected.add(victim);
    this.mesh.send(victim, { t: "please-leave" });
    return this.nameOf(victim);
  }

  // ---------------------------------------------------------------- talking
  // files: [{ name, text }], documents the question is about. They go to the host only.
  ask(text, { files = [], by = null } = {}) {
    text = String(text || "").trim(); files = tidyFiles(files);
    if (!text && files.length) text = files.length > 1 ? "Summarise these documents." : "Summarise this document.";
    if (!text) return;
    if (!this.isHost) { if (!this.mesh.send(this.hostId, { t: "ask", text, files, think: this.settings.think })) this.toast("The host is not reachable right now.", "error"); return; }
    if (!["ready", "answering"].includes(this.phase) || !this.host) { this.toast("The room is not ready yet.", "error"); return; }
    return this.host.ask(text, { by: by || this.name, think: this.settings.think, files });
  }
  stop() { if (this.isHost) this.host?.stop(); else this.mesh.send(this.hostId, { t: "stop" }); }
  regenerate() { if (this.isHost) return this.host?.regenerate({ think: this.settings.think }); this.mesh.send(this.hostId, { t: "regenerate", think: this.settings.think }); }
  editTurn(id, text) {
    text = String(text || "").trim();
    if (!text) return;
    if (this.isHost) return this.host?.edit(id, text, { think: this.settings.think });
    this.mesh.send(this.hostId, { t: "edit", id, text, think: this.settings.think });
  }
  newChat() {
    if (!this.isHost) { this.mesh.send(this.hostId, { t: "clear" }); return; }
    this.seed = this._fixedSeed ?? newSeed();
    return this.host?.clear();
  }

  // From room/host.js while it works.
  // Only what differs goes out. A long conversation would otherwise cross every link again
  // with every question.
  chatChanged() {
    const was = this._shown || [], now = (this.host?.convo.turns || []).map(shown), same = (a, b) => a && b && a.id === b.id && a.text === b.text && a.thinking === b.thinking && a.streaming === b.streaming;
    let from = 0;
    while (from < now.length && same(was[from], now[from])) from++;
    this.chat = now; this._shown = now.map((t) => ({ ...t }));
    this.mesh.broadcast({ t: "chat", from, chat: now.slice(from) });
    this.changed();
  }
  wrote(turn, parts) {
    this.mesh.broadcast({ t: "token", id: turn.id, parts });
    const row = this.chat.find((t) => t.id === turn.id);
    if (row) Object.assign(row, shown(turn));
    for (const p of parts) this._emit("token", { turn: turn.id, ...p });
    this._statsSoon();
    // a crash or a dead battery should cost a few words, not the conversation
    if (Date.now() - (this._savedAt || 0) > 4000) this._save();
  }
  answered(turn) {
    const row = this.chat.find((t) => t.id === turn.id);
    if (row) Object.assign(row, shown(turn));
    this.mesh.broadcast({ t: "turn", turn: shown(turn) });
    this._shown = this.chat.map((t) => ({ ...t }));
    this.setPhase("ready");
    this.changed();
    this._save();
    this._refresh().catch(() => {});
  }
  progress(p) { this.reading = p; this.changed(); }
  _statsSoon() { if (this._st) return; this._st = setTimeout(() => { this._st = null; this.changed(); }, 200); }

  // ---------------------------------------------------------------- messages
  _wire() {
    const m = this.mesh;
    m.on("roster", () => { if (!this.isHost) this._outlookSoon(); this.changed(); });
    m.on("link", () => this._announceSoon());
    m.on("impostor", (id, name) => this.toast(`The connection to ${name || "a device"} is not what the invitation says it should be. It was closed.`, "error"));
    m.on("lobby", (owner) => { this.lobbyOwner = owner; this.setPhase("lobby"); });
    m.on("knock", (k) => { if (k) this._emit("knock", k); this.changed(); });
    m.on("owner", () => this.changed());
    m.on("removed", () => { this.toast("The room's owner removed this device.", "error"); this.leave(); });
    m.on("signal-lost", () => this.log("info", "lost the introduction server; the room carries on"));
    m.on("peer", (p) => {
      // A device that came back while the host was waiting for it is picked up there.
      if (this.isHost || (this.isOwner && !this.hostId)) { this.mesh.send(p.id, { t: "status", s: this._status() }); if (this.chat.length) this.mesh.send(p.id, { t: "chat", chat: this.chat }); }
      if (this.isHost) this.mesh.send(p.id, { t: "host-is", id: this.id });
      this.changed();
    });
    m.on("left", (id, why) => this._left(id, why));
    m.on("msg", (from, msg) => this._onMsg(from, msg).catch((e) => this.log("error", e.message)));
    m.on("frame", (from, f) => {
      if (this.isHost) { if (f.t === "ret") this.chain?.answer(from, f); }
      else if (from === this.prev) this.stage?.push(from, f);
    });
  }

  _left(id, why) {
    this.log("info", `${this.nameOf(id)} left: ${why}`);
    this._emit("left", { id, why });
    if (this.isHost && this.order.includes(id)) {
      const name = this.mesh.peers.get(id)?.name || this.view?.names?.[id];
      this.away.set(id, { since: Date.now(), until: null, name: name || "a device", range: this.ranges.get(id) });
      this._waiting?.lost(id, "a device left while the room was loading");
      const e = new ChainError("a device left the chain", id);
      this.chain?.fail(e);
      // With nothing being written there is no lap to fail: mend now rather than letting
      // the next question find out.
      if (this.chain && !this._healing) this.heal(e).catch(() => {});
    } else if (!this.isHost && id === this.hostId) {
      this.stage?.close(); this.stage = null;
      const was = this.view, running = ["ready", "answering", "recovering", "waiting", "loading"].includes(was?.phase);
      this.hostGone = { name: was?.names?.[id] || this.nameOf(id), at: Date.now() };
      this.view = null; this.hostId = null;
      for (const t of this.chat) if (t.streaming) { t.streaming = false; t.stopped = "failed"; }
      this.setPhase("idle");
      this.toast(running && this.chat.length ? "The host left. Waiting a moment for it to come back." : "The host left. The room's owner can start it again.", "warn");
      clearTimeout(this._heir);
      if (running && was.model && this.chat.length) this._heir = setTimeout(() => this._succeed(was).catch((e) => this.log("warn", e.message)), SUCCEED_MS);
    }
    this._outlookSoon();
    this.changed();
  }

  // The host has not come back. Everyone still has the conversation on screen, so the room's
  // owner, whoever that is by now, has it carried on by the best of the devices left.
  async _succeed(was) {
    if (this.hostId || this.isHost || this._starting || this.phase !== "idle" || !this.isOwner) return;
    this.toast(`${this.hostGone?.name || "The host"} did not come back. Carrying on without it.`, "info");
    this.modelChoice = was.model; this.contextChoice = was.choice?.context ?? "auto"; this.strategy = was.choice?.strategy || this.strategy;
    await this.start();
  }

  async _onMsg(from, m) {
    const me = { hostId: this.hostId, ownerId: this.mesh.ownerId, isHost: this.isHost, chain: this.order };
    if (!mayReceive(m.t, from, me)) {
      // Links are independent: a new host's deal can overtake the news that it is the host.
      if (m.t === "deal") this._early.set(from, { m, at: Date.now() });
      else if (m.t !== "status" && m.t !== "chat") this.log("warn", `ignored "${String(m.t).slice(0, 20)}" from ${this.nameOf(from)}: not allowed`);
      return;
    }
    switch (m.t) {
      case "host-is": {
        if (m.id === this.id) return;
        this.isHost = false; this.hostId = m.id; this.hostGone = null;
        const e = this._early.get(m.id);
        this._early.delete(m.id);
        if (e && Date.now() - e.at < 10000) await this._onMsg(m.id, e.m);
        this.changed();
        break;
      }
      case "become-host": {
        // Re-solve here rather than trusting a plan computed elsewhere: by now this
        // device may know links the other did not.
        await this._linksMeasured();
        this.contextChoice = m.context ?? "auto"; this.strategy = m.strategy || "auto";
        Object.assign(this.settings, m.settings || {});
        if (m.seed != null) this.setSeed(m.seed);
        this._inherited = m.talk || null;
        let s = await this._solve(m.model);
        if (!s.plan) { this.toast("This device was asked to host but the room no longer holds the model.", "error"); return; }
        if (s.plan.host !== this.id) {
          const own = await this._solve(m.model, { host: this.id });
          if (own.plan) s = own;
        }
        try { await this._host(m.model, s); }
        catch (e) { this.log("error", e.message); this.toast("The room did not start: " + e.message, "error"); this.setPhase("failed"); }
        break;
      }
      case "deal": await this._dealt(from, m); break;
      case "stand-by": this.stage?.close(); this.stage = null; this._letGo(); this.changed(); break;
      case "please-leave": this.toast("The host asked this device to leave.", "info"); this.leave(); break;

      case "progress":
        if (m.deal !== this.dealNo) break;
        this._waiting?.heard(from);
        this.loads.set(from, { stage: m.stage, pct: m.pct, bytes: m.bytes, totalBytes: m.totalBytes, cached: m.cached });
        this.changed();
        break;
      case "ready":
        if (m.deal !== this.dealNo) break;
        (this._readySpeeds ||= new Map()).set(from, m.ms);
        this.loads.set(from, { ...this.loads.get(from), stage: "ready", pct: 100 });
        this._waiting?.done(from);
        this.changed();
        break;
      case "cannot-load":
      case "stage-failed": {
        if (m.deal !== this.dealNo) break;
        this.log("warn", `${this.nameOf(from)}: ${m.why}`);
        const e = Object.assign(new ChainError(`${this.nameOf(from)} ${m.t === "cannot-load" ? "could not load its layers" : "stopped working"}: ${m.why}`, from), { why: m.t });
        if (m.t === "cannot-load") this._cannot(from);
        this._waiting?.lost(from, e.message);
        if (this.chain) { this.chain.fail(e); if (!this._healing && !this.host.busy) this.heal(e).catch(() => {}); }
        break;
      }

      case "ask":
        if (!this.isHost || !this.host) break;
        if (this.host.busy && this.host.current) { this.mesh.send(from, { t: "toast", text: "The room is still answering. Ask again in a moment.", tone: "info" }); break; }
        await this.host.ask(String(m.text || "").slice(0, LONGEST), { by: this.nameOf(from), think: !!m.think, files: tidyFiles(m.files) });
        break;
      case "stop": this.host?.stop(); break;
      case "regenerate": if (this.isHost) await this.host?.regenerate({ think: !!m.think }); break;
      case "edit": if (this.isHost) await this.host?.edit(m.id, String(m.text || "").slice(0, LONGEST), { think: !!m.think }); break;
      case "clear": if (this.isHost) await this.newChat(); break;
      case "go-on": if (this.isHost) this.continueWithout(m.id); break;

      case "status": this.view = m.s; if (!this.isHost) this.phase = m.s.phase; this.changed(); break;
      case "chat": this.chat = this.chat.slice(0, m.from || 0).concat(m.chat || []); this.changed(); break;
      case "turn": { const i = this.chat.findIndex((t) => t.id === m.turn.id); if (i >= 0) this.chat[i] = m.turn; else this.chat.push(m.turn); this.changed(); break; }
      case "token": {
        const t = this.chat.find((x) => x.id === m.id);
        for (const p of m.parts) { if (t) { if (p.kind === "thinking") t.thinking += p.text; else t.text += p.text; } this._emit("token", { turn: m.id, ...p }); }
        this._statsSoon();
        break;
      }
      case "toast": this._emit("toast", { text: m.text, tone: m.tone }); break;
    }
  }

  // This device was dealt layers.
  async _dealt(from, m) {
    this.hostId = from; this.isHost = false;
    const deal = m.deal;
    this.dealNo = deal;
    await this.stage?.close(); this.stage = null;
    try {
      const gap = capabilityGap(getModel(m.model), this.caps || {});
      if (gap) throw new Error(gap);
      await this._take(m);
    } catch (e) {
      if (this.dealNo !== deal) return;                 // a newer deal took over; it will answer
      this.mesh.send(from, { t: "cannot-load", deal, why: e.message });
      this.toast(`Could not load layers ${m.range[0] + 1} to ${m.range[1]}: ${e.message}`, "error");
      return;
    }
    if (this.dealNo !== deal) return;
    this.prev = m.prev;
    this.stage = new Stage({
      engine: this.engine, deal, next: m.next, host: from, enc: m.enc,
      send: (to, f) => this.mesh.sendFrame(to, f),
      onFlow: (f) => this._flow(f), onRun: (r) => this._ran(r),
      onFail: (e) => this.mesh.send(from, { t: "stage-failed", deal, why: e.message }),
    });
    this.mesh.send(from, { t: "ready", deal, range: m.range, ms: this.measured[m.model] });
    this.changed();
  }

  // ---------------------------------------------------------------- what others are told
  _status() {
    const p = this.lastPlan;
    return {
      phase: this.phase, host: this.hostId, model: this.model, ctx: this.ctx,
      names: Object.fromEntries([[this.id, this.name], ...this.peers.map((x) => [x.id, x.name])]),
      plan: p && this.isHost ? { strategy: p.strategy, chain: this.order, ranges: this.order.map((id) => this.ranges.get(id)), predictedTps: +p.predicted.tokensPerSec.toFixed(1), why: this.spill?.length ? [...p.why, `${this.spill.map((id) => this.nameOf(id)).join(" and ")} ${this.spill.length > 1 ? "keep" : "keeps"} the model's less used experts in the computer's own memory or on its disk, and fetches them when a word needs them.`] : p.why, compare: this._compare(), spill: this.spill || [] } : null,
      loads: Object.fromEntries(this.loads), away: Object.fromEntries(this.away),
      context: this.host?.context() || null, stats: this._stats(), reading: this.reading, enc: this.enc || null,
      choice: { model: this.modelChoice, context: this.contextChoice, strategy: this.strategy }, outlook: this.isHost ? null : this.outlook || null,
    };
  }
  _publish() {
    if (!(this.isHost || (this.isOwner && !this.hostId))) return;
    const now = Date.now(), due = 180 - (now - (this._told || 0));
    if (due > 0) { this._tell ||= setTimeout(() => { this._tell = null; this._publish(); }, due); return; }
    this._told = now;
    this.mesh.broadcast({ t: "status", s: this._status() });
  }
  _stats() {
    const t = this.chat.findLast?.((x) => x.role === "assistant" && x.stats) || null;
    const ms = this.laps.map((l) => l.ms).sort((a, b) => a - b);
    return { tps: t?.stats?.tps ?? null, lapMs: ms.length ? +ms[ms.length >> 1].toFixed(1) : null, guessed: this.host?.guesser?.stats ?? null };
  }
  _lap(l) { if (l.kind !== "prompt") { this.laps.push(l); if (this.laps.length > 32) this.laps.shift(); } this._nudge(); }
  // While an answer is on its way round, keep the radios of any phones in the chain awake.
  _nudge() {
    if (this._awake) return;
    const phones = this.order.filter((id) => this._peer(id)?.meta?.kind === "phone");
    if (!phones.length) return;
    let n = 0;
    this._awake = setInterval(() => { for (const id of phones) this.mesh.nudge(id); if (++n > 100) { clearInterval(this._awake); this._awake = null; } }, 15);
  }
  _flow(f) { this._emit("flow", { from: f.from || this.id, to: f.to || this.id, bytes: f.bytes, n: f.n, kind: f.kind }); }

  // ---------------------------------------------------------------- what the page shows
  state() {
    const v = this.isHost || (this.isOwner && !this.hostId) ? this._status() : this.view || this._status();
    const chain = v.plan?.chain || [], roster = this.peers, spec = this._viewSpec(v);
    const row = (id, name, m, p) => {
      const i = chain.indexOf(id), range = i >= 0 ? v.plan.ranges[i] : null, gap = m.caps ? capabilityGap(getModel(v.model || this._chosenModel()), m.caps) : null;
      const real = v.model && m.measured?.[v.model], guess = !real && spec ? speedFromProbe(m.probe, spec) : null;
      return {
        id, name, self: id === this.id, isHost: id === v.host, isOwner: id === this.mesh.ownerId, kind: m.kind || "computer",
        gpu: m.gpu || null, canRun: !gap, why: gap || (m.v && m.v !== PROTOCOL ? "runs an older version of this page; reload it" : null),
        pledgeBytes: m.pledge || 0, maxPledgeBytes: m.maxPledge || 0, hidden: !!m.hidden, quiet: !!p?.quiet,
        speed: { msPerLayer: real || guess?.msPerLayer || null, source: real ? "measured" : guess ? "probe" : "guess" },
        link: p ? { rttMs: p.rtt, mbps: p.mbps, path: p.path, verified: p.verified ?? null } : null,
        role: id === v.host && range ? "host" : range ? "worker" : gap ? "guest" : v.plan ? "standby" : "guest",
        range, usedBytes: range && spec ? memoryFor(spec, range[1] - range[0], id === v.host, range[0]) : 0,
        load: v.loads?.[id] || null, away: null,
      };
    };
    const devices = [row(this.id, this.name, this.mesh.meta || {}, null), ...roster.map((p) => row(p.id, p.name, p.meta || {}, p))];
    for (const [id, a] of Object.entries(v.away || {})) if (!devices.some((d) => d.id === id)) devices.push({ id, name: a.name, self: false, kind: "computer", gpu: null, canRun: true, role: "worker", range: a.range, away: a, speed: {}, link: null, load: null, pledgeBytes: 0, usedBytes: 0 });
    if (chain.length) devices.sort((a, b) => ((chain.indexOf(a.id) + 1 || 99) - (chain.indexOf(b.id) + 1 || 99)));
    const id = v.model || v.choice?.model, d = id && id !== "auto" ? getModel(id) : null, row0 = (v.outlook || this.outlook || []).find((r) => r.id === (d?.id || this._chosenModel()));
    return {
      phase: this.phase, code: this.code, link: this.link(), me: this.id, host: v.host || null, owner: this.mesh.ownerId,
      devices, knocking: [...this.mesh.knocking.values()], lobbyOwner: this.lobbyOwner || null,
      model: d ? { id: d.id, label: d.label, params: d.params || null, layers: spec?.layers || null, hidden: spec?.hidden || null, size: d.provenance?.bytes || null, contextMax: spec?.contextMax || null, thinking: !!d.thinking } : null,
      modelChoice: v.choice?.model ?? this.modelChoice, models: v.outlook || this.outlook || [],
      context: { ...(v.context || { used: 0, limit: 0, turns: 0, dropped: 0 }), window: v.ctx || row0?.ctx || 0, choice: v.choice?.context ?? this.contextChoice, options: row0?.options || [] },
      plan: v.plan || null,
      chat: this.chat, settings: { ...this.settings, seed: this.seed, seedFixed: this._fixedSeed != null },
      stats: v.stats, reading: v.reading || null, wire: v.enc, delivery: this.delivery || null, strategy: v.choice?.strategy ?? this.strategy,
      resume: this._saved ? { turns: this._saved.convo.turns.length, model: this._saved.model } : null,
    };
  }
  _viewSpec(v) { return v.model && v.ctx ? this.specs.get(v.model + "|" + v.ctx) || (this._spec(v.model, v.ctx).then(() => this.changed()).catch(() => {}), null) : null; }
  _compare() {
    if (this._cmp?.deal === this.dealNo) return this._cmp.rows;
    let rows = [];
    try { rows = compareAll(this.spec, this._devices(this.model, this.spec), this._links()).map((r) => ({ strategy: r.strategy, tokensPerSec: r.tokensPerSec, devices: r.devices, relative: r.relative })); } catch { /* not solvable any more */ }
    this._cmp = { deal: this.dealNo, rows };
    return rows;
  }
  link() {
    if (typeof location === "undefined" || !this.code) return null;
    const u = new URL(location.href);
    // Opened as "localhost", which means a different computer on every computer. The
    // development server says what the others should type instead (tools/serve.mjs).
    if (this.cfg?.shareOrigin && /^(localhost|127\.0\.0\.1|\[::1\])$/.test(u.hostname)) { const o = new URL(this.cfg.shareOrigin); u.protocol = o.protocol; u.host = o.host; }
    u.search = ""; u.hash = "room=" + this.code + (this.key ? "&k=" + this.key : "");
    return u.toString();
  }

  // ---------------------------------------------------------------- the door
  approve(id) { this.mesh.admit(id); }
  deny(id) { this.mesh.deny(id); }
  remove(id) { this.mesh.remove(id); }

  // ---------------------------------------------------------------- surviving a reload
  //
  // The conversation lives on the host. A closed tab or a crash should not end it, so it
  // is kept in this browser's own storage and offered again when the same device opens
  // the same room.
  _save() {
    if (!this.isHost || !this.host) return;
    this._savedAt = Date.now();
    store.set(SAVE_KEY, { at: this._savedAt, code: this.code, model: this.model, context: this.contextChoice, strategy: this.strategy, chain: this.order, seed: this.seed, fixed: this._fixedSeed, settings: this.settings, convo: this.host.convo.save() });
  }
  _offerResume() {
    const s = store.get(SAVE_KEY);
    if (!s || s.code !== this.code || Date.now() - s.at > 24 * 3600e3 || !s.convo?.turns?.length) return;
    // Kept even when someone else owns the room: they may start it again and find this
    // device the best host, and then the conversation is where it was left.
    this._saved = s;
    if (!this.isOwner) return;
    this.modelChoice = s.model; this.contextChoice = s.context; this.strategy = s.strategy || this.strategy;
    Object.assign(this.settings, s.settings || {});
    if (s.seed != null) { this.seed = s.seed; this._fixedSeed = s.fixed ?? null; }
    this.chat = s.convo.turns.map(shown);
    this.changed();
    // Someone who pressed reload wants the page they had, not a form to fill in again.
    if (Date.now() - s.at < RESUME_MS && !this.view) this._carryOn(s).catch((e) => this.log("warn", e.message));
  }
  async _carryOn(s) {
    const others = (s.chain || []).filter((id) => id !== this.id), until = Date.now() + 6000;
    const here = () => others.filter((id) => this._peer(id)?.ready).length;
    while (here() < others.length && Date.now() < until && this.phase === "idle") await wait(100);
    if (this.phase !== "idle" || this._starting || this._saved !== s) return;     // someone acted meanwhile
    this.toast("Picking up where this page left off.", "info");
    await this.start();
  }
  forgetSaved() { this._saved = null; this.chat = []; try { localStorage.removeItem(SAVE_KEY); } catch { /* absent */ } this.changed(); }
}

const tidyFiles = (files) => (Array.isArray(files) ? files : []).slice(0, 12).filter((f) => f && typeof f.text === "string" && f.text).map((f) => ({ name: String(f.name || "document").replace(/[\u0000-\u001f]/g, "").slice(0, 120), text: f.text.slice(0, LONGEST) }));
// What everyone sees of a turn. A document's name and size, not its text: that is between
// the person who added it and the device that reads it.
const shown = (t) => ({ id: t.id, role: t.role, by: t.by || null, text: t.text || "", ...(t.files?.length ? { files: t.files.map((f) => ({ name: f.name, chars: f.text?.length ?? f.chars ?? 0 })) } : {}), thinking: t.thinking || "", streaming: !!t.streaming, stopped: t.stopped || null, stats: t.stats || null });

export { newKey };
