// A stand-in for room/room.js with the same API, for building and testing the pages
// without a model, a second device or a network. Loaded only for room.html?mock=1.
//
//   ?mock=1&scene=three     you, then a laptop and a phone; press Start (default)
//   scene=one | eight | small | knock | guest | lobby | failed | resume | cpu
//   scene=chat              a running room with a conversation in it, nothing moving
//   scene=full              the same with the window nearly used up
//   &fast=1                 everything six times quicker (tests)
//
// window.__mock has the switches a person would otherwise need three devices for:
// leaveNow(id), comeBack(id), knock(), fail(), loseHost(), thrownOut(), fill().
//
// Every number here is made up. Nothing on a real page ever comes from this file.

const GB = 2 ** 30;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const MODELS = [
  { id: "qwen3.5-0.8b", label: "Qwen3.5 0.8B", blurb: "Quick and light. Good for one phone or an old laptop.", params: "0.8B", layers: 24, hidden: 1024, weights: .58, kv: 12288, status: "verified" },
  { id: "qwen3.5-2b", label: "Qwen3.5 2B", blurb: "Short questions, summaries, simple code.", params: "2B", layers: 24, hidden: 2048, weights: 1.5, kv: 24576, status: "verified" },
  { id: "qwen3.5-4b", label: "Qwen3.5 4B", blurb: "The everyday choice: writes well, reasons, codes.", params: "4B", layers: 32, hidden: 2560, weights: 2.8, kv: 32768, status: "verified" },
  { id: "qwen3.5-9b", label: "Qwen3.5 9B", blurb: "Noticeably stronger at reasoning and long documents.", params: "9B", layers: 32, hidden: 4096, weights: 5.4, kv: 32768, status: "verified" },
  { id: "qwen3.6-35b", label: "Qwen3.6 35B", blurb: "The big one. 256 experts, 8 at work per word, so it stays quick.", params: "35B", layers: 40, hidden: 2048, weights: 20.6, kv: 20480, status: "experimental" },
  { id: "qwen3-1.7b", label: "Qwen3 1.7B", blurb: "The previous generation. Every layer looks back, so long chats take much more memory.", params: "1.7B", layers: 28, hidden: 2048, weights: 1.8, kv: 229376, status: "verified", shelf: "earlier" },
];
const LADDER = [8192, 16384, 32768, 65536, 131072, 262144];

const PEOPLE = {
  me: { id: "me", name: "Tanmay's laptop", kind: "computer", gpu: { label: "NVIDIA RTX, Ampere", vendor: "nvidia", arch: "ampere", integrated: false }, pledge: 5, max: 6, ms: .6 },
  panshul: { id: "p2", name: "Panshul's ThinkPad", kind: "computer", gpu: { label: "Intel Iris Xe", vendor: "intel", arch: "gen-12lp", integrated: true }, pledge: 4, max: 8, ms: 3.1 },
  aaarati: { id: "p3", name: "Aaarati's phone", kind: "phone", gpu: { label: "Qualcomm adreno-7xx", vendor: "qualcomm", arch: "adreno-7xx", integrated: true }, pledge: 1.5, max: 3, ms: 9.5 },
  lab1: { id: "p4", name: "Lab PC 14", kind: "computer", gpu: { label: "AMD Radeon, RDNA 2", vendor: "amd", arch: "rdna-2", integrated: null }, pledge: 6, max: 8, ms: 1.1 },
  lab2: { id: "p5", name: "desktop-with-a-very-long-hostname-07", kind: "computer", gpu: { label: "NVIDIA RTX, Turing", vendor: "nvidia", arch: "turing", integrated: false }, pledge: 5.5, max: 6, ms: .9 },
  mac: { id: "p6", name: "MacBook Air", kind: "computer", gpu: { label: "Apple GPU", vendor: "apple", arch: "metal-3", integrated: null }, pledge: 8, max: 12, ms: 1.4 },
  node: { id: "p7", name: "workstation (terminal)", kind: "terminal", gpu: { label: "NVIDIA RTX, Lovelace", vendor: "nvidia", arch: "lovelace", integrated: false }, pledge: 10, max: 12, ms: .3 },
  tab: { id: "p8", name: "Old tablet", kind: "phone", gpu: null, pledge: .5, max: 1, ms: 40, cannot: "This browser has no WebGPU." },
};
const SCENES = {
  one: ["me"], three: ["me", "panshul", "aaarati"], small: ["me", "aaarati"], knock: ["me", "panshul"], guest: ["me", "panshul", "lab1"], lobby: ["me"], failed: ["me", "panshul"], resume: ["me", "panshul"],
  chat: ["me", "panshul", "aaarati"], full: ["me", "panshul", "aaarati"], eight: ["me", "node", "lab2", "lab1", "mac", "panshul", "aaarati", "tab"],
};

const THOUGHT = "The person wants to know why the sky is blue. The key idea is Rayleigh scattering: short wavelengths scatter far more strongly than long ones. I should mention why it isn't violet, since that is the usual follow-up: sunlight has less violet and our eyes are less sensitive to it.\n\nI will keep it short, then offer a small table and a snippet to check the ratio.";
const ANSWER = `Sunlight is a mix of every colour, and **air scatters short waves much more than long ones**. Blue light bounces around the sky and reaches you from every direction; red mostly travels straight on.

### Why not violet?

Violet scatters even more, but two things hide it:

1. The sun sends out less violet than blue.
2. Your eyes are less sensitive to it:
   - the blue-sensitive cells peak near 445 nm
   - violet at 400 nm barely registers

| Colour | Wavelength | Scattering next to red |
|:--|--:|--:|
| Blue | 450 nm | 5.9× |
| Green | 530 nm | 3.1× |
| Red | 700 nm | 1× |

You can check those ratios yourself, because the strength follows \`1 / wavelength⁴\`:

\`\`\`python
def scattering(nm, against=700):
    """How much more strongly a wavelength scatters than red light."""
    return (against / nm) ** 4

for name, nm in {"blue": 450, "green": 530, "red": 700}.items():
    print(f"{name:>5}: {scattering(nm):.1f}x")
\`\`\`

At sunset the light crosses far more air, most of the blue is scattered out along the way, and **red and orange are what is left**.`;
const SHORT = "Yes. Seen from Mars the daytime sky is butterscotch, because fine dust does the scattering there instead of thin air, and the sunsets turn *blue*. The rule is the same one: what fills the sky decides which colours get thrown about.";

const pieces = (s) => s.match(/\s?[^\s]{1,7}|\s+/g) || [];

export class Room {
  constructor({ code, name, key = null, model = "auto", context = "auto", open = false } = {}) {
    const q = new URLSearchParams(location.search);
    this.scene = SCENES[q.get("scene")] ? q.get("scene") : "three";
    this.k = q.get("fast") ? 1 / 6 : 1;
    this.h = new Map();
    this.code = "QK7M2P";
    this.cast = SCENES[this.scene].map((k) => ({ ...PEOPLE[k] }));
    if (name) this.cast[0].name = name;
    this.owner = this.scene === "guest" ? "p2" : "me";
    this.modelChoice = this.scene === "small" ? "qwen3.6-35b" : ["chat", "full"].includes(this.scene) ? "qwen3.5-4b" : model; this.running = null; this.key = key; this.open = open;
    this.choice = context; this.strategy = "auto";
    this.phase = "offline"; this.hostId = null; this.present = []; this.chatLog = []; this.used = 0; this.dropped = 0;
    this.settings = { think: true, sampling: "recommended", custom: null, guessAhead: true, exact: false }; this.seed = 1843290; this.seedFixed = false; this.door = []; this.reading = null;
    this.stats = { tps: null, lapMs: null, hopMs: null }; this.n = 0;
    window.__mock = this;
  }
  on(e, f) { if (!this.h.has(e)) this.h.set(e, new Set()); this.h.get(e).add(f); return this; }
  emit(e, ...a) { for (const f of this.h.get(e) || []) f(...a); }
  changed() { if (this.due) return; this.due = requestAnimationFrame(() => { this.due = 0; this.emit("change", this.state()); }); }
  log(text, level = "info") { this.emit("log", { level, text, at: Date.now() }); }
  toast(text, tone = "info") { this.emit("toast", { text, tone }); }
  later(ms) { return wait(ms * this.k); }

  // ------------------------------------------------------------ sums
  need(m, ctx) { return m.weights * GB + m.kv * ctx + .15 * GB; }
  get lent() { return this.present.filter((d) => !d.away && !d.cannot).reduce((s, d) => s + d.pledge * GB, 0); }
  best() { return MODELS.filter((x) => this.need(x, 32768) <= this.lent).at(-1) || null; }
  get model() { return MODELS.find((m) => m.id === (this.running || (this.modelChoice === "auto" ? this.best()?.id : this.modelChoice))) || MODELS[0]; }
  get limit() {
    if (this.choice !== "auto") return this.choice;
    return LADDER.filter((c) => this.need(this.model, c) <= this.lent * .92).at(-1) || LADDER[0];
  }
  // shares the layers at the longest window that still divides into whole layers
  deal() {
    for (const c of LADDER.filter((x) => x <= this.limit).reverse()) { const r = this.share(c); if (r) { this.window = c; return r; } }
    return null;
  }
  share(ctx) {
    const able = this.present.filter((d) => !d.away && !d.cannot).sort((a, b) => (b.id === this.hostId) - (a.id === this.hostId) || a.ms - b.ms);
    const m = this.model, per = this.need(m, ctx) / m.layers;
    let at = 0; const out = new Map();
    for (const d of able) { const n = Math.min(m.layers - at, Math.max(0, Math.floor((d.pledge * GB * .94 - (d.id === this.hostId ? .5 * GB : 0)) / per))); if (n > 0) { out.set(d.id, [at, at + n]); at += n; } }
    return at >= m.layers ? out : null;
  }

  state() {
    const m = this.model, plan = this.ranges, L = plan ? this.window || this.limit : this.limit;
    const deviceOf = (d) => {
      const r = plan?.get(d.id) || null, holds = r ? (r[1] - r[0]) * this.need(m, L) / m.layers + (d.id === this.hostId ? .5 * GB : 0) : 0;
      return { id: d.id, name: d.name, self: d.id === "me", isHost: d.id === this.hostId, isOwner: d.id === this.owner, kind: d.kind, gpu: d.gpu, canRun: !d.cannot, why: d.cannot || null,
        pledgeBytes: d.pledge * GB, maxPledgeBytes: d.max * GB, speed: { msPerLayer: d.ms, source: r ? "measured" : "probe" }, link: d.id === "me" ? null : { rttMs: d.kind === "phone" ? 14 : 4, mbps: d.kind === "phone" ? 90 : 420, path: "direct" },
        role: r ? (d.id === this.hostId ? "host" : "worker") : d.cannot || !plan ? "guest" : "standby", range: r, usedBytes: holds,
        load: d.load || (r ? { stage: "ready", pct: 100, bytes: holds, totalBytes: holds, cached: true } : null), away: d.away || null };
    };
    const models = [...MODELS].reverse().sort((a, b) => !!a.shelf - !!b.shelf).map((x) => { const need = this.need(x, Math.min(L, 32768)), fits = need <= this.lent; return { id: x.id, label: x.label, blurb: x.blurb, shelf: x.shelf || null, params: x.params, needBytes: need, haveBytes: this.lent, fits, shortBytes: Math.max(0, need - this.lent), recommended: false, contextMax: 262144, status: x.status, thinking: true, tps: fits ? +(60 / Math.sqrt(x.weights)).toFixed(1) : null, why: null, ctx: LADDER.filter((c) => this.need(x, c) <= this.lent * .92).at(-1) || LADDER[0], options: LADDER.map((c) => ({ ctx: c, needBytes: this.need(x, c), fits: this.need(x, c) <= this.lent, sameSpeed: this.need(x, c) <= this.lent * .7 })) }; });
    const best = models.find((x) => x.fits); if (best) best.recommended = true;
    const names = plan ? [...plan.keys()].map((id) => this.present.find((d) => d.id === id)).filter(Boolean) : [];
    const tps = plan ? 1000 / names.reduce((s, d) => { const r = plan.get(d.id); return s + (r[1] - r[0]) * d.ms; }, names.length > 1 ? names.length * 4 + 3 : 3) : null;
    return {
      phase: this.phase, code: this.code, link: location.origin + location.pathname + "#room=" + this.code + "&k=4f1c9a", me: "me", host: this.hostId, owner: this.owner,
      devices: this.present.map(deviceOf), knocking: this.door.map((d) => ({ id: d.id, name: d.name, meta: { kind: d.kind, gpu: d.gpu, pledge: d.pledge * GB } })), lobbyOwner: this.phase === "lobby" ? PEOPLE.panshul.name : null,
      model: !this.running && this.modelChoice === "auto" ? null : { id: m.id, label: m.label, layers: this.running ? m.layers : null, hidden: m.hidden, params: m.params, size: m.weights * GB, contextMax: 262144, thinking: true },
      modelChoice: this.modelChoice, models,
      context: { used: this.used, limit: plan ? L : 0, turns: this.chatLog.length, window: L, choice: this.choice, dropped: this.dropped, options: LADDER.map((c) => ({ ctx: c, needBytes: this.need(m, c), fits: this.need(m, c) <= this.lent, sameSpeed: this.need(m, c) <= this.lent * .7 })) },
      plan: plan ? { strategy: this.strategy, chain: names.map((d) => d.id), ranges: names.map((d) => plan.get(d.id)), predictedTps: tps,
        why: [`${names[0].name} is the fastest chip here, so it is filled first and hosts: ${plan.get(names[0].id)[1]} layers and the output head.`, ...names.slice(1).map((d) => `${d.name} takes the next ${plan.get(d.id)[1] - plan.get(d.id)[0]} layers; without it the model does not fit.`), ...this.present.filter((d) => !plan.has(d.id) && !d.pending).map((d) => `${d.name} stays free as a spare: the others already hold everything, and one more trip per word would only slow the room down.`)],
        compare: this.hostId !== "me" ? [] : [{ strategy: "optimal", tokensPerSec: tps, devices: names.length, relative: 1 }, { strategy: "fastest", tokensPerSec: tps, devices: names.length, relative: 1 }, { strategy: "compute", tokensPerSec: tps * .71, devices: this.present.length, relative: 1.41 }, { strategy: "memory", tokensPerSec: tps * .58, devices: this.present.length, relative: 1.72 }, { strategy: "even", tokensPerSec: tps * .44, devices: this.present.length, relative: 2.27 }, { strategy: "solo", tokensPerSec: null, devices: 0, relative: null }] } : null,
      chat: this.chatLog.map((t) => ({ ...t })), settings: { ...this.settings, seed: this.seed, seedFixed: this.seedFixed }, stats: { ...this.stats },
      reading: this.reading, wire: "f32", delivery: { origin: "mirror", label: "this computer" }, strategy: this.strategy, resume: this.saved ? { turns: this.chatLog.length, model: "qwen3.5-4b" } : null,
    };
  }

  // ------------------------------------------------------------ joining
  async join({ pledgeBytes } = {}) {
    if (pledgeBytes) this.cast[0].pledge = pledgeBytes / GB;
    this.phase = "joining"; this.changed();
    await this.later(500);
    if (this.scene === "failed" && !Room.tried) { Room.tried = true; this.phase = "offline"; this.changed(); throw new Error("The room's meeting point did not answer (wss://signal.example/signal)."); }
    this.present = [this.cast[0]];
    if (this.scene === "lobby") { this.phase = "lobby"; this.owner = "p2"; this.changed(); await this.later(3500); this.present.push({ ...PEOPLE.panshul }); }
    this.phase = "idle"; this.log("joined room " + this.code); if (this.scene === "resume") { this.canned(); this.saved = true; this.modelChoice = "qwen3.5-4b"; } this.changed();
    if (this.scene === "chat" || this.scene === "full") { this.present = this.cast.slice(); this.hostId = "me"; this.ranges = this.deal(); this.running = this.model.id; this.phase = "ready"; this.canned(); this.changed(); return; }
    (async () => {
      for (const d of this.cast.slice(1)) { await this.later(700); this.present.push(d); this.toast(`${d.name} joined`); this.log(`${d.name} joined, ${d.gpu?.label || "no graphics chip"}`); this.changed(); }
      if (this.scene === "knock") { await this.later(900); this.knock(); }
      if (this.scene === "guest") { await this.later(2600); this.hostId = "p2"; await this.start(true); }
    })();
  }
  leave() { this.phase = "offline"; this.present = []; this.changed(); }
  setPledge(b) { this.cast[0].pledge = b / GB; this.changed(); }
  setModel(id) { this.modelChoice = id; this.changed(); }
  forgetSaved() { this.saved = null; this.chatLog = []; this.changed(); }
  remove(id) { this.present = this.present.filter((x) => x.id !== id); this.changed(); }
  setExact(b) { this.settings.exact = b; this.changed(); }
  setSeed(v) { this.seedFixed = v != null && v !== ""; this.seed = this.seedFixed ? Number(v) >>> 0 : 77123; this.changed(); }
  setContext(c) { this.choice = c; this.changed(); }
  setStrategy(s) { this.strategy = s; this.changed(); }
  setThink(b) { this.settings.think = b; this.changed(); }
  setGuessAhead(b) { this.settings.guessAhead = b; this.changed(); }
  setSampling(mode, custom) { this.settings.sampling = mode; this.settings.custom = custom || null; this.changed(); }
  approve(id) { const d = this.door.find((x) => x.id === id); this.deny(id); if (d) { this.present.push(d); this.toast(`${d.name} joined`); this.changed(); } }
  deny(id) { this.door = this.door.filter((x) => x.id !== id); this.changed(); }
  knock() { this.door.push({ ...PEOPLE.mac, id: "px", name: "Unknown MacBook" }); this.changed(); }

  async start() {
    const was = this.running;
    this.hostId ||= "me"; this.running = null; this.running = this.model.id;
    const r = this.deal();
    if (!r) { this.running = was; this.toast("This room cannot hold that model yet.", "error"); return; }
    this.ranges = r; this.phase = "loading"; this.saved = null; this.reading = null;
    const parts = this.present.filter((d) => r.has(d.id));
    for (const d of parts) d.load = { stage: "download", pct: 0, bytes: 0, totalBytes: (r.get(d.id)[1] - r.get(d.id)[0]) * this.model.weights * GB / this.model.layers, cached: d.id === "me" };
    this.log(`plan: ${parts.length} devices, ${this.model.label}`); this.changed();
    for (let t = 0; parts.some((d) => d.load.stage !== "ready"); t++) {
      await this.later(120);
      for (const d of parts) { if (d.load.stage === "ready") continue; d.load.pct = Math.min(100, d.load.pct + (d.load.cached ? 9 : d.kind === "phone" ? 2.2 : 4)); d.load.bytes = d.load.totalBytes * d.load.pct / 100; if (d.load.pct > 90) d.load.stage = "gpu"; if (d.load.pct >= 100) { d.load = { ...d.load, stage: "ready" }; this.log(`${d.name} is ready`); } }
      this.changed();
    }
    await this.later(300);
    this.phase = "ready"; this.toast("The room is ready"); this.changed();
  }

  // ------------------------------------------------------------ answering
  async ask(text, { files = [] } = {}) {
    if (this.phase !== "ready") return;
    const by = this.present[0].name;
    this.chatLog.push({ id: "t" + ++this.n, role: "user", by, text: text || "Summarise this document.", ...(files.length ? { files: files.map((f) => ({ name: f.name, chars: f.text.length })) } : {}) });
    this.used += files.reduce((a, f) => a + Math.ceil(f.text.length / 3.8), 0);
    await this.answer(this.chatLog.length > 2 ? SHORT : ANSWER);
  }
  async answer(full) {
    const turn = { id: "t" + ++this.n, role: "assistant", by: this.model.label, text: "", thinking: "", streaming: true, stopped: null, stats: null };
    this.chatLog.push(turn); this.phase = "answering"; this.halt = false; this.changed();
    const chain = this.ranges ? [...this.ranges.keys()] : ["me"], lap = (kind, n) => { chain.forEach((from, i) => { if (chain.length > 1) this.emit("flow", { from, to: chain[(i + 1) % chain.length], bytes: 10240 * n, n, kind: i === chain.length - 1 ? "return" : kind }); }); };
    for (let i = 1; i <= 4; i++) { this.reading = { kind: "reading", done: i * 64, total: 256 }; this.changed(); lap("prompt", 64); await this.later(130); }
    this.reading = null;
    const t0 = performance.now(); let made = 0, guessed = 0, first = null;
    const say = async (kind, s) => {
      const list = pieces(s);
      for (let i = 0; i < list.length && !this.halt; ) {
        const n = this.settings.guessAhead ? 1 + [0, 2, 3, 1, 0, 3, 2][(i * 7 + list.length) % 7] : 1;
        lap(n > 1 ? "verify" : "token", n);
        for (let j = 0; j < n && i < list.length; j++, i++) {
          const g = j < n - 1 ? 1 : 0; made++; guessed += g; first ??= performance.now();
          turn[kind === "thinking" ? "thinking" : "text"] += list[i];
          this.used += 1; this.emit("token", { turn: turn.id, kind, text: list[i], guessed: g });
        }
        this.stats = { tps: made / ((performance.now() - t0) / 1000), lapMs: 74, hopMs: 5.5 };
        this.changed();
        while (this.mending) await wait(60);
        await this.later(70);
      }
    };
    if (this.settings.think) await say("thinking", THOUGHT);
    await say("answer", full);
    turn.streaming = false; turn.stopped = this.halt ? "stopped" : null;
    turn.stats = { tokens: made, tps: made / ((performance.now() - t0) / 1000), promptTokens: 38, promptMs: 410, guessed };
    this.phase = "ready"; this.stats = { ...this.stats, tps: null }; this.changed();
  }
  stop() { this.halt = true; }
  async regenerate() { if (this.phase !== "ready") return; if (this.chatLog.at(-1)?.role === "assistant") this.chatLog.pop(); await this.answer(this.chatLog.length > 2 ? SHORT : ANSWER); }
  async editTurn(id, text) { const at = this.chatLog.findIndex((t) => t.id === id); if (at < 0 || this.phase !== "ready") return; this.chatLog.length = at; await this.ask(text); }
  newChat() { this.chatLog = []; this.used = 0; this.dropped = 0; this.changed(); }
  canned() {
    const user = (text, by = "Tanmay's laptop") => ({ id: "t" + ++this.n, role: "user", by, text }), bot = (text, thinking, stats) => ({ id: "t" + ++this.n, role: "assistant", by: this.model.label, text, thinking, streaming: false, stopped: null, stats });
    this.chatLog = [user("Why is the sky blue? Show me the numbers too."), bot(ANSWER, THOUGHT, { tokens: 512, tps: 23.4, promptTokens: 38, promptMs: 410, guessed: 208 }), user("Is it the same on Mars?", "Aaarati's phone"), bot(SHORT, "", { tokens: 61, tps: 25.1, promptTokens: 17, promptMs: 220, guessed: 22 })];
    this.used = this.scene === "full" ? Math.round(this.limit * .93) : 1204; if (this.scene === "full") this.dropped = 2;
  }

  // ------------------------------------------------------------ trouble
  async dropWorker(id) { return this.leaveNow(id || [...(this.ranges?.keys() || [])].at(-1)); }
  async leaveNow(id) {
    const d = this.present.find((x) => x.id === id); if (!d || d.id === "me") return;
    const since = Date.now(), until = since + 20000 * this.k; d.away = { since, until, name: d.name, range: this.ranges?.get(id) };
    this.mending = true; this.phase = "waiting"; this.changed();
    while (d.away && Date.now() < until && !this.goOn) await wait(80);
    if (!d.away) return;
    await this.rebuild(d, false);
  }
  async rebuild(d, back) {
    this.goOn = false; this.phase = "recovering"; this.changed();
    await this.later(300);
    if (!back) { this.present = this.present.filter((x) => x !== d); this.ranges = this.deal() || this.ranges; }
    const w = this.present.find((x) => this.ranges.has(x.id) && x.id !== "me") || this.present[0];
    for (let p = 0; p <= 100; p += 10) { w.load = { stage: p < 100 ? "download" : "ready", pct: p, bytes: p * 6e6, totalBytes: 6e8, cached: false }; this.changed(); await this.later(160); }
    for (let p = 0; p <= 100; p += 10) { this.reading = { kind: "catching up", done: Math.round(this.used * p / 100), total: this.used }; this.changed(); await this.later(180); }
    this.reading = null; this.mending = false; this.phase = this.chatLog.at(-1)?.streaming ? "answering" : "ready"; this.toast(back ? `${d.name} is back` : "Carried on without " + d.name); this.changed();
  }
  comeBack(id) { const d = this.present.find((x) => x.id === id); if (!d?.away) return; d.away = null; this.rebuild(d, true); }
  continueWithout() { this.goOn = true; }
  fail() { this.toast("The devices that are left cannot hold the model between them. Add one, or start again with a smaller model.", "error"); this.phase = "failed"; this.changed(); }
  // the host was someone else, and its page is gone
  loseHost() { this.hostId = null; this.ranges = null; this.running = null; this.toast("The host left. Its page can be reopened to carry on, or the room's owner can start again.", "warn"); this.phase = "idle"; this.changed(); }
  // taken out of the room by its owner
  thrownOut() { this.toast("The room's owner removed this device.", "error"); this.leave(); }
  fill() { this.used = Math.round(this.limit * .97); this.dropped = 2; this.changed(); }
}
