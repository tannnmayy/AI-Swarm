// Host + Chain + Stage + the real engine in one page: a real talk, solo and split, with guessing, thinking and a lost worker.
//   node research/talk.mjs --gpu=nvidia --model=qwen3.5-0.8b --cuts=10 [--guess=1] [--kill=60] [--think=1] [--ctx=8192]
import { serve, launch, OURS, args } from "./lib.mjs";
const s = await serve(OURS), b = await launch(args.gpu || "nvidia");
try {
  const p = await b.newPage(); const errs = [];
  p.on("pageerror", (e) => errs.push(String(e).slice(0, 400))); p.on("console", (m) => { if (m.type() === "error") errs.push(m.text().slice(0, 300)); if (m.text().startsWith("@")) console.error(m.text()); });
  await p.goto(s.url + "/__blank.html");
  const r = await p.evaluate(async ({ model, cuts, ctx, guess, kill, think, enc }) => {
    const now = () => performance.now(), out = {};
    const { createEngine } = await import("/engine/factory.mjs"); const { textFromGGUF } = await import("/engine/text.mjs");
    const { getModel } = await import("/models/registry.mjs"); const { resolveDelivery } = await import("/models/delivery.mjs");
    const { loadManifest, shapeOf } = await import("/engine/manifest.mjs");
    const { Chain, Stage, ChainError } = await import("/room/chain.js"); const { Host } = await import("/room/host.js");
    const { encodeFrame, takeSlice, makeReassembler } = await import("/room/wire.js");
    const d = await resolveDelivery(getModel(model), { prefer: "mirror" }), sh = shapeOf(await loadManifest(model)), T = await textFromGGUF(d);
    class R {
      constructor() { this.ctx = ctx; this.seed = 11; this.settings = { guessAhead: !!guess }; this.logs = []; this.dealNo = 0; this.healed = 0; this.dead = new Set(); }
      async build(cuts) {
        for (const e of this.all || []) e.dispose();
        const edges = [0, ...cuts, sh.layers]; this.cuts = cuts; this.all = []; const t = now();
        for (let i = 0; i + 1 < edges.length; i++) this.all.push(await createEngine(d, { layerRange: [edges[i], edges[i + 1]], hasEmbed: !i, hasHead: !i, maxSeq: ctx }));
        out.loadS = +((now() - t) / 1000).toFixed(1);
        this.engine = this.all[0]; const W = this.all.slice(1), deal = ++this.dealNo, ids = W.map((_, i) => "w" + i), rs = {}, n = {}; this.dead = new Set();
        const link = (a, z, f, go) => { const k = a + z; rs[k] ||= makeReassembler(); n[k] = (n[k] || 0) + 1; for (const x of encodeFrame(f, n[k])) for (const g of takeSlice(rs[k], x)) queueMicrotask(() => { if (deal === this.dealNo && !this.dead.has(z) && !this.dead.has(a)) go(a, g); }); return true; };
        const st = W.map((e, i) => new Stage({ engine: e, deal, host: "h", next: ids[i + 1] || null, enc, send: (to, f) => { if (this.killAt && f.t !== "prompt" && --this.killAt === 0) { this.dead.add(ids[i]); setTimeout(() => this.chain.fail(new ChainError("left", ids[i])), 5); return true; } return link(ids[i], to, f, to === "h" ? (a, g) => this.chain.answer(a, g) : (a, g) => st[ids.indexOf(to)].push(a, g)); }, onFail: (e) => { this.logs.push("stage: " + e.message); this.chain.fail(new ChainError(e.message)); } }));
        this.chain = new Chain({ engine: this.engine, workers: ids, deal, enc, frameWidth: 256, send: (to, f) => link("h", to, f, (a, g) => st[0].push(a, g)) });
        this.host.attach(this.chain);
      }
      heal() { return (this.h ||= (async () => { this.healed++; const t = now(); this.chain.close(); await this.build(this.cuts.slice(1)); await this.host.replay(); out.healS = +((now() - t) / 1000).toFixed(1); return true; })().finally(() => { this.h = null; })); }
      samplingFor(t) { const s = getModel(model).sampling; return t ? s.thinking : s.nonThinking; }
      toast(t) { this.logs.push(t); } log(l, t) { if (l !== "info") this.logs.push(l + ": " + t); } setPhase() {} chatChanged() {} changed() {} answered() {} progress() {} wrote() {}
    }
    const room = new R(); room.host = new Host({ room, text: T, descriptor: getModel(model) });
    await room.build(cuts); room.killAt = kill || 0;
    const qs = ["Hi! In one sentence, what is a hash map?", "Give me a tiny Python example of one.", "Which part of that example is the key? One sentence.", "Thanks. Now say 'नमस्ते दुनिया 🚀' and stop."];
    const turns = [];
    for (let i = 0; i < qs.length; i++) { const t = now(); await room.host.ask(qs[i], { think: !!think && i === 2 }); const a = room.host.convo.turns.at(-1); turns.push({ a: a.text, th: a.thinking ? a.thinking.length : 0, tok: a.stats.tokens, tps: a.stats.tps, promptTok: a.stats.promptTokens, promptMs: a.stats.promptMs, g: a.stats.guessed, stop: a.stopped, s: +((now() - t) / 1000).toFixed(1) }); console.log("@ " + JSON.stringify(turns.at(-1)).slice(0, 160)); }
    out.turns = turns; out.fed = room.host.convo.fed.length; out.healed = room.healed; out.logs = room.logs; out.guess = room.host.guesser.stats; out.arms = room.host.guesser.arms; out.speeds = [...room.host.guesser.speed].map(([k, v]) => [k, +(v * 1000).toFixed(1)]);
    out.gpuErr = room.all.map((e) => e.device.__lastValidationError).filter(Boolean).map((x) => x.slice(0, 200));
    let h = 0; for (const t of room.host.convo.fed) h = (Math.imul(h, 31) + t) | 0; out.hash = h;
    return out;
  }, { model: args.model || "qwen3.5-0.8b", cuts: args.cuts ? args.cuts.split(",").map(Number) : [], ctx: +(args.ctx || 8192), guess: +(args.guess ?? 1), kill: +(args.kill || 0), think: +(args.think || 0), enc: args.enc || "f32" });
  console.log(JSON.stringify({ ...r, ...(errs.length ? { errs: errs.slice(0, 4) } : {}) }, null, 1));
} catch (e) { console.log(JSON.stringify({ error: String(e).slice(0, 1500) })); } finally { await b.close(); s.srv.close(); }
