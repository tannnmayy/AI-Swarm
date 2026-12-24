// A room reduced to what room/host.js needs: one conversation over a chain of engines in
// this process, with real frames between real stages, and devices that can be made to
// disappear at a chosen moment. Used with the toy engine for logic and with the CPU engine
// for real arithmetic.

import { Chain, Stage, ChainError } from "../../room/chain.js";
import { Host } from "../../room/host.js";
import { encodeFrame, takeSlice, makeReassembler } from "../../room/wire.js";

export class Bench {
  // make({ layerRange, hasEmbed, hasHead, maxSeq, ... }) -> an engine, or a promise of one
  constructor({ make, layers, text, descriptor, sampling, enc = "f32", width = 32, cuts = [], guess = true, oracle = null, maxSeq = 4096, delay = 0, answerLength = 40, seed = 7 }) {
    Object.assign(this, { make, layers, sampling, enc, width, cuts, oracle, ctx: maxSeq, delay, answerLength, seed });
    this.settings = { guessAhead: guess }; this.toasts = []; this.logs = []; this.healed = 0; this.dealNo = 0; this.killAt = null;
    this.host = new Host({ room: this, text, descriptor });
  }
  static async open(opts) { const b = new Bench(opts); await b.build(b.cuts); return b; }
  async build(cuts) {
    const edges = [0, ...cuts, this.layers], opts = { maxSeq: this.ctx, delay: this.delay, answerLength: this.answerLength };
    this.cuts = cuts;
    this.engine = await this.make({ ...opts, layerRange: [0, edges[1]], hasEmbed: true, hasHead: true, oracle: this.oracle });
    this.workers = await Promise.all(edges.slice(1, -1).map((lo, i) => this.make({ ...opts, layerRange: [lo, edges[i + 2]] })));
    const deal = ++this.dealNo, ids = this.workers.map((_, i) => "w" + (i + 1)), rs = new Map(), n = new Map();
    // every link: slices out, slices in, in order
    const link = (from, to, deliver) => (f) => {
      const key = from + to; if (!rs.has(key)) { rs.set(key, makeReassembler()); n.set(key, 1); }
      const slices = encodeFrame(f, n.get(key)); n.set(key, n.get(key) + 1);
      // setImmediate, not a timer: a timer on Windows takes up to 16 ms, a hundred thousand times over
      setImmediate(() => { if (this.dealNo !== deal || this.dead?.has(to) || this.dead?.has(from)) return; for (const s of slices) for (const g of takeSlice(rs.get(key), s)) deliver(from, g); });
      return true;
    };
    this.dead = new Set();
    const stages = this.workers.map((e, i) => new Stage({
      engine: e, deal, host: "h", next: ids[i + 1] || null, enc: this.enc,
      send: (to, f) => { if (this.dead.has(ids[i])) return true; this.count(ids[i], f); return link(ids[i], to, to === "h" ? (who, g) => this.chain.answer(who, g) : (who, g) => stages[ids.indexOf(to)].push(who, g))(f); },
      onFail: (err) => { this.logs.push(err.message); this.chain.fail(new ChainError(err.message, ids[i])); },
    }));
    this.chain = new Chain({
      engine: this.engine, workers: ids, deal, enc: this.enc, frameWidth: this.width,
      send: (to, f) => { this.count("h", f); return link("h", to, (who, g) => stages[0].push(who, g))(f); },
    });
    this.host.attach(this.chain);
  }
  // killAt: { who, t, nth }: the device goes away when it is about to send its nth such frame
  count(who, f) {
    const k = this.killAt;
    if (!k || k.who !== who || (k.t && k.t !== f.t) || --k.nth > 0) return;
    this.killAt = null;
    this.dead.add(who);
    const chain = this.chain;
    setImmediate(() => chain.fail(new ChainError(who + " left", who)));
  }
  heal() { return (this._h ||= (async () => {
    this.healed++;
    const cuts = this.cuts.slice(); cuts.splice(Math.floor(cuts.length / 2), 1);     // the survivors take over its layers
    this.chain.close();
    await this.build(this.keepCuts || cuts);
    try { await this.host.replay(); return true; } catch (e) { if (e instanceof ChainError) { this._h = null; return this.heal(); } throw e; }
  })().finally(() => { this._h = null; })); }
  samplingFor() { return this.sampling; }
  toast(t, tone) { this.toasts.push(tone + ": " + t); } log(l, t) { this.logs.push(t); }
  setPhase() {} chatChanged() {} changed() {} answered() {} progress() {}
  wrote(turn, parts) { this.onWrote?.(turn, parts); }
  say() { return this.host.convo.turns.map((t) => `${t.role[0]}:${t.thinking || ""}|${t.text}`); }
}
