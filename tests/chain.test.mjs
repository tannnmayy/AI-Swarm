// The conversation over a chain of devices, with devices coming and going.
//
// The claim under test is the project's central one: however the model is split, whatever
// is guessed, whoever leaves and whenever, the words are the ones a single device would
// have written, and every device ends up holding exactly the state it should.
//
// Run: node tests/chain.test.mjs

import { ToyEngine, ToyText, TOY_HIDDEN } from "./helpers/toy.mjs";
import { Chain, ChainError } from "../room/chain.js";
import { Guesser } from "../room/guess.js";
import { Bench as Base } from "./helpers/bench.mjs";

// How deep to guess is normally settled by the clock (tests/guess.test.mjs), and a toy
// model is so fast that not guessing always wins. What is tested here is that no depth
// ever changes a word, so they all take turns.
const DEPTHS = [3, 0, 5, 7, 3, 2];
Guesser.prototype.depth = function () { return this.arms.length > 1 ? DEPTHS[(this.k = (this.k || 0) + 1) % DEPTHS.length] : 0; };
Object.defineProperty(Guesser.prototype, "worthIt", { get() { return this.arms.length > 1; } });

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

const L = 24, SAMPLING = { temperature: 0.9, topK: 12, topP: 0.95, presencePenalty: 0.8 };
const descriptor = { label: "toy", engineKind: "hybrid-gguf", thinking: true, maxTokensDefault: 400 };

// The toy engine, and what every device should hold after a talk.
class Bench extends Base {
  static async open(opts = {}) {
    const b = new Bench({ make: (o) => new ToyEngine(o), layers: L, text: new ToyText(), descriptor, sampling: SAMPLING, ...opts });
    await b.build(b.cuts);
    return b;
  }
  // what a fresh single device would hold after the same conversation, fed the same way
  async expected() {
    const c = this.host.convo, e = new ToyEngine({ layerRange: [0, L], hasEmbed: true, hasHead: true, maxSeq: this.ctx }), one = new Set(c.frames.map(([s]) => s));
    for (let p = 0; p < c.fed.length;) { const f = one.has(p) && c.frames.find(([s]) => s === p); if (f) { await e.runPrompt(c.fed.slice(f[0], f[1]), p); p = f[1]; } else { await e.embedRun(c.fed[p], p); p++; } }
    return e;
  }
  async consistent() {
    const e = await this.expected(), n = this.host.convo.fed.length, all = [this.engine, ...this.workers];
    // an order still to be sent (an undo at the very end of an answer) is applied by the next frame
    if (Object.keys(this.chain.orders).length) { const o = this.chain.orders; this.chain.orders = {}; for (const w of this.workers) { if (o.undo != null) w.undoTo(o.undo); if (o.rewind) w.rewind(o.rewind); if (o.reset) w.reset(); } this.chain.orders = o.rewind || o.reset ? o : {}; }
    return all.every((x) => { const [s, r] = JSON.parse(x.fingerprint(n)), [S, R] = JSON.parse(e.fingerprint(n)); return JSON.stringify(s) === JSON.stringify(S.slice(x.lo, x.hi)) && JSON.stringify(r) === JSON.stringify(R.slice(x.lo, x.hi)); });
  }
}

const QUESTIONS = [["Tell me about the sea.", false], ["Why is it salty? Think about it.", true], ["And the lakes?", false], ["Say that again but shorter, please, and mention rivers as well as lakes.", true]];
async function talk(bench, qs = QUESTIONS) { for (const [q, think] of qs) await bench.host.ask(q, { think }); return bench.say(); }

// A drafter that is right about seven times in ten, from a finished run of the same talk.
const oracleFrom = (fed) => (pos) => (pos * 7919 % 10 < 7 ? fed.get(pos) ?? 97 : 98);
async function record(opts = {}) {
  const b = await Bench.open({ guess: false, ...opts }), at = new Map(), take = b.host.convo.tookIn.bind(b.host.convo);
  b.host.convo.tookIn = (ids, frames) => { ids.forEach((id, i) => at.set(b.host.convo.fed.length + i, id)); take(ids, frames); };
  return { said: await talk(b), at, bench: b };
}

console.log("\none device, then the same talk split over more");
const solo = await record();
{
  ok("the talk is long enough to mean something", solo.said.join("").length > 200, String(solo.said.join("").length));
  ok("some answers thought first", solo.bench.host.convo.turns.some((t) => t.thinking));
  ok("thoughts are not kept in the memories", !solo.bench.host.convo.fed.includes(302) || solo.bench.host.convo.turns.filter((t) => t.keep).length > 0);
  ok("one device holds the state it should", await solo.bench.consistent());
  for (const cuts of [[12], [5, 17], [3, 8, 14, 20]]) {
    const b = await Bench.open({ cuts, guess: false });
    ok(`${cuts.length + 1} devices write the same words`, JSON.stringify(await talk(b)) === JSON.stringify(solo.said));
    ok(`${cuts.length + 1} devices hold the state they should`, await b.consistent());
  }
}

{
  const long = "The tide rose at dawn and the boats left in pairs. ".repeat(60), a = await Bench.open({ guess: false, maxSeq: 8192 }), b = await Bench.open({ guess: false, cuts: [6, 13], maxSeq: 8192 });
  for (const x of [a, b]) await x.host.ask(long, {});
  ok("a long question goes to a lone device several runs at a time", a.engine.calls > 0 && a.engine.calls < a.host.convo.frames.length / 2, `${a.engine.calls} calls for ${a.host.convo.frames.length} runs`);
  ok("and leaves it as it would have been run by run", (await a.consistent()) && JSON.stringify(a.say()) === JSON.stringify(b.say()));
}

console.log("\nguessing ahead");
{
  for (const cuts of [[], [12], [5, 17]]) {
    const b = await Bench.open({ cuts, oracle: oracleFrom(solo.at) }), said = await talk(b), g = b.host.guesser.stats;
    ok(`${cuts.length + 1} device(s): the same words with guessing on`, JSON.stringify(said) === JSON.stringify(solo.said));
    ok(`${cuts.length + 1} device(s): every state still right`, await b.consistent());
    ok(`${cuts.length + 1} device(s): guesses were used`, g.right > (cuts.length ? 20 : 4), JSON.stringify(g));
  }
  const b = await Bench.open({ cuts: [9], oracle: () => 98 });
  ok("a drafter that is always wrong costs time, not words", JSON.stringify(await talk(b)) === JSON.stringify(solo.said));
}

console.log("\na device leaves");
{
  const cases = [["while the prompt is going round", { who: "w1", t: "prompt", nth: 2 }], ["on the way back to the host", { who: "w2", t: "ret", nth: 9 }],
    ["in the middle of an answer", { who: "w1", t: "step", nth: 30 }], ["while guesses are being checked", { who: "w2", t: null, nth: 60 }], ["the host's next frame never arrives", { who: "w1", t: null, nth: 70 }]];
  for (const [name, killAt] of cases) for (const oracle of [null, oracleFrom(solo.at)]) {
    const b = await Bench.open({ cuts: [5, 17], oracle, guess: !!oracle });
    b.killAt = { ...killAt, t: oracle && killAt.t === "step" ? "verify" : killAt.t };
    const said = await talk(b);
    ok(`${name}${oracle ? ", guessing" : ""}: same words`, JSON.stringify(said) === JSON.stringify(solo.said) && b.healed === 1, `healed ${b.healed}`);
    ok(`${name}${oracle ? ", guessing" : ""}: right state`, await b.consistent());
  }
  const b = await Bench.open({ cuts: [3, 8, 14, 20], oracle: oracleFrom(solo.at) });
  let n = 0; const count = b.count.bind(b);
  b.count = (who, f) => { if (++n % 90 === 0 && b.cuts.length) b.killAt = { who: "w1", t: null, nth: 1 }; count(who, f); };
  ok("four devices leave one after another: same words", JSON.stringify(await talk(b)) === JSON.stringify(solo.said) && b.healed >= 3, `healed ${b.healed}`);
  ok("and the last one standing holds the right state", await b.consistent());
}

console.log("\nchanging one's mind");
{
  const a = await Bench.open({ guess: false }), b = await Bench.open({ cuts: [7, 15], oracle: oracleFrom(new Map()) });
  for (const x of [a, b]) {
    await talk(x, QUESTIONS.slice(0, 3));
    await x.host.edit(x.host.convo.turns[2].id, "Why is it blue?", { think: false });
    await x.host.regenerate({ think: false });
    await x.host.regenerate({ think: true });
  }
  ok("editing and trying again agree between one device and three", JSON.stringify(a.say()) === JSON.stringify(b.say()));
  ok("the edited conversation is what every device holds", await a.consistent() && await b.consistent());
  const before = b.say().at(-1);
  await b.host.regenerate({ think: true });
  ok("trying again gives another answer", b.say().at(-1) !== before);
  ok("editing went back to a saved point instead of starting over", b.logs.every((l) => !/saved point/.test(l)));
  await b.host.clear(); await b.host.ask("Tell me about the sea.", { think: false });
  ok("a new chat starts from nothing", b.host.convo.turns.length === 2 && await b.consistent());
}

console.log("\nstopping");
{
  const b = await Bench.open({ cuts: [12], delay: 1, answerLength: 5000 });
  let shown = 0;
  b.onWrote = () => { if (++shown === 12) b.host.stop(); };
  await b.host.ask("Go on for a long time.", { think: false });
  const t = b.host.convo.turns.at(-1);
  ok("a stopped answer keeps what was said", t.stopped === "stopped" && t.text.length > 0, t.stopped);
  b.onWrote = null; b.answerLength = 40; for (const e of [b.engine, ...b.workers]) { e.answerLength = 30; e.delay = 0; }
  await b.host.ask("Thanks.", { think: false });
  ok("and the talk goes on after it", b.host.convo.turns.length === 4 && await b.consistent());
}

console.log("\nlonger than the window");
{
  const b = await Bench.open({ cuts: [6, 12], maxSeq: 1400, oracle: oracleFrom(solo.at) });
  for (let i = 0; i < 14; i++) await b.host.ask(`Question number ${i}: ${"tell me more about the tides and the moon. ".repeat(2)}`, { think: i % 3 === 0 });
  ok("fourteen questions fit a window of four", b.host.convo.turns.length === 28 && b.host.convo.turns.every((t) => t.stopped !== "failed"));
  ok("the oldest were let go, with a word about it", b.host.convo.dropped > 0 && b.toasts.some((t) => /no longer in the model's memory/.test(t)), JSON.stringify(b.toasts.slice(0, 2)));
  ok("nothing was ever fed past the end", b.host.convo.fed.length < 1400);
  ok("and the state is right after all of it", await b.consistent());
  await b.host.ask("x".repeat(3000), {});
  ok("a message longer than the window is refused, not mangled", b.host.convo.turns.length === 28 && b.toasts.some((t) => /window holds/.test(t)));
}

console.log("\norders and frames");
{
  const e = new ToyEngine({ layerRange: [0, 12], hasEmbed: true, hasHead: true }), sent = [];
  const c = new Chain({ engine: e, workers: ["w"], deal: 3, enc: "f32", send: (_, f) => (sent.push(f), true) });
  const p = c.step(65, 0);
  await new Promise((r) => setTimeout(r, 5));
  const f = sent[0];
  c.answer("someone-else", { deal: 3, lap: f.lap, data: new Float32Array(TOY_HIDDEN), enc: "f32" });
  c.answer("w", { deal: 2, lap: f.lap, data: new Float32Array(TOY_HIDDEN), enc: "f32" });
  ok("an answer from the wrong device or an old deal is ignored", c.waiting.size === 1);
  c.answer("w", { deal: 3, lap: f.lap, data: Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8), enc: "f32" });
  ok("the right one resolves the lap", (await p).ids.length > 0);
  const q = c.step(66, 1); await new Promise((r) => setTimeout(r, 5));
  c.answer("w", { deal: 3, lap: sent[1].lap, data: Float32Array.of(NaN, 0, 0, 0, 0, 0, 0, 0), enc: "f32" });
  ok("numbers that are not finite break the chain loudly", await q.then(() => false, (x) => x instanceof ChainError));
  c.close();
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
