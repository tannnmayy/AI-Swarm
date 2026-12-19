// The real Room, end to end: a host and its workers, wired together in memory.
//
//   node tests/room-chain.test.mjs
//
// tests/split.test.mjs proves the layer arithmetic splits cleanly and
// tests/recovery.test.mjs proves the recovery algorithm, both against small
// stand-ins. This file runs the actual room/room.js -- deal, load, prompt, decode,
// the turn-closing tokens, recovery and replay -- with real CPU engine slices
// (SmolLM2 135M), over an in-memory mesh that carries every activation through the
// real wire codec (encodeFrame on one side, decodeSlice on the other).
//
// It exists for the prompt path. A turn's prompt now goes round the chain as
// batched laps, and the LM head runs once per prompt instead of once per prompt
// token. Both are only worth having if nothing else moves, so the gate is the same
// one the rest of the project uses: the answer is IDENTICAL -- to a single device,
// to the one-lap-per-token path, and to an uninterrupted run after a device leaves
// in the middle of a batch.

globalThis.location = { protocol: "https:", host: "test.invalid" };

import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const { Room } = await import("../room/room.js");
const { Tokenizer } = await import("../tools/tokenizer.mjs");
const { modelSpec } = await import("../scheduler/plan.js");
const { chooseEncoding, encodeFrame, decodeSlice, makeReassembler } = await import("../room/wire.js");
const { getModel } = await import("../models/registry.mjs");

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DIR = join(ROOT, "models/smollm2-135m");
const manifest = JSON.parse(await readFile(join(DIR, "manifest.json"), "utf8"));
const tok = await Tokenizer.load(join(DIR, "tokenizer.json"));

const MAX_SEQ = 256;
const NEW_TOKENS = 5;
const TURNS = ["Name a colour.", "And a fruit?"];

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => {
  if (cond) { pass++; console.log("  ok   " + name); }
  else { fail++; console.log("  FAIL " + name + (extra ? "\n         " + extra : "")); }
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// ---------------------------------------------------------------- the network
//
// Stands in for signalling + WebRTC. Control messages are JSON-copied; activation
// frames are sliced and reassembled by the real codec. Delivery is asynchronous,
// so the host and its workers interleave on the event loop the way separate
// browsers would.
class Net {
  constructor() { this.meshes = new Map(); this.killWhen = null; }
  add(m) { this.meshes.set(m.id, m); }
  // A device walks out: it stops receiving, and everyone else hears "left".
  leave(id, why = "left the room") {
    const m = this.meshes.get(id);
    if (!m?.alive) return;
    m.alive = false;
    for (const other of this.meshes.values()) if (other.alive) setImmediate(() => other._emit("left", id, why));
  }
  // `killWhen = { id, t, nth }`: device `id` walks out on receiving its nth frame of
  // kind `t`, before processing it -- mid-lap, from the host's point of view.
  intercept(to, f) {
    const k = this.killWhen;
    if (!k || k.id !== to.id || k.t !== f.t) return false;
    k.seen = (k.seen || 0) + 1;
    if (k.seen < k.nth) return false;
    this.killWhen = null;
    this.leave(to.id, "killed by the test");
    return true;
  }
}

class FakeMesh {
  constructor(net, id) {
    this.net = net; this.id = id; this.name = id; this.room = "TEST";
    this.meta = {}; this.alive = true; this._h = new Map(); this.rs = new Map(); this.msgId = 1;
    this.sent = {};                      // frame kind -> how many this device sent
    net.add(this);
  }
  on(evt, fn) { if (!this._h.has(evt)) this._h.set(evt, new Set()); this._h.get(evt).add(fn); return this; }
  _emit(evt, ...a) { for (const fn of this._h.get(evt) || []) fn(...a); }
  roster() {
    return [...this.net.meshes.values()].filter((m) => m !== this && m.alive)
      .map((m) => ({ id: m.id, name: m.name, meta: m.meta, rtt: 5, ready: true }));
  }
  setMeta(meta) { this.meta = meta; }
  send(id, obj) {
    const to = this.net.meshes.get(id);
    if (!this.alive || !to?.alive) return false;
    const copy = JSON.parse(JSON.stringify(obj));
    setImmediate(() => { if (to.alive) to._emit("msg", this.id, copy); });
    return true;
  }
  broadcast(obj) {
    let n = 0;
    for (const m of this.net.meshes.values()) if (m !== this && this.send(m.id, obj)) n++;
    return n;
  }
  sendFrame(id, msg) {
    const to = this.net.meshes.get(id);
    if (!this.alive || !to?.alive) return false;
    this.sent[msg.t] = (this.sent[msg.t] || 0) + 1;
    for (const slice of encodeFrame(msg, this.msgId++)) {
      setImmediate(() => {
        if (!to.alive) return;
        let rs = to.rs.get(this.id);
        if (!rs) to.rs.set(this.id, (rs = makeReassembler()));
        const f = decodeSlice(rs, slice);
        if (f && !this.net.intercept(to, f)) to._emit("frame", this.id, f);
      });
    }
    return true;
  }
  close() { this.net.leave(this.id); }
}

// A real Room on the fake mesh. join() is skipped -- it fetches the model over HTTP
// and measures the device -- and the state it would set is filled in directly.
function device(net, id, { batch = true } = {}) {
  const room = new Room({ code: "TEST", name: id, model: "smollm2-135m", batchPrefill: batch });
  room.mesh = new FakeMesh(net, id);
  room._wire();                          // re-register the room's handlers on the fake mesh
  room.descriptor = { ...getModel("smollm2-135m"), dir: DIR };
  room.spec = modelSpec(manifest, { precision: "f32", maxSeq: MAX_SEQ });
  room.tok = tok;
  room.eosId = tok.special.get("<|im_end|>");
  room.wireEnc = chooseEncoding(room.spec.hidden);
  room.myProfile = { msPerLayer: 5, stable: true };
  room.pledgeBytes = 4 * 2 ** 30;
  room._announce();
  room.errors = [];
  room.on("error", (e) => room.errors.push(String(e)));
  return room;
}

// Run a conversation on a room of `n` devices and report what came out.
//
//   sampling / seed  decode with these settings instead of the model's default
//   stop             { at, by }: when the host emits its `at`-th token of the first
//                    turn, the device `by` ("host" or a worker id) presses stop
async function converse({ n = 1, strategy = "even", batch = true, workerBatch = true, kill = null, countHeads = false,
                          sampling = null, seed = null, stop = null, turns = TURNS, maxTokens = NEW_TOKENS } = {}) {
  const net = new Net();
  const host = device(net, "host", { batch });
  const rooms = { host };
  for (let i = 1; i < n; i++) {
    const w = device(net, "w" + i);
    rooms[w.id] = w;
    if (!workerBatch) {
      // An older build: whatever this device announces (the room re-announces after
      // loading and calibrating), it never claims to read batched frames.
      const set = w.mesh.setMeta.bind(w.mesh);
      w.mesh.setMeta = (meta) => set({ ...meta, batch: undefined });
      w._announce();
    }
  }
  await host.start({ strategy: n === 1 ? "solo" : strategy });
  if (sampling) host.setSampling("custom", sampling);
  if (seed != null) host.setSeed(seed);
  const recovered = [];
  host.on("recovered", (r) => recovered.push(r));
  if (stop) {
    let emitted = 0;
    host.on("token", () => { if (++emitted === stop.at) rooms[stop.by].stop(); });
  }
  const perTurn = [];
  for (const [i, text] of turns.entries()) {
    let heads = 0;
    if (countHeads) {
      const real = host.engine.headFromHidden.bind(host.engine);
      host.engine.headFromHidden = (x) => { heads++; return real(x); };
    }
    if (kill && kill.turn === i) net.killWhen = { ...kill.rule };
    const sentBefore = { ...host.mesh.sent };
    let stats = null;
    host.on("gen-done", (s) => { stats = s; });
    const promptLen = tok.encode(host._turnPrompt(text)).length;
    await host.generate(text, null, { maxTokens });
    const sent = (t) => (host.mesh.sent[t] || 0) - (sentBefore[t] || 0);
    perTurn.push({ heads, stats, promptLen, batchLaps: sent("hidden-b"), singleLaps: sent("hidden") });
  }
  return {
    answers: host.turns.filter((t) => t.role === "assistant").map((t) => t.content),
    history: host.history.slice(),
    batches: host.batches.slice(),
    chain: [host.id, ...host.chain],
    errors: host.errors,
    recovered,
    perTurn,
    rooms,
  };
}

// ---------------------------------------------------------------- reference
console.log("\nreference: one device, batched prompt path");
const ref = await converse({ n: 1, countHeads: true });
console.log(`  -> ${JSON.stringify(ref.answers)}`);
ok("the reference generates real text, not one token repeated",
   ref.answers.every((a) => a.length > 0) && new Set(ref.history.slice(-NEW_TOKENS)).size > 1);
ok("no errors on one device", ref.errors.length === 0, ref.errors.join("; "));
ok("each turn's prompt is recorded as a batched range",
   ref.batches.length === 2 * TURNS.length, JSON.stringify(ref.batches));
ok("the LM head runs once per prompt plus once per generated token, not once per prompt token",
   ref.perTurn.every((t) => t.heads === 1 + t.stats.tokens),
   JSON.stringify(ref.perTurn.map((t) => ({ heads: t.heads, tokens: t.stats.tokens, prompt: t.promptLen }))));
ok("gen-done reports how long the prompt took",
   ref.perTurn.every((t) => t.stats.prefill.tokens === t.promptLen && t.stats.prefill.ms >= 0));

// ---------------------------------------------------------------- batched == one lap per token
console.log("\none lap per token (the old prompt path) gives the same answer");
{
  const old = await converse({ n: 1, batch: false });
  ok("identical answers", same(old.answers, ref.answers), JSON.stringify(old.answers));
  ok("identical token history", same(old.history, ref.history));
  ok("nothing recorded as batched on that path", old.batches.length === 0);
}

// ---------------------------------------------------------------- split == solo
for (const n of [2, 3]) {
  console.log(`\n${n} devices, batched prompts over the wire`);
  const got = await converse({ n, countHeads: true });
  ok("the room really split", got.chain.length === n, JSON.stringify(got.chain));
  ok("identical answers to one device", same(got.answers, ref.answers), JSON.stringify(got.answers));
  ok("identical token history", same(got.history, ref.history));
  ok("same batched ranges as one device", same(got.batches, ref.batches));
  ok("a turn costs one batched lap for the prompt and one for the closing tokens",
     got.perTurn.every((t) => t.batchLaps === Math.ceil(t.promptLen / 64) + 1),
     JSON.stringify(got.perTurn.map((t) => t.batchLaps)));
  ok("and one single lap per generated token",
     got.perTurn.every((t) => t.singleLaps === t.stats.tokens),
     JSON.stringify(got.perTurn.map((t) => [t.singleLaps, t.stats.tokens])));
  ok("the LM head still runs only where logits are read", got.perTurn.every((t) => t.heads === 1 + t.stats.tokens));
  ok("no errors", got.errors.length === 0, got.errors.join("; "));
}

// ---------------------------------------------------------------- recovery
console.log("\nthe middle device leaves in the middle of a batched prompt");
{
  // Armed at the start of turn 2, so the first batched frame w1 sees is turn 2's
  // prompt. By then the history holds batched ranges (turn 1's prompt and closing
  // tokens) and single positions (its answer), and the replay has to reproduce each
  // the way it was originally fed.
  const got = await converse({ n: 3, kill: { turn: 1, rule: { id: "w1", t: "hidden-b", nth: 1 } } });
  ok("the room recovered", got.recovered.length === 1, JSON.stringify(got.recovered));
  ok("over the two devices left", got.chain.length === 2 && !got.chain.includes("w1"), JSON.stringify(got.chain));
  ok("the answers are IDENTICAL to the uninterrupted run", same(got.answers, ref.answers), JSON.stringify(got.answers));
  ok("identical token history", same(got.history, ref.history));
  ok("replay rebuilt the same batched ranges", same(got.batches, ref.batches), JSON.stringify(got.batches));
}

console.log("\nthe last device leaves while a generated token is in flight");
{
  const got = await converse({ n: 3, kill: { turn: 0, rule: { id: "w2", t: "hidden", nth: 3 } } });
  ok("the room recovered", got.recovered.length === 1, JSON.stringify(got.recovered));
  ok("the answers are IDENTICAL to the uninterrupted run", same(got.answers, ref.answers), JSON.stringify(got.answers));
  ok("identical token history", same(got.history, ref.history));
}

// ---------------------------------------------------------------- mixed builds
console.log("\na worker that does not announce batched frames");
{
  const got = await converse({ n: 2, workerBatch: false });
  ok("the host falls back to one lap per token", got.perTurn.every((t) => t.batchLaps === 0),
     JSON.stringify(got.perTurn.map((t) => t.batchLaps)));
  ok("and the answers are still identical", same(got.answers, ref.answers), JSON.stringify(got.answers));
}

// ---------------------------------------------------------------- sampling
//
// With sampling on, every draw is keyed by (seed, position). So for a fixed seed the
// room is exactly as deterministic as it was greedy: a split equals one device, and
// a recovery that replays the conversation draws the same words it would have.
console.log("\nsampled answers with a fixed seed");
{
  const S = { temperature: 0.9, topK: 40, topP: 0.95 };
  const solo = await converse({ n: 1, sampling: S, seed: 1234, turns: TURNS.slice(0, 1) });
  console.log(`  -> ${JSON.stringify(solo.answers)}`);
  const greedyFirst = ref.history.slice(0, solo.history.length);
  ok("sampling actually changes the answer from greedy", !same(solo.history, greedyFirst));
  const split = await converse({ n: 3, sampling: S, seed: 1234, turns: TURNS.slice(0, 1) });
  ok("three devices draw exactly the same tokens as one", same(split.history, solo.history), JSON.stringify(split.answers));
  const healed = await converse({ n: 3, sampling: S, seed: 1234, turns: TURNS.slice(0, 1),
    kill: { turn: 0, rule: { id: "w2", t: "hidden", nth: 3 } } });
  ok("a device leaving mid-answer still yields the identical sampled answer",
     healed.recovered.length === 1 && same(healed.history, solo.history), JSON.stringify(healed.answers));
  let differs = false;
  for (const other of [99, 2026, 7]) {
    const o = await converse({ n: 1, sampling: S, seed: other, turns: TURNS.slice(0, 1) });
    if (!same(o.history, solo.history)) { differs = true; break; }
  }
  ok("another seed gives another answer", differs);
}

// ---------------------------------------------------------------- stop
console.log("\nstopping an answer");
{
  const got = await converse({ n: 2, stop: { at: 3, by: "host" }, maxTokens: 12 });
  const first = got.perTurn[0];
  ok("the host's stop ends the answer after the token it was pressed on",
     first.stats.stopped === "stopped" && first.stats.tokens === 3, JSON.stringify({ stopped: first.stats.stopped, tokens: first.stats.tokens }));
  const close = tok.encode("<|im_end|>\n");
  const end = first.promptLen + first.stats.tokens;
  ok("the turn is still closed in the cache", same(got.history.slice(end, end + close.length), close));
  ok("and the next question is answered normally",
     got.perTurn[1].stats.stopped !== "stopped" && got.perTurn[1].stats.tokens > 0 && got.errors.length === 0,
     JSON.stringify(got.perTurn[1].stats) + " " + got.errors.join("; "));
}
{
  const got = await converse({ n: 2, stop: { at: 2, by: "w1" }, maxTokens: 12, turns: TURNS.slice(0, 1) });
  const s = got.perTurn[0].stats;
  ok("a worker can stop the answer too", s.stopped === "stopped" && s.tokens >= 2 && s.tokens < 12,
     JSON.stringify({ stopped: s.stopped, tokens: s.tokens }));
}

// ---------------------------------------------------------------- thinking
console.log("\nthinking on and off");
{
  const net = new Net();
  const room = device(net, "solo");
  room.descriptor = { ...getModel("qwen3-0.6b") };
  const off = room._turnPrompt("hi", { think: false }), on = room._turnPrompt("hi", { think: true });
  ok("thinking off opens the answer with an empty think block, as Qwen3's template does",
     off.endsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
  ok("thinking on leaves the turn open for the model's own <think>", on.endsWith("<|im_start|>assistant\n"));
  ok("each mode decodes with its own model-card settings",
     room.samplingFor(true).temperature === 0.6 && room.samplingFor(true).topP === 0.95 &&
     room.samplingFor(false).temperature === 0.7 && room.samplingFor(false).topP === 0.8);
  room.setSampling("greedy");
  ok("greedy overrides the model card", room.samplingFor(true).temperature === 0);
  room.descriptor = { ...getModel("smollm2-135m") };
  ok("a model without a think block ignores the switch", room._turnPrompt("hi", { think: false }).endsWith("<|im_start|>assistant\n"));
}
{
  // The asker's choice crosses the room with the question.
  const net = new Net();
  const host = device(net, "host"), w = device(net, "w1");
  await host.start({ strategy: "even" });
  let asked = null;
  const real = host.generate.bind(host);
  host.generate = (text, by, opts) => { asked = { text, by, think: opts?.think }; return real(text, by, { ...opts, maxTokens: 2 }); };
  await w.generate("Name a colour.", null, { think: false });
  for (let i = 0; i < 200 && !asked; i++) await new Promise((r) => setImmediate(r));
  ok("a question from a worker carries its think choice to the host", asked?.think === false && asked?.by === "w1",
     JSON.stringify(asked));
  while (host.busy) await new Promise((r) => setTimeout(r, 20));
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
