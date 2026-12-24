// Correctness gate for the wire. Run: node tests/wire.test.mjs
// A silent bug here shows up as garbage text three hops away, so this runs first.

import {
  f32ToF16, f16ToF32, packF16, unpackF16, looksBad,
  encodeFrame, takeSlice, skipMissing, makeReassembler, SLICE_BYTES, HDR,
  chooseEncoding, packWire, packReturn, unpackWire,
} from "../room/wire.js";
import { HIGH_WATER, Lanes } from "../room/lanes.js";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => {
  if (cond) { pass++; console.log("  ok   " + name); }
  else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); }
};

// performance.now exists in Node 23, but be explicit for older runtimes
if (typeof performance === "undefined") globalThis.performance = { now: () => Date.now() };

console.log("\nf16 round trip");
{
  const exact = [0, -0, 1, -1, 0.5, -0.5, 2, 1024, -2048, 65504, -65504];
  let allExact = true;
  for (const v of exact) {
    const r = f16ToF32(f32ToF16(v));
    if (!Object.is(r, v)) { allExact = false; console.log("     " + v + " -> " + r); }
  }
  ok("values representable in f16 survive exactly", allExact);

  // f16 has an 11-bit significand, so relative error is bounded by 2^-11 -- but only
  // for normals. Below 2^-14 (6.1e-5) the format goes subnormal and trades precision
  // for range, which is correct behaviour, not a bug. Assert each regime honestly.
  let worst = 0, worstAt = 0;
  for (let i = 0; i < 50000; i++) {
    const mag = Math.pow(10, Math.random() * 8 - 4);           // 1e-4 .. 1e4
    const v = (Math.random() < 0.5 ? -1 : 1) * mag;
    if (Math.abs(v) > 65504) continue;                          // beyond f16 range
    const r = f16ToF32(f32ToF16(v));
    const rel = Math.abs(r - v) / Math.abs(v);
    if (rel > worst) { worst = rel; worstAt = v; }
  }
  ok("relative error <= 2^-11 for f16 normals", worst <= 4.88e-4,
     "worst " + worst.toExponential(2) + " at " + worstAt.toExponential(3));

  // subnormals: relative error grows, but absolute error must stay under one ulp
  // of the subnormal grid (2^-24), or small activations would drift rather than
  // simply lose resolution.
  let worstAbs = 0;
  for (let i = 0; i < 20000; i++) {
    const v = (Math.random() * 2 - 1) * 6.1e-5;
    worstAbs = Math.max(worstAbs, Math.abs(f16ToF32(f32ToF16(v)) - v));
  }
  ok("subnormal absolute error within one ulp (2^-24)", worstAbs <= Math.pow(2, -24),
     "worst " + worstAbs.toExponential(2));

  ok("subnormals survive", (() => {
    for (const v of [6e-8, 1e-7, 5.96e-8, -6e-8]) {
      const r = f16ToF32(f32ToF16(v));
      if (Math.abs(r - v) / Math.abs(v) > 0.5) return false;
    }
    return true;
  })());

  ok("Infinity and NaN survive", (() => {
    if (f16ToF32(f32ToF16(Infinity)) !== Infinity) return false;
    if (f16ToF32(f32ToF16(-Infinity)) !== -Infinity) return false;
    if (!Number.isNaN(f16ToF32(f32ToF16(NaN)))) return false;
    return true;
  })());

  ok("overflow saturates to Infinity, not garbage", f16ToF32(f32ToF16(1e30)) === Infinity);
  ok("negative zero keeps its sign", Object.is(f16ToF32(f32ToF16(-0)), -0));
}

console.log("\npack / unpack");
{
  const n = 576;                                   // SmolLM2-135M hidden size
  const src = new Float32Array(n);
  for (let i = 0; i < n; i++) src[i] = Math.sin(i * 0.37) * 3.5;
  const back = unpackF16(packF16(src));
  let worst = 0;
  for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(back[i] - src[i]));
  ok("hidden state survives pack/unpack", worst < 2e-3, "worst abs " + worst.toExponential(2));
  ok("packed size is half", packF16(src).byteLength === src.byteLength / 2);
  ok("looksBad passes a clean vector", !looksBad(back));
  const dirty = back.slice(); dirty[300] = NaN;
  ok("looksBad catches an injected NaN", looksBad(dirty));
}

// one frame through a fresh link; the first frame on a link is number 1
const through = (msg, { id = 1, shuffle = false, twice = false } = {}) => {
  const slices = encodeFrame(msg, id), rs = makeReassembler(), got = [];
  rs.next = id;
  const order = shuffle ? slices.slice().reverse() : slices;
  for (const s of twice ? [...order, ...order] : order) got.push(...takeSlice(rs, s));
  return { got, out: got[0] || null, slices };
};
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

console.log("\nframing");
{
  const mk = (n) => packF16(Float32Array.from({ length: n }, (_, i) => (i % 211) * 0.013 - 1.3));
  for (const n of [1, 576, 2048, 5120]) {
    const data = mk(n), { out, slices } = through({ t: "step", pos: 7, data });
    ok(`n=${n} (${data.byteLength} B, ${slices.length} slice${slices.length > 1 ? "s" : ""}) round-trips exactly`, out && same(out.data, data));
  }

  // exactly on the slice boundary is where off-by-ones live
  const per = SLICE_BYTES - HDR, fill = (n) => new Uint16Array(n).fill(0x3c00);
  const edge = through({ t: "step", pos: 0, data: fill(per / 2) });
  ok(`exact slice boundary (${per} B) is one slice`, edge.slices.length === 1 && !!edge.out);
  ok("one value over the boundary becomes two slices", through({ t: "step", pos: 0, data: fill(per / 2 + 1) }).slices.length === 2);

  const big = mk(5120);
  ok("out-of-order slices reassemble", same(through({ t: "step", pos: 0, data: big }, { shuffle: true }).out.data, big));
  const dup = through({ t: "step", pos: 3, data: big }, { twice: true });
  ok("a frame that arrives twice is delivered once", dup.got.length === 1 && same(dup.out.data, big));
  ok("every slice fits the SCTP budget", through({ t: "prompt", pos: 0, n: 8, data: mk(5120 * 8) }).slices.every((x) => x.byteLength <= SLICE_BYTES));

  const all = { t: "verify", pos: 123456, n: 8, deal: 40000, lap: 65535, reset: true, all: true, undo: 5, rewind: 3, mark: 4, data: mk(576) };
  const h = through(all).out;
  ok("every header field survives", ["t", "pos", "n", "deal", "lap", "reset", "all", "undo", "rewind", "mark"].every((k) => h[k] === all[k]), JSON.stringify({ ...h, data: 0 }));
  const plain = through({ t: "ret", pos: 0, data: mk(4) }).out;
  ok("orders that were not given read as not given", plain.undo === null && plain.rewind === null && plain.mark === null && !plain.reset && !plain.all);
  ok("keeping no guess at all is an order, not its absence", through({ t: "step", pos: 0, undo: 0, data: mk(4) }).out.undo === 0);

  const rs = makeReassembler();
  ok("a foreign buffer is rejected, not misparsed", !takeSlice(rs, new ArrayBuffer(64)).length && !takeSlice(rs, new ArrayBuffer(4)).length && !takeSlice(rs, "text").length);
  // slices that contradict each other: a count that does not fit the length, an index out
  // of range, a second description of the same frame
  const good = encodeFrame({ t: "step", pos: 0, data: big }, 1);
  const bad = (f) => { const b = good[0].slice(0); f(new DataView(b)); return b; };
  ok("slices that contradict themselves are dropped", [(d) => d.setUint16(16, 1), (d) => d.setUint16(14, 99), (d) => d.setUint32(20, 12), (d) => d.setUint8(2, 200)].every((f) => !takeSlice(rs, bad(f)).length));
  ok("and do not spoil the real frame", (() => { let out = []; for (const x of good) out.push(...takeSlice(rs, x)); return out.length === 1 && same(out[0].data, big); })());
}

console.log("\norder");
{
  const f = (id, v) => encodeFrame({ t: "step", pos: id, data: Float32Array.of(v) }, id)[0];
  const rs = makeReassembler();
  ok("a frame that overtakes another waits for it", takeSlice(rs, f(2, 2)).length === 0 && takeSlice(rs, f(3, 3)).length === 0);
  ok("and all of them come out in the order they were sent", takeSlice(rs, f(1, 1)).map((x) => x.pos).join() === "1,2,3");
  takeSlice(rs, f(5, 5));
  ok("a frame that is gone for good can be given up on", skipMissing(rs).map((x) => x.pos).join() === "5" && takeSlice(rs, f(4, 4)).length === 0 && takeSlice(rs, f(6, 6)).length === 1);
}

console.log("\nprecision choice");
{
  // f16 rounds, and where it rounds depends on where the model is cut. It is only worth
  // that on a link too slow to carry the real numbers.
  ok("dim 576 (SmolLM2 135M) sends f32 — same slice count", chooseEncoding(576) === "f32");
  ok("dim 1024 (0.8B) sends f32 on any link — same slice count", chooseEncoding(1024) === "f32" && chooseEncoding(1024, 1) === "f32");
  ok("dim 2560 (4B) sends f32 on a home network", chooseEncoding(2560, 100) === "f32");
  ok("dim 2560 sends f16 on a slow link", chooseEncoding(2560, 8) === "f16");
  ok("a wider model needs a faster link for it", chooseEncoding(2560, 25) === "f32" && chooseEncoding(4096, 25) === "f16" && chooseEncoding(4096, 40) === "f32");
  ok("a link nobody has measured is not assumed to be fast", chooseEncoding(2560) === "f16");

  const src = Float32Array.from({ length: 576 }, (_, i) => Math.sin(i * 0.41) * 2.7 + 1e-7 * i);
  const a = through({ t: "step", pos: 5, data: packWire(src, "f32") });
  ok("an f32 frame round-trips BIT-EXACTLY", a.out.enc === "f32" && a.slices.length === 1 && same(unpackWire(a.out.data, a.out.enc), src));
  ok("f32 costs no extra slice at dim 576", through({ t: "step", pos: 0, data: packWire(src, "f16") }).slices.length === 1);
  // a peer that sent f16 and one that sent f32 both decode correctly, with no negotiation
  const b = through({ t: "step", pos: 1, data: packWire(src, "f16") }).out;
  ok("the receiver reads the encoding from the frame, not from configuration", b.enc === "f16" && unpackWire(b.data, b.enc).some((v, i) => v !== src[i]));
}

// A prompt run crosses the wire as one frame of n consecutive hidden states. At 256
// positions of the 4B model that is 2.6 MB, so reassembly is exercised at a size the
// single-token path never reaches.
console.log("\nprompt frames");
{
  const D = 1024, N = 64, run = Float32Array.from({ length: N * D }, (_, i) => Math.cos(i * 0.013) * 3.1 + 1e-6 * (i % 97));
  const a = through({ t: "prompt", pos: 37, n: N, data: packWire(run, "f32") });
  ok("64 positions round-trip bit-exactly, with their count and first position", a.out.n === N && a.out.pos === 37 && a.slices.length > 50 && same(unpackWire(a.out.data, a.out.enc), run));
  ok("the same run reassembles from slices arriving in reverse", same(through({ t: "prompt", pos: 0, n: N, data: run }, { shuffle: true }).out.data, run));
  const h = through({ t: "prompt", pos: 0, n: N, data: packWire(run, "f16") }), back = unpackWire(h.out.data, h.out.enc);
  let worst = 0; for (let i = 0; i < run.length; i++) worst = Math.max(worst, Math.abs(back[i] - run[i]) / Math.max(1e-3, Math.abs(run[i])));
  ok("f16 carries the same positions at half the bytes", worst <= 4.88e-4 && h.slices.length <= Math.ceil(a.slices.length / 2) + 1);
  const r = packReturn(run, N, "f32"), m = through({ t: "ret", pos: 37, n: N, all: true, ...r }), got = unpackWire(m.out.data, m.out.enc, m.out.n);
  let off = 0; for (let i = 0; i < run.length; i++) off = Math.max(off, Math.abs(got[i] - run[i]) / Math.max(1e-3, Math.abs(run[i])));
  ok("a prompt's return is half the size and exact where the next word is decided", got.length === run.length && same(got.subarray((N - 1) * D), run.subarray((N - 1) * D)) && off > 0 && off <= 4.88e-4 && r.data.byteLength < 0.52 * run.byteLength);
  ok("one position alone comes back exact", same(packReturn(run.subarray(0, D), 1, "f32").data, run.subarray(0, D)) && packReturn(run, N, "f16").data instanceof Uint16Array);
  const view = run.subarray(5 * D, 9 * D);
  ok("a subarray view is framed from its own bytes, not its parent buffer's start", same(through({ t: "prompt", pos: 5, n: 4, data: view }).out.data, view));
}

// Two lanes to one device: small frames on both, large ones spread out, and nothing
// visible to the receiver but the frames in order.
console.log("\nlanes");
{
  class Wire extends EventTarget {
    constructor() { super(); this.readyState = "open"; this.bufferedAmount = 0; this.sent = []; this.lossy = () => false; this.peer = null; this.limit = Infinity; }
    send(b) { if (this.readyState !== "open") throw new Error("closed"); if (this.bufferedAmount + b.byteLength > this.limit) throw new Error("full"); this.sent.push(b); this.bufferedAmount += this.hold ? b.byteLength : 0; if (!this.lossy(this.sent.length)) this.peer?.onmessage({ data: b }); }
    flush() { this.bufferedAmount = 0; this.onbufferedamountlow?.(); }
    close() { this.readyState = "closed"; this.dispatchEvent(new Event("close")); }
  }
  const pair = () => {
    const got = [], a = new Lanes({ onFrame() {} }), b = new Lanes({ onFrame: (f) => got.push(f) }), wires = [0, 1].map(() => { const x = new Wire(), y = new Wire(); x.peer = y; a.add(x); b.add(y); return x; });
    return { a, b, wires, got };
  };
  const step = (pos) => ({ t: "step", pos, data: Float32Array.of(pos, 1, 2) });
  {
    const { a, wires, got } = pair();
    for (let i = 0; i < 5; i++) a.send(step(i));
    ok("a small frame goes out on both lanes and arrives once", got.map((f) => f.pos).join() === "0,1,2,3,4" && wires.every((w) => w.sent.length === 5) && a.stats.twice === 5);
  }
  {
    const { a, wires, got } = pair();
    wires[0].lossy = () => true;                                   // everything on this lane is lost
    for (let i = 0; i < 5; i++) a.send(step(i));
    ok("losing one lane's packets costs nothing", got.map((f) => f.pos).join() === "0,1,2,3,4");
  }
  {
    const { a, wires, got } = pair(), big = new Float32Array(200000).fill(1.5);
    wires.forEach((w) => { w.hold = true; });
    a.send({ t: "prompt", pos: 0, n: 1, data: big });
    const deep = Math.max(...wires.map((w) => w.bufferedAmount));
    for (let i = 0; i < 50 && a.queue.length; i++) wires.forEach((w) => w.flush());
    const share = wires.map((w) => w.sent.length);
    ok("a large frame is spread over both lanes, once each slice", Math.abs(share[0] - share[1]) <= share[0] / 4 && got.length === 1 && a.stats.twice === 0, share.join());
    ok("and never piles up inside a channel", deep <= HIGH_WATER && deep > HIGH_WATER / 2, String(deep));
  }
  {
    const { a, wires, got } = pair(), big = new Float32Array(3e6).fill(0.25);      // 12 MB: more than may be queued
    wires.forEach((w) => { w.hold = true; w.limit = 5 << 20; });
    a.send({ t: "prompt", pos: 0, n: 1, data: big }); a.send(step(9));
    const waiting = a.queue.length;
    for (let i = 0; i < 200 && a.queue.length; i++) wires.forEach((w) => w.flush());
    ok("what the channels cannot take waits its turn, in order", waiting > 0 && got.map((f) => f.pos).join() === "0,9", `${waiting} waited`);
  }
  {
    // 100 pieces of 4.5 KB: 3.6 Mbit. The clock is ours.
    let t = 1000; const pace = (feed) => { const L = new Lanes({ onFrame() {}, now: () => t }); feed(L); return L.mbps; };
    const even = pace((L) => { for (let i = 0; i < 100; i++) { t += 0.72; L._pace(4500, t); } });
    ok("the speed of a link is read off what pours in", even > 45 && even < 55, String(even));
    const busy = pace((L) => { L._pace(4500, t); t += 72; for (let i = 0; i < 100; i++) { t += 0.02; L._pace(4500, t); } });
    ok("a page that was busy and then gets everything at once is not fooled", busy < 55, String(busy));
  }
  {
    const { a, b, wires, got } = pair();
    a.send(step(0)); wires[0].close();
    a.send(step(1));
    ok("a closed lane leaves the other carrying everything", got.length === 2 && a.ready);
    wires[1].close();
    ok("with no lane left, sending says so", a.send(step(2)) === false);
    a.close(); b.close();
  }
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
