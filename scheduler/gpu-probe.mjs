// How fast is this device's GPU at running a model layer? Answered in under a second,
// before a single weight is downloaded.
//
// Placement is decided while people are still joining, so the planner needs a speed for
// a device that holds nothing yet. The CPU probe (scheduler/probe.js) timed a JavaScript
// loop, which is right for the CPU engine and meaningless for a GPU: on a laptop with
// two graphics chips it gave both the same number, and the room picked between a chip
// that writes 60 tokens a second and one that writes 14 by chance.
//
// The obvious shortcut is memory bandwidth: every token reads every weight, so time a
// big copy and divide. It orders devices well and sizes them badly. Timed on two real
// chips, a layer is not one long read but eight to twelve short programs run in strict
// order, and on small models most of a layer's time is everything except the reading.
//
// So this runs a few layers' worth of the engine's own programs, in the engine's order,
// each waiting for the one before, over made-up weights. Two sizes of layer give a fixed
// part and a per-weight part, which between them price any model in the registry:
//
//   ms per layer = fixed + per million weights * weights + state update
//
// Using the real programs matters. An earlier version ran a plain matrix-vector program
// of its own and was 5% off on an NVIDIA chip and 44% off on an integrated Radeon, whose
// compiler makes the fused feed-forward program half as fast per weight as the others.
// It also costs nothing twice: the browser keeps what it compiled here for the load that
// follows. What is left out is the rest of the engine, whose hundred-odd programs take
// seconds to compile and are not needed to know how fast the chip is.

import { WGSL } from "../engine/upstream/wgsl/base.js";
import { coopWGSL, probeUnpack } from "../engine/upstream/wgsl/coop.js";
import { WGSL2 } from "../engine/upstream/wgsl/qwen35.js";
import { moduleSet } from "../engine/upstream/wgsl/prune.js";
import { isPhone } from "../engine/device.mjs";

const MB = 2 ** 20;

// The two layers, shaped like a Gated DeltaNet layer of Qwen3.5 0.8B and of 4B.
//   dim    width of the hidden state         mix  rows of the first projection
//   inner  width the recurrence works at     ffn  width of the feed-forward block
//   heads  recurrent heads: 128 x 128 numbers of state each, read and rewritten per token
const SMALL = { dim: 1024, mix: 8192, inner: 2048, ffn: 3584, heads: 16 };
const LARGE = { dim: 2560, mix: 12288, inner: 4096, ffn: 9216, heads: 32 };
const weightsOf = (l) => l.mix * l.dim + l.dim * l.inner + 3 * l.ffn * l.dim;

// A layer reads fresh weights every time, so these walk through a ring of them larger
// than any cache it might otherwise sit in (desktop chips have up to 128 MB).
const RING = { computer: 160 * MB, phone: 48 * MB };

// How the engine shapes its matrix programs in a room (engine/upstream/preset.js): the
// same text compiles to the same program, which is what lets the browser reuse it.
const THREADS = 256, ROWS = 4, BATCH_COLS = 16, BATCH_ROWS = 1;

// The programs, with the kind of each binding: r read, w written, u a small constant.
const PROGRAMS = {
  rmsnorm: "rrwu", matvec_q4_coop: "rrrwu", matvec_q4_coop_acc: "rrrwu", matvec_q8_coop: "rrrwu",
  matvec_q4_gu: "rrrrrwu", dn_delta_gn: "rrrwrrwu",
};

// `glue` stands in for the short programs between the projections (the convolution and
// its gates): a few thousand numbers in, as many out.
//
// `noise` fills the weights. Graphics drivers may keep blank memory compressed, which would
// make it quicker to read than any real model, so the probe does not leave it blank.
const OWN = /* wgsl */ `
@group(1) @binding(0) var<storage, read> a: array<f32>;
@group(1) @binding(1) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(64)
fn glue(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < arrayLength(&b)) { b[g.x] = a[g.x % arrayLength(&a)] * 0.999 + 0.001; }
}

@group(1) @binding(0) var<storage, read_write> w: array<vec4<u32>>;
@compute @workgroup_size(256)
fn noise(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= arrayLength(&w)) { return; }
  var h = vec4<u32>(g.x * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
  h = (h ^ (h >> vec4<u32>(16u))) * 0x7feb352du;
  h = (h ^ (h >> vec4<u32>(15u))) * 0x846ca68bu;
  w[g.x] = h ^ (h >> vec4<u32>(16u));
}`;

// ---------------------------------------------------------------- measuring

const clock = () => performance.now();
const middle = (a) => { const s = a.slice().sort((x, y) => x - y), h = s.length >> 1; return s.length & 1 ? s[h] : (s[h - 1] + s[h]) / 2; };
const isHidden = () => typeof document !== "undefined" && document.visibilityState === "hidden";

// Measure a GPU.
//
//   source  a GPUAdapter (a device is made for the probe and destroyed after), a GPUDevice
//           (only the probe's own buffers are made and freed), or null to ask the browser
//           for its high-performance adapter
//   info    the adapter's info, recorded so the result can be remembered per chip
//
// Returns null when there is no WebGPU or the GPU will not run it, never throws. Fields:
//   small, large  { ms, weights, stateMs } of the two layers
//   stateMs       { 16: ms, 32: ms } for a state update on its own
//   gbps          effective GB/s reading 8-bit weights: what the output head runs at
//   stageMs       the cost of a stage besides its layers: submit, wait, read back
//   hidden        measured in a background tab, where the numbers mean little: ask again
//   ms            how long the probe took
export async function probeGpu(source = null, info = null, { budgetMs = 1000 } = {}) {
  const t0 = clock();
  let device = null, own = false;
  const made = [];
  try {
    if (!source) {
      if (typeof navigator === "undefined" || !navigator.gpu) return null;
      source = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!source) return null;
    }
    if (typeof source.requestDevice === "function") {
      info = info || source.info || null;
      device = await source.requestDevice();
      own = true;
    } else device = source;

    let broken = false;
    device.pushErrorScope("validation");
    device.pushErrorScope("out-of-memory");
    const result = await measure(device, made, budgetMs, () => clock() - t0);
    for (let i = 0; i < 2; i++) if (await device.popErrorScope()) broken = true;
    if (broken || !result) return null;
    return {
      ...result,
      hidden: isHidden(),
      gpu: info ? [info.vendor, info.architecture].filter(Boolean).join(" ") || null : null,
      ms: Math.round(clock() - t0),
    };
  } catch {
    return null;                                    // no device, a lost device, a program it will not compile
  } finally {
    for (const b of made) { try { b.destroy(); } catch { /* the device went first */ } }
    if (own) { try { device?.destroy(); } catch { /* already gone */ } }
  }
}

async function compile(device) {
  const C = GPUShaderStage.COMPUTE, TYPE = { r: "read-only-storage", w: "storage", u: "uniform" };
  const layoutOf = (kinds) => device.createBindGroupLayout({
    entries: [...kinds].map((k, binding) => ({ binding, visibility: C, buffer: { type: TYPE[k] } })),
  });
  const shared = layoutOf("uu");
  const engine = moduleSet(device, WGSL + coopWGSL(THREADS, ROWS, 64, BATCH_COLS, BATCH_ROWS, await probeUnpack(device), true, true) + WGSL2);
  const make = async (name, kinds, module) => {
    const layout = layoutOf(kinds);
    const pipe = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [shared, layout] }), compute: { module, entryPoint: name },
    });
    return [name, { pipe, layout }];
  };
  const own = device.createShaderModule({ code: OWN });
  const programs = Object.fromEntries(await Promise.all([
    ...Object.entries(PROGRAMS).map(([name, kinds]) => make(name, kinds, engine(name))),
    make("glue", "rw", own), make("noise", "w", own),
  ]));
  return { programs, shared };
}

async function measure(device, made, budgetMs, spent) {
  const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const buffer = (size, usage = STORAGE) => { const b = device.createBuffer({ size, usage }); made.push(b); return b; };
  const constant = (data) => { const b = buffer(data.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST); device.queue.writeBuffer(b, 0, data); return b; };
  const { programs, shared } = await compile(device);
  const group = (layout, bufs) => device.createBindGroup({
    layout, entries: bufs.map((b, binding) => ({ binding, resource: b.buffer ? b : { buffer: b } })),
  });
  const op = (name, bufs, groups) => ({ pipe: programs[name].pipe, group: group(programs[name].layout, bufs), groups });

  const cfg = new ArrayBuffer(48);
  new Float32Array(cfg)[8] = 1e-6;                                  // the norms' epsilon; nothing else is read
  const common = group(shared, [constant(new Uint8Array(cfg)), constant(new Uint32Array(4))]);

  const ring = Math.min(isPhone() ? RING.phone : RING.computer, device.limits.maxStorageBufferBindingSize);
  const weights = buffer(ring), scales = buffer(ring / 8);       // scales stay zero: finite whatever the weights are
  const back = buffer(256, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  // 256 threads x 16 bytes a group, in as many launches as the 65,535-group limit asks for
  for (let from = 0, most = 65535 * 4096 - (65535 * 4096) % 256; from < ring; from += most) {
    const enc = device.createCommandEncoder(), p = enc.beginComputePass(), size = Math.min(most, ring - from);
    const fill = op("noise", [{ buffer: weights, offset: from, size }], Math.ceil(size / 4096));
    p.setPipeline(fill.pipe); p.setBindGroup(0, common); p.setBindGroup(1, fill.group); p.dispatchWorkgroups(fill.groups); p.end();
    device.queue.submit([enc.finish()]);
  }

  // A matrix at the next place in the ring: [weights, scales], both on 256-byte boundaries.
  let at = 0;
  const matrix = (rows, cols, bits) => {
    const bytes = rows * cols * bits / 8, sc = rows * cols / 16;
    if (at + bytes > ring) at = 0;
    const out = [{ buffer: weights, offset: at, size: bytes }, { buffer: scales, offset: Math.floor(at / 8 / 256) * 256, size: sc }];
    at = Math.ceil((at + bytes) / 2048) * 2048;
    return out;
  };
  const shape = (rows, cols) => constant(new Uint32Array([rows, cols, 0, 0]));

  // The programs of `n` layers in a row, as a list of passes. Each reads what the one
  // before wrote, so nothing can overlap that would not in the real thing.
  const layers = (l, n) => {
    const x = buffer(l.dim * 4), xn = buffer(l.dim * 4), ones = buffer(l.dim * 4), dim = constant(new Uint32Array([l.dim, 0, 0, 0]));
    const mixed = buffer(l.mix * 4), conv = buffer(l.mix * 4), ff = buffer(l.ffn * 4), o = buffer(l.heads * 128 * 4);
    const state = buffer(l.heads * 128 * 128 * 4), gates = buffer(64 * 4), decay = buffer(64 * 4);
    const dn = new ArrayBuffer(48);
    new Uint32Array(dn).set([l.mix - l.inner, 128, 16, l.heads, 2048, 64, 256, l.inner]);
    const norm = op("rmsnorm", [x, ones, xn, dim], 1);
    const update = op("dn_delta_gn", [conv, gates, decay, state, mixed, ones, o, constant(new Uint8Array(dn))], l.heads);
    const between = [op("glue", [mixed, conv], l.mix / 64), op("glue", [conv, gates], 1), update];
    const s1 = shape(l.mix, l.dim), s2 = shape(l.dim, l.inner), s3 = shape(l.ffn, l.dim), s4 = shape(l.dim, l.ffn);
    const passes = [];
    for (let i = 0; i < n; i++) {
      passes.push([norm, op("matvec_q4_coop", [...matrix(l.mix, l.dim, 4), xn, mixed, s1], l.mix / ROWS), ...between,
        op("matvec_q4_coop_acc", [...matrix(l.dim, l.inner, 4), o, x, s2], l.dim / ROWS)]);
      passes.push([norm, op("matvec_q4_gu", [...matrix(l.ffn, l.dim, 4), ...matrix(l.ffn, l.dim, 4), xn, ff, s3], l.ffn / ROWS),
        op("matvec_q4_coop_acc", [...matrix(l.dim, l.ffn, 4), ff, x, s4], l.dim / ROWS)]);
    }
    return { passes, update };
  };

  // Submit and wait for a small readback, as a stage of the room does.
  const result = buffer(256);
  const time = async (passes) => {
    const t = clock();
    const enc = device.createCommandEncoder();
    for (const ops of passes) {
      const p = enc.beginComputePass();
      for (const { pipe, group: g, groups } of ops) { p.setPipeline(pipe); p.setBindGroup(0, common); p.setBindGroup(1, g); p.dispatchWorkgroups(groups); }
      p.end();
    }
    enc.copyBufferToBuffer(result, 0, back, 0, 256);
    device.queue.submit([enc.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    back.unmap();
    return clock() - t;
  };

  // A first idea of the speed, from enough layers to be seen at all: a browser may take
  // three milliseconds to notice that the GPU is done, and whatever is shorter than that
  // reads as nothing.
  let rough = 0;
  for (let n = 2; n <= 64 && !rough; n *= 4) {
    const { passes } = layers(SMALL, n);
    await time(passes);
    const ms = await time(passes);
    if (ms > 12 || n >= 32) rough = Math.max(0.04, ms / n);
  }
  if (rough > 60) {                                                 // a software renderer: no need to prove it
    const per = rough / weightsOf(SMALL);
    return { small: { ms: rough, weights: weightsOf(SMALL), stateMs: 0 }, large: { ms: per * weightsOf(LARGE), weights: weightsOf(LARGE), stateMs: 0 },
      stateMs: { [SMALL.heads]: 0, [LARGE.heads]: 0 }, gbps: 1.0625 / per / 1e6, stageMs: 0 };
  }

  // Everything is priced as extra work on top of a run that is already long enough to be
  // seen, never as a difference between two short ones.
  const count = (ms, each, most) => Math.max(1, Math.min(most, Math.round(ms / each)));
  const ratio = weightsOf(LARGE) / weightsOf(SMALL);
  const nBase = count(9, rough, 64), nSmall = count(22, rough, 96), nLarge = count(26, rough * ratio * 0.55, 32);
  const nHead = count(16, rough * 16384 * 2048 / weightsOf(SMALL), 24), nState = 48;
  const base = layers(SMALL, nBase).passes, small = layers(SMALL, nSmall), large = layers(LARGE, nLarge);
  const hx = buffer(2048 * 4), hy = buffer(16384 * 4), hs = shape(16384, 2048);
  const head = Array.from({ length: nHead }, () => op("matvec_q8_coop", [...matrix(16384, 2048, 8), hx, hy, hs], 16384 / ROWS));
  const extras = {
    small: small.passes, large: large.passes, head: [head],
    [SMALL.heads]: [Array(nState).fill(small.update)], [LARGE.heads]: [Array(nState).fill(large.update)],
  };

  // An idle laptop GPU takes a few hundred milliseconds of steady work to reach its
  // working clock, and a cold number is wrong by severalfold: keep it busy until it stops
  // getting faster.
  for (let t = clock(), last = Infinity, still = 0; clock() - t < 400 && still < 3;) {
    const ms = await time([...base, ...large.passes]);
    still = clock() - t > 60 && ms > last * 0.94 ? still + 1 : 0;
    last = Math.min(last, ms);
  }

  // Rounds, each timing everything once, so a chip that heats up or an app that wakes up
  // in the middle touches every number and no single one.
  const seen = { base: [], ...Object.fromEntries(Object.keys(extras).map((k) => [k, []])) };
  for (let round = 0; round < 6 && (round < 3 || spent() < budgetMs); round++) {
    const b0 = await time(base);
    seen.base.push(b0);
    for (const [k, work] of Object.entries(extras)) seen[k].push(await time([...base, ...work]) - b0);
  }
  const smallMs = Math.max(0.004, middle(seen.small) / nSmall), largeMs = Math.max(0.004, middle(seen.large) / nLarge);
  const updates = Object.fromEntries([SMALL, LARGE].map((l) => [l.heads, Math.max(0, middle(seen[l.heads]) / nState)]));

  return {
    small: { ms: smallMs, weights: weightsOf(SMALL), stateMs: Math.min(updates[SMALL.heads], smallMs * 0.8) },
    large: { ms: largeMs, weights: weightsOf(LARGE), stateMs: Math.min(updates[LARGE.heads], largeMs * 0.8) },
    stateMs: updates,
    gbps: 16384 * 2048 * 34 / 32 / Math.max(0.001, middle(seen.head) / nHead) / 1e6,
    stageMs: Math.max(0, middle(seen.base) - nBase * smallMs),
  };
}

// ---------------------------------------------------------------- using it

// The timed layers are all 4-bit projections. A real one stores some of them in 8 bits and
// one layer in four reads K and V back, which adds to the part that grows with the model;
// and it overlaps a little of what the timed layers do strictly in turn. Both factors come
// from fitting the engine's own times on an RTX 3060 and an integrated Radeon together.
const PER_WEIGHT = 1.25, FIXED = 0.9;

// What one average layer of a model costs on a probed GPU, in ms: the number the planner
// takes. The two timed layers fix a line through "weights read per layer"; the state
// update is priced apart, because two models can read the same weights and differ there.
export function msPerLayer(probe, spec) {
  if (!probe) return null;
  const { small, large } = probe;
  const a = small.ms - small.stateMs, b = large.ms - large.stateMs;
  const slope = Math.max(0, (b - a) / (large.weights - small.weights));
  // A chip can measure the large layer cheaper than the line through zero allows; the
  // fixed part is never negative.
  const fixed = Math.max(0, a - slope * small.weights);
  const weights = spec.weightsRead ?? spec.layerMACs;
  return Math.max(0.003, FIXED * fixed + PER_WEIGHT * slope * weights + stateCost(probe, spec));
}

// The state update for this model's head count, averaged over its layers (attention
// layers have none). Cost between the two measured counts follows the bytes; past the
// larger one it is memory-bound and grows in proportion.
function stateCost(probe, spec) {
  const heads = spec.stateHeads || 0;
  if (!heads) return 0;
  const lo = probe.stateMs[SMALL.heads], hi = probe.stateMs[LARGE.heads];
  const each = heads <= SMALL.heads ? lo * heads / SMALL.heads
    : heads <= LARGE.heads ? lo + (hi - lo) * (heads - SMALL.heads) / (LARGE.heads - SMALL.heads)
      : hi * heads / LARGE.heads;
  return each * (spec.recurrentShare ?? 1);
}

// Everything the planner wants to know about a probed device, for this model.
export function speedFromProbe(probe, spec) {
  if (!probe) return null;
  return { msPerLayer: msPerLayer(probe, spec), gbps: probe.gbps, stageMs: probe.stageMs, source: "probe", hidden: probe.hidden };
}
