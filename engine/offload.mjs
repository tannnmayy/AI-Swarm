// Running a mixture-of-experts model on a graphics card that cannot hold it.
//
// Nearly all of such a model is experts: 18 of the 21 GB of Qwen3.6 35B. A token uses 8
// of the 256 in each layer, and the ones it uses are mostly ones used a moment ago. So
// the rest of the model stays on the card, a cache of recently used experts stays with
// it, and the others wait in this computer's memory or on its disk until a token picks
// them. The answer is the same to the last bit; only the waiting differs.
//
// This file decides how to divide one device's share (offloadPlan) and builds the store
// the engine reads experts through (makeExperts), in a page or in Node. The store itself
// is the vendored ExpertStore; the engine stops at each such layer, asks it for the
// experts the token chose, and goes on.
//
//   const plan = offloadPlan({ manifest, range: [0, 12], ctx, hasHead, budgetBytes, ramBytes, disk: true });
//   if (plan.fits && plan.offload) experts = await makeExperts(device, plan, { header, url });
//   ... createEngine(descriptor, { ..., device, experts, draft: false })

import { ExpertStore } from "./upstream/expert_store.js";
import { expertDisk } from "./upstream/expert_disk.js";

const GB = 2 ** 30, MB = 2 ** 20;

// ---------------------------------------------------------------- sizes

// Bytes a tensor takes on the card: Q4_0 as in the file, every other quantised type as
// Q8, plain numbers as 32-bit floats.
const onCard = ([type, shape]) => {
  const n = shape.reduce((a, b) => a * b, 1);
  return shape.length > 1 && type !== 0 && type !== 1 && type !== 30 ? n * (type === 2 ? 18 : 34) / 32 : n * 4;
};
const EXPERT = /^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$/;

// One layer's experts: how many, and the bytes of one of them on the card.
export function layerExperts(manifest, i) {
  const parts = ["gate", "up", "down"].map((p) => manifest.tensors[`blk.${i}.ffn_${p}_exps.weight`]);
  if (parts.some((t) => !t)) return null;
  const count = parts[0][1][0], bytes = parts.reduce((s, t) => s + onCard(t), 0);
  return { count, each: bytes / count, bytes, fileBytes: parts.reduce((s, t) => s + t[3], 0) };
}

// Everything but the experts that a share needs on the card. The working buffers are
// measured, not derived: 0.57 GB for the 35B natively on Direct3D, which rounds every
// buffer up more than other systems do.
export function fixedBytes(manifest, { range: [lo, hi], ctx, kv = "f16", hasHead = false, draft = false }) {
  const M = (k) => manifest.meta["qwen35." + k], hidden = M("embedding_length"), every = M("full_attention_interval") || 4;
  const kvRow = 2 * M("attention.head_count_kv") * M("attention.key_length") * (kv === "q8" ? 1.125 : 2);
  const heads = M("ssm.time_step_rank"), size = M("ssm.state_size"), conv = 2 * size * M("ssm.group_count") + M("ssm.inner_size");
  const recurrent = heads * size * size * 4 + 3 * conv * 4;
  let weights = 0, state = 0;
  for (const [name, t] of Object.entries(manifest.tensors)) {
    const m = /^blk\.(\d+)\./.exec(name), i = m ? +m[1] : -1;
    if (i >= lo && i < hi && !EXPERT.test(name)) weights += onCard(t);
    if (draft && hasHead && i === M("block_count") - 1) weights += onCard(t);
  }
  for (let i = lo; i < hi; i++) state += (i + 1) % every === 0 ? kvRow * ctx : recurrent;
  const head = hasHead ? onCard(manifest.tensors["output.weight"] || manifest.tensors["token_embd.weight"]) : 0;
  return { weights, state, head, work: hidden * 300 * 1024, total: weights + state + head + hidden * 300 * 1024 };
}

// ---------------------------------------------------------------- how often a cache is right

// The share of a token's experts found in a cache holding this share of a layer's
// experts. The first three points are this project's own runs of the 35B (19, 30 and 38
// of 256 kept); the rest of the curve is Pooled's traces of the 122B (docs/research
// there), which agree with ours where they overlap to within a few points.
const HITS = [[0, 0], [0.074, 0.58], [0.117, 0.67], [0.148, 0.74], [0.25, 0.85], [0.5, 0.94], [1, 1]];
export function hitRate(share) {
  if (share >= 1) return 1;
  for (let i = 1; i < HITS.length; i++) {
    const [x1, y1] = HITS[i], [x0, y0] = HITS[i - 1];
    if (share <= x1) return y0 + (y1 - y0) * Math.max(0, share - x0) / (x1 - x0);
  }
  return 1;
}

// What things cost, measured on an RTX 3060 Laptop with its experts on an NVMe drive
// (Qwen3.6 35B, native): a layer that stays on the card, the stop at one that does not,
// and moving an expert. Only their proportions matter to the decision, and those hold
// across the machines this was written for.
export const RATES = Object.freeze({ layerMs: 0.52, stopMs: 0.2, ramGBps: 4.9, diskGBps: 0.85 });

// ---------------------------------------------------------------- the plan

const MIN_SLOTS = 16;                    // under this, one token's experts push out the last one's

// How to run layers [lo, hi) in budgetBytes of graphics memory.
//   ramBytes  memory of the computer itself that may hold experts (0: none). Not for a
//             chip that shares the computer's memory: it would pay for the same bytes twice.
//   disk      experts may be read from this device's disk
// -> { fits: true, offload: false }                          everything stays on the card
//    { fits: true, offload: true, layers, source, vramBytes, slots, ramBytes, estimate, ... }
//    { fits: false, shortBytes, why }
export function offloadPlan({ manifest, range, ctx, kv = "f16", hasHead = false, draft = false, budgetBytes, ramBytes = 0, disk = false, rates = {}, minSlots = MIN_SLOTS }) {
  const [lo, hi] = range, n = hi - lo, R = { ...RATES, ...rates }, K = manifest.meta["qwen35.expert_used_count"] || 0;
  const fixed = fixedBytes(manifest, { range, ctx, kv, hasHead, draft }), ex = [];
  for (let i = lo; i < hi; i++) ex.push(layerExperts(manifest, i));
  if (!K || ex.some((e) => !e)) {
    const short = fixed.total - budgetBytes;
    return short > 0 ? { fits: false, shortBytes: short, why: "this model has no experts that could be kept elsewhere" } : { fits: true, offload: false, fixedBytes: fixed.total };
  }
  const all = ex.reduce((s, e) => s + e.bytes, 0);
  if (fixed.total + all <= budgetBytes) return { fits: true, offload: false, fixedBytes: fixed.total + all, estimate: { msPerToken: n * R.layerMs } };

  let best = null, lack = Infinity;
  // Trying every number of layers to send away: fewer means fewer stops, but each layer
  // that stays takes the room of hundreds of cached experts from the others.
  for (let m = 1; m <= n; m++) {
    const out = ex.slice(n - m), stay = ex.slice(0, n - m).reduce((s, e) => s + e.bytes, 0);
    const each = out.reduce((s, e) => s + e.each, 0), moved = out.reduce((s, e) => s + e.bytes, 0);
    // Prompts are read many tokens at a time and touch most of a layer's experts at once:
    // the largest layer's whole set needs room besides the cache.
    const region = Math.max(...out.map((e) => e.bytes)), count = out[0].count;
    const free = budgetBytes - fixed.total - stay, slots = Math.min(count, Math.floor((free - region) / each));
    if (slots < Math.min(minSlots, count)) { lack = Math.min(lack, region + minSlots * each - free); continue; }
    const inRam = ramBytes >= moved * 1.01;
    if (!inRam && !disk) { lack = Math.min(lack, moved * 1.01 - ramBytes); continue; }
    const mean = moved / (m * count);                                      // one expert, on average
    const near = hitRate(slots / count);
    const ramSlots = inRam ? count : Math.floor(ramBytes / each), either = inRam ? 1 : Math.max(near, hitRate(Math.min(1, (slots + ramSlots) / count)));
    const fromRam = K * (either - near), fromDisk = K * (1 - either);
    const ms = n * R.layerMs + m * (R.stopMs + (fromRam + fromDisk) * mean / R.ramGBps / 1e6 + fromDisk * mean / R.diskGBps / 1e6);
    if (!best || ms < best.estimate.msPerToken) {
      best = {
        fits: true, offload: true,
        layers: Array.from({ length: m }, (_, i) => hi - m + i),
        source: inRam ? "ram" : "disk",
        slots, regionBytes: region, vramBytes: free, fixedBytes: fixed.total + stay,
        ramBytes: inRam ? Math.ceil(moved * 1.01) : Math.min(ramBytes, moved),
        expertBytes: moved, diskBytes: inRam ? 0 : moved,
        estimate: { msPerToken: ms, onCard: near, inRam: either - near, diskBytesPerToken: m * fromDisk * mean },
      };
    }
  }
  if (best) return best;
  return { fits: false, shortBytes: Math.max(0, Math.ceil(lack)), why: disk ? "too little graphics memory even with the experts on disk" : "too little graphics memory, and too little memory of its own to keep the experts in" };
}

// One line a person can read.
export function describeOffload(plan) {
  if (!plan?.fits) return plan?.why || "";
  if (!plan.offload) return "all of it on the graphics card";
  const gb = (b) => `${(b / GB).toFixed(1)} GB`;
  return `${gb(plan.fixedBytes + plan.vramBytes)} on the graphics card, ${gb(plan.expertBytes)} of experts ${plan.source === "ram" ? "in this computer's memory" : `on disk${plan.ramBytes > 100 * MB ? ` (${gb(plan.ramBytes)} of them kept in memory)` : ""}`}`;
}

// ---------------------------------------------------------------- the store

// Upload buffers that are used again instead of made anew for every expert read from
// disk. In a page each fresh one is a trip through the browser's own copying machinery.
class UploadRing {
  constructor(device, slotBytes, slots) {
    this.slotBytes = Math.ceil(slotBytes / 256) * 256;
    this.slots = Array.from({ length: slots }, () => ({ buf: device.createBuffer({ size: this.slotBytes, usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true }), state: "free" }));
    this.stats = { puts: 0, full: 0, bytes: 0 };
  }
  get bytes() { return this.slots.length * this.slotBytes; }
  // An expert's six arrays into one free buffer, or null when none is free: the store
  // then writes them the ordinary way, which is only slower.
  put(arrays) {
    const s = this.slots.find((x) => x.state === "free");
    if (!s) { this.stats.full++; return null; }
    const view = new Uint8Array(s.buf.getMappedRange()), offs = [];
    let at = 0;
    for (const a of arrays) { view.set(a, at); offs.push(at); at += a.byteLength; }
    s.state = "filled"; this.stats.puts++; this.stats.bytes += at;
    return { buf: s.buf, offs };
  }
  seal() { for (const s of this.slots) if (s.state === "filled") { s.buf.unmap(); s.state = "sealed"; } }
  // Called once everything that copies from sealed buffers has been handed to the GPU.
  recycle() {
    for (const s of this.slots) if (s.state === "sealed") {
      s.state = "mapping";
      s.ready = s.buf.mapAsync(GPUMapMode.WRITE).then(() => { if (s.state === "mapping") s.state = "free"; }, () => { s.state = "lost"; });
    }
  }
  async waitFree() {
    while (!this.slots.some((s) => s.state === "free")) {
      const m = this.slots.filter((s) => s.state === "mapping");
      if (!m.length) return false;
      await Promise.race(m.map((s) => s.ready));
    }
    return true;
  }
  destroy() { for (const s of this.slots) { s.state = "lost"; s.buf.destroy(); } this.slots = []; }
}

// A graphics card with nothing to do for a few milliseconds drops into a low-power state
// and takes several to come back. Reading experts from disk makes exactly such a gap at
// every layer: on the RTX 3060 the layer after it took 4.6 ms instead of 1.5. So while a
// read is pending the card is kept turning over with a task of under half a millisecond,
// one at a time. It never delays real work by more than the one in progress.
class Awake {
  constructor(device) { this.device = device; this.pending = 0; this.running = false; this.on = true; this.turns = 0; }
  async _prepare() {
    const dev = this.device, buffer = dev.createBuffer({ size: 65536, usage: GPUBufferUsage.STORAGE });
    const module = dev.createShaderModule({ code: `@group(0) @binding(0) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u) { var x = b[g.x]; for (var i = 0u; i < 100000u; i++) { x = x * 1.0001 + 0.5; } b[g.x] = x; }` });
    const pipe = await dev.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
    this.job = { pipe, bind: dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer } }] }) };
  }
  async _turn() {
    if (this.running) return;
    this.running = true;
    try {
      if (!this.job) await this._prepare();
      while (this.pending > 0 && this.on) {
        const enc = this.device.createCommandEncoder(), p = enc.beginComputePass();
        p.setPipeline(this.job.pipe); p.setBindGroup(0, this.job.bind); p.dispatchWorkgroups(64); p.end();
        this.device.queue.submit([enc.finish()]);
        this.turns++;
        await this.device.queue.onSubmittedWorkDone();
      }
    } catch { this.on = false; }                              // a lost device: the engine reports it
    this.running = false;
  }
  // The same reader, with the card kept awake while any of its reads is under way.
  wrap(reader) {
    return {
      awake: this,
      get stats() { return reader.stats; },
      ...(reader.expertBytes ? { expertBytes: (l) => reader.expertBytes(l) } : {}),
      readPart: async (info, e) => {
        this.pending++; this._turn();
        try { return await reader.readPart(info, e); } finally { this.pending--; }
      },
      close: () => { this.on = false; return reader.close?.(); },
    };
  }
}

const inNode = () => typeof process !== "undefined" && !!process.versions?.node;

// Byte ranges of the published file, for a page copying experts to its disk. They go
// past the weight cache on purpose: that would keep a second copy of the largest part
// of the model.
export function rangeReader(url, { fetchImpl = (...a) => fetch(...a), tries = 6 } = {}) {
  let direct = null;
  return async (_shard, off, len, { signal } = {}) => {
    for (let t = 0; ; t++) {
      try {
        const res = await fetchImpl(direct || url, { headers: { Range: `bytes=${off}-${off + len - 1}` }, cache: "no-store", signal });
        if (res.status === 401 || res.status === 403 || res.status === 410) { if (!direct) throw Object.assign(new Error(`HTTP ${res.status}`), { fatal: true }); direct = null; continue; }
        if (res.status !== 206) throw Object.assign(new Error(res.ok ? "the server ignored the byte range" : `HTTP ${res.status}`), { fatal: res.ok || res.status === 404 });
        if (res.redirected && res.url) direct = res.url;
        const b = new Uint8Array(await res.arrayBuffer());
        if (b.length !== len) throw new Error(`${b.length} of ${len} bytes arrived`);
        return b;
      } catch (e) {
        if (signal?.aborted) throw signal.reason ?? e;
        if (e.fatal || t >= tries) throw new Error(`could not download the model's experts: ${e.message}`);
        direct = null;
        await new Promise((r) => setTimeout(r, Math.min(8000, 400 * 2 ** t)));
      }
    }
  };
}

// The store for a plan that offloads, ready to be filled by the loader.
//   header   { meta, tensors } as engine/manifest.mjs toHeader returns
//   url      where to read the experts from when this device has to copy them first (a page)
//   reader / readAt   the caller's own way of reading: reader has readPart(info, e); readAt(shard, offset, length)
//   awake    keep the graphics card from dozing off during reads (default on)
//   onProgress(doneBytes, totalBytes)   the copy to disk
// The returned store has one method more than the vendored one: loaderView(), see below.
export async function makeExperts(device, plan, { header, url = null, reader = null, readAt = null, onProgress = null, signal = null, ring = null, workers = 4, awake = true } = {}) {
  if (!plan?.offload) return null;
  const layers = plan.layers;
  let disk = null;
  if (plan.source === "disk") {
    let r = reader;
    if (!r && readAt) r = expertDisk({ readAt });
    if (!r) {
      if (!url) throw new Error("these experts are to be read from disk, but there is no reader and no address to copy them from");
      r = await tabDisk(header, layers, { url, onProgress, signal, workers });
    }
    const slotBytes = Math.max(...layers.map((i) => ["gate", "up", "down"].reduce((s, p) => { const t = header.tensors[`blk.${i}.ffn_${p}_exps.weight`]; return s + onCard([t.ggmlType, t.shape]) / t.shape[0]; }, 0)));
    const want = ring ?? (inNode() ? 0 : 32);                // natively the plain path measured the same
    if (awake) r = new Awake(device).wrap(r);
    disk = { layers, reader: r, ramBytes: plan.ramBytes, ring: want ? new UploadRing(device, slotBytes, want) : null };
  }
  const store = new ExpertStore(device, {
    layers, vramBytes: plan.vramBytes, disk,
    ...(plan.source === "ram" ? { ramBytes: plan.ramBytes, expectBytes: plan.expertBytes, parkBytes: 256 * MB } : {}),
  });
  store.loaderView = () => loaderView(store);
  return store;
}

// What engine/loader.mjs passes to the vendored assembly code instead of the store itself.
//
// The loader finishes one tensor at a time and can hand a layer's experts to the store
// right then (store.park), so they are never all in memory twice. The vendored code would
// park them itself at the very end; through this view it finds the job done.
function loaderView(store) {
  return {
    has: (i) => store.has(i),
    isDisk: (i) => store.isDisk(i),
    attach: (...a) => store.attach(...a),
    park: (layer, part, e, count) => (e?.offload ? e : store.park(layer, part, e, count)),
  };
}

// A page's private disk: the experts of these layers, converted and laid out one after
// another so that using one is a single read. Copied once; a later visit finds them.
async function tabDisk(header, layers, { url, onProgress, signal, workers }) {
  const O = await import("./upstream/expert_opfs.js");
  const read = rangeReader(url), contentSig = await O.expertContentSig(header, read), layout = O.expertLayout(header, layers, { contentSig });
  if (!O.ingested(await O.readManifest([O.EXPERT_OPFS_DIR, layout.key]), layout)) {
    await O.ingestStorage(layout.totalBytes);                              // asks to be kept; a refusal changes nothing
    const store = await O.opfsExpertStore(layout);
    try {
      await O.ingestExperts({ layout, readAt: read, store, signal, estimate: () => navigator.storage.estimate(), onProgress: onProgress && ((p) => onProgress(p.doneBytes, p.totalBytes)) });
    } finally { await store.shutdown(); }
  }
  return O.OpfsExpertReader.open(layout, { workers });
}

// Give the disk space back: every layer this browser copied for one model.
export async function removeTabExperts(header, url) {
  const O = await import("./upstream/expert_opfs.js");
  return O.removeExperts(O.expertModelKey(header, await O.expertContentSig(header, rangeReader(url))));
}
