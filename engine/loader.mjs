// From a weight file to the structures the engines are built from.
//
// The vendored engines take { layers, embed, finalNorm, head, mtp } where each tensor
// is either numbers in memory or, for the large quantised matrices, buffers that are
// already on the GPU. This file produces that for one device's share of a model:
//
//   file order     the share is read as a few long runs, not tensor by tensor
//   GPU unpacking  Q4_0 / Q8_0 blocks go to the GPU exactly as they are in the file and
//                  a small compute pass separates each block's scale from its numbers.
//                  That loop used to run in JavaScript and was most of a reload.
//   worker threads everything the kernels cannot read becomes Q8 off the page's thread
//   flat memory    nothing the size of a layer is ever held in JavaScript
//
// The result is bit for bit what the vendored loader produces (gpu-adapter-test.html
// and tests/loader.test.mjs hold it to that), so nothing downstream can tell.

import { convertEntry, ggufWeights, ggufShardBytes, qwen35Weights, qwen35NamesFor, ggmlLayerNames,
  q4RepackInto, q8RepackInto, GGML_EMBED, GGML_FINAL_NORM, GGML_OUTPUT, GGML_F32, GGML_F16, GGML_BF16, GGML_Q4_0, GGML_Q8_0, ggmlTypeBytes } from "./upstream/gguf.js";
import { RequantPool } from "./requant.mjs";

// Two blocks at a time, because two is where a block pair starts on a word boundary
// again: 2 x 18 bytes for Q4_0, 2 x 34 for Q8_0. The first block's numbers straddle
// words and are stitched from halves; the second's are already aligned.
const UNPACK = (q4) => /* wgsl */`
struct P { base: u32, pairs: u32, odd: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> raw: array<u32>;
@group(0) @binding(1) var<storage, read_write> qs: array<u32>;
@group(0) @binding(2) var<storage, read_write> sc: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
const W: u32 = ${q4 ? 4 : 8}u;        // words of numbers per block
const PAIR: u32 = ${q4 ? 9 : 17}u;    // words per block pair in the file
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= p.pairs) { return; }
  let r = i * PAIR;
  let o = (p.base + i) * 2u * W;
  let mid = raw[r + W];
  for (var k = 0u; k < W; k++) {
    qs[o + k] = (raw[r + k] >> 16u) | (raw[r + k + 1u] << 16u);
  }
  // a tensor with an odd number of blocks: its last pair has only a first half
  if (p.odd == 1u && i + 1u == p.pairs) { sc[p.base + i] = raw[r] & 0xffffu; return; }
  for (var k = 0u; k < W; k++) { qs[o + W + k] = raw[r + W + 1u + k]; }
  sc[p.base + i] = (raw[r] & 0xffffu) | (mid & 0xffff0000u);
}`;

const STAGE = 36 * 68 * 3424;     // ~8 MB, whole block pairs of either format

// GPU buffers for one tensor. An allocation that fails says so only through an error
// scope, and waiting for each scope's answer means waiting for everything already
// queued, hundreds of times per load. So the answers are collected as they come and the
// first bad one ends the load at the next step.
class Allocator {
  constructor(device) { this.device = device; this.checks = new Set(); this.failed = null; }
  pair(info, sizes) {
    const dev = this.device, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    dev.pushErrorScope("out-of-memory");
    const bufs = sizes.map((size) => dev.createBuffer({ size, usage }));
    const c = dev.popErrorScope().then((oom) => {
      if (oom) this.failed ||= new Error(`GPU out of memory while allocating ${info.name} (${(info.byteLength / 2 ** 20).toFixed(0)} MB): this device pledged more than its GPU can hold`);
    }).catch(() => {}).finally(() => this.checks.delete(c));
    this.checks.add(c);
    return bufs;
  }
  check() { if (this.failed) throw this.failed; }
  async settle() { await Promise.all([...this.checks]); this.check(); }
}

class Unpacker {
  constructor(device, alloc) { this.device = device; this.alloc = alloc; this.pipes = {}; this.stage = null; this.pending = 0; }
  _pipe(kind) {
    return this.pipes[kind] ||= (async () => {
      const module = this.device.createShaderModule({ code: UNPACK(kind === "q4") });
      return this.device.createComputePipelineAsync
        ? this.device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } })
        : this.device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
    })();
  }
  async open(kind, info) {
    const dev = this.device, B = GPUBufferUsage, nb = info.nElems / 32, words = kind === "q4" ? 4 : 8;
    const [qs, sc] = this.alloc.pair(info, [nb * words * 4, Math.ceil(nb / 2) * 4]);
    const pipe = await this._pipe(kind);
    this.stage ||= dev.createBuffer({ size: STAGE, usage: B.STORAGE | B.COPY_DST });
    const uni = dev.createBuffer({ size: 16, usage: B.UNIFORM | B.COPY_DST });
    const bind = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [this.stage, qs, sc, uni].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const pairBytes = kind === "q4" ? 36 : 68, blockBytes = pairBytes / 2;
    return {
      qs, sc, pairBytes,
      // bytes: whole pairs, except that a tensor's last chunk may end on a single block
      put: async (bytes, basePair) => {
        const blocks = bytes.length / blockBytes, pairs = Math.ceil(blocks / 2);
        const padded = bytes.length % 4 ? (() => { const t = new Uint8Array(Math.ceil(bytes.length / 4) * 4); t.set(bytes); return t; })() : bytes;
        dev.queue.writeBuffer(this.stage, 0, padded.buffer, padded.byteOffset, padded.byteLength);
        dev.queue.writeBuffer(uni, 0, new Uint32Array([basePair, pairs, blocks % 2, 0]));
        const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(pairs / 64)); pass.end();
        dev.queue.submit([enc.finish()]);
        // Bytes handed to the queue stay in memory until the GPU has taken them.
        if ((this.pending += bytes.length) > 96 * 2 ** 20) { this.pending = 0; await dev.queue.onSubmittedWorkDone(); }
      },
      done: () => uni.destroy(),
    };
  }
  close() { this.stage?.destroy(); this.stage = null; }
}

const isFloat = (t) => t === GGML_F32 || t === GGML_F16 || t === GGML_BF16;
const flat = (info) => (info.shape.length === 3 ? { ...info, shape: [info.shape[0] * info.shape[1], info.shape[2]] } : info);

// Q4_0 / Q8_0 blocks separated in memory as they arrive, for tensors the CPU reads (the
// word table, one row per token): the same split the GPU pass makes, without ever
// holding the packed and the separated copy side by side.
function cpuBlocks(kind, info) {
  const nb = info.nElems / 32, B = kind === "q4" ? 18 : 34, Q = B - 2;
  const qs = new Uint8Array(nb * Q), scales = new Uint32Array(Math.ceil(nb / 2)), sc16 = new Uint16Array(scales.buffer);
  const into = kind === "q4" ? q4RepackInto : q8RepackInto;
  let block = 0, carry = null;
  const take = (b) => {
    const n = Math.floor(b.length / B);
    if (n) { into(b, qs.subarray(block * Q), sc16.subarray(block), 0, n); block += n; }
    return b.length - n * B ? b.slice(n * B) : null;
  };
  return {
    write: (b) => {
      if (carry) {
        const need = Math.min(b.length, B - carry.length), m = new Uint8Array(carry.length + need);
        m.set(carry); m.set(b.subarray(0, need), carry.length);
        b = b.subarray(need); carry = take(m);
        if (carry) return;
      }
      carry = take(b);
    },
    end: () => {
      if (block !== nb) throw new Error(`short tensor ${info.name}: ${block} of ${nb} blocks`);
      return { kind, shape: info.shape, qs, scales };
    },
  };
}

// Takes one tensor's bytes in order and resolves to its engine entry.
//   gpu   the numbers end up on the GPU; cpu: in memory (the word table keeps both)
async function openSink(ctx, info0, { gpu, cpu }) {
  const info = flat(info0), t = info.ggmlType;
  if (info.shape.length !== 2 || isFloat(t)) {
    const buf = new Uint8Array(info.byteLength);
    let at = 0;
    return { write: async (b) => { buf.set(b, at); at += b.length; }, end: async () => convertEntry(info, buf) };
  }
  if (t === GGML_Q4_0 || t === GGML_Q8_0) {
    const kind = t === GGML_Q4_0 ? "q4" : "q8", keep = cpu ? cpuBlocks(kind, info) : null;
    if (!gpu) return { write: async (b) => keep.write(b), end: async () => keep.end() };
    const u = await ctx.unpacker.open(kind, info);
    let carry = new Uint8Array(0), pair = 0;
    const flush = async (b, last) => {
      for (let o = 0; o < b.length;) {
        const room = Math.min(b.length - o, STAGE), take = last && o + room === b.length ? room : Math.floor(room / u.pairBytes) * u.pairBytes;
        if (!take) return b.slice(o);
        await u.put(b.subarray(o, o + take), pair);
        pair += Math.ceil(take / u.pairBytes); o += take;
      }
      return new Uint8Array(0);
    };
    return {
      write: async (b) => {
        keep?.write(b);
        if (carry.length) {                        // finish the pair the last piece cut in half
          const need = Math.min(b.length, u.pairBytes - carry.length), m = new Uint8Array(carry.length + need);
          m.set(carry); m.set(b.subarray(0, need), carry.length);
          b = b.subarray(need); carry = m;
          if (carry.length < u.pairBytes) return;
          await flush(carry, false); carry = new Uint8Array(0);
        }
        carry = await flush(b, false);
      },
      end: async () => {
        if (carry.length) await flush(carry, true);
        u.done();
        return { ...(keep ? keep.end() : { kind, shape: info.shape }), gpu: { kind, qs: u.qs, sc: u.sc } };
      },
    };
  }

  // Any other quantised type: rows, a slice at a time, through the worker pool.
  const [rows, cols] = info.shape, rowBytes = ggmlTypeBytes(t, cols);
  if (!(rowBytes > 0) || cols % 32) throw new Error(`cannot convert ${info.name}: type ${t}, ${cols} columns`);
  const n = rows * cols, dev = ctx.device;
  const [qs, sc] = gpu ? ctx.alloc.pair(info, [n, Math.ceil(n / 64) * 4]) : [null, null];
  const q8 = cpu ? new Uint8Array(n) : null, s8 = cpu ? new Uint8Array(Math.ceil(n / 64) * 4) : null;
  // an even number of rows, so every slice's scales start on a word
  const step = Math.max(2, Math.floor((2 * 2 ** 20) / cols) & ~1), slice = new Uint8Array(step * rowBytes);
  let fill = 0, row = 0;
  const jobs = new Set();
  const send = async () => {
    const rc = fill / rowBytes, r0 = row;
    if (!Number.isInteger(rc)) throw new Error(`short tensor ${info.name}`);
    row += rc; fill = 0;
    const bytes = slice.slice(0, rc * rowBytes);
    const j = ctx.pool.run({ type: t, rows: rc, cols, bytes }).then((r) => {
      if (qs) {
        dev.queue.writeBuffer(qs, r0 * cols, r.qs.buffer, r.qs.byteOffset, r.qs.byteLength);
        dev.queue.writeBuffer(sc, (r0 * cols / 32) * 2, r.scales.buffer, r.scales.byteOffset, r.scales.byteLength);
      }
      if (q8) { q8.set(r.qs, r0 * cols); s8.set(r.scales, (r0 * cols / 32) * 2); }
    }).finally(() => jobs.delete(j));
    jobs.add(j);
    if (jobs.size >= Math.max(2, ctx.pool.size * 2)) await Promise.race(jobs);
  };
  return {
    write: async (b) => {
      for (let o = 0; o < b.length;) {
        const take = Math.min(b.length - o, slice.length - fill);
        slice.set(b.subarray(o, o + take), fill); fill += take; o += take;
        if (fill === slice.length) await send();
      }
    },
    end: async () => {
      if (fill) await send();
      await Promise.all(jobs);
      if (row !== rows) throw new Error(`short tensor ${info.name}: ${row} of ${rows} rows`);
      return { kind: "q8", shape: info.shape, ...(cpu ? { qs: q8, scales: new Uint32Array(s8.buffer) } : {}), ...(qs ? { gpu: { kind: "q8", qs, sc } } : {}) };
    },
  };
}

// One tensor through the same path, in whatever pieces it arrives: for the self-test page.
export async function loadTensor(device, info, pieces, want = { gpu: true, cpu: false }) {
  const alloc = new Allocator(device), ctx = { device, alloc, unpacker: new Unpacker(device, alloc), pool: new RequantPool() };
  try {
    const sink = await openSink(ctx, info, want);
    for (const p of pieces) await sink.write(p);
    const e = await sink.end();
    await alloc.settle();
    return e;
  } finally { await device.queue.onSubmittedWorkDone(); ctx.unpacker.close(); ctx.pool.close(); }
}

// The tensors one device needs, by name.
export function tensorsFor(G, family, { lo, hi, hasEmbed, hasHead, draft = false, experts = null }) {
  const names = new Set();
  const add = (o) => { for (const n of Object.values(o)) if (typeof n === "string" && G.tensors[n]) names.add(n); };
  for (let i = lo; i < hi; i++) add(family === "dense" ? ggmlLayerNames(i) : qwen35NamesFor(G, i));
  if (experts?.isDisk) for (let i = lo; i < hi; i++) if (experts.isDisk(i)) for (const p of ["gate", "up", "down"]) names.delete(`blk.${i}.ffn_${p}_exps.weight`);
  if (hasEmbed || hasHead) names.add(GGML_EMBED);
  if (hasHead) { names.add(GGML_FINAL_NORM); if (G.tensors[GGML_OUTPUT]) names.add(GGML_OUTPUT); }
  if (draft && hasHead) {
    const N = G.meta["qwen35.block_count"] - 1, p = `blk.${N}.nextn.`;
    if (G.tensors[p + "eh_proj.weight"]) {
      add(qwen35NamesFor(G, N, true));
      for (const s of ["eh_proj", "enorm", "hnorm", "shared_head_norm"]) names.add(`${p}${s}.weight`);
    }
  }
  return [...names].map((n) => G.tensors[n]).sort((a, b) => a.byteOffset - b.byteOffset);
}

export function shareBytes(G, family, range) {
  return tensorsFor(G, family, range).reduce((s, t) => s + t.byteLength, 0);
}

// opts: { device, header, family, source, range: {lo, hi, hasEmbed, hasHead, draft}, experts?, onProgress(done, total, fromDisk) }
// -> the `weights` object DenseEngine.create / Qwen35Engine.create take.
export async function loadWeights({ device, header: G, family, source, range, experts = null, onProgress = null }) {
  const list = tensorsFor(G, family, { ...range, experts }), total = list.reduce((s, t) => s + t.byteLength, 0);
  const alloc = new Allocator(device);
  const ctx = { device, alloc, unpacker: new Unpacker(device, alloc), pool: new RequantPool() };
  const entries = new Map();
  const tied = range.hasHead && !G.tensors[GGML_OUTPUT];
  const parked = (name) => { const m = /^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$/.exec(name); return m && experts?.has(+m[1]) ? { layer: +m[1], part: m[2] } : null; };
  let done = 0, disk = 0;
  try {
    // Neighbours in the file are read as one run; a gap worth skipping ends it.
    for (let i = 0; i < list.length;) {
      let j = i;
      while (j + 1 < list.length && list[j + 1].byteOffset - (list[j].byteOffset + list[j].byteLength) < 2 ** 20) j++;
      const runEnd = list[j].byteOffset + list[j].byteLength;
      let at = list[i].byteOffset, k = i, sink = null;
      const begin = async () => {
        alloc.check();
        const t = list[k], embed = t.name === GGML_EMBED;
        sink = await openSink(ctx, t, { gpu: embed ? tied : !parked(t.name), cpu: embed || parked(t.name) });
      };
      await begin();
      for await (const piece of source.read(at, runEnd, (_n, fromDisk) => { if (fromDisk) disk++; })) {
        let b = piece;
        while (b.length) {
          const t = list[k], from = t.byteOffset, to = from + t.byteLength;
          if (at < from) { const skip = Math.min(b.length, from - at); b = b.subarray(skip); at += skip; continue; }
          const take = Math.min(b.length, to - at);
          await sink.write(b.subarray(0, take));
          b = b.subarray(take); at += take; done += take;
          onProgress?.(done, total, disk > 0 && source.stats.network === 0);
          if (at === to) {
            const e = await sink.end(), p = parked(t.name);
            // Experts that live in this computer's memory move into the store at once: a
            // layer's worth of them twice over is more than a page can ask for.
            entries.set(t.name, p ? experts.park(p.layer, p.part, e, G.meta["qwen35.expert_count"]) : e);
            if (++k > j) { b = b.subarray(b.length); break; }
            await begin();
          }
        }
      }
      if (k <= j) throw new Error(`the file ended inside ${list[k].name}`);
      i = j + 1;
    }
    await alloc.settle();
    await device.queue.onSubmittedWorkDone();
  } finally { ctx.unpacker.close(); ctx.pool.close(); }

  // The vendored assembly code asks for each tensor by name; it finds them all ready.
  const ready = { ...G, entryCache: { get: async (info) => entries.get(info.name) || null, put: async () => {} } };
  const never = async (info) => { throw new Error(`${info.name} was not part of this device's share`); };
  const { lo, hi, hasEmbed, hasHead } = range;
  const w = family === "dense"
    ? await ggufWeights(ready, never, { lo, hi, hasEmbed, hasHead })
    : await qwen35Weights(ready, never, { lo, hi, hasEmbed, hasHead, mtp: !!range.draft, experts: experts?.loaderView ? experts.loaderView() : experts });
  // Tied models use the word table as the output head too. It is already on the GPU, so
  // hand the engine that copy instead of letting it upload the table a second time.
  if (tied && w.embed?.gpu) w.head = { kind: w.embed.kind, shape: w.embed.shape, gpu: w.embed.gpu };
  if (w.embed?.gpu) { const { gpu, ...cpuOnly } = w.embed; w.embed = cpuOnly; }
  return { weights: w, bytes: total };
}

export { ggufShardBytes };
