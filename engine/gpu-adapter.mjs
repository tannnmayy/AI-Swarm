// GpuEngineAdapter: the boundary between the room runtime and the imported
// upstream DenseEngine (engine/upstream/dense.js), for models whose every layer is
// full attention (Qwen3). engine/hybrid.mjs is its counterpart for Qwen3.5 and later;
// the two answer the same calls, and the room does not know which one it holds.
//
//   embedRun(tokenId, pos)   host   : embed a token, then run my layers
//   runHidden(x, pos)        worker : run my layers on an incoming hidden state
//   headFromHidden(x)        host   : final norm + LM head -> logits
//   runPrompt / runVerify / undoTo / mark / rewind : runs of positions, see the class
//   reset()                  all    : new conversation, caches back to position 0
//
// Most of this file is not numerical glue -- it is what DenseEngine.create() does NOT
// do for you: a WebGPU device with a classified error instead of a thrown string
// (engine/device.mjs), knowing a GGUF's layout before committing to a multi-GB
// download, mapping GGUF metadata onto the {hidden_size, num_attention_heads, ...}
// shape the engine expects, fetching only the assigned layers plus host-only tensors
// (engine/loader.mjs), and validating that what the file contains matches what the
// model descriptor (models/registry.mjs) claims.
//
// Kept deliberately separate from engine/upstream/: everything in this file is
// locally owned and can change freely; everything under upstream/ is vendored,
// unmodified, third-party code (see THIRD_PARTY_NOTICES.md).

import { DenseEngine } from "./upstream/dense.js";
import {
  parseGGUFHeader, ggmlLayerNames,
  GGML_EMBED, GGML_OUTPUT, GGML_F32, GGML_F16, GGML_Q8_0, GGML_Q4_0,
} from "./upstream/gguf.js";
import { acquireDevice, checkDeviceLost, explainDeviceLoss, GpuCapabilityError } from "./device.mjs";
import { loadManifest, toHeader } from "./manifest.mjs";
import { WeightSource } from "./source.mjs";
import { loadWeights } from "./loader.mjs";

export { acquireDevice, checkDeviceLost, GpuCapabilityError };

// Everything else in this module is pure (no fetch, no GPU) and Node-testable —
// see tests/gpu-adapter.test.mjs. Only GpuEngineAdapter.load() needs a real GPU.

const ARCH_TYPE_NAME = { [GGML_F32]: "F32", [GGML_F16]: "F16", [GGML_Q8_0]: "Q8_0", [GGML_Q4_0]: "Q4_0" };

// Map GGUF metadata onto the shape engine/upstream/dense.js expects. GGUF keys
// upstream are namespaced by architecture ("qwen3.embedding_length", not a fixed
// schema), so this has to read the architecture out of the file rather than
// assume one — see llama.cpp's GGUF key convention, which is what every
// converter (including the official Qwen3 GGUF releases) follows.
//
// Takes the whole parsed header (`{ meta, tensors }`), not just `meta`: header
// fetches always parse with `skipTokenizer: true` (a 150k-entry token array is
// pure waste for a value this adapter only wants once per load), which drops
// `tokenizer.ggml.tokens` — so vocab_size cannot depend on that array. The
// reliable source is the embedding tensor's own shape, which is always present.
export function cfgFromGGUFMeta(G, { archHint } = {}) {
  const meta = G.meta || G;               // tolerate a bare meta object, e.g. from a unit test
  const tensors = G.tensors || {};
  const arch = meta["general.architecture"] || archHint;
  if (!arch) throw new Error("GGUF file has no general.architecture key and no architecture hint was given");
  const p = (suffix) => meta[`${arch}.${suffix}`];

  const hidden_size = p("embedding_length");
  const num_hidden_layers = p("block_count");
  const intermediate_size = p("feed_forward_length");
  const num_attention_heads = p("attention.head_count");
  const num_key_value_heads = p("attention.head_count_kv") ?? num_attention_heads;
  const head_dim = p("attention.key_length") || (hidden_size && num_attention_heads ? hidden_size / num_attention_heads : undefined);
  const rms_norm_eps = p("attention.layer_norm_rms_epsilon") ?? 1e-6;
  const rope_theta = p("rope.freq_base") ?? 10000;

  let vocab_size = p("vocab_size");
  if (vocab_size == null && tensors["token_embd.weight"]) vocab_size = tensors["token_embd.weight"].shape[0];
  if (vocab_size == null && Array.isArray(meta["tokenizer.ggml.tokens"])) vocab_size = meta["tokenizer.ggml.tokens"].length;

  const fields = { hidden_size, num_hidden_layers, intermediate_size, num_attention_heads, num_key_value_heads, head_dim, vocab_size };
  const missing = Object.entries(fields).filter(([, v]) => v == null).map(([k]) => k);
  if (missing.length) throw new Error(`GGUF metadata for architecture "${arch}" is missing: ${missing.join(", ")}`);

  return { ...fields, rms_norm_eps, rope_theta, architecture: arch };
}

export function eosFromMeta(meta) {
  const id = meta["tokenizer.ggml.eos_token_id"];
  return Number.isFinite(id) ? id : null;
}

// Refuse a range that does not fit the model this GGUF actually describes, and a
// quantization the file does not actually contain — a wrong scale layout
// produces plausible but incorrect language (blueprint section 3, Phase 7 task 3),
// so this must fail loudly before any weight bytes are fetched.
export function validateDescriptor(descriptor, G, cfg) {
  const gotArch = G.meta["general.architecture"];
  if (descriptor.architecture && gotArch !== descriptor.architecture) {
    throw new Error(`architecture mismatch: descriptor "${descriptor.id}" expects "${descriptor.architecture}", the GGUF file reports "${gotArch}"`);
  }

  if (descriptor.expectedFormat) {
    const probe = G.tensors["blk.0.attn_q.weight"] || G.tensors["blk.0." + "ffn_gate.weight"];
    if (probe) {
      const gotFormat = ARCH_TYPE_NAME[probe.ggmlType] || `ggml-type-${probe.ggmlType}`;
      if (gotFormat !== descriptor.expectedFormat) {
        throw new Error(`quantization mismatch: descriptor "${descriptor.id}" expects ${descriptor.expectedFormat}, the GGUF file's weights are ${gotFormat}`);
      }
    }
  }
}

export function validateLayerRange(layerRange, cfg) {
  const [lo, hi] = layerRange || [0, cfg.num_hidden_layers];
  if (!Number.isInteger(lo) || !Number.isInteger(hi) || lo < 0 || hi > cfg.num_hidden_layers || lo >= hi) {
    throw new Error(`layer range [${lo}, ${hi}) is invalid for a ${cfg.num_hidden_layers}-layer model`);
  }
  return [lo, hi];
}

// The header (metadata + tensor table) sits at the front of the file. 16 MiB is
// comfortably more than any Qwen3-family GGUF header observed upstream, and a
// short range request means a device never pulls the multi-GB tensor payload
// just to read metadata (blueprint section 4.2 step 1).
const HEADER_PROBE_BYTES = 16 * 2 ** 20;

async function fetchHeader(url) {
  const res = await fetch(url, { headers: { Range: `bytes=0-${HEADER_PROBE_BYTES - 1}` } });
  // A file smaller than the probe window (real GGUFs never are; test fixtures can
  // be) makes a spec-compliant server answer 416 rather than clamp the range —
  // that is proof the server DOES support Range, and "the whole file is the
  // header", not "range-fetch is broken". Anything else that is not 206 means the
  // server ignored Range outright, which for a real multi-GB model is exactly the
  // failure this check exists to catch.
  if (res.status === 416) {
    const whole = await fetch(url);
    if (!whole.ok) throw new Error(`HTTP ${whole.status} fetching GGUF header from ${url}`);
    return parseGGUFHeader(await whole.arrayBuffer(), { skipTokenizer: true });
  }
  if (!res.ok && res.status !== 206) throw new Error(`HTTP ${res.status} fetching GGUF header from ${url}`);
  if (res.status !== 206) {
    throw new Error(`server ignored the Range request for ${url} (got a full ${res.status} response) — ` +
      "range-fetch is required so a device only downloads its own assigned layers");
  }
  const buf = await res.arrayBuffer();
  return parseGGUFHeader(buf, { skipTokenizer: true });
}

// Fetch and validate a GGUF's header only — no weight bytes, no GPU device. This
// is what the room calls at join time (before any device is profiled or any
// layer is assigned) to build the scheduler's model spec and resolve the
// tokenizer; GpuEngineAdapter.load() calls it too, unless a caller already has
// the result and passes it in as `opts.preloaded` to avoid a second header fetch.
export async function probeHeader(descriptor) {
  if (!descriptor.modelUrl) {
    throw new Error(`${descriptor.label} has no modelUrl configured yet — it is a roadmap entry, not a loadable model`);
  }
  // Every model in the registry ships a manifest, so this is normally a local read of
  // a few kilobytes. A descriptor without one (a test fixture, a file someone points
  // the self-test page at) still works by asking the file itself.
  const manifest = await loadManifest(descriptor.id).catch(() => null);
  const header = manifest ? toHeader(manifest) : await fetchHeader(descriptor.modelUrl);
  header.fileBytes = manifest?.file.bytes ?? null;
  const cfg = cfgFromGGUFMeta(header, { archHint: descriptor.architecture });
  validateDescriptor(descriptor, header, cfg);
  return { header, cfg };
}

// Real per-layer byte size, summed from the file's own tensor lengths rather than
// a bytes-per-weight guess: Q8_0/Q4_0 blocks carry scale overhead a naive "bpw"
// constant misses, and the blueprint is explicit that per-layer cost must come
// from parsed metadata (section 5.3), not a hardcoded figure. Dense models are
// uniform across layers (that is the scheduler's own current limitation — see
// scheduler/plan.js — so layer 0 stands in for all of them here too.
function layerByteSize(header, layerIndex) {
  const names = ggmlLayerNames(layerIndex);
  let total = 0;
  for (const name of Object.values(names)) {
    const t = header.tensors[name];
    if (t) total += t.byteLength; // qNorm/kNorm are Qwen3-only and optional
  }
  return total;
}

// Build the same spec shape scheduler/cost.js's modelSpec() produces for the CPU
// manifest path, but from real GGUF tensor sizes. This is what lets the existing
// placement solver, memoryFor()/layerCap()/canHost(), and predict() run unchanged
// against a Qwen3 GGUF — they only ever read this shape, never a model's engine
// kind.
export function modelSpecFromGGUF(header, cfg, descriptor, { maxSeq = 512 } = {}) {
  const D = cfg.hidden_size;
  const kvDim = cfg.num_key_value_heads * cfg.head_dim;

  // Same MACs accounting as scheduler/cost.js's modelSpec(): attention over the
  // KV cache is folded into measured ms/layer rather than modelled here too.
  const layerMACs = D * D + D * kvDim + D * kvDim + D * D + 3 * D * cfg.intermediate_size;
  const headMACs = cfg.vocab_size * D;

  const embedTensor = header.tensors[GGML_EMBED];
  if (!embedTensor) throw new Error(`GGUF file has no ${GGML_EMBED} tensor`);
  const outputTensor = header.tensors[GGML_OUTPUT];

  return {
    label: descriptor.label,
    layers: cfg.num_hidden_layers,
    hidden: D,
    maxSeq,
    precision: `gguf-${descriptor.expectedFormat || "?"}`,

    layerMACs,
    headMACs,
    headRatio: headMACs / layerMACs,

    layerBytes: layerByteSize(header, 0),
    embedBytes: embedTensor.byteLength,
    kvBytesPerLayer: 2 * maxSeq * kvDim * 4,
    wireBytes: D * 2,
    scratchBytes: (cfg.vocab_size + 8 * D + 4 * cfg.intermediate_size) * 4,
    tiedEmbeddings: !outputTensor,
  };
}

export class GpuEngineAdapter {
  // opts: { layerRange, hasEmbed, hasHead, maxSeq, onProgress, signal, device?, caps?, preloaded?, source? }
  // A caller may pass an already-acquired `device`/`caps` and/or an already-fetched
  // `preloaded: { header, cfg }` from probeHeader() to avoid doing either twice.
  static async load(descriptor, opts = {}) {
    const { layerRange, hasEmbed = false, hasHead = false, maxSeq = null, onProgress = null, preloaded = null, signal = null } = opts;
    let { device, caps } = opts;
    if (!device) ({ device, caps } = await acquireDevice());

    const { header: G, cfg } = preloaded || await probeHeader(descriptor);
    const [lo, hi] = validateLayerRange(layerRange, cfg);
    const resolvedMaxSeq = maxSeq || descriptor.maxSeqDefault || 512;

    let fileBytes = G.fileBytes;
    if (!fileBytes) fileBytes = Math.max(...Object.values(G.tensors).map((t) => t.byteOffset + t.byteLength));
    const source = opts.source || new WeightSource(descriptor.modelUrl, fileBytes, { signal, cacheKey: descriptor.cacheKey || null });

    device.pushErrorScope?.("out-of-memory");
    let dense, bytes = 0;
    try {
      const got = await loadWeights({
        device, header: G, family: "dense", source, range: { lo, hi, hasEmbed, hasHead },
        onProgress: onProgress && ((done, total, fromDisk) => onProgress(total ? 0.97 * done / total : 0.97, done, total, fromDisk ? "disk" : "download")),
      });
      bytes = got.bytes;
      dense = await DenseEngine.create({ device, cfg, weights: got.weights, layerRange: [lo, hi], hasEmbed, hasHead, maxSeq: resolvedMaxSeq });
    } catch (e) {
      throw explainDeviceLoss(device, e);
    } finally {
      // The device may already be gone by the time we get here (that is exactly
      // what explainDeviceLoss() above is for), so popErrorScope() itself failing
      // must not mask the real error with a second, more confusing one.
      let oom = false;
      try { oom = await device.popErrorScope?.(); } catch { /* device already lost */ }
      if (oom) throw new Error(`GPU ran out of memory loading ${descriptor.label} layers [${lo}, ${hi}) — this device pledged more than its GPU can hold`);
    }
    source.settle().catch(() => {});

    const e = new GpuEngineAdapter();
    e.kind = "dense";
    e.dense = dense;
    e.device = device;
    e.caps = caps;
    e.descriptor = descriptor;
    e.lo = lo; e.hi = hi;
    e.maxSeq = resolvedMaxSeq;
    e.hidden = cfg.hidden_size; e.vocab = cfg.vocab_size;
    e.hasEmbed = hasEmbed; e.hasHead = hasHead;
    e.bytesLoaded = bytes;
    e.fromDisk = source.stats.network === 0;
    e.cache = null;
    e.cfg = { ...cfg, eos: eosFromMeta(G.meta) };
    e.marks = new Map();
    e.lastVerify = null;
    onProgress?.(1, bytes, bytes, "ready");
    return e;
  }

  get layerCount() { return this.hi - this.lo; }
  get pos() { return this.dense.pos; }
  set pos(p) { this.dense.pos = p; }
  async _run(fn) {
    try { return await fn(); }
    catch (e) { checkDeviceLost(this.device); throw e; }
  }

  // ---------------------------------------------------------------- one token
  reset() { this.dense.reset(); this.marks.clear(); }
  embedRun(tokenId, pos) { return this._run(() => this.dense.embedRun(tokenId, pos)); }
  runHidden(x, pos) { return this._run(() => this.dense.runHidden(x, pos)); }
  headFromHidden(x) { return this._run(() => this.dense.headFromHidden(x)); }
  topFromHidden(x) { return this.headFromHidden(x); }          // this engine ranks on the CPU
  stepAlone(id, pos) { return this._run(() => { this.dense.pos = pos; return this.dense.forwardToken(id); }); }

  // ---------------------------------------------------------------- prompts
  //
  // DenseEngine's prompt kernels are exactly four columns wide, and a four-column
  // pass writes the KV slots of all four positions it covers, so only whole groups
  // of four go through them; a remainder of one to three runs through the
  // single-token path. That grouping is a pure function of (pos0, n), and it has to
  // be: the two kinds of kernel sum in different orders, so the same position
  // processed both ways differs in the last bits. room/room.js records which ranges
  // were batched so a recovery replay repeats them exactly.
  get promptWidth() { return 64; }
  get promptTile() { return 4; }
  async embedRunBatch(ids, pos0) {
    const D = this.hidden, n = ids.length;
    this._checkSpan(pos0, n);
    const out = new Float32Array(n * D);
    await this._run(async () => {
      let i = 0;
      for (; n - i >= 4; i += 4) out.set(await this.dense.embedRunBatch(ids.slice(i, i + 4), pos0 + i), i * D);
      for (; i < n; i++) out.set(await this.dense.embedRun(ids[i], pos0 + i), i * D);
    });
    return out;
  }
  async runHiddenBatch(xs, pos0) {
    const D = this.hidden, n = xs.length / D;
    if (!Number.isInteger(n) || n < 1) {
      throw new Error(`runHiddenBatch: ${xs.length} values is not a whole number of ${D}-wide hidden states`);
    }
    this._checkSpan(pos0, n);
    const out = new Float32Array(xs.length);
    await this._run(async () => {
      let i = 0;
      for (; n - i >= 4; i += 4) out.set(await this.dense.runHiddenBatch(xs.subarray(i * D, (i + 4) * D), pos0 + i), i * D);
      for (; i < n; i++) out.set(await this.dense.runHidden(xs.subarray(i * D, (i + 1) * D), pos0 + i), i * D);
    });
    return out;
  }
  runPrompt(src, pos) { return src instanceof Float32Array ? this.runHiddenBatch(src, pos) : this.embedRunBatch(Array.from(src), pos); }
  promptAlone(ids, pos) {
    this._checkSpan(pos, ids.length);
    return this._run(async () => { this.dense.pos = pos; await this.dense.prefillTokens(Array.from(ids)); });
  }

  // ---------------------------------------------------------------- guesses
  // Bit for bit what single tokens would give, four columns to a pass.
  get verifyWidth() { return 4; }
  get maxDrafts() { return this.dense.maxDrafts; }
  async runVerify(src, pos, part = null) {
    const D = this.hidden, hid = src instanceof Float32Array, n = hid ? src.length / D : src.length;
    this._checkSpan(pos, n);
    const base = part?.base || 0, total = part?.total || n, out = new Float32Array(n * D);
    await this._run(async () => {
      for (let c = 0; c < n; c += 4) {
        const m = Math.min(4, n - c), p = { base: base + c, total };
        out.set(hid ? await this.dense.runHiddenBatch(src.subarray(c * D, (c + m) * D), pos + c, p) : await this.dense.embedRunBatch(src.slice(c, c + m), pos + c, p), c * D);
      }
    });
    this.lastVerify = pos - base;
    return out;
  }
  undoTo(keep) { if (this.lastVerify != null) this.dense.pos = this.lastVerify + keep; }
  get canDraft() { return false; }
  guessWith(next, pick, drafts, chain = {}) { return this._run(() => this.dense.specStepDrafts(next, pick, drafts, chain)); }
  fillDrafts() {}
  setHidden() {}
  noteNext() {}

  // ---------------------------------------------------------------- saved points
  // Rows before a position never change, so a saved point is only the position.
  mark(slot, pos = this.dense.pos) { this.marks.set(slot, { pos }); }
  rewind(slot) {
    const m = this.marks.get(slot);
    if (!m) throw new Error(`no saved point ${slot} on this device`);
    this.dense.pos = m.pos;
    this.forgetAfter(m.pos);
    return m.pos;
  }
  forget(slot) { this.marks.delete(slot); }
  forgetAfter(pos) { for (const [s, m] of [...this.marks]) if (m.pos > pos) this.marks.delete(s); }

  // A batch past the end of the KV cache would make the GPU copy out of bounds,
  // which WebGPU reports as a validation error and then silently skips.
  _checkSpan(pos0, n) {
    if (!Number.isInteger(pos0) || pos0 < 0 || pos0 + n > this.maxSeq) {
      throw new Error(`positions [${pos0}, ${pos0 + n}) do not fit this engine's ${this.maxSeq}-position KV cache`);
    }
  }
  dispose() { this.device?.destroy?.(); }
}
