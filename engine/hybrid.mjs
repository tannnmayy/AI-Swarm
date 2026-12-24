// HybridEngine: one device's share of a Qwen3.5 / 3.6 / 3.8 model, behind the calls the
// room makes. The arithmetic is the vendored Qwen35Engine's; what is ours here is the
// boundary around it: loading only a share, saved points that stay cheap in a long
// conversation, and one vocabulary for prompts, guesses and single tokens.
//
// What makes the family worth it: three layers in four keep a fixed-size running summary
// (a Gated DeltaNet state) and only every fourth keeps a row per token. A long
// conversation therefore costs a quarter of the memory it costs an all-attention model,
// and the summaries are small enough to copy at will. That second fact is what mark()
// and rewind() are built on.

import { Qwen35Engine } from "./upstream/qwen35.js";
import { roomQwen35Options, applyRoomFlags } from "./upstream/preset.js";
import { TOPK_MAX } from "./upstream/topk.js";
import { acquireDevice, checkDeviceLost, explainDeviceLoss, GpuCapabilityError, isPhone } from "./device.mjs";
import { loadManifest, toHeader, shapeOf } from "./manifest.mjs";
import { WeightSource } from "./source.mjs";
import { loadWeights } from "./loader.mjs";
import { offloadPlan, makeExperts, describeOffload } from "./offload.mjs";

// Prompt columns per pass on the wide kernels, and the narrowest frame that uses them.
const WIDE = 256, TILE = 64;

export class HybridEngine {
  // opts: { layerRange, hasEmbed, hasHead, maxSeq, kv: "f16"|"q8", exact, experts, onProgress, signal, device?, caps?, source? }
  // offload: { budgetBytes, ramBytes, disk, reader? } for a mixture of experts that may not fit on
  // the card: what may be used instead (engine/offload.mjs)
  // tune: options for the vendored engine, for measuring one setting against another
  static async load(descriptor, opts = {}) {
    const { layerRange, hasEmbed = false, hasHead = false, maxSeq, kv = "f16", exact = false, onProgress = null, signal = null } = opts;
    const manifest = opts.manifest || await loadManifest(descriptor.id);
    const shape = shapeOf(manifest), G = toHeader(manifest);
    const [lo, hi] = layerRange || [0, shape.layers];
    if (!Number.isInteger(lo) || !Number.isInteger(hi) || lo < 0 || hi > shape.layers || lo >= hi) {
      throw new Error(`layer range [${lo}, ${hi}) is invalid for a ${shape.layers}-layer model`);
    }
    if (!(maxSeq > 0) || maxSeq > shape.contextMax) throw new Error(`a window of ${maxSeq} tokens is outside this model's 1 to ${shape.contextMax}`);

    let { device, caps, adapterInfo = null } = opts;
    if (!device) ({ device, caps, adapterInfo } = await acquireDevice());
    // One K (or V) row per token, bound as one buffer: a chip that cannot bind it
    // cannot hold an attention layer at this window, however much memory it has.
    const row = shape.kvDim * (kv === "q8" ? 1 : 2);
    if (maxSeq * row > device.limits.maxStorageBufferBindingSize) {
      throw new GpuCapabilityError("window-too-long", `this graphics chip binds at most ${Math.floor(device.limits.maxStorageBufferBindingSize / 2 ** 20)} MB at once, ` +
        `which is a window of ${Math.floor(device.limits.maxStorageBufferBindingSize / row).toLocaleString("en")} tokens for this model`);
    }

    const source = opts.source || new WeightSource(descriptor.modelUrl, manifest.file.bytes,
      { signal, parallel: isPhone() ? 2 : 4, cacheKey: descriptor.cacheKey || null });
    const e = new HybridEngine();
    let experts = opts.experts || null;
    try {
      const plan = opts.offload && shape.experts && !experts ? offloadPlan({ manifest, range: [lo, hi], ctx: maxSeq, kv, hasHead, ...opts.offload }) : null;
      if (plan && !plan.fits) throw new Error(`this device cannot run layers ${lo + 1} to ${hi}: ${plan.why}`);
      if (plan?.offload) experts = await makeExperts(device, plan, { header: G, url: descriptor.modelUrl, reader: opts.offload.reader || null, signal });
      const draft = hasHead && shape.draft && descriptor.draft !== false && !experts;
      const { weights, bytes } = await loadWeights({
        device, header: G, family: "hybrid", source, experts,
        range: { lo, hi, hasEmbed, hasHead, draft },
        onProgress: onProgress && ((done, total, fromDisk) => onProgress(total ? 0.96 * done / total : 0.96, done, total, fromDisk ? "disk" : "download")),
      });
      signal?.throwIfAborted?.();
      onProgress?.(0.97, bytes, bytes, "gpu");
      device.pushErrorScope?.("out-of-memory");
      e.core = await Qwen35Engine.create({
        device, meta: G.meta, weights, layerRange: [lo, hi], hasEmbed, hasHead, maxSeq, vocab: shape.vocab, adapterInfo,
        ...roomQwen35Options(""),
        kvQ8: kv === "q8",
        // The vendored default uses the wide prompt kernels only on the device that holds
        // the first layer. In a chain every device sees whole frames, so all of them do.
        ...(shape.experts ? {} : { prefillUbatch: WIDE }),
        // exact: the same arithmetic on every chip. The int8 prompt kernels are faster on
        // NVIDIA and round differently from the ones every other chip runs, so a layer
        // that moves from one to the other would rebuild a slightly different memory.
        ...(exact ? { prefillDp4a: false, moeGroupDp4a: false } : {}),
        ...(opts.tune || {}),
      });
      applyRoomFlags(e.core, "");
      await experts?.checkAlloc?.();
      e.experts = experts; e.offloaded = !!experts; e.where = plan ? describeOffload(plan) : null;
      const oom = await device.popErrorScope?.();
      if (oom) throw new Error(`GPU ran out of memory loading ${descriptor.label} layers [${lo}, ${hi}) — this device pledged more than its GPU can hold`);
      e.bytesLoaded = bytes;
      e.fromDisk = source.stats.network === 0;
      source.settle().catch(() => {});
    } catch (err) {
      const why = explainDeviceLoss(device, err);
      try { if (!opts.device) device.destroy(); } catch { /* already gone */ }
      throw why;
    }
    e.kind = "hybrid"; e.device = device; e.caps = caps; e.descriptor = descriptor; e.shape = shape;
    e.lo = lo; e.hi = hi; e.maxSeq = maxSeq; e.hidden = shape.hidden; e.vocab = shape.vocab; e.kv = kv;
    e.hasEmbed = hasEmbed; e.hasHead = hasHead;
    e.cfg = { hidden_size: shape.hidden, num_hidden_layers: shape.layers, vocab_size: shape.vocab };
    e.marks = new Map(); e.spare = [];
    onProgress?.(1, e.bytesLoaded, e.bytesLoaded, "ready");
    return e;
  }

  get layerCount() { return this.hi - this.lo; }
  get pos() { return this.core.pos; }
  set pos(p) { this.core.pos = p; }

  // Turns whatever a dead GPU makes the next call throw into the reason it died.
  async _run(fn) {
    try { return await fn(); }
    catch (e) { checkDeviceLost(this.device); throw e; }
  }

  // ---------------------------------------------------------------- one token
  reset() { this.core.reset(); this.forgetAfter(-1); }
  embedRun(id, pos) { return this._run(() => this.core.embedRun(id, pos)); }
  runHidden(x, pos) { return this._run(() => this.core.runHidden(x, pos)); }
  headFromHidden(x) { return this._run(() => this.core.headFromHidden(x)); }

  // The best candidates for the next token instead of every score: the ranking runs on
  // the GPU, so 512 bytes come back per token rather than a megabyte. room/sampling.js
  // can tell when they are not enough and asks for the full scores instead.
  topFromHidden(x) { return this._run(() => this.core.headFromHiddenIds(x, TOP)); }

  // The whole model on this device: one submission per token, nothing read back but the
  // candidates.
  stepAlone(id, pos) { return this._run(() => { this.core.pos = pos; return this.core.forwardTokenIds(id, TOP); }); }

  // ---------------------------------------------------------------- prompts
  // Columns per frame this engine reads fastest. Frames narrower than a tile fall back
  // to the kernels guesses use.
  get promptWidth() { return this.core.prefillFrame() || 64; }
  get promptTile() { return this.core.ubatch ? TILE : 16; }

  // A run of consecutive positions, from token ids (the device with the word table) or
  // from hidden states (everyone after it). Returns a hidden state per position.
  runPrompt(src, pos) {
    this._span(pos, src instanceof Float32Array ? src.length / this.hidden : src.length);
    return this._run(() => this.core.prefillHidden(src, pos));
  }
  // The same for a device holding every layer: nothing has to come back.
  promptAlone(ids, pos) {
    this._span(pos, ids.length);
    return this._run(async () => { this.core.pos = pos; await this.core.prefillTokens(ids); });
  }

  // The vendored naming, kept for callers that predate runPrompt.
  embedRunBatch(ids, pos) { return this.runPrompt(Array.from(ids), pos); }
  runHiddenBatch(xs, pos) { return this.runPrompt(xs, pos); }

  // A batch past the end of the window would write past the end of a buffer, which
  // WebGPU reports once, to nobody in particular, and then ignores.
  _span(pos, n) {
    if (!Number.isInteger(n) || n < 1) throw new Error("a run needs a whole number of positions");
    if (!Number.isInteger(pos) || pos < 0 || pos + n > this.maxSeq) {
      throw new Error(`positions [${pos}, ${pos + n}) do not fit this engine's ${this.maxSeq}-position window`);
    }
  }

  // ---------------------------------------------------------------- guesses
  // Run a few guessed tokens in one pass with the same bits single tokens would give,
  // remembering enough to take the tail back. part: { base, total } when a long guess
  // is split over several passes.
  get verifyWidth() { return this.core.NC; }
  get maxDrafts() { return this.core.maxDrafts; }
  runVerify(src, pos, part = null) {
    const n = src instanceof Float32Array ? src.length / this.hidden : src.length;
    this._span(pos, n);
    const snap = part || { base: 0, total: n };
    this.lastVerify = pos - snap.base;
    return this._run(() => (src instanceof Float32Array ? this.core.runHiddenBatch(src, pos, snap) : this.core.embedRunBatch(src, pos, snap)));
  }
  // Keep the first `keep` columns of the last verified run and forget the rest.
  undoTo(keep) { this.core.restoreDN(keep - 1); this.core.pos = this.lastVerify + keep; }

  get canDraft() { return !!this.core.mtp; }
  // One guess-and-check step (see room/generate.js): the draft block proposes, `runTrunk`
  // carries the proposal round the chain (null: this device holds every layer), and
  // `pick` decides each token exactly as it would have without guessing.
  guess(next, pick, depth, chain = {}) { return this._run(() => this.core.specStep(next, pick, depth, chain)); }
  guessWith(next, pick, drafts, chain = {}) { return this._run(() => this.core.specStepDrafts(next, pick, drafts, chain)); }
  // The draft block has a memory of its own. After a prompt went round the chain it is
  // filled from the hidden states that came back: column c of `h` belongs to position
  // pos + c and is paired with the token that follows it, ids[at + c + 1].
  fillDrafts(h, ids, at, pos, n) {
    const E = this.core;
    if (!E.mtp) return;
    if (!E.B) E._initBatch();
    const D = this.hidden, q = this.device.queue;
    for (let c = 0; c < n; c += E.NC) {
      const m = Math.min(E.NC, n - c);
      if (ids[at + c + 1] === undefined) break;
      for (let k = 0; k < m; k++) q.writeBuffer(E.B.x.buf, k * E.B.x.stride, h.subarray((c + k) * D, (c + k + 1) * D));
      E._mtpFillBatch(ids, at + c, pos + c, m);
    }
  }
  // The trunk's last hidden state, which the draft block starts its next guess from.
  setHidden(h) { this.core.setHidden(h); }
  // Pair the last hidden state with the token that turned out to follow it.
  noteNext(id, pos) { if (this.core.mtp) return this._run(() => this.core.mtpRun(null, id, pos, false)); }

  // ---------------------------------------------------------------- saved points
  //
  // A row-per-token memory needs no copy to be rewound: rows before a position never
  // change, so forgetting the tail is only a matter of counting less far. The running
  // summaries do change, all of them, on every token. A saved point is therefore a copy
  // of the summaries and a position: a few tens of megabytes for a whole model, the
  // same at 100 tokens and at 100,000.
  //
  // Points form a line, not a tree. Going back to one and writing something else
  // replaces the rows every later point relied on, so those are dropped.
  _states() {
    const E = this.core, out = [];
    for (const L of E.layers) if (!L.isFull) out.push(L.S, L.convState);
    out.push(E.x);
    return out;
  }
  mark(slot, pos = this.core.pos) {
    const E = this.core, B = GPUBufferUsage;
    E._settleAhead?.();
    this.forget(slot);
    const live = this._states(), bufs = this.spare.pop() || live.map((b) => this.device.createBuffer({ size: b.size, usage: B.COPY_SRC | B.COPY_DST }));
    const enc = this.device.createCommandEncoder();
    live.forEach((b, i) => enc.copyBufferToBuffer(b, 0, bufs[i], 0, b.size));
    this.device.queue.submit([enc.finish()]);
    this.marks.set(slot, { pos, bufs });
  }
  rewind(slot) {
    const m = this.marks.get(slot), E = this.core;
    if (!m) throw new Error(`no saved point ${slot} on this device`);
    E._settleAhead?.();
    const enc = this.device.createCommandEncoder();
    this._states().forEach((b, i) => enc.copyBufferToBuffer(m.bufs[i], 0, b, 0, b.size));
    this.device.queue.submit([enc.finish()]);
    E.pos = m.pos; E._pre = null; E._failed = null;
    this.forgetAfter(m.pos);
    return m.pos;
  }
  forget(slot) {
    const m = this.marks.get(slot);
    if (!m) return;
    this.marks.delete(slot);
    // keep one set of buffers for the next mark: a turn is one forget and one mark
    if (!this.spare.length) this.spare.push(m.bufs); else for (const b of m.bufs) b.destroy();
  }
  forgetAfter(pos) { for (const [s, m] of [...this.marks]) if (m.pos > pos) this.forget(s); }

  dispose() { this.marks.clear(); this.spare = []; this.experts?.close?.().catch?.(() => {}); this.device?.destroy?.(); }
}

// What the room's sampler is offered per token. 64 is the most the kernels rank.
export const TOP = Object.freeze({ kind: "topk", k: TOPK_MAX, temp: 1 });
