// What a model costs, layer by layer, read off its manifest.
//
// The planner decides from three numbers per layer: the GPU bytes its weights take,
// the GPU bytes its running state takes at the chosen context window, and how much
// work one token is. For the original demo model all layers were alike and one number
// of each was enough. The Qwen3.5 / 3.6 family breaks that: three layers in four are
// Gated DeltaNet, whose state is a fixed 1-2 MB however long the conversation gets,
// and every fourth is full attention, whose K and V grow with every token. Dealing
// those as if they were the same either wastes memory or runs a device out of it.
//
// Every formula here follows what the engine really allocates (engine/upstream/
// qwen35.js and dense.js), checked by adding up every createBuffer call the engine
// makes: see the numbers in tests/scheduler-spec.test.mjs. The alternative, a
// "bytes per weight" constant with headroom on top, is how a room is told a model
// fits and then loses its GPU ten seconds into the first answer.
//
// Pure: no GPU, no network, no DOM. The page plans with it before a byte is fetched.

const MB = 2 ** 20;

// ggml tensor types as they appear in a manifest.
const F32 = 0, F16 = 1, Q4_0 = 2, BF16 = 30;
const FLOATS = new Set([F32, F16, BF16]);

// The loader keeps Q4_0 as 4-bit blocks (16 B of weights + a 2 B scale per 32) and
// turns every other quantised type, Q8_0 included, into 8-bit blocks (32 B + 2 B).
const Q4_BYTES = 18 / 32, Q8_BYTES = 34 / 32;

// How the room creates the hybrid engine (engine/upstream/preset.js): prompt columns
// per batched pass, the vocabulary rows drafting may use, and the wide prompt pass.
const BATCH_COLS = 16, DRAFT_ROWS = 65536, DENSE_WIDE = 256, MOE_WIDE = 512;
const MAX_DRAFTS = 15, TOPK_MAX = 64;

// Attention reads the K and V of every position so far. The planner compares devices
// on an ordinary conversation, not an empty or a full window.
export const TYPICAL_FILL = 2048;

const elems = (shape) => shape.reduce((a, b) => a * b, 1);
const is1D = (shape) => shape.length < 2;

// GPU bytes of one tensor after the loader's conversion. Stacked expert tensors are
// three-dimensional, [experts, rows, columns], and are ordinary matrices of
// experts x rows as far as the GPU is concerned.
export function gpuTensorBytes([type, shape]) {
  const n = elems(shape);
  if (FLOATS.has(type) || is1D(shape)) return n * 4;
  return n * (type === Q4_0 ? Q4_BYTES : Q8_BYTES);
}

// The largest single binding a tensor needs: its weights and its scales are separate
// buffers, and a device that cannot bind the bigger one cannot run the layer.
const tensorBinding = ([type, shape]) => (FLOATS.has(type) || is1D(shape) ? elems(shape) * 4
  : elems(shape) * (type === Q4_0 ? 0.5 : 1));

// A column of a batched buffer starts on a 256-byte boundary.
const column = (floats) => Math.ceil(floats * 4 / 256) * 256;
// Row-merged matrices pad every part but the last to 64 rows.
const pad64 = (rows) => Math.ceil(rows / 64) * 64;

// ---------------------------------------------------------------- families

export function familyOf(manifest) {
  const arch = manifest?.meta?.["general.architecture"];
  if (arch === "qwen3") return "dense";
  if (arch === "qwen35" || arch === "qwen35moe") return "hybrid";
  return null;
}

// The context length the model was trained for: no window beyond it makes sense.
export function contextMax(manifest) {
  const m = manifest.meta, arch = m["general.architecture"];
  return m[`${arch}.context_length`] || m["qwen35.context_length"] || m["qwen3.context_length"] || null;
}

const layerTensors = (manifest) => {
  const per = [];
  for (const [name, t] of Object.entries(manifest.tensors)) {
    const m = /^blk\.(\d+)\.(.+)$/.exec(name);
    if (m) (per[+m[1]] ||= {})[m[2]] = t;
  }
  return per;
};

// ---------------------------------------------------------------- hybrid (Qwen3.5 / 3.6 / 3.8)

function hybridDims(manifest) {
  const m = manifest.meta;
  const k = (name) => m["qwen35." + name] ?? m["qwen35moe." + name];
  const blocks = k("block_count");
  // The file ends with one extra block that drafts the next token. Only the host runs it.
  const drafts = k("nextn_predict_layers") || (manifest.tensors[`blk.${blocks - 1}.nextn.eh_proj.weight`] ? 1 : 0);
  const dState = k("ssm.state_size"), dInner = k("ssm.inner_size"), nKH = k("ssm.group_count");
  const experts = k("expert_count") || 0;
  const expertFfn = k("expert_feed_forward_length") || 0, sharedFfn = k("expert_shared_feed_forward_length") || 0;
  const heads = k("attention.head_count"), headDim = k("attention.key_length");
  return {
    layers: blocks - drafts, drafts,
    dim: k("embedding_length"),
    heads, headDim, kvHeads: k("attention.head_count_kv"),
    qDim: heads * headDim, kvDim: k("attention.head_count_kv") * headDim,
    inter: experts ? sharedFfn || expertFfn : k("feed_forward_length"),
    interval: k("full_attention_interval") || 4,
    dState, dInner, nKH, nVH: k("ssm.time_step_rank"), convDim: 2 * dState * nKH + dInner,
    experts, expertsUsed: k("expert_used_count") || 0, expertFfn, sharedFfn,
    vocab: manifest.tensors["token_embd.weight"][1][0],
  };
}

const isAttention = (d, i) => (i + 1) % d.interval === 0;

// One layer's weights on the GPU: { bytes, read, expert, binding, macs }.
//   read      what one decoded token reads of them: an expert layer holds 256 experts and reads 8
//   macs      the same as a number of weights: GPUs are as often limited by arithmetic as by
//             memory here, and then a 4-bit weight costs what an 8-bit one does
//   expert    the routed experts' share of `bytes`, which an offload plan can move to RAM or disk
function hybridLayerWeights(d, t) {
  let bytes = 0, expert = 0, binding = 0, macs = 0;
  const used = d.experts ? d.expertsUsed / d.experts : 0;
  for (const [name, tensor] of Object.entries(t)) {
    if (/^nextn\./.test(name)) continue;
    if (!is1D(tensor[1]) && !/conv1d/.test(name)) macs += elems(tensor[1]) * (/_exps\.weight$/.test(name) ? used : 1);
    if (/^ssm_(alpha|beta)\.weight$/.test(name) || /^ffn_gate_inp/.test(name)) continue;       // merged below
    const b = gpuTensorBytes(tensor);
    bytes += b;
    if (/_exps\.weight$/.test(name)) expert += b;
    binding = Math.max(binding, tensorBinding(tensor));
  }
  // The two small DeltaNet gates are merged into one f32 matrix, the first padded to 64 rows.
  if (t["ssm_beta.weight"]) bytes += (pad64(d.nVH) + d.nVH) * d.dim * 4;
  // The expert router and the shared expert's gate become one matrix, kept in bf16 when the file has it so.
  if (t["ffn_gate_inp.weight"]) bytes += (d.experts + 1) * d.dim * (t["ffn_gate_inp.weight"][0] === BF16 ? 2 : 4);
  return { bytes, read: bytes - expert + expert * used, expert, binding, macs };
}

const recurrentState = (d) => d.nVH * d.dState * d.dState * 4;      // the DeltaNet matrix
const convWindow = (d) => d.convDim * 3 * 4;                        // the last three inputs of its convolution

// What a recurrent layer keeps on the GPU besides its weights, whatever the window: the
// state itself, and what undoing rejected guesses needs (a second copy of the state,
// each batch column's update, and the convolution window after every column). The engine
// makes the second part with its first batched pass, so every device that reads a
// prompt has it.
function recurrentBytes(d) {
  const gateColumn = column(pad64(d.nVH) + d.nVH);
  return 2 * recurrentState(d) + convWindow(d) * (1 + Math.min(MAX_DRAFTS, BATCH_COLS - 1))
    + BATCH_COLS * (column(d.convDim) + 2 * gateColumn);
}

const kvBytesPerToken = (kvDim, kv) => 2 * kvDim * (kv === "q8" ? 1 + 4 / 32 : 2);

// Working buffers every device allocates, whatever it holds.
function hybridScratch(d, ctx) {
  const small = 4 * (3 * d.dim + 2 * d.inter + 2 * (d.convDim + d.dInner) + d.dInner + 2 * d.qDim * 2 + 2 * d.kvDim + d.qDim);
  // Attention partials: the window is cut into at most 128 slices per head, each at least
  // 256 positions, for every batch column.
  const slices = Math.max(Math.ceil(ctx / Math.max(256, pad64(ctx / 128))), 16, Math.floor(256 / d.kvHeads));
  const attention = BATCH_COLS * d.heads * slices * (d.headDim + 2) * 4;
  const perColumn = 3 * column(d.dim) + 2 * column(d.inter) + column(d.convDim + d.dInner) + column(d.convDim)
    + 2 * column(d.dInner) + 3 * column(pad64(d.nVH) + d.nVH) + column(2 * d.qDim) + 3 * column(d.qDim) + column(2 * d.kvDim);
  const batch = BATCH_COLS * (perColumn + d.dim * 4 + d.vocab * 4);
  let moe = 0;
  if (d.experts) {
    const slots = d.expertsUsed + 1, width = Math.max(d.expertFfn, d.sharedFfn);
    const perToken = slots * (width + d.dim) * 4 * 2 + column(d.experts + 1);
    // Experts are read once for a whole run of 512 prompt tokens, which needs a run-wide workspace.
    moe = BATCH_COLS * perToken + MOE_WIDE * (2 * column(d.dim) + slots * (width + d.dim) * 4
      + (d.dim + slots * width) * 9 / 8 + 2 * column(d.experts + 1));
  }
  return small + attention + batch + moe + (d.experts ? wideBytes(d) : 0);
}

// The wide prompt pass: every batch buffer again, 256 columns wide (512 with experts).
// A dense model runs it on the device that holds the embedding, an expert model everywhere.
function wideBytes(d) {
  const cols = d.experts ? MOE_WIDE : DENSE_WIDE;
  const perColumn = 2 * column(d.dim) + column(d.convDim + d.dInner) + column(d.convDim) + 2 * column(d.dInner)
    + 3 * column(pad64(d.nVH) + d.nVH) + column(2 * d.qDim) + column(2 * d.kvDim) + column(d.qDim)
    + (d.experts ? 0 : 2 * column(d.inter));
  const widest = Math.max(d.dim, d.qDim, d.dInner, d.experts ? 0 : d.inter);
  return cols * (perColumn + widest * 9 / 8);
}

// The bytes only the host holds on its GPU: the output head, the drafting block with its
// own K and V, the first 65,536 rows of the embedding (drafting looks tokens up there),
// and the buffers logits land in.
function hybridHost(manifest, d, { ctx, kv, drafter }) {
  const embed = manifest.tensors["token_embd.weight"], out = manifest.tensors["output.weight"] || embed;
  const head = gpuTensorBytes(out);
  const topk = BATCH_COLS * Math.ceil(d.vocab / 4096) * (2 * TOPK_MAX + 2) * 4;
  let bytes = head + 3 * d.vocab * 4 + BATCH_COLS * (d.vocab * 4) + topk + wideBytes(d) * (d.experts ? 0 : 1);
  let binding = tensorBinding(out), draft = 0;
  if (drafter && d.drafts) {
    const t = layerTensors(manifest)[d.layers];
    const w = hybridLayerWeights(d, t);
    draft += w.bytes;
    for (const [name, tensor] of Object.entries(t)) if (/^nextn\./.test(name)) draft += gpuTensorBytes(tensor);
    draft += ctx * kvBytesPerToken(d.kvDim, kv);
    // a 4-bit table keeps its format, every other one is 8-bit by the time drafting copies it
    draft += Math.min(DRAFT_ROWS, d.vocab) * d.dim * (embed[0] === Q4_0 ? Q4_BYTES : Q8_BYTES);
    draft += (BATCH_COLS + DENSE_WIDE) * (column(d.dim) + column(2 * d.dim));
    binding = Math.max(binding, w.binding);
  }
  return { bytes: bytes + draft, head, draft, binding, ram: gpuTensorBytes(embed) };
}

// ---------------------------------------------------------------- dense (Qwen3)

function denseDims(manifest) {
  const m = manifest.meta, k = (name) => m["qwen3." + name];
  const heads = k("attention.head_count"), kvHeads = k("attention.head_count_kv") ?? heads;
  const headDim = k("attention.key_length") || k("embedding_length") / heads;
  return {
    layers: k("block_count"), dim: k("embedding_length"), heads, kvHeads, headDim,
    qDim: heads * headDim, kvDim: kvHeads * headDim, inter: k("feed_forward_length"),
    vocab: manifest.tensors["token_embd.weight"][1][0],
  };
}

function denseLayerWeights(t) {
  let bytes = 0, binding = 0, macs = 0;
  for (const tensor of Object.values(t)) {
    bytes += gpuTensorBytes(tensor);
    binding = Math.max(binding, tensorBinding(tensor));
    if (!is1D(tensor[1])) macs += elems(tensor[1]);
  }
  return { bytes, read: bytes, expert: 0, binding, macs };
}

// Attention scores for every head and position (four columns of them with the fast
// kernels), and the four-column batched pass.
function denseScratch(d, ctx) {
  return 4 * d.heads * ctx * 4 * 2
    + 5 * 4 * (3 * d.dim + 2 * d.inter + 2 * d.qDim + 2 * d.kvDim)
    + 8 * d.dim * 4 * 2;
}

// ---------------------------------------------------------------- the spec

// opts:
//   ctx      context window in tokens
//   kv       "f16" (default) or "q8": the format of a hybrid model's K and V. The dense
//            engine keeps f32 and ignores it.
//   drafter  whether the host loads the block that guesses ahead
//   marks    saved points the room keeps per device, to rewind to (engine contract:
//            mark / rewind). One costs a recurrent layer its state once more and an
//            attention layer nothing, because K and V are only ever appended to.
//   wire     "f32" (lossless, the default) or "f16": what a hidden state costs per hop
export function specFromManifest(manifest, { ctx = 8192, kv = "f16", drafter = true, marks = 4, wire = "f32", label = null } = {}) {
  const family = familyOf(manifest);
  if (!family) throw new Error(`no cost model for architecture "${manifest?.meta?.["general.architecture"]}"`);
  const hybrid = family === "hybrid";
  const d = hybrid ? hybridDims(manifest) : denseDims(manifest);
  const per = layerTensors(manifest), L = d.layers;
  const fill = Math.min(ctx, TYPICAL_FILL);
  const kvToken = hybrid ? kvBytesPerToken(d.kvDim, kv) : 2 * d.kvDim * 4;
  // K and V are one buffer each and are bound whole, so the window is also limited by
  // the largest binding a device allows, not only by its memory.
  const kvBinding = ctx * d.kvDim * (hybrid ? (kv === "q8" ? 1 : 2) : 4);

  const bytesOf = [], stateOf = [], readOf = [], macsOf = [], markOf = [], expertBytesOf = [], bindOf = [], kinds = [];
  for (let i = 0; i < L; i++) {
    const w = hybrid ? hybridLayerWeights(d, per[i]) : denseLayerWeights(per[i]);
    const attention = !hybrid || isAttention(d, i);
    const mark = attention ? 0 : recurrentState(d) + convWindow(d);
    bytesOf.push(w.bytes);
    expertBytesOf.push(w.expert);
    macsOf.push(w.macs);
    markOf.push(mark);
    stateOf.push(attention ? ctx * kvToken : recurrentBytes(d) + marks * mark);
    // A recurrent layer reads and rewrites its whole state for every token.
    readOf.push(w.read + (attention ? fill * kvToken : 2 * recurrentState(d)));
    bindOf.push(Math.max(w.binding, attention ? kvBinding : 0));
    kinds.push(attention ? "attention" : "recurrent");
  }
  const total = (a) => a.reduce((x, y) => x + y, 0);
  const meanRead = total(readOf) / L;

  const embed = manifest.tensors["token_embd.weight"], output = manifest.tensors["output.weight"];
  const host = hybrid ? hybridHost(manifest, d, { ctx, kv, drafter })
    : { bytes: gpuTensorBytes(output || embed) + (3 + 8 + 4) * d.vocab * 4, head: gpuTensorBytes(output || embed),
      draft: 0, binding: tensorBinding(output || embed), ram: gpuTensorBytes(embed) };
  const headWork = host.head / meanRead;

  return {
    label: label || manifest.meta["general.name"] || manifest.id,
    id: manifest.id, family,
    layers: L, hidden: d.dim, maxSeq: ctx, kv: hybrid ? kv : "f32", contextMax: contextMax(manifest),
    precision: `gguf-${bytesOf.length && per[0]["ffn_gate.weight"]?.[0] === Q4_0 ? "Q4_0" : "Q8_0"}`,

    // Weights one token multiplies by, in an average layer and in the head. The GPU probe
    // (scheduler/gpu-probe.mjs) prices a layer from these three.
    layerMACs: total(macsOf) / L, weightsRead: total(macsOf) / L,
    headMACs: d.vocab * d.dim,
    stateHeads: hybrid ? d.nVH : 0,
    recurrentShare: kinds.filter((x) => x === "recurrent").length / L,
    // The head runs on the host only, so it counts as this many average layers there.
    headRatio: headWork, headWork,

    layerBytes: total(bytesOf) / L,
    kvBytesPerLayer: total(stateOf) / L,
    bytesOf, stateOf, expertBytesOf, markOf, bindOf, kinds,
    readOf,                                              // bytes one token reads, per layer
    headRead: host.head,
    workOf: readOf.map((r) => r / meanRead),

    embedBytes: host.bytes,
    hostRamBytes: host.ram,
    hostBind: host.binding,
    draftBytes: host.draft,
    scratchBytes: hybrid ? hybridScratch(d, ctx) : denseScratch(d, ctx),
    wireBytes: d.dim * (wire === "f16" ? 2 : 4),
    tiedEmbeddings: !output,
    experts: d.experts ? { count: d.experts, used: d.expertsUsed } : null,
  };
}

// Everything the room's GPUs hold between them for this spec, the working buffers of
// `devices` devices included: the number to show a person next to "your room has".
export function roomBytes(spec, devices = 1) {
  const layers = spec.bytesOf
    ? spec.bytesOf.reduce((s, b, i) => s + b + spec.stateOf[i], 0)
    : spec.layers * (spec.layerBytes + spec.kvBytesPerLayer);
  return layers + spec.embedBytes + devices * spec.scratchBytes;
}

export const describeBytes = (b) => (b >= 1024 * MB ? (b / 2 ** 30).toFixed(1) + " GB" : Math.round(b / MB) + " MB");
