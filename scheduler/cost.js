// The cost model: what one token actually costs on a given arrangement of devices.
//
// Everything the planner decides rests on this file, so it states its assumptions
// out loud rather than burying them in a solver.
//
// THE CENTRAL FACT. Single-stream decode is a *sum* of stages plus hops, not a max.
// One token is in flight at a time and it walks the whole chain, so splitting a model
// over more devices makes a single stream SLOWER, never faster. exo measures this
// directly: 1, 2 and 3 x M4 Pro give 49.3, 44.4 and 39.7 tok/s. prima.cpp's 70B win
// (674 ms/token against 10,120 on one machine) comes from escaping memory exhaustion,
// not from parallelism.
//
// A swarm therefore buys CAPACITY, not SPEED. The scheduler's job is to know when not
// to split at all, and to minimise the damage when the model genuinely does not fit.
// A planner built on the opposite belief -- that more devices means faster -- would
// happily add a phone that costs more in hops than it returns in compute.
//
// Units: milliseconds and bytes throughout. No implicit seconds anywhere.

// ---------------------------------------------------------------- model spec

// Two makers of the same shape. scheduler/spec.js reads a GGUF model's manifest and
// fills the per-layer arrays below, because the models people chat with here mix two
// kinds of layer. This one serves the CPU demo model, whose layers are all alike.
//
//   bytesOf[i]  GPU bytes of layer i's weights       (absent: layerBytes for every layer)
//   stateOf[i]  bytes of its running state           (absent: kvBytesPerLayer)
//   workOf[i]   its decode cost, average layer = 1   (absent: 1)
//   bindOf[i]   its largest single buffer binding    (absent: no limit applies)
//
// Everything downstream goes through layerSums(), so a caller never has to ask which
// kind of spec it was given.
//
// Derive everything the planner needs from a model manifest.
//
// `precision` is the width weights occupy IN MEMORY, which is not the width on disk.
// Our CPU engine widens f16 shards to f32 arrays, so it costs twice the download.
// A future WebGPU path keeping f16 in buffers passes "f16" and the caps double.
export function modelSpec(manifest, { precision = "f32", maxSeq = 512 } = {}) {
  const c = manifest.config;
  const D = c.hiddenSize;
  const kvDim = c.kvHeads * c.headDim;
  const bpw = precision === "f16" ? 2 : 4;

  // Multiply-accumulates in one transformer block, decoding a single token.
  // Attention over the KV cache is O(seq) and small next to the projections at
  // these sizes, so it is folded into the measured ms/layer rather than modelled.
  const layerMACs =
    D * D +                 // q
    D * kvDim +             // k
    D * kvDim +             // v
    D * D +                 // o
    3 * D * c.intermediate; // gate, up, down

  const headMACs = c.vocab * D;
  const layerParams = layerMACs + 2 * D;             // + the two RMSNorm vectors
  const embedParams = c.vocab * D;

  return {
    label: manifest.label,
    layers: c.layers,
    hidden: D,
    maxSeq,
    precision,

    layerMACs,
    headMACs,
    // The LM head is one matvec over the whole vocabulary, and it runs on the host
    // alone. At 49,152 x 576 that is ~8 layers of arithmetic -- the single largest
    // serial term in the model, and the reason host election matters at all.
    headRatio: headMACs / layerMACs,

    layerBytes: layerParams * bpw,
    embedBytes: embedParams * bpw,
    // K and V for every position we might reach. Grows with the layer count, so a
    // device holding more layers pays for more cache.
    kvBytesPerLayer: 2 * maxSeq * kvDim * 4,
    // Hidden state on the wire, f16. This is what crosses the network per hop.
    wireBytes: D * 2,
    // Activations, logits and the odd scratch vector. Small and roughly fixed.
    scratchBytes: (c.vocab + 8 * D + 4 * c.intermediate) * 4,
    tiedEmbeddings: !!c.tiedEmbeddings,
  };
}

// ---------------------------------------------------------------- per-layer sums

// Running totals over the layers, so any contiguous range costs one subtraction:
// memory of layers [a, b) is need[b] - need[a]. Cached per spec; a spec is never
// edited after it is made.
const sumsOf = new WeakMap();
export function layerSums(spec) {
  let s = sumsOf.get(spec);
  if (s) return s;
  const L = spec.layers;
  const need = new Float64Array(L + 1), work = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) {
    need[i + 1] = need[i] + (spec.bytesOf ? spec.bytesOf[i] + spec.stateOf[i] : spec.layerBytes + spec.kvBytesPerLayer);
    work[i + 1] = work[i] + (spec.workOf ? spec.workOf[i] : 1);
  }
  s = { need, work, uniform: !spec.bytesOf && !spec.workOf };
  sumsOf.set(spec, s);
  return s;
}

// Decode work of layers [from, from + count), in average layers.
export function workFor(spec, count, from = 0) {
  const { work } = layerSums(spec);
  return work[from + count] - work[from];
}

// ---------------------------------------------------------------- memory

export function memoryFor(spec, layerCount, isHost, from = 0) {
  const { need } = layerSums(spec);
  return (
    (need[from + layerCount] - need[from]) +
    (isHost ? spec.embedBytes : 0) +
    spec.scratchBytes
  );
}

// How many layers this device could hold in one run, as host or as a worker. When the
// layers differ the answer depends on where the run starts, hence `from`; a host always
// starts at layer 0.
//
// Two limits, not one: the memory it pledged, and the largest buffer its GPU will bind.
// An attention layer's K for the whole window is a single binding, so a phone that
// binds 128 MB cannot take an attention layer of a very long window however much memory
// it lends -- the engine would refuse the load, after the download.
export function layerCap(spec, device, isHost, from = 0) {
  const free = device.budgetBytes - (isHost ? spec.embedBytes : 0) - spec.scratchBytes;
  if (free <= 0) return 0;
  if (!spec.bytesOf) return Math.max(0, Math.floor(free / (spec.layerBytes + spec.kvBytesPerLayer)));

  const { need } = layerSums(spec), L = spec.layers, bind = device.maxBindBytes || Infinity;
  let n = 0;
  while (from + n < L && need[from + n + 1] - need[from] <= free && !(spec.bindOf?.[from + n] > bind)) n++;
  return n;
}

// A host must hold the output head on its GPU, the embedding table in ordinary memory,
// and at least one layer. Devices that cannot are workers only -- typically phones.
export function canHost(spec, device) {
  if (device.canHost === false) return false;
  if (device.ramBytes != null && spec.hostRamBytes > device.ramBytes) return false;
  if (device.maxBindBytes && spec.hostBind > device.maxBindBytes) return false;
  return layerCap(spec, device, true) >= 1;
}

// ---------------------------------------------------------------- latency

// One hop, one way: half the round trip, plus the time to push the bytes.
// Slicing keeps a hop to a single one-way trip (see room/wire.js), so this does not
// carry the extra round trip an unsliced 10 KB send would pay.
export function hopMs(spec, rttMs, linkMbps) {
  const serialize = linkMbps > 0 ? (spec.wireBytes * 8) / (linkMbps * 1e6) * 1000 : 0;
  return rttMs / 2 + serialize;
}

// What the host does that nobody else can: embed, final norm, the LM head matvec,
// and sampling. Charged at the host's own measured speed.
//
// On a GPU a layer's time is partly reading its weights and partly the fixed cost of
// launching a dozen small programs, while the head is one launch over a large matrix.
// Scaling the head by whole layers would charge that fixed cost seventeen times over
// on a small model, so a device whose memory speed is known (`gbps`, from
// scheduler/gpu-probe.mjs) is charged for the bytes instead.
export function hostOverheadMs(spec, hostMsPerLayer, device = null) {
  const byLayers = spec.headRatio * hostMsPerLayer;
  if (!(device?.gbps > 0) || !spec.headRead) return byLayers;
  return Math.min(byLayers, spec.headRead / (device.gbps * 1e6));
}

// The part of a stage that does not depend on how many layers it holds: handing the
// GPU its work and waiting for the result to come back. Only a chain pays it. A device
// that has not measured it reports nothing and is charged nothing.
export const stageMs = (device, chainLength) => (chainLength > 1 ? device.stageMs || 0 : 0);

// Predict the per-token latency of a concrete arrangement.
//
//   chain    device ids in layer order, host first
//   counts   layers held by each, same order; the ranges run on from layer 0
//   The hidden state travels host -> chain[1] -> ... -> chain[k] -> host, so a chain
//   of k workers pays k+1 hops. A solo host pays none.
export function predict(spec, { chain, counts }, byId, rtt) {
  const host = byId.get(chain[0]);
  const starts = [];
  counts.reduce((at, c) => (starts.push(at), at + c), 0);
  const compute = chain.map((id, i) =>
    workFor(spec, counts[i], starts[i]) * byId.get(id).msPerLayer + stageMs(byId.get(id), chain.length));
  const computeMs = compute.reduce((a, b) => a + b, 0);

  const hops = [];
  for (let i = 0; i < chain.length; i++) {
    const from = chain[i];
    const to = chain[(i + 1) % chain.length];   // last one wraps back to the host
    if (chain.length === 1) break;              // solo: no hops at all
    hops.push({ from, to, ms: hopMs(spec, rtt(from, to), rtt.mbps ? rtt.mbps(from, to) : 0) });
  }
  const hopMsTotal = hops.reduce((a, h) => a + h.ms, 0);
  const hostMs = hostOverheadMs(spec, host.msPerLayer, host);
  const totalMs = computeMs + hopMsTotal + hostMs;

  return {
    totalMs,
    tokensPerSec: totalMs > 0 ? 1000 / totalMs : 0,
    breakdown: {
      computeMs,
      hopMs: hopMsTotal,
      hostMs,
      hopShare: totalMs > 0 ? hopMsTotal / totalMs : 0,
    },
    perDevice: chain.map((id, i) => ({
      id,
      name: byId.get(id).name,
      layers: counts[i],
      computeMs: compute[i],
      msPerLayer: byId.get(id).msPerLayer,
      memoryBytes: memoryFor(spec, counts[i], i === 0, starts[i]),
    })),
    hops,
  };
}

// Convenience: build an rtt(a, b) lookup from a flat matrix or a Map of maps.
// Unknown pairs fall back to `fallback` rather than zero -- assuming a free link to a
// device we have never measured is exactly the optimism that produces bad plans.
export function rttLookup(matrix, { fallback = 25, selfMs = 0 } = {}) {
  const fn = (a, b) => {
    if (a === b) return selfMs;
    const row = matrix instanceof Map ? matrix.get(a) : matrix[a];
    const v = row instanceof Map ? row.get(b) : row?.[b];
    if (v == null || !Number.isFinite(v)) {
      const back = matrix instanceof Map ? matrix.get(b) : matrix[b];
      const w = back instanceof Map ? back.get(a) : back?.[a];
      return w == null || !Number.isFinite(w) ? fallback : w;
    }
    return v;
  };
  return fn;
}
