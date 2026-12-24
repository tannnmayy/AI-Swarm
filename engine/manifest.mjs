// A model's manifest: what a device needs to know about a weight file before it
// asks for any weights. Built by tools/make-manifest.mjs, a few tens of kilobytes,
// shipped with the pages. See that file for why this exists rather than reading
// the GGUF header over the network on every device.

const cache = new Map();

// Resolved against this module rather than the page, so it works from a page in a
// sub-folder, from a worker and from Node alike.
const urlFor = (id) => new URL(`../models/manifests/${encodeURIComponent(id)}.json`, import.meta.url);

async function readJSON(url) {
  if (url.protocol === "file:") {                       // Node: tests and the terminal node
    const { readFile } = await import("node:fs/promises");
    return JSON.parse(await readFile(url, "utf8"));
  }
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`HTTP ${res.status} reading ${url.pathname}`);
  return res.json();
}

export async function loadManifest(id) {
  if (!cache.has(id)) {
    const p = readJSON(urlFor(id)).then((m) => {
      if (m.format !== 1 || !m.tensors || !m.meta) throw new Error(`models/manifests/${id}.json is not a manifest this build reads`);
      return m;
    });
    p.catch(() => cache.delete(id));                    // a failed fetch must not stick
    cache.set(id, p);
  }
  return cache.get(id);
}

// The vendored loaders take the shape their own GGUF parser returns:
// { meta, tensors: { name: { name, ggmlType, shape, nElems, byteOffset, byteLength } } }.
export function toHeader(manifest) {
  const tensors = {};
  for (const [name, [ggmlType, shape, byteOffset, byteLength]] of Object.entries(manifest.tensors)) {
    tensors[name] = { name, ggmlType, shape, byteOffset, byteLength, nElems: shape.reduce((a, b) => a * b, 1) };
  }
  return { meta: { ...manifest.meta }, tensors };
}

// "dense": every layer is full attention (Qwen3). "hybrid": three Gated DeltaNet
// layers, then one of full attention, repeated (Qwen3.5 and later), dense or MoE.
export function familyOf(manifest) {
  const arch = manifest.meta["general.architecture"];
  if (arch === "qwen3") return "dense";
  if (/^qwen35(moe)?$/.test(arch)) return "hybrid";
  throw new Error(`no engine for architecture "${arch}"`);
}

// The numbers the room, the planner and the pages ask for, whatever the family.
export function shapeOf(manifest) {
  const M = manifest.meta, family = familyOf(manifest);
  const p = family === "dense" ? "qwen3." : "qwen35.";
  const blocks = M[p + "block_count"];
  // the draft block sits after the trunk and is not a layer of the model
  const draft = family === "hybrid" && !!manifest.tensors[`blk.${blocks - 1}.nextn.eh_proj.weight`];
  const heads = M[p + "attention.head_count"], hidden = M[p + "embedding_length"];
  const headDim = M[p + "attention.key_length"] || hidden / heads;
  return {
    family, hidden, headDim, heads,
    layers: draft ? blocks - 1 : blocks,
    draft,
    kvHeads: M[p + "attention.head_count_kv"] ?? heads,
    kvDim: (M[p + "attention.head_count_kv"] ?? heads) * headDim,
    interval: family === "hybrid" ? M[p + "full_attention_interval"] || 4 : 1,
    vocab: manifest.tensors["token_embd.weight"][1][0],
    contextMax: M[p + "context_length"],
    experts: M[p + "expert_count"] || 0,
    expertsUsed: M[p + "expert_used_count"] || 0,
  };
}

export const isAttentionLayer = (shape, i) => shape.interval <= 1 || (i + 1) % shape.interval === 0;
