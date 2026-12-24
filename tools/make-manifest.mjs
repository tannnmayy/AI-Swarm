// Build a model's manifest: everything a device needs to know about a GGUF file
// before it asks for a single weight, in tens of kilobytes instead of tens of megabytes.
//
//   node tools/make-manifest.mjs <model id> <path to the .gguf> [more parts...]
//
// A Qwen3.5 GGUF opens with its tokenizer: about 250,000 token strings and as many
// merge rules sit between the metadata and the tensor table, so reading "where is
// layer 12?" from the file costs a 15+ MB download on every device, phones included.
// Only the device that turns text into tokens needs that. The manifest keeps the
// metadata and the tensor table and records where the header ends, so a worker
// starts from this small file and the host fetches the tokenizer's bytes once.
//
// The offsets describe one exact file. The registry pins that file by revision and
// sha256, and engine/manifest.mjs refuses a manifest whose recorded size disagrees.

import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { parseGGUFHeader } from "../engine/upstream/gguf.js";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const [id, ...paths] = process.argv.slice(2);
if (!id || !paths.length) {
  console.error("usage: node tools/make-manifest.mjs <model id> <file.gguf>");
  process.exit(1);
}
if (paths.length > 1) throw new Error("split GGUF files are not supported by this project's loader");

const file = paths[0];
const size = fs.statSync(file).size;
const fd = fs.openSync(file, "r");
const head = Buffer.alloc(Math.min(size, 64 * 2 ** 20));
fs.readSync(fd, head, 0, head.length, 0);
fs.closeSync(fd);

const G = parseGGUFHeader(head.buffer.slice(head.byteOffset, head.byteOffset + head.length), { skipTokenizer: true });
const headerBytes = Math.min(...Object.values(G.tensors).map((t) => t.byteOffset));

// Prose, licences and quantiser bookkeeping are not needed to run the model.
const meta = {};
for (const [k, v] of Object.entries(G.meta)) {
  if (/^(quantize\.|general\.(description|url|repo_url|tags|languages|datasets|base_model|license|dataset))/.test(k)) continue;
  meta[k] = typeof v === "bigint" ? Number(v) : v;
}

const sha256 = await new Promise((resolve, reject) => {
  const h = createHash("sha256");
  fs.createReadStream(file, { highWaterMark: 8 << 20 }).on("data", (d) => h.update(d)).on("end", () => resolve(h.digest("hex"))).on("error", reject);
});

const manifest = {
  format: 1,
  id,
  file: { bytes: size, sha256, headerBytes },
  meta,
  // name -> [ggml type, shape (rows first), byte offset in the file, byte length]
  tensors: Object.fromEntries(Object.entries(G.tensors).map(([n, t]) => [n, [t.ggmlType, t.shape, t.byteOffset, t.byteLength]])),
};
const out = path.join(ROOT, "models", "manifests", id + ".json");
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, JSON.stringify(manifest) + "\n");
console.log(`${id}: ${Object.keys(manifest.tensors).length} tensors, header ${(headerBytes / 2 ** 20).toFixed(1)} MB in the file, manifest ${(fs.statSync(out).size / 1024).toFixed(0)} KB, sha256 ${sha256}`);
