// Getting weights onto a device: reading a file in pieces over a bad network, keeping the
// pieces, and turning tensors into what the engines take. No GPU; the GPU half of the
// loader is checked bit for bit in gpu-adapter-test.html.
//
//   node tests/loader.test.mjs

import { WeightSource, PIECE, storedFiles, removeStored } from "../engine/source.mjs";
import { RequantPool, requantRows } from "../engine/requant.mjs";
import { tensorsFor, shareBytes } from "../engine/loader.mjs";
import { loadManifest, toHeader, shapeOf, isAttentionLayer } from "../engine/manifest.mjs";
import { qwen35ShardBytes, ggufShardBytes, requantQ8Streaming, ggmlTypeBytes } from "../engine/upstream/gguf.js";
import { MODELS } from "../models/registry.mjs";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

// ---------------------------------------------------------------- a file, a server, a disk
const SIZE = 3 * PIECE + 12345, FILE = new Uint8Array(SIZE);
for (let i = 0; i < SIZE; i += 1) FILE[i] = (i * 2654435761 >>> 13) & 255;
const same = (a, b) => a.length === b.length && Buffer.compare(Buffer.from(a.buffer, a.byteOffset, a.length), Buffer.from(b.buffer, b.byteOffset, b.length)) === 0;

class Disk {
  constructor() { this.m = new Map(); this.full = false; }
  async match(k) { const v = this.m.get(k); return v ? new Response(v) : undefined; }
  async put(k, r) { if (this.full) throw new DOMException("full", "QuotaExceededError"); this.m.set(k, new Uint8Array(await r.arrayBuffer())); }
  async delete(k) { return this.m.delete(k.url || k); }
  async keys() { return [...this.m.keys()].map((url) => ({ url })); }
}
let disk = new Disk();
globalThis.caches = { open: async () => disk, delete: async () => { disk = new Disk(); return true; } };

// trouble(n, url, from): what happens to the n-th request
function server(trouble = () => null) {
  const log = [];
  const f = async (url, { headers, signal }) => {
    signal?.throwIfAborted();
    const [, a, b] = /bytes=(\d+)-(\d+)/.exec(headers.Range), from = +a, to = +b, t = trouble(log.length, url, from) || {};
    log.push({ url, from, to });
    if (t.throw) throw new TypeError("network");
    if (t.status) return { status: t.status, ok: t.status < 300, redirected: false, body: null };
    const end = t.cut ? from + t.cut : to + 1, chunk = 1 << 20;
    let at = from;
    const body = new ReadableStream({ pull(c) { if (at >= end) { if (t.cut) c.error(new TypeError("connection reset")); else c.close(); return; } const n = Math.min(chunk, end - at); c.enqueue(FILE.slice(at, at + n)); at += n; } });
    return { status: 206, ok: true, redirected: !!t.to, url: t.to || url, body };
  };
  f.log = log;
  return f;
}
const open = (f, o = {}) => new WeightSource("https://host.test/model.gguf", SIZE, { fetchImpl: f, keep: false, ...o });

console.log("\nreading a file in pieces");
{
  const f = server(), s = open(f);
  ok("a range comes back exactly", same(await s.readAll(1000, 2 * PIECE + 77), FILE.subarray(1000, 2 * PIECE + 77)));
  ok("in whole pieces, so neighbours can share them", f.log.every((r) => r.from % PIECE === 0));
  ok("the end of the file is not asked for past its end", same(await open(f).readAll(SIZE - 500, SIZE), FILE.subarray(SIZE - 500)) && f.log.at(-1).to === SIZE - 1);
}

console.log("\na network that misbehaves");
{
  let f = server((n) => (n === 0 ? { cut: 5 << 20 } : null)), s = open(f, { parallel: 1 });
  ok("a dropped connection resumes where it stopped", same(await s.readAll(0, PIECE), FILE.subarray(0, PIECE)) && f.log[1].from === 5 << 20, JSON.stringify(f.log));
  f = server((n) => (n < 3 ? { throw: true } : null));
  ok("a network that is briefly away is tried again", same(await open(f, { parallel: 1 }).readAll(0, 1000), FILE.subarray(0, 1000)));
  // the publisher redirects to a signed address; later pieces go there directly, until it expires
  f = server((n, url) => (url.includes("signed") ? (n > 3 ? { status: 403 } : null) : { to: "https://cdn.test/signed" + n }));
  s = open(f, { parallel: 1 });
  ok("the redirect is followed once, then used directly, then renewed", same(await s.readAll(0, SIZE), FILE) && f.log[1].url.includes("signed"), f.log.map((r) => r.url.slice(8, 20)).join());
  f = server(() => ({ status: 200 }));
  ok("a server that ignores ranges is refused at once, not downloaded whole", await open(f).readAll(0, 10).then(() => false, (e) => /whole file/.test(e.message)) && f.log.length <= 4);
  f = server(() => ({ status: 404 }));
  ok("a missing file is not asked for again and again", await open(f, { parallel: 1 }).readAll(0, 10).then(() => false, (e) => /404/.test(e.message)) && f.log.length === 1);
  const stop = new AbortController();
  f = server(); s = open(f, { signal: stop.signal, parallel: 1 });
  const it = s.read(0, SIZE)[Symbol.asyncIterator](); await it.next(); stop.abort(new Error("changed my mind"));
  ok("a load can be stopped", await (async () => { for (;;) { const r = await it.next(); if (r.done) return false; } })().catch((e) => /changed my mind/.test(e.message)));
}

console.log("\nkeeping what was downloaded");
{
  const f = server(), a = open(f, { keep: true, cacheKey: "repo@1/model.gguf" });
  await a.readAll(0, 2 * PIECE); await a.settle();
  const n = f.log.length, b = new WeightSource("http://192.168.0.9/models/model.gguf", SIZE, { fetchImpl: f, keep: true, cacheKey: "repo@1/model.gguf" });
  ok("what is stored can be asked about", await b.stored(100, PIECE + 100) === PIECE && await b.stored(2 * PIECE, SIZE) === 0);
  // a device that is dealt other layers after someone left
  ok("the same bytes are not fetched twice, whichever host has them", same(await b.readAll(PIECE - 10, PIECE + 10), FILE.subarray(PIECE - 10, PIECE + 10)) && f.log.length === n && b.stats.network === 0);
  await b.readAll(PIECE, SIZE); await b.settle();
  ok("only the missing pieces are", f.log.slice(n).every((r) => r.from >= 2 * PIECE), JSON.stringify(f.log.slice(n)));
  ok("a person can see what is kept", (await storedFiles())[0].bytes === SIZE && (await storedFiles())[0].url === "repo@1/model.gguf");
  const k = [...disk.m.keys()][0]; disk.m.set(k, disk.m.get(k).slice(0, 100));
  const c = open(f, { keep: true, cacheKey: "repo@1/model.gguf" });
  ok("a piece cut short on disk is noticed and fetched again", same(await c.readAll(0, 500), FILE.subarray(0, 500)) && c.stats.network > 0); await c.settle();
  disk.full = true; await removeStored("repo@1/model.gguf"); ok("and can have the space back", (await storedFiles()).length === 0);
  const d = open(f, { keep: true, cacheKey: "x" });
  ok("a full disk only means nothing is kept", same(await d.readAll(0, SIZE), FILE)); await d.settle();
  ok("a file served by this very machine is not copied", new WeightSource("http://localhost:8442/m.gguf", 10).keep === false && new WeightSource("https://huggingface.co/m.gguf", 10).keep === true);
}

console.log("\nwhat a device has to fetch");
{
  for (const id of Object.keys(MODELS).filter((x) => MODELS[x].provenance)) {
    const m = await loadManifest(id), G = toHeader(m), s = shapeOf(m), mid = s.layers >> 1;
    const vendored = (r) => (s.family === "dense" ? ggufShardBytes(G, r) : qwen35ShardBytes(G, { ...r, mtp: !!r.hasHead }));
    const host = { lo: 0, hi: mid, hasEmbed: true, hasHead: true, draft: s.draft }, worker = { lo: mid, hi: s.layers };
    ok(`${id}: a share is what the engine will ask for, no more`, shareBytes(G, s.family, host) === vendored(host) && shareBytes(G, s.family, worker) === vendored(worker), `${shareBytes(G, s.family, host)} ${vendored(host)}`);
    ok(`${id}: tensors come in file order`, tensorsFor(G, s.family, host).every((t, i, a) => !i || t.byteOffset > a[i - 1].byteOffset));
    if (s.family === "hybrid") ok(`${id}: a quarter of the layers look back`, Array.from({ length: s.layers }, (_, i) => isAttentionLayer(s, i)).filter(Boolean).length === s.layers / 4);
  }
}

console.log("\nconverting formats");
{
  // 64 rows of random blocks in each format the files contain besides Q4_0 / Q8_0
  for (const [name, type] of [["Q4_1", 3], ["Q6_K", 14]]) {
    const rows = 64, cols = 1024, bytes = new Uint8Array(rows * ggmlTypeBytes(type, cols));
    let h = 12345; for (let i = 0; i < bytes.length; i++) { h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d) + 0x9e3779b9 | 0; bytes[i] = h >>> 24; }
    // keep the scales ordinary numbers: exponent bits all set would be an infinity
    if (type === 3) for (let b = 0; b < bytes.length; b += 20) { bytes[b + 1] &= 0x3b; bytes[b + 3] &= 0x3b; } else for (let b = 0; b < bytes.length; b += 210) bytes[b + 209] &= 0x3b;
    const want = requantQ8Streaming({ ggmlType: type, nElems: rows * cols, shape: [rows, cols] }, bytes);
    const pool = new RequantPool(), half = rows / 2, rb = bytes.length / rows;
    const parts = await Promise.all([0, 1].map((k) => pool.run({ type, rows: half, cols, bytes: bytes.slice(k * half * rb, (k + 1) * half * rb) })));
    pool.close();
    ok(`${name}: slices of rows give the vendored result`, same(Buffer.concat(parts.map((p) => p.qs)), want.qs) && same(Buffer.concat(parts.map((p) => p.scales)), new Uint8Array(want.scales.buffer)));
    ok(`${name}: with or without worker threads`, same(requantRows({ type, rows: half, cols, bytes: bytes.slice(0, half * rb) }).qs, parts[0].qs));
  }
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
