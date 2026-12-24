// The native device and the expert planner, without a graphics card or a network.
//   npm --prefix native test

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { localModelFile } from "../env.mjs";
import { expertFileReader } from "../experts.mjs";
import { defaultPledge, matchGpu, sharedMemoryBytes } from "../hardware.mjs";
import { parseRoom } from "../join.mjs";
import { browserArgs, findBrowsers } from "../launch.mjs";
import { offloadPlan, layerExperts, fixedBytes, hitRate, describeOffload } from "../../engine/offload.mjs";
import { convertEntry } from "../../engine/upstream/gguf.js";

const GB = 2 ** 30;

test("a room link, a code with its key, and a bare code", () => {
  assert.deepEqual(parseRoom("https://192.168.1.5:8443/room.html#room=k7qx&k=s3cret"), { page: "https://192.168.1.5:8443/room.html", code: "K7QX", key: "s3cret", signalUrl: null });
  assert.equal(parseRoom("https://swarm.example/room.html#K7QX9P").code, "K7QX9P");
  assert.deepEqual(parseRoom("k7q-x9p", "https://swarm.example/some/page"), { page: "https://swarm.example/some/page", code: "K7QX9P", key: null, signalUrl: null });
  assert.throws(() => parseRoom("K7QX"), /--host-url/);
  assert.throws(() => parseRoom("https://swarm.example/room.html"), /no room code/);
  assert.throws(() => parseRoom("not a room!", "https://x.example"), /not a room link/);
});

test("choosing a graphics chip by maker, by part of its name and by number", () => {
  const list = [{ index: 0, name: "AMD Radeon(TM) Graphics" }, { index: 1, name: "NVIDIA GeForce RTX 3060 Laptop GPU" }];
  for (const w of ["nvidia", "NVIDIA", "3060", "rtx", "1"]) assert.equal(matchGpu(list, w)?.index, 1, w);
  for (const w of ["amd", "radeon", "0"]) assert.equal(matchGpu(list, w)?.index, 0, w);
  assert.equal(matchGpu(list, "intel"), null);
  assert.equal(matchGpu(list, null), null);
});

test("what a chip lends leaves room for the desktop", () => {
  const card = defaultPledge({ integrated: false, totalBytes: 6 * GB, freeBytes: 5.86 * GB });
  assert.ok(card > 4.9 * GB && card < 5.4 * GB);
  assert.equal(sharedMemoryBytes({ total: 16 * GB, free: 1 * GB }), 0);
  assert.ok(sharedMemoryBytes({ total: 16 * GB, free: 12 * GB }) <= 16 * GB * 0.45);
  assert.ok(defaultPledge({ integrated: true, totalBytes: 0, freeBytes: 0 }) >= 0.5 * GB);
});

test("a local model file is used only when it is the exact file", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ai-swarm-test-"));
  try {
    fs.mkdirSync(path.join(dir, "qwen-x"));
    fs.writeFileSync(path.join(dir, "qwen-x", "Model-Q4_0.gguf"), Buffer.alloc(1000));
    fs.writeFileSync(path.join(dir, "qwen-x", "tokenizer.json"), "{}");
    const sizes = new Map([["Model-Q4_0.gguf", 1000], ["Maker_Model-Q4_0.gguf", 1000]]);
    const own = path.join(dir, "qwen-x", "Model-Q4_0.gguf");
    assert.equal(localModelFile([dir], "/models/qwen-x/Model-Q4_0.gguf", sizes), own);
    assert.equal(localModelFile([dir], "/pub/resolve/abc/Maker_Model-Q4_0.gguf", sizes), own);
    assert.equal(localModelFile([dir], "/models/qwen-x/Model-Q4_0.gguf", new Map([["Model-Q4_0.gguf", 999]])), null);
    assert.equal(localModelFile([dir], "/models/qwen-x/tokenizer.json", sizes), path.join(dir, "qwen-x", "tokenizer.json"));
    assert.equal(localModelFile([dir], "/models/other/tokenizer.json", sizes), null);          // another model's
    assert.equal(localModelFile([dir], "/models/%2e%2e/%2e%2e/secret.json", sizes), null);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("one expert read from the file is the bytes the loader would have made", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ai-swarm-test-"));
  const nExp = 6, rows = 4, cols = 64;
  const make = (type, block) => {
    const b = Buffer.alloc((nExp * rows * cols / 32) * block);
    for (let i = 0; i < b.length; i++) b[i] = (i * 2654435761) >>> 24;
    for (let i = 0; i < b.length; i += block) { b[i + 1] = 0x3c; if (type === 3) b[i + 3] = 0xbc; }   // sane scales
    return b;
  };
  try {
    const pad = 96, q4 = make(2, 18), q41 = make(3, 20), file = path.join(dir, "x.gguf");
    fs.writeFileSync(file, Buffer.concat([Buffer.alloc(pad), q4, q41]));
    const r = expertFileReader(file, { threads: 2 });
    const infos = [{ name: "a", ggmlType: 2, shape: [nExp, rows, cols], byteOffset: pad }, { name: "b", ggmlType: 3, shape: [nExp, rows, cols], byteOffset: pad + q4.length }];
    for (const [info, all, block] of [[infos[0], q4, 18], [infos[1], q41, 20]]) {
      const len = rows * cols / 32 * block;
      const got = await Promise.all(Array.from({ length: nExp }, (_, e) => r.readPart(info, e)));
      got.forEach((g, e) => {
        const ref = convertEntry({ ggmlType: info.ggmlType, shape: [rows, cols], nElems: rows * cols }, new Uint8Array(all.subarray(e * len, (e + 1) * len)));
        assert.deepEqual(Buffer.from(g.qs), Buffer.from(ref.qs.buffer, ref.qs.byteOffset, ref.qs.byteLength));
        assert.deepEqual(Buffer.from(g.sc), Buffer.from(ref.scales.buffer, ref.scales.byteOffset, ref.scales.byteLength));
      });
    }
    // two requests for one expert at once: one read, two buffers of their own
    const [x, y] = await Promise.all([r.readPart(infos[0], 1), r.readPart(infos[0], 1)]);
    assert.notEqual(x.qs.buffer, y.qs.buffer);
    assert.deepEqual(x.qs, y.qs);
    assert.equal(r.stats.shared, 1);
    await assert.rejects(r.readPart(infos[0], nExp));
    await r.close();
    await assert.rejects(r.readPart(infos[0], 0), /closed/);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

// A model with the 35B's proportions: 40 layers, 256 experts of which 8 are used, and
// larger experts in the first five layers, as its published file has.
function moe() {
  const tensors = { "token_embd.weight": [2, [248320, 2048], 0, 0], "output.weight": [14, [248320, 2048], 0, 0] };
  for (let i = 0; i < 40; i++) {
    for (const p of ["gate", "up"]) tensors[`blk.${i}.ffn_${p}_exps.weight`] = [2, [256, 512, 2048], 0, 0];
    tensors[`blk.${i}.ffn_down_exps.weight`] = [i < 5 ? 3 : 2, [256, 2048, 512], 0, 0];
    tensors[`blk.${i}.attn_qkv.weight`] = [2, [8192, 6144], 0, 0];
  }
  return { meta: { "qwen35.embedding_length": 2048, "qwen35.block_count": 41, "qwen35.full_attention_interval": 4, "qwen35.attention.head_count_kv": 2, "qwen35.attention.key_length": 256,
    "qwen35.ssm.time_step_rank": 32, "qwen35.ssm.state_size": 128, "qwen35.ssm.group_count": 16, "qwen35.ssm.inner_size": 4096, "qwen35.expert_count": 256, "qwen35.expert_used_count": 8 }, tensors };
}

test("the expert planner", () => {
  const manifest = moe(), base = { manifest, ctx: 8192, hasHead: true, range: [0, 40] };
  assert.ok(layerExperts(manifest, 0).each > layerExperts(manifest, 9).each);

  // enough card: nothing is sent away
  assert.equal(offloadPlan({ ...base, budgetBytes: 24 * GB }).offload, false);

  // a small card with a disk: every byte accounted for, inside what was lent
  const p = offloadPlan({ ...base, budgetBytes: 5.2 * GB, ramBytes: 1.5 * GB, disk: true });
  assert.ok(p.fits && p.offload && p.source === "disk");
  assert.ok(p.slots >= 16 && p.slots < 256);
  const each = p.layers.reduce((s, i) => s + layerExperts(manifest, i).each, 0);
  assert.ok(p.fixedBytes + p.regionBytes + p.slots * each <= 5.2 * GB + 1);
  assert.ok(p.vramBytes >= p.regionBytes + p.slots * each);
  assert.ok(p.ramBytes <= 1.5 * GB);
  assert.match(describeOffload(p), /on disk/);

  // plenty of memory of its own: no disk needed
  const r = offloadPlan({ ...base, budgetBytes: 11 * GB, ramBytes: 24 * GB, disk: true });
  assert.equal(r.source, "ram");
  assert.equal(r.diskBytes, 0);

  // the layers kept on the card and the ones sent away are the share, once each
  assert.deepEqual(p.layers, [...new Set(p.layers)]);
  assert.ok(p.layers.every((i) => i >= 0 && i < 40));

  // more card is never slower
  let last = Infinity;
  for (const g of [4.5, 5, 6, 8, 12, 16, 20]) {
    const q = offloadPlan({ ...base, budgetBytes: g * GB, ramBytes: 1 * GB, disk: true });
    assert.ok(q.fits, `${g} GB`);
    assert.ok(q.estimate.msPerToken <= last + 1e-9, `${g} GB`);
    last = q.estimate.msPerToken;
  }

  // and what cannot work says by how much
  const no = offloadPlan({ ...base, budgetBytes: 2 * GB, disk: true });
  assert.equal(no.fits, false);
  assert.ok(no.shortBytes > 0);
  const lacking = offloadPlan({ ...base, budgetBytes: 2 * GB + no.shortBytes + 64 * 2 ** 20, disk: true });
  assert.equal(lacking.fits, true);
  assert.equal(offloadPlan({ ...base, budgetBytes: 8 * GB }).fits, false);                     // nowhere to put them
  assert.ok(fixedBytes(manifest, { range: [0, 40], ctx: 65536 }).state > fixedBytes(manifest, { range: [0, 40], ctx: 8192 }).state);
});

test("the hit curve only rises", () => {
  for (let x = 0, y = -1; x <= 1; x += 0.01) { const h = hitRate(x); assert.ok(h >= y && h <= 1); y = h; }
  assert.equal(hitRate(1), 1);
});

test("starting a browser on the strong chip changes nothing else", () => {
  const a = browserArgs({ profile: "/x", platform: "win32" });
  assert.ok(a.includes("--force_high_performance_gpu"));
  assert.ok(a.some((f) => f === "--user-data-dir=/x"));                                       // never the everyday profile
  assert.ok(!browserArgs({ profile: "/x", weak: true }).includes("--force_high_performance_gpu"));
  assert.ok(Array.isArray(findBrowsers("linux", {})));
});
