#!/usr/bin/env node
// Run one model on this computer alone, from the terminal: no room, no browser.
//
//   node native/solo.mjs <model id or .gguf file> [question] [options]
//
// For trying a model on a machine before lending it to a room, and for measuring one:
// it reports what every number in this project's documents reports, the time to read the
// prompt and the speed of writing after it. A model larger than the graphics card runs
// too when it is made of experts (engine/offload.mjs): what does not fit is kept in this
// computer's memory or read from the disk.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { installNative, own, localModelFile, REPO } from "./env.mjs";

const HELP = `
  Run one model on this computer alone.

    node native/solo.mjs <model id or .gguf file> [question] [options]

  --gpu <which>      nvidia, amd, intel, part of a chip's name, or its number
  --memory <GB>      graphics memory to use (default: what is free, less a margin)
  --ram <GB>         this computer's own memory for experts that do not fit (default: a quarter of what is free)
  --context <n>      length of the conversation in tokens (default 8192)
  --tokens <n>       longest answer (default 256)
  --models <folder>  look here for model files too; can be given more than once
  --greedy           always the likeliest token: the same answer every time
  --json             print the measurements as one line of JSON
`;

const GB = 2 ** 30;
const o = { models: [], _: [] }, flags = new Set(["greedy", "json", "help"]);
for (let i = 2, a = process.argv; i < a.length; i++) {
  if (!a[i].startsWith("--")) { o._.push(a[i]); continue; }
  const [k, v] = a[i].slice(2).split(/=(.*)/s);
  if (flags.has(k)) o[k] = true; else if (k === "models") o.models.push(path.resolve(v ?? a[++i])); else o[k] = v ?? a[++i];
}
if (o.help || !o._.length) { console.log(HELP); process.exit(o.help ? 0 : 2); }
const say = (...x) => { if (!o.json) console.log(...x); };
const fail = (why) => { console.error(`\n  ${why}\n`); process.exit(1); };

const roots = [path.join(REPO, "models"), ...o.models];
const env = await installNative({ gpu: o.gpu, models: roots }).catch((e) => fail(e.message));
const { acquireDevice } = await import(own("engine/device.mjs"));
const { toHeader, shapeOf } = await import(own("engine/manifest.mjs"));
const { loadWeights } = await import(own("engine/loader.mjs"));
const { WeightSource } = await import(own("engine/source.mjs"));
const { offloadPlan, makeExperts, describeOffload, fixedBytes } = await import(own("engine/offload.mjs"));
const { Qwen35Engine } = await import(own("engine/upstream/qwen35.js"));
const { roomQwen35Options, applyRoomFlags } = await import(own("engine/upstream/preset.js"));
const { parseGGUFHeader, tokenizerFromGGUF } = await import(own("engine/upstream/gguf.js"));
const { makeTokenizer } = await import(own("engine/upstream/tokenizer.js"));
const { sampleToken, newSeed } = await import(own("room/sampling.js"));

// ---------------------------------------------------------------- the file

async function findModel(what) {
  if (/\.gguf$/i.test(what)) return fs.existsSync(what) ? { file: path.resolve(what), label: path.basename(what) } : fail(`${what} is not there`);
  const { MODELS } = await import(own("models/registry.mjs"));
  const m = MODELS[what] || fail(`there is no model called "${what}". Known here: ${Object.keys(MODELS).join(", ")}, or give the path of a .gguf file`);
  const url = m.sources?.upstream?.model, file = url && localModelFile(roots, new URL(url).pathname, new Map([[path.posix.basename(url), m.provenance?.bytes || 0]]));
  return file ? { file, label: m.label, sampling: m.sampling } : url ? { url, bytes: m.provenance.bytes, label: m.label, sampling: m.sampling } : fail(`${m.label} cannot be run by itself from here`);
}
const model = await findModel(o._[0]);
const size = model.file ? fs.statSync(model.file).size : model.bytes;
// The project's manifests describe published files; a file from anywhere else describes
// itself, in the first few megabytes.
const source = new WeightSource(model.file ? (await import("node:url")).pathToFileURL(model.file).href : model.url, size, { keep: !model.file, fetchImpl: (u, init) => fetch(u, init) });
const head = parseGGUFHeader((await source.readAll(0, Math.min(size, 32 * 2 ** 20))).buffer);
const manifest = { format: 1, id: model.label, file: { bytes: size }, meta: Object.fromEntries(Object.entries(head.meta).filter(([k]) => !k.startsWith("tokenizer."))), tensors: Object.fromEntries(Object.entries(head.tensors).map(([n, t]) => [n, [t.ggmlType, t.shape, t.byteOffset, t.byteLength]])) };
if (!/^qwen35/.test(String(manifest.meta["general.architecture"]))) fail("this command runs the Qwen3.5 and 3.6 family");
const shape = shapeOf(manifest), G = toHeader(manifest), L = shape.layers;

// ---------------------------------------------------------------- where everything goes

const ctx = +(o.context || 8192), budget = o.memory ? +o.memory * GB : env.gpu.pledgeBytes;
const shared = env.gpu.memory.integrated;                    // a chip without memory of its own has nothing to gain from the computer's
const ram = o.ram != null ? +o.ram * GB : shared ? 0 : Math.max(0, Math.min(os.freemem() * 0.25, os.freemem() - 3 * GB));
const draft = shape.draft && !shape.experts;                 // the draft block of an expert model is as large as two of its layers
const plan = offloadPlan({ manifest, range: [0, L], ctx, hasHead: true, draft, budgetBytes: budget, ramBytes: ram, disk: !!model.file });
if (!plan.fits) {
  const need = shape.experts ? plan.shortBytes : fixedBytes(manifest, { range: [0, L], ctx, hasHead: true, draft }).total - budget;
  fail(`${model.label} does not fit on ${env.gpu.name} with a ${ctx.toLocaleString("en")}-token conversation: ${(need / GB).toFixed(1)} GB short.` +
    `${!model.file && shape.experts ? " With the file on this computer's disk it may: download it and give its folder with --models." : ""}`);
}
say(`\n  ${model.label}  ·  ${env.gpu.name}  ·  ${describeOffload(plan)}`);

const t0 = performance.now();
const { device, adapterInfo } = await acquireDevice();
let gpuErrors = 0;
device.addEventListener("uncapturederror", (e) => { if (!gpuErrors++) console.error("  graphics error:", e.error?.message?.slice(0, 200)); });
const { expertFileReader } = await import(own("native/experts.mjs"));
const experts = await makeExperts(device, plan, { header: G, reader: model.file ? expertFileReader(model.file) : null });
let shown = 0;
const { weights } = await loadWeights({
  device, header: G, family: "hybrid", source, experts, range: { lo: 0, hi: L, hasEmbed: true, hasHead: true, draft },
  onProgress: (d, t) => { if (!o.json && process.stdout.isTTY && performance.now() - shown > 200) { shown = performance.now(); process.stdout.write(`\r  loading ${Math.round(100 * d / t)}%  `); } },
});
const E = await Qwen35Engine.create({ device, meta: G.meta, weights, layerRange: [0, L], hasEmbed: true, hasHead: true, maxSeq: ctx, vocab: shape.vocab, adapterInfo, ...roomQwen35Options("") });
applyRoomFlags(E, "");
await device.queue.onSubmittedWorkDone();
await experts?.checkAlloc();
const loadS = (performance.now() - t0) / 1000;
say(`\r  ready in ${loadS.toFixed(1)} s\n`);

// ---------------------------------------------------------------- one question

const tok = makeTokenizer(tokenizerFromGGUF(head.meta)), V = tok.vocab, end = V["<|im_end|>"];
const question = o._.slice(1).join(" ") || "Explain what a hash map is in two sentences.";
const ids = [V["<|im_start|>"], ...tok.encode("user\n" + question), end, ...tok.encode("\n"), V["<|im_start|>"], ...tok.encode("assistant\n"), V["<think>"], ...tok.encode("\n\n"), V["</think>"], ...tok.encode("\n\n")];
if (ids.length + 8 > ctx) fail(`the question is ${ids.length} tokens long and the conversation holds ${ctx}`);
const settings = o.greedy ? { temperature: 0 } : model.sampling?.nonThinking || { temperature: 0.7, topP: 0.8, topK: 20 }, seed = o.seed ? +o.seed : newSeed(), seen = new Set();
const pick = (logits, pos) => { const t = sampleToken(logits, settings, { seed, pos, seen }); seen.add(t); return t; };

const t1 = performance.now();
await E.prefillTokens(ids.slice(0, -1));
let t = pick(await E.forwardToken(ids.at(-1)), ids.length);
const promptMs = performance.now() - t1, out = [t], limit = Math.min(+(o.tokens || 256), ctx - ids.length - 2);
experts?.resetStats();
let written = "";
const show = () => { const s = tok.decode(out.filter((x) => x !== end)); if (!s.endsWith("\ufffd")) { if (!o.json) process.stdout.write(s.slice(written.length)); written = s; } };
if (!o.json) process.stdout.write("  ");
show();
const t2 = performance.now();
while (t !== end && out.length < limit) { t = pick(await E.forwardToken(t), ids.length + out.length); out.push(t); show(); }
const secs = (performance.now() - t2) / 1000, tps = (out.length - 1) / secs;

const s = experts?.stats, r = { model: model.label, gpu: env.gpu.name, context: ctx, loadS: +loadS.toFixed(1), promptTokens: ids.length, promptMs: Math.round(promptMs), tokens: out.length, tokensPerSec: +tps.toFixed(2),
  ...(s ? { offload: { source: plan.source, cached: plan.slots, onCard: +(s.hits / Math.max(1, s.lookups)).toFixed(3), diskMBPerToken: +(s.diskBytes / 2 ** 20 / Math.max(1, out.length - 1)).toFixed(0), waitingForDisk: +(s.diskWaitMs / 1000 / secs).toFixed(2) } } : {}),
  processGB: +(process.memoryUsage().rss / GB).toFixed(2), gpuErrors, ...(o.json ? { text: written } : {}) };
if (o.json) console.log(JSON.stringify(r));
else {
  console.log(`\n\n  ${tps.toFixed(1)} tokens a second  ·  the ${ids.length}-token prompt took ${(promptMs / 1000).toFixed(1)} s`);
  if (s) console.log(`  ${Math.round(100 * r.offload.onCard)}% of the experts were already on the card  ·  ${r.offload.diskMBPerToken} MB read from disk per token`);
  console.log("");
}
await experts?.close();
device.destroy();
process.exit(gpuErrors ? 1 : 0);
