// What a model costs, and what a device should lend: scheduler/spec.js, pledge.js and
// speed-memory.js.
//
//   node tests/scheduler-spec.test.mjs
//
// The memory figures are checked against the engine itself, not against another formula.
// Each MEASURED row is the sum of every createBuffer call engine/upstream makes in
// Chrome for that model, window and range of layers, after a prompt, a decode and two
// rounds of guessing ahead (RTX 3060 Laptop, 24 December 2026). A change to the engine
// that moves these is meant to fail here.

import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { specFromManifest, roomBytes, familyOf, gpuTensorBytes, contextMax } from "../scheduler/spec.js";
import { memoryFor, layerCap, layerSums, workFor, canHost, hostOverheadMs } from "../scheduler/cost.js";
import { suggestPledge, isIntegrated } from "../scheduler/pledge.js";
import { recallSpeed, rememberSpeed, forgetSpeeds, gpuKey } from "../scheduler/speed-memory.js";
import { msPerLayer, speedFromProbe, probeGpu } from "../scheduler/gpu-probe.mjs";
import { moeManifest } from "./scheduler.fixtures.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const MIB = 2 ** 20, GB = 2 ** 30;
let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => {
  if (cond) { pass++; console.log("  ok   " + name); }
  else { fail++; console.log("  FAIL " + name + (extra ? "\n         " + extra : "")); }
};
const sum = (a, lo = 0, hi = a.length) => a.slice(lo, hi).reduce((x, y) => x + y, 0);
const manifests = {};
const load = async (id) => (manifests[id] ||= JSON.parse(await readFile(join(ROOT, `models/manifests/${id}.json`), "utf8")));

console.log("\nGPU memory, against the engine's own allocations");
{
  //        model          window  role      layers     MiB on the GPU
  const MEASURED = [
    ["qwen3.5-0.8b", 8192, "whole", 0, 24, 905.1],
    ["qwen3.5-0.8b", 32768, "whole", 0, 24, 1241.1],
    ["qwen3.5-0.8b", 8192, "worker", 8, 16, 182.4],
    ["qwen3.5-0.8b", 32768, "worker", 8, 16, 278.4],
    ["qwen3.5-4b", 8192, "worker", 8, 16, 641.2],
    ["qwen3.5-4b", 8192, "whole", 0, 32, 3583.3],
    ["qwen3.5-4b", 32768, "whole", 0, 32, 4463.5],
    ["qwen3-0.6b", 2048, "whole", 0, 28, 1056.4],
    ["qwen3-0.6b", 2048, "worker", 8, 16, 256.4],
    ["qwen3-0.6b", 8192, "whole", 0, 28, 2401.9],
    ["qwen3-0.6b", 8192, "worker", 8, 16, 641.9],
  ];
  for (const [id, ctx, role, lo, hi, mib] of MEASURED) {
    // marks: 0, because the measured runs saved no points to rewind to
    const s = specFromManifest(await load(id), { ctx, marks: 0 });
    const got = memoryFor(s, hi - lo, role === "whole", lo) / MIB;
    ok(`${id} at ${ctx}, ${role} [${lo}, ${hi}): ${mib} MiB`, Math.abs(got / mib - 1) < 0.01, `predicted ${got.toFixed(1)}`);
  }
}

console.log("\nthe shape of a hybrid model");
{
  const m = await load("qwen3.5-4b"), a = specFromManifest(m, { ctx: 8192 }), b = specFromManifest(m, { ctx: 131072 });
  ok("leaves the drafting block out of the layers", a.layers === 32 && m.meta["qwen35.block_count"] === 33);
  ok("every fourth layer is attention", a.kinds.every((k, i) => (k === "attention") === ((i + 1) % 4 === 0)));
  ok("a recurrent layer costs the same at 8K and at 128K", a.stateOf[0] === b.stateOf[0]);
  ok("an attention layer's K and V grow with the window, 4 KB a token", b.stateOf[3] - a.stateOf[3] === (131072 - 8192) * 4096);
  ok("8-bit K and V take 9/16 of the 16-bit ones", specFromManifest(m, { ctx: 8192, kv: "q8" }).stateOf[3] === a.stateOf[3] * 9 / 16);
  ok("a saved point costs recurrent layers their state and attention layers nothing",
    a.markOf[3] === 0 && specFromManifest(m, { ctx: 8192, marks: 5 }).stateOf[0] - specFromManifest(m, { ctx: 8192, marks: 1 }).stateOf[0] === 4 * a.markOf[0]);
  ok("work averages one per layer", Math.abs(sum(a.workOf) / a.layers - 1) < 1e-12);
  ok("a K buffer at 128K is the binding that limits an attention layer", b.bindOf[3] === 131072 * 1024 * 2 && b.bindOf[0] < b.bindOf[3]);
  ok("not loading the drafting block saves the host its weights, its K and V and its table",
    a.embedBytes - specFromManifest(m, { ctx: 8192, drafter: false }).embedBytes === a.draftBytes && a.draftBytes > 300 * MIB);
  ok("knows the window the model was trained for", contextMax(m) === 262144 && a.contextMax === 262144);
  ok("a lossless hop carries four bytes a number, a packed one two",
    a.wireBytes === 2560 * 4 && specFromManifest(m, { wire: "f16" }).wireBytes === 2560 * 2);
  ok("the embedding a host keeps in ordinary memory is counted", a.hostRamBytes === 248320 * 2560 * 34 / 32);
}

console.log("\nmodels made of experts");
{
  const m = moeManifest(), s = specFromManifest(m, { ctx: 32768 });
  ok("recognises the family", familyOf(m) === "hybrid" && s.layers === 40 && s.experts.count === 256 && s.experts.used === 8);
  ok("counts every expert in memory", s.expertBytesOf[10] === 3 * 256 * 512 * 2048 * 18 / 32, String(s.expertBytesOf[10]));
  ok("a layer whose experts the loader widens to 8 bits costs more", s.bytesOf[0] > s.bytesOf[10] && s.expertBytesOf[0] === (2 * 18 + 34) / 32 * 256 * 512 * 2048);
  ok("but a token reads only the eight it uses", s.readOf[8] < 0.12 * (s.bytesOf[8] + s.stateOf[8]) && s.weightsRead < 70e6, `${(s.weightsRead / 1e6).toFixed(1)}M`);
  ok("the whole room needs about 21 GB at 32K", Math.abs(roomBytes(s, 1) / GB - 21.2) < 0.4, (roomBytes(s, 1) / GB).toFixed(2));
}

console.log("\nsums and limits per layer");
{
  const s = specFromManifest(await load("qwen3.5-9b"), { ctx: 65536 });
  const { need } = layerSums(s);
  let good = true;
  for (let lo = 0; lo < s.layers; lo++) for (let hi = lo; hi <= s.layers; hi++) {
    if (Math.abs(need[hi] - need[lo] - sum(s.bytesOf, lo, hi) - sum(s.stateOf, lo, hi)) > 1) good = false;
    if (Math.abs(workFor(s, hi - lo, lo) - sum(s.workOf, lo, hi)) > 1e-9) good = false;
  }
  ok("running totals agree with adding layers up, for every range", good);

  const d = { id: "d", name: "D", msPerLayer: 1, budgetBytes: 2.2 * GB };
  const caps = s.bytesOf.map((_, i) => layerCap(s, d, false, i));
  ok("what a device holds depends on where its run starts", new Set(caps.slice(0, 20)).size > 1, caps.join(" "));
  ok("a run at its limit fits, and one layer more does not", caps.every((c, i) =>
    memoryFor(s, c, false, i) <= d.budgetBytes && (i + c === s.layers || memoryFor(s, c + 1, false, i) > d.budgetBytes)));
  const phone = { ...d, budgetBytes: 64 * GB, maxBindBytes: 64 * MIB };
  ok("a chip that cannot bind an attention layer's K stops before it", layerCap(s, phone, false, 0) === 3 && layerCap(s, phone, false, 3) === 0);
  ok("nobody hosts without memory for the embedding", canHost(s, { ...d, budgetBytes: 8 * GB }) && !canHost(s, { ...d, budgetBytes: 8 * GB, ramBytes: 0.3 * GB }));
  ok("nor when told not to, nor with too small a binding for the head",
    !canHost(s, { ...d, budgetBytes: 8 * GB, canHost: false }) && !canHost(s, { ...d, budgetBytes: 8 * GB, maxBindBytes: 512 * MIB }));
  ok("a chip with known memory speed is charged the head's bytes, not whole layers",
    hostOverheadMs(s, 1) === s.headRatio && hostOverheadMs(s, 1, { gbps: 200 }) === s.headRead / 200e6);
}

console.log("\nthe GPU probe's arithmetic");
{
  // What the probe reported on this project's laptop, and what the engine then took.
  const nvidia = { small: { ms: 0.187, weights: 21495808, stateMs: 0.016 }, large: { ms: 0.402, weights: 112721920, stateMs: 0.017 }, stateMs: { 16: 0.016, 32: 0.017 }, gbps: 244, stageMs: 1.9 };
  const radeon = { small: { ms: 1.773, weights: 21495808, stateMs: 0.076 }, large: { ms: 4.44, weights: 112721920, stateMs: 0.162 }, stateMs: { 16: 0.076, 32: 0.162 }, gbps: 30, stageMs: 2.6 };
  const TIMED = [["qwen3.5-0.8b", nvidia, 0.163, 8.0], ["qwen3.5-4b", nvidia, 0.494, 20.2], ["qwen3.5-0.8b", radeon, 1.521, 56.9], ["qwen3.5-4b", radeon, 5.572, 195]];
  for (const [id, probe, layer, token] of TIMED) {
    const s = specFromManifest(await load(id), { ctx: 4096 }), ms = msPerLayer(probe, s);
    const whole = probe.stageMs + s.layers * ms + hostOverheadMs(s, ms, probe);
    ok(`${id} on the ${probe === nvidia ? "RTX 3060" : "Radeon"}: ${layer} ms a layer, ${token} ms a token`,
      Math.abs(ms / layer - 1) < 0.35 && Math.abs(whole / token - 1) < 0.35, `says ${ms.toFixed(3)} and ${whole.toFixed(1)}`);
  }
  const s4 = specFromManifest(await load("qwen3.5-4b"), { ctx: 4096 }), s08 = specFromManifest(await load("qwen3.5-0.8b"), { ctx: 4096 });
  ok("a bigger model is never priced below a smaller one", msPerLayer(nvidia, s4) > msPerLayer(nvidia, s08));
  ok("a probe whose larger layer came out quicker still gives a usable number",
    msPerLayer({ ...nvidia, large: { ...nvidia.large, ms: 0.1 } }, s4) > 0);
  ok("no probe, no number", msPerLayer(null, s4) === null && speedFromProbe(null, s4) === null);
  ok("without WebGPU the probe answers null instead of failing", (await probeGpu()) === null);
}

console.log("\nremembered speeds");
{
  forgetSpeeds();
  ok("nothing remembered, nothing recalled", recallSpeed("nvidia ampere", "m") === null);
  rememberSpeed({ vendor: "nvidia", architecture: "ampere" }, "m", 0.5);
  ok("recalled per chip and model", recallSpeed("NVIDIA Ampere", "m") === 0.5 && recallSpeed("nvidia ampere", "other") === null && recallSpeed("amd gcn-5", "m") === null);
  rememberSpeed("nvidia ampere", "m", 0.7);
  ok("a similar measurement is averaged in", Math.abs(recallSpeed("nvidia ampere", "m") - 0.6) < 1e-9);
  rememberSpeed("nvidia ampere", "m", 6);
  ok("a very different one replaces it", recallSpeed("nvidia ampere", "m") === 6);
  for (const bad of [0, -1, NaN, Infinity, 1e9, null]) rememberSpeed("nvidia ampere", "m", bad);
  ok("nonsense is ignored", recallSpeed("nvidia ampere", "m") === 6);
  for (let i = 0; i < 100; i++) rememberSpeed("chip" + i, "m", 1 + i);
  ok("the list does not grow for ever", recallSpeed("chip99", "m") === 100 && recallSpeed("chip0", "m") === null);
  ok("a chip without a name has a key", gpuKey(null) === "unknown" && gpuKey({}) === "unknown");
  forgetSpeeds();
}

console.log("\nwhat a device should lend");
{
  const lend = (caps, deviceMemoryGB, kind) => { const p = suggestPledge({ caps, deviceMemoryGB, kind }); return { ...p, d: p.defaultBytes / GB, m: p.maxBytes / GB }; };
  const tier = { maxBufferSize: 2 * GB };
  ok("a 6 GB graphics card lends about 5", lend({ vendor: "nvidia", architecture: "ampere", ...tier }, 16).d === 5);
  ok("an integrated chip in a 16 GB laptop lends about 6, and at most half the memory", (({ d, m }) => d === 6 && m === 8)(lend({ vendor: "amd", architecture: "gcn-5", ...tier }, 16)));
  ok("in an 8 GB laptop, about 3", lend({ vendor: "intel", architecture: "xe", ...tier }, 8).d === 3);
  ok("a phone lends about 1.5", lend({ vendor: "qualcomm", architecture: "adreno-7xx", maxBufferSize: GB }, 8, "phone").d === 1.5);
  ok("an iPhone never offers more than Safari survives", lend({ vendor: "apple", maxBufferSize: GB }, null, "phone").m <= 1);
  ok("a card the driver has measured lends most of what it really has", (({ d, m }) => d > 4.5 && m < 6)(lend({ vendor: "nvidia", memoryBytes: 6 * GB }, null, "terminal")));
  ok("small buffers mean a small GPU, whatever its name", lend({ vendor: "nvidia", architecture: "ampere", maxBufferSize: 0.25 * GB }, 16).m <= 3);
  ok("a chip that hides its name still gets a safe answer", (({ d, m }) => d >= 2 && d <= 4 && m >= d)(lend({}, null)));
  ok("the default never exceeds the limit, and every answer gives a reason", ["computer", "phone", "terminal"].every((kind) =>
    [null, 1, 2, 4, 8, 16, 32].every((ram) => ["nvidia", "amd", "intel", "apple", "qualcomm", ""].every((vendor) =>
      [0.125, 0.25, 1, 2, 4].every((buf) => { const p = lend({ vendor, maxBufferSize: buf * GB }, ram, kind); return p.d > 0 && p.d <= p.m && p.why.endsWith("."); })))));
  ok("tells own memory from shared where the name allows", isIntegrated({ vendor: "nvidia", architecture: "ampere" }) === false
    && isIntegrated({ vendor: "amd", architecture: "gcn-5" }) === true && isIntegrated({ vendor: "intel", architecture: "xe-hpg" }) === false
    && isIntegrated({ vendor: "amd", architecture: "rdna-3" }) === null && isIntegrated({ vendor: "apple" }) === true);
}

console.log("\ntensors after loading");
{
  const n = 64 * 128;
  ok("4-bit blocks stay 4-bit, everything else quantised becomes 8-bit, floats stay 32-bit",
    gpuTensorBytes([2, [64, 128]]) === n * 18 / 32 && gpuTensorBytes([3, [64, 128]]) === n * 34 / 32 && gpuTensorBytes([14, [64, 128]]) === n * 34 / 32
    && gpuTensorBytes([8, [64, 128]]) === n * 34 / 32 && gpuTensorBytes([0, [64, 128]]) === n * 4 && gpuTensorBytes([0, [128]]) === 512);
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
