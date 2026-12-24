// How much background work keeps a waiting graphics chip at speed? Modes run interleaved, in rounds, because the clock drifts over seconds.
//   node research/clock.mjs --gpu=nvidia --range=8,32 --gap=90
import { spawn } from "node:child_process"; const smi = [], sp = spawn("nvidia-smi", ["--query-gpu=clocks.sm,power.draw,utilization.gpu,pstate,temperature.gpu", "--format=csv,noheader,nounits", "-lms", "400"]); sp.stdout.on("data", (d) => { for (const l of String(d).trim().split("\n")) smi.push([Date.now(), l.trim()]); }); sp.on("error", () => {});
import { serve, launch, OURS, args } from "./lib.mjs";
const T0 = Date.now(), s = await serve(OURS), b = await launch(args.gpu || "nvidia");
try {
  const p = await b.newPage(); p.on("console", (m) => console.error(((Date.now() - T0) / 1000).toFixed(1), m.text().slice(0, 200))); p.on("pageerror", (e) => console.log("ERR", String(e).slice(0, 300)));
  await p.goto(s.url + "/__blank.html");
  const res = await p.evaluate(async ({ model, range, gap, sec }) => {
    const { createEngine } = await import("/engine/factory.mjs"); const { getModel } = await import("/models/registry.mjs"); const { resolveDelivery } = await import("/models/delivery.mjs");
    const d = await resolveDelivery(getModel(model), { prefer: "mirror" }), E = await createEngine(d, { layerRange: range, maxSeq: 4096 }), dev = E.device, now = () => performance.now(), wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const x = new Float32Array(E.hidden).map((_, i) => Math.sin(i * .31) * .7);
    const mod = dev.createShaderModule({ code: `@group(0) @binding(0) var<storage,read_write> b: array<f32>; @compute @workgroup_size(256) fn wide(@builtin(global_invocation_id) g: vec3u) { var x = b[g.x]; for (var i = 0u; i < 20000u; i++) { x = x * 1.0001 + 0.5; } b[g.x] = x; } struct N { n: u32 }; @group(0) @binding(1) var<uniform> u: N; @compute @workgroup_size(1) fn thin(@builtin(global_invocation_id) g: vec3u) { var x = b[0]; let n = min(u.n, 3000000u); for (var i = 0u; i < n; i++) { x = x * 1.0001 + 0.5; } b[0] = x; }` });
    const pl = dev.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "wide" } }), buf = dev.createBuffer({ size: 4 * 256 * 2048, usage: GPUBufferUsage.STORAGE }), bg = dev.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
    const task = (groups) => { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pl); c.setBindGroup(0, bg); c.dispatchWorkgroups(groups); c.end(); dev.queue.submit([e.finish()]); return dev.queue.onSubmittedWorkDone(); };
    const cost = async (g) => { await task(g); const t = now(); let q; for (let i = 0; i < 100; i++) q = task(g); await q; return (now() - t) / 100; };
    const med = (a) => a.slice().sort((p, q) => p - q)[a.length >> 1], out = { gpu: E.caps.label, layers: E.layerCount };
    const pt = dev.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "thin" } }), ub = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), bt = dev.createBindGroup({ layout: pt.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }, { binding: 1, resource: { buffer: ub } }] });
    const thin = () => { const e = dev.createCommandEncoder(), c = e.beginComputePass(); c.setPipeline(pt); c.setBindGroup(0, bt); c.dispatchWorkgroups(1); c.end(); dev.queue.submit([e.finish()]); return dev.queue.onSubmittedWorkDone(); };
    const setN = (n) => dev.queue.writeBuffer(ub, 0, new Uint32Array([n]));
    setN(100000); await thin(); { const t = now(); let q; for (let i = 0; i < 40; i++) q = thin(); await q; out.thin100k = +((now() - t) / 40).toFixed(3); }
    const per = 100000 / out.thin100k; const g = 64 / await cost(64);
    let on = null; const loop = (kind, ms, depth) => { const me = on = {}; if (kind === "thin") setN(Math.round(per * ms)); const n = Math.max(1, Math.min(2048, Math.round(g * ms))); const lane = async () => { while (on === me) await (kind === "thin" ? thin() : task(n)); }; for (let i = 0; i < depth; i++) lane(); };
    const run = async (n) => { const a = []; for (let i = 0; i < n; i++) { await wait(gap); const t = now(); await E.runHidden(x, 5 + i % 50); a.push(now() - t); } return a; };
    { E.reset(); const a = []; for (let i = 0; i < 40; i++) { const t = now(); await E.runHidden(x, i); a.push(now() - t); } out.busy = +med(a.slice(10)).toFixed(1); }
    const modes = { off: null, "thin 1ms x2": ["thin", 1, 2], "thin 2ms x2": ["thin", 2, 2], "thin 4ms x1": ["thin", 4, 1], "wide 1ms x2": ["wide", 1, 2], "off again": null };
    out.stamps = []; for (const [k, m] of Object.entries(modes)) { console.log("mode " + k); if (m) loop(...m); out.stamps.push([k, Date.now()]); const a = await run(Math.round(sec * 1000 / (gap + 30))); on = null; const h = a.slice(a.length >> 1); out[k] = [+med(h).toFixed(1), +Math.max(...h).toFixed(0)]; await wait(20); }
    out.stamps.push(["end", Date.now()]);
    return out;
  }, { model: args.model || "qwen3.5-4b", range: (args.range || "8,32").split(",").map(Number), gap: +args.gap || 90, sec: +args.sec || 6 });
  const st = res.stamps; delete res.stamps; console.log(JSON.stringify(res)); for (let i = 0; i + 1 < st.length; i++) { const mid = (st[i][1] + st[i + 1][1]) / 2, w = smi.filter(([t]) => t > mid && t < st[i + 1][1]).map(([, l]) => l); console.log(st[i][0].padEnd(12), w.slice(-3).join(" | ")); }
} finally { await b.close(); s.srv.close(); sp.kill(); process.exit(0); }
