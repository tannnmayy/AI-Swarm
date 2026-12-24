// How fast a long prompt goes in, and what limits it.
//   node research/read.mjs --gpu=nvidia --model=qwen3.5-4b --n=8192 --tune='{"prefillUbatch":512}' [--mode=alone|frames|hidden] [--width=256] [--range=0,32]
import { serve, launch, OURS, args } from "./lib.mjs";
const s = await serve(OURS), b = await launch(args.gpu || "nvidia");
try {
  const p = await b.newPage(); p.on("pageerror", (e) => console.log("ERR", String(e).slice(0, 300))); await p.goto(s.url + "/__blank.html");
  console.log(JSON.stringify(await p.evaluate(async ({ model, n, tune, mode, width, range, seg }) => {
    const { createEngine } = await import("/engine/factory.mjs"); const { getModel } = await import("/models/registry.mjs"); const { resolveDelivery } = await import("/models/delivery.mjs"); const { loadManifest, shapeOf } = await import("/engine/manifest.mjs");
    const d = await resolveDelivery(getModel(model), { prefer: "mirror" }), sh = shapeOf(await loadManifest(model)), now = () => performance.now(); let err = null, t0 = now();
    const full = !range, E = await createEngine(d, { layerRange: range || [0, sh.layers], hasEmbed: full || range[0] === 0, hasHead: full, maxSeq: n + 512, tune }); E.device.addEventListener("uncapturederror", (e) => { err ||= e.error.message.slice(0, 200); });
    const loadS = (now() - t0) / 1000, ids = Array.from({ length: n }, (_, i) => 1000 + (i * 7919) % 50000), x = mode === "hidden" ? new Float32Array(width * E.hidden).map((_, i) => Math.sin(i * .37) * .6) : null;
    const go = (at, m) => (mode === "alone" ? E.promptAlone(ids.slice(at, at + m), at) : mode === "frames" ? E.runPrompt(ids.slice(at, at + m), at) : E.runPrompt(m === width ? x : x.subarray(0, m * E.hidden), at));
    await go(0, Math.min(width, 256)); E.reset();
    const rows = []; let t = now(), from = 0; const start = t;
    for (let at = 0; at < n; at += width) { await go(at, Math.min(width, n - at)); if (at + width - from >= seg || at + width >= n) { const m = now(); rows.push(Math.round((at + width - from) / ((m - t) / 1000))); t = m; from = at + width; } }
    const total = Math.round(n / ((now() - start) / 1000)); let after = null;
    if (full) { let c = await E.stepAlone(5, n); for (let i = 0; i < 10; i++) c = await E.stepAlone(c.ids[0], n + 1 + i); const t1 = now(); for (let i = 0; i < 30; i++) c = await E.stepAlone(c.ids[0], n + 11 + i); after = +(30 / ((now() - t1) / 1000)).toFixed(1); }
    return { gpu: E.caps.label, model, mode, width, tune, loadS: +loadS.toFixed(1), total, per: rows.join(" "), writeAfter: after, dp4a: E.core.prefillDp4a, err };
  }, { model: args.model || "qwen3.5-4b", n: +(args.n || 8192), tune: args.tune ? JSON.parse(args.tune) : undefined, mode: args.mode || "alone", width: +(args.width || 256), range: args.range ? args.range.split(",").map(Number) : null, seg: +(args.seg || 1024) })));
} finally { await b.close(); s.srv.close(); process.exit(0); }
