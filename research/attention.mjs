// Cost of reading at a given distance into a conversation, for one engine setting after another. Rows that were never written are zeros; the work is the same.
//   node research/attention.mjs --gpu=nvidia --model=qwen3.5-0.8b --at=0,32768,65536 --set='[{},{"attnPrefillSplits":16}]'
import { serve, launch, OURS, args } from "./lib.mjs";
const s = await serve(OURS), b = await launch(args.gpu || "nvidia");
try {
  for (const tune of JSON.parse(args.set || "[{}]")) { const p = await b.newPage(), warn = []; p.on("console", (m) => { if (/disabled|off/.test(m.text())) warn.push(m.text().slice(0, 160)); }); await p.goto(s.url + "/__blank.html");
    const r = await p.evaluate(async ({ model, at, tune, n, range }) => {
      const { createEngine } = await import("/engine/factory.mjs"); const { getModel } = await import("/models/registry.mjs"); const { resolveDelivery } = await import("/models/delivery.mjs"); const { loadManifest, shapeOf } = await import("/engine/manifest.mjs");
      const d = await resolveDelivery(getModel(model), { prefer: "mirror" }), sh = shapeOf(await loadManifest(model)), now = () => performance.now(); let err = null;
      const E = await createEngine(d, { layerRange: range || [0, sh.layers], hasEmbed: true, hasHead: !range, maxSeq: Math.max(...at) + 2048, tune }); E.device.addEventListener("uncapturederror", (e) => { err ||= e.error.message.slice(0, 200); });
      const ids = Array.from({ length: n }, (_, i) => 1000 + (i * 7919) % 50000), go = (q) => (range ? E.runPrompt(ids, q) : E.promptAlone(ids, q)), out = {};
      await go(0); for (const q of at) { const a = []; for (let k = 0; k < 3; k++) { const t = now(); await go(q); a.push(now() - t); } out[q] = +(Math.min(...a) / n).toFixed(3); }
      const c = E.core.attnPTCfg; return { ms: out, cfg: c && Object.fromEntries(Object.entries(c).filter(([, v]) => typeof v !== "object")), err };
    }, { model: args.model || "qwen3.5-0.8b", at: (args.at || "0,32768,65536").split(",").map(Number), tune, n: +(args.n || 512), range: args.range ? args.range.split(",").map(Number) : null });
    console.log(JSON.stringify(tune), JSON.stringify(r), warn.join(" | ")); await p.close(); }
} finally { await b.close(); s.srv.close(); process.exit(0); }
