// A share of the 35B with every expert on the card, and the same share with most of them in the computer's memory: same bits?
//   node research/spill.mjs --range=0,6 --vram=2.2 --ram=4
import { serve, launch, OURS, args } from "./lib.mjs";
const s = await serve(OURS), b = await launch(args.gpu || "nvidia");
try {
  const out = {};
  for (const how of (args.how || "card,ram").split(",")) { const p = await b.newPage(); p.on("pageerror", (e) => console.log("ERR", String(e).slice(0, 300))); p.on("console", (m) => { if (/error|warn/.test(m.type()) && !/404|powerPref/.test(m.text())) console.log("@", m.text().slice(0, 300)); }); await p.goto(s.url + "/__blank.html");
    out[how] = await p.evaluate(async ({ how, range, vram, ram }) => {
      const { createEngine } = await import("/engine/factory.mjs"); const { getModel } = await import("/models/registry.mjs"); const { resolveDelivery } = await import("/models/delivery.mjs"), now = () => performance.now(), GB = 2 ** 30;
      const d = await resolveDelivery(getModel("qwen3.6-35b"), { prefer: "mirror" }); let t = now(), err = null;
      const E = await createEngine(d, { layerRange: range, hasEmbed: range[0] === 0, maxSeq: 4096, offload: how === "ram" ? { budgetBytes: vram * GB, ramBytes: ram * GB } : null }); E.device.addEventListener("uncapturederror", (e) => { err ||= e.error.message.slice(0, 200); });
      const r = { loadS: +((now() - t) / 1000).toFixed(1), where: E.where, heap: Math.round((performance.memory?.usedJSHeapSize || 0) / 2 ** 20) }, D = E.hidden, h = (a) => { let x = 0; const u = new Uint32Array(a.buffer, a.byteOffset, a.length); for (let i = 0; i < u.length; i++) x = Math.imul(x ^ u[i], 16777619) >>> 0; return x; };
      let seed = 5; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, x = (n) => Float32Array.from({ length: n * D }, () => (rnd() - .5) * 2);
      E.reset(); t = now(); const P = await E.runPrompt(x(200), 0); r.promptMs = Math.round(now() - t); r.prompt = h(P); const ms = []; let y; for (let i = 0; i < 40; i++) { t = now(); y = await E.runHidden(x(1), 200 + i); ms.push(now() - t); } r.steps = h(y); r.stepMs = +ms.sort((a, b) => a - b)[20].toFixed(2);
      const V = await E.runVerify(x(4), 240); r.verify = h(V); const st = E.experts?.stats; if (st) r.stats = JSON.stringify(st).slice(0, 200); r.err = err; r.mark = (() => { E.mark(3, 244); E.rewind(3); return E.pos; })(); return r;
    }, { how, range: (args.range || "0,6").split(",").map(Number), vram: +(args.vram || 2.2), ram: +(args.ram || 4) }); console.log(how, JSON.stringify(out[how])); await p.close(); }
  if (out.card && out.ram) console.log("same bits:", ["prompt", "steps", "verify"].map((k) => k + " " + (out.card[k] === out.ram[k])).join(", "));
} finally { await b.close(); s.srv.close(); process.exit(0); }
