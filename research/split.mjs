// The adapter's promises, on a real GPU: a split chain gives the solo answer bit for bit (f32 between the parts),
// guessing ahead gives the plain answer, and rewinding to a saved point repeats what was said.
//   node research/split.mjs --gpu=nvidia --model=qwen3.5-0.8b --cuts=10 [--ctx=4096] [--long=700]
import { serve, launch, OURS, args } from "./lib.mjs";
const s = await serve(OURS), b = await launch(args.gpu || "nvidia");
try {
  const p = await b.newPage(); const errs = [];
  p.on("pageerror", (e) => errs.push(String(e).slice(0, 400))); p.on("console", (m) => { if (m.type() === "error") errs.push(m.text().slice(0, 300)); });
  await p.goto(s.url + "/__blank.html");
  const r = await p.evaluate(async ({ model, cuts, ctx, long, n }) => {
    const out = {}, now = () => performance.now();
    const { createEngine } = await import("/engine/factory.mjs"); const { textFromGGUF } = await import("/engine/text.mjs");
    const { getModel } = await import("/models/registry.mjs"); const { resolveDelivery } = await import("/models/delivery.mjs");
    const { loadManifest, shapeOf } = await import("/engine/manifest.mjs");
    const d = await resolveDelivery(getModel(model), { prefer: "mirror" }), sh = shapeOf(await loadManifest(model));
    const T = await textFromGGUF(d);
    let t0 = now();
    const solo = await createEngine(d, { layerRange: [0, sh.layers], hasEmbed: true, hasHead: true, maxSeq: ctx });
    out.soloLoadS = +((now() - t0) / 1000).toFixed(1); out.gpu = solo.caps.label;
    const chat = (q) => [T.special("<|im_start|>"), ...T.encode("user\n" + q), T.special("<|im_end|>"), ...T.encode("\n"), T.special("<|im_start|>"), ...T.encode("assistant\n"), T.special("<think>"), ...T.encode("\n\n"), T.special("</think>"), ...T.encode("\n\n")];
    const story = "The history of computing is a story of many small steps. People built machines to count, to weave and to guide ships, and each one taught the next builder something new. ";
    const prompt = chat((long ? story.repeat(Math.ceil(long / 32)) + "\n\n" : "") + "Explain what a hash map is in two sentences.");
    out.promptTokens = prompt.length;
    const greedy = (c) => (c.ids ? c.ids[0] : c.indexOf(Math.max(...c)));
    const A = { ids: [] };
    { solo.reset(); await solo.promptAlone(prompt.slice(0, 32), 0); solo.reset();
      t0 = now(); await solo.promptAlone(prompt.slice(0, -1), 0); out.soloPromptMs = Math.round(now() - t0);
      let c = await solo.stepAlone(prompt.at(-1), prompt.length - 1); let pos = prompt.length; t0 = now();
      while (A.ids.length < n) { const t = greedy(c); A.ids.push(t); if (t === T.special("<|im_end|>")) break; c = await solo.stepAlone(t, pos++); }
      out.soloTps = +(A.ids.length / ((now() - t0) / 1000)).toFixed(1); out.text = T.decode(A.ids); }
    // the solo engine driven through frames: what a one-device room with exact replay would hold
    const chain = []; const edges = [0, ...cuts, sh.layers];
    t0 = now();
    for (let i = 0; i + 1 < edges.length; i++) chain.push(await createEngine(d, { layerRange: [edges[i], edges[i + 1]], hasEmbed: i === 0, hasHead: i === 0, maxSeq: ctx }));
    out.chainLoadS = +((now() - t0) / 1000).toFixed(1); out.chain = edges.join("-");
    const [host, ...rest] = chain;
    const lap = async (id, pos) => { let h = await host.embedRun(id, pos); for (const w of rest) h = await w.runHidden(h, pos); return h; };
    const frame = async (ids, pos) => { let h = await host.runPrompt(ids, pos); for (const w of rest) h = await w.runPrompt(h, pos); return h; };
    const eq = (x, y) => { let m = 0; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); return m; };
    // 1. bits: the same frames through one engine and through the chain
    const W = Math.min(256, prompt.length), hs1 = await (solo.reset(), solo.runPrompt(prompt.slice(0, W), 0));
    chain.forEach((e) => e.reset()); const hs2 = await frame(prompt.slice(0, W), 0);
    out.frameDiff = eq(hs1, hs2);
    const l1 = await solo.embedRun(prompt[W] ?? 100, W), l2 = await lap(prompt[W] ?? 100, W); out.lapDiff = eq(l1, l2);
    // 2. the whole answer through the chain, in frames, with drafts filled
    chain.forEach((e) => e.reset()); let pos = 0, last;
    t0 = now();
    for (let i = 0; i < prompt.length; i += 256) { const f = prompt.slice(i, i + 256), h = await frame(f, i); host.fillDrafts(h, prompt, i, i, f.length); last = h.slice((f.length - 1) * sh.hidden); pos = i + f.length; }
    out.chainPromptMs = Math.round(now() - t0);
    const MARK = 7; chain.forEach((e) => { e.mark(MARK); });
    const plain = async () => { const ids = []; let h = last, q = prompt.length; while (ids.length < n) { const t = greedy(await host.topFromHidden(h)); ids.push(t); if (t === T.special("<|im_end|>")) break; h = await lap(t, q++); } return ids; };
    t0 = now(); const B = await plain(); out.chainTps = +(B.length / ((now() - t0) / 1000)).toFixed(1);
    const same = (x, y) => { const k = Math.min(x.length, y.length); for (let i = 0; i < k; i++) if (x[i] !== y[i]) return `differs at ${i}`; return "same"; };
    out.chainVsSolo = same(A.ids, B);
    // 3. back to the saved point, again
    chain.forEach((e) => e.rewind(MARK)); chain.forEach((e) => e.mark(MARK)); out.posAfterRewind = chain.map((e) => e.pos).join();
    const C = await plain(); out.rewindVsFirst = same(B, C);
    // 4. guessing ahead from the same point
    if (host.canDraft) {
      chain.forEach((e) => e.rewind(MARK)); const ids = [], pick = Object.assign((c) => greedy(c), { gpu: { kind: "topk", k: 64, temp: 1 } });
      host.setHidden(last); let next = greedy(await host.topFromHidden(last)); ids.push(next); host.setHidden(last); host.pos = prompt.length;
      let laps = 0, acc = 0; t0 = now();
      const trunk = { preTrunk: true, runTrunk: async (tokens, q, pre) => { laps++; let h = pre?.hs || await host.runVerify(tokens, q); for (const w of rest) h = await w.runVerify(h, q); return h; }, onReject: async (k) => { for (const w of rest) w.undoTo(k + 1); } };
      while (ids.length < B.length && next !== T.special("<|im_end|>")) { const got = await host.guess(next, pick, 3, trunk); acc += got.length - 1; for (const t of got) ids.push(t); next = got.at(-1); const e = ids.indexOf(T.special("<|im_end|>")); if (e >= 0) { ids.length = e + 1; break; } }
      out.guessTps = +(ids.length / ((now() - t0) / 1000)).toFixed(1); out.guessVsPlain = same(B, ids); out.guess = `${ids.length} tokens in ${laps} laps, ${acc} guessed right`;
    }
    // 5. saved points do not grow with the conversation
    out.markMB = chain.map((e) => +([...e.marks.values()][0]?.bufs?.reduce((a, x) => a + x.size, 0) / 2 ** 20 || 0).toFixed(1));
    out.gpuErr = [solo, ...chain].map((e) => e.device.__lastValidationError).filter(Boolean).map((x) => x.slice(0, 300));
    return out;
  }, { model: args.model || "qwen3.5-0.8b", cuts: (args.cuts || "10").split(",").map(Number), ctx: +(args.ctx || 4096), long: +(args.long || 0), n: +(args.n || 60) });
  console.log(JSON.stringify({ ...r, ...(errs.length ? { errs: errs.slice(0, 4) } : {}) }, null, 1));
} catch (e) { console.log(JSON.stringify({ error: String(e).slice(0, 1200) })); } finally { await b.close(); s.srv.close(); }
