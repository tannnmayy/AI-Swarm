// Does an answer continue as it would have, after a device has left and its layers were
// rebuilt somewhere else?
//
//   node research/drift.mjs --model=qwen3.5-0.8b [--from=nvidia --to=amd] [--cuts=12,8] [--exact=1] [--q=0,8] [--out=file.jsonl]
//
// The original answer is written by a host with layers [0, A) and a worker with [A, L), both
// on the chip `from`. Then the worker leaves. For each case below its layers, or all layers
// from B on, are rebuilt from the recorded tokens and run on, the way the room does it:
// prompts as the same runs, single tokens as checked runs of 16, which give the same bits
// as one at a time. Every position gets the original's tokens, so each is a comparison of
// its own.
//
//   expected changes   for one position: the share of random numbers u for which the two
//                      distributions pick different tokens. Summed over positions and
//                      scaled to a million it measures rare changes without waiting for them.
//
// exact=1 is the room's "same answer on any chip": every chip uses the same prompt kernels.
// Without it NVIDIA chips read prompts with faster 8-bit ones.

import { serve, launch, args, save } from "./lib.mjs";

const FROM = args.from || "nvidia", TO = args.to || "amd", MODEL = args.model || "qwen3.5-0.8b", [A, B] = (args.cuts || "12,8").split(",").map(Number);
const [q0, q1] = (args.q || "0,8").split(",").map(Number), EXACT = args.exact === "1", G = +(args.tokens || 160), F = +(args.leave || 40);
// Larger models: only one engine besides the host's stays loaded, or a 6 GB card runs out.
const KEEP = !/4b|9b/.test(MODEL);
const BOOK = "The harbour town had one road in and one road out, and for eleven months of the year the second was closed by snow. People kept their boats upside down on the beach and their quarrels short, because there was nobody else to talk to. In the spring the road opened, and with it came traders, letters and the travelling dentist. The schoolteacher kept a list of everyone who left and everyone who came back, and by the end of her life the second list was four names shorter than the first. ";
const QS = ["Why is the sky blue?", BOOK.repeat(3) + "\n\nWhat did the schoolteacher keep, and what did it show?", "Explain how a bicycle stays upright.", BOOK.repeat(4) + "\n\nWrite a different ending for this story.",
  "What causes ocean tides?", BOOK.repeat(2) + "\n\nSummarise this in three sentences.", "How does a refrigerator work?", BOOK.repeat(5) + "\n\nWhy were quarrels kept short? Explain with examples.",
  "Write a short story about a lighthouse keeper.", BOOK.repeat(3) + "\n\nTranslate the first two sentences into French.", "Give three tips for learning a new language.", BOOK.repeat(4) + "\n\nList every person mentioned and what they do.",
  "Compare tea and coffee.", BOOK.repeat(2) + "\n\nContinue the story.", "Plan a one-day trip to the mountains.", BOOK.repeat(5) + "\n\nWhat would change if the road stayed open all year?"];
// the settings two kinds of answers are written with (the models' own recommendations)
const SAMPLING = { plain: { temperature: 0.7, topP: 0.8, topK: 20 }, thinking: { temperature: 1, topP: 0.95, topK: 20 } };

const s = await serve(), chrome = { [FROM]: await launch(FROM) };
if (TO !== FROM) chrome[TO] = await launch(TO);
const pages = {};
for (const [gpu, b] of Object.entries(chrome)) {
  const p = pages[gpu] = await b.newPage();
  p.on("pageerror", (e) => console.log("page error:", String(e).slice(0, 300)));
  await p.goto(s.url + "/__blank.html");
  await p.evaluate(async ({ MODEL, EXACT, SAMPLING }) => {
    const { createEngine } = await import("/engine/factory.mjs"), { getModel } = await import("/models/registry.mjs"), { resolveDelivery } = await import("/models/delivery.mjs"), { textFromGGUF } = await import("/engine/text.mjs");
    const { loadManifest, shapeOf } = await import("/engine/manifest.mjs"), S = await import("/room/sampling.js"), W = await import("/room/wire.js"), w = window;
    const d = await resolveDelivery(getModel(MODEL), { prefer: "mirror" });
    w.L = shapeOf(await loadManifest(MODEL)).layers;
    w.f16 = (x) => W.unpackWire(W.packWire(x, "f16"), "f16");
    w.pack = (f) => { const u = new Uint8Array(f.buffer, f.byteOffset, f.byteLength); let r = ""; for (let i = 0; i < u.length; i += 32768) r += String.fromCharCode.apply(null, u.subarray(i, i + 32768)); return btoa(r); };
    w.open = (t) => { const r = atob(t), u = new Uint8Array(r.length); for (let i = 0; i < r.length; i++) u[i] = r.charCodeAt(i); return new Float32Array(u.buffer); };
    w.engines = {};
    w.engine = async (lo, hi) => (w.engines[lo + "-" + hi] ||= await createEngine(d, { layerRange: [lo, hi], hasEmbed: lo === 0, hasHead: lo === 0, maxSeq: 2048, exact: EXACT }));
    w.drop = (lo, hi) => { w.engines[lo + "-" + hi]?.dispose(); delete w.engines[lo + "-" + hi]; };
    w.text = async () => (w.T ||= await textFromGGUF(d));
    // Everything through one device: the prompt in runs of 256, the rest in checked runs of 16.
    w.run = async (E, src, P, N) => {
      const D = E.hidden, out = new Float32Array(N * D), at = (a, b) => (src instanceof Float32Array ? src.subarray(a * D, b * D) : src.slice(a, b));
      E.reset();
      for (let p = 0; p < P; p += 256) out.set(await E.runPrompt(at(p, Math.min(P, p + 256)), p), p * D);
      for (let p = P; p < N; p += 16) out.set(await E.runVerify(at(p, Math.min(N, p + 16)), p), p * D);
      return out;
    };
    w.writeOriginal = async (q, seed, A, G) => {
      const T = await w.text(), sp = (n) => T.special(n), H = await w.engine(0, A), K = await w.engine(A, w.L), D = H.hidden;
      const prompt = [sp("<|im_start|>"), ...T.encode("system\nYou are a helpful assistant."), sp("<|im_end|>"), ...T.encode("\n"), sp("<|im_start|>"), ...T.encode("user\n" + q), sp("<|im_end|>"), ...T.encode("\n"), sp("<|im_start|>"), ...T.encode("assistant\n"), sp("<think>"), ...T.encode("\n\n"), sp("</think>"), ...T.encode("\n\n")];
      H.reset(); K.reset();
      let h; for (let p = 0; p < prompt.length; p += 256) h = await K.runPrompt(await H.runPrompt(prompt.slice(p, p + 256), p), p);
      h = h.slice(h.length - D);
      const ids = prompt.slice();
      for (let n = 0; n < G; n++) { const t = S.sampleToken(await H.topFromHidden(h), SAMPLING.plain, { seed, pos: ids.length }); if (t === sp("<|im_end|>")) break; h = await K.runHidden(await H.embedRun(t, ids.length), ids.length); ids.push(t); }
      return { ids, P: prompt.length };
    };
    w.scores = async (h, from, to) => { const E = await w.engine(0, w.A), D = E.hidden, out = []; for (let p = from; p < to; p++) out.push(await E.topFromHidden(h.slice(p * D, (p + 1) * D))); return out; };
    const miss = (a, b) => { let i = 0, j = 0, ca = a.probs[0], cb = b.probs[0], u = 0, m = 0; while (i < a.ids.length && j < b.ids.length) { const x = Math.min(ca, cb); if (a.ids[i] !== b.ids[j]) m += Math.max(0, x - u); u = Math.max(u, x); if (ca <= cb) { i++; ca += a.probs[i] ?? 0; } else { j++; cb += b.probs[j] ?? 0; } } return m; };
    // h, base: final hidden states of a recovered chain and of the original, all positions
    w.compare = async (h, base, from, to, seed) => {
      const D = h.length / to, X = await w.scores(base, from, to), Y = await w.scores(h, from, to), r = { positions: 0, exact: 0, largest: 0, greedy: 0, sampled: 0, plain: [], thinking: [] };
      for (let k = 0; k < to - from; k++) {
        let same = true; for (let i = (from + k) * D; i < (from + k + 1) * D; i++) if (h[i] !== base[i]) { same = false; break; }
        const x = X[k], y = Y[k], at = new Map(Array.from(y.ids, (id, j) => [id, y.vals[j]])), o = { seed, pos: from + k + 1 };
        x.ids.forEach((id, j) => { if (at.has(id)) r.largest = Math.max(r.largest, Math.abs(at.get(id) - x.vals[j])); });
        r.positions++; if (same) r.exact++;
        if (x.ids[0] !== y.ids[0]) r.greedy++;
        if (S.sampleToken(x, SAMPLING.plain, o) !== S.sampleToken(y, SAMPLING.plain, o)) r.sampled++;
        for (const how of ["plain", "thinking"]) r[how].push(same ? 0 : +miss(S.nucleus(x, SAMPLING[how]), S.nucleus(y, SAMPLING[how])).toPrecision(4));
      }
      return r;
    };
  }, { MODEL, EXACT, SAMPLING });
}
const X = pages[FROM], Y = pages[TO], t0 = Date.now(), log = (...a) => console.log(((Date.now() - t0) / 1000).toFixed(0) + "s", ...a);
try {
  await X.evaluate((A) => { window.A = A; }, A);
  const qs = [];
  for (let i = q0; i < q1; i++) qs.push({ i, seed: 1000 + i, ...(await X.evaluate(([q, seed, A, G]) => window.writeOriginal(q, seed, A, G), [QS[i], 1000 + i, A, G])) });
  log("originals", qs.map((q) => `${q.P}+${q.ids.length - q.P}`).join(" "));
  // one share, on one chip, for every question: src "ids" or a list of hidden states
  const share = async (page, lo, hi, src, { round = false, keep = false } = {}) => {
    const out = [];
    for (const [k, q] of qs.entries()) out.push(await page.evaluate(async ([lo, hi, src, P, N, round]) => { const h = await window.run(await window.engine(lo, hi), typeof src === "string" ? window.open(src) : src, P, N); return window.pack(round ? window.f16(h) : h); }, [lo, hi, src === "ids" ? q.ids : src[k], q.P, q.ids.length, round]));
    if (!keep) await page.evaluate(([lo, hi]) => window.drop(lo, hi), [lo, hi]);
    return out;
  };
  const L = await X.evaluate(() => window.L);
  const cutA = await share(X, 0, A, "ids", { keep: true }), cutA16 = await share(X, 0, A, "ids", { keep: true, round: true });
  const orig = await share(X, A, L, cutA, { keep: true }), orig16 = await share(X, A, L, cutA16, { round: true, keep: true });
  log("original chains done");
  const rows = [];
  const judge = async (name, got, base) => {
    const total = { positions: 0, exact: 0, largest: 0, greedy: 0, sampled: 0 }, each = [];
    for (const [k, q] of qs.entries()) {
      const r = await X.evaluate(async ([h, b, from, to, seed]) => window.compare(window.open(h), window.open(b), from, to, seed), [got[k], base[k], q.P + F, q.ids.length, q.seed]);
      for (const f of ["positions", "exact", "greedy", "sampled"]) total[f] += r[f];
      total.largest = Math.max(total.largest, r.largest);
      each.push({ q: q.i, plain: r.plain, thinking: r.thinking });
    }
    const per = (how) => +(1e6 * each.flatMap((e) => e[how]).reduce((a, b) => a + b, 0) / total.positions).toFixed(1);
    const row = { model: MODEL, from: FROM, to: TO, exactKernels: EXACT, cuts: [A, B], case: name, ...total, largest: +total.largest.toPrecision(2), perMillion: per("plain"), perMillionThinking: per("thinking") };
    log(JSON.stringify(row)); rows.push({ at: new Date().toISOString(), ...row, each });
  };
  const other = TO === FROM ? [] : [["other chip", Y]];
  for (const [who, page] of [["same chip", X], ...other]) {
    await judge(`${who}, same cut, exact numbers`, await share(page, A, L, cutA, { keep: true }), orig);
    await judge(`${who}, same cut, rounded`, await share(page, A, L, cutA16, { round: true }), orig16);
  }
  // the host now ends at layer B; it keeps its engine for the output head
  if (!KEEP) await X.evaluate(([a, b]) => window.drop(a, b), [A, L]);
  const cutB = await share(X, 0, B, "ids", { keep: true }), cutB16 = await share(X, 0, B, "ids", { round: true });
  for (const [who, page] of [["same chip", X], ...other]) {
    await judge(`${who}, cut moved, exact numbers`, await share(page, B, L, cutB, { keep: true }), orig);
    await judge(`${who}, cut moved, rounded`, await share(page, B, L, cutB16, { round: true }), orig16);
    const mid = await share(page, B, A, cutB, { round: true });
    await judge(`${who}, cut moved, rounded where it was`, await share(page, A, L, mid, { round: true }), orig16);
  }
  if (args.out) for (const r of rows) save(args.out, r);
  log("done");
} catch (e) { console.log("STOPPED", String(e).slice(0, 700)); }
finally { for (const b of Object.values(chrome)) await b.close(); s.srv.close(); process.exit(0); }
