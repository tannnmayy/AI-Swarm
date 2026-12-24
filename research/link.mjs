// Raw data-channel throughput between two Chrome processes, by message size, how much is queued at once, and number of connections.
//   node research/link.mjs [--gpuA=nvidia --gpuB=amd] [--mb=12]
import http from "node:http"; import { launch, args } from "./lib.mjs"; 
const srv = http.createServer((q, r) => { r.setHeader("content-type", "text/html"); r.end("<!doctype html>x"); }); await new Promise((r) => srv.listen(0, "127.0.0.1", r)); const url = `http://localhost:${srv.address().port}/`;
const A = await launch(args.gpuA || "nvidia"), B = await launch(args.gpuB || "amd");
try {
  const a = await (await A.newContext()).newPage(), b = await (await B.newContext()).newPage(); await a.goto(url); await b.goto(url);
  const setup = () => { window.pcs = {}; window.make = async (k, n) => { const L = pcs[k] = []; for (let i = 0; i < n; i++) { const pc = new RTCPeerConnection(); const ch = pc.createDataChannel("x", { negotiated: true, id: 5, ordered: true }); ch.binaryType = "arraybuffer"; const ice = []; pc.onicecandidate = (e) => e.candidate && ice.push(e.candidate.toJSON()); L.push({ pc, ch, ice }); } }; };
  await a.evaluate(setup); await b.evaluate(setup);
  const link = async (k, n) => { await a.evaluate(([k, n]) => make(k, n), [k, n]); await b.evaluate(([k, n]) => make(k, n), [k, n]);
    const gather = (p, k) => p.evaluate(async (k) => { for (const l of pcs[k]) while (l.pc.iceGatheringState !== "complete") await new Promise((r) => setTimeout(r, 20)); return pcs[k].map((l) => ({ sdp: l.pc.localDescription.toJSON() })); }, k);
    await a.evaluate(async (k) => { for (const l of pcs[k]) await l.pc.setLocalDescription(await l.pc.createOffer()); }, k); const off = await gather(a, k);
    await b.evaluate(async ([k, off]) => { for (let i = 0; i < off.length; i++) { const l = pcs[k][i]; await l.pc.setRemoteDescription(off[i].sdp); await l.pc.setLocalDescription(await l.pc.createAnswer()); } }, [k, off]); const ans = await gather(b, k);
    await a.evaluate(async ([k, ans]) => { for (let i = 0; i < ans.length; i++) await pcs[k][i].pc.setRemoteDescription(ans[i].sdp); for (const l of pcs[k]) while (l.ch.readyState !== "open") await new Promise((r) => setTimeout(r, 10)); }, [k, ans]); };
  const run = async (n, size, high, mb) => { const k = `${n}/${size}/${high}`; await link(k, n);
    const got = b.evaluate(([k, want]) => new Promise((res) => { let g = 0, t0 = 0, worst = 0, last = 0; const line = []; for (const l of pcs[k]) l.ch.onmessage = (e) => { const t = performance.now(); if (!t0) t0 = last = t; worst = Math.max(worst, t - last); last = t; g += e.data.byteLength; if (g >= want) res({ ms: Math.round(t - t0), worst: Math.round(worst) }); }; setTimeout(() => res({ ms: null, got: +(g / 2 ** 20).toFixed(1), worst: Math.round(worst) }), 9000); }), [k, mb * 2 ** 20]);
    await a.evaluate(async ([k, size, high, total]) => { let left = total; const buf = new Uint8Array(size), L = pcs[k]; const pump = () => { while (left > 0) { const l = L.reduce((x, y) => (y.ch.bufferedAmount < x.ch.bufferedAmount ? y : x)); if (l.ch.bufferedAmount + size > high) return; l.ch.send(buf); left -= size; } }; for (const l of L) { l.ch.bufferedAmountLowThreshold = high >> 1; l.ch.onbufferedamountlow = pump; } pump(); const t = setInterval(() => { pump(); if (left <= 0) clearInterval(t); }, 5); }, [k, size, high, mb * 2 ** 20]);
    const r = await got; await a.evaluate((k) => pcs[k].forEach((l) => l.pc.close()), k); await b.evaluate((k) => pcs[k].forEach((l) => l.pc.close()), k); return `${n} conn, ${size} B msgs, ${high >> 10} KB queued: ${r.ms ? ((mb * 8 * 1.048576) / (r.ms / 1000)).toFixed(0) + " Mbit/s" : "only " + r.got + " MB in 9 s"}, longest silence ${r.worst} ms`; };
  const mb = +(args.mb || 8); for (const [n, s, h] of JSON.parse(args.set)) console.log(await run(n, s, h, mb));
} finally { await A.close(); await B.close(); srv.close(); process.exit(0); }
