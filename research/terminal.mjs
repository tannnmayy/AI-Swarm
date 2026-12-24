// A real room: Chrome tab(s) plus this project's terminal device, real signalling, WebRTC and weights.
//   node research/terminal.mjs [--tab=amd:2.5] [--mem=4] [--model=qwen3.5-0.8b] [--strategy=auto] [--turns=2] [--gpu=nvidia] [--ctx=8192] [--leave=1]
import http from "node:http"; import { spawn } from "node:child_process"; import { pathToFileURL } from "node:url";
const { launch, OURS, args } = await import("./lib.mjs");
const { createStaticHandler } = await import(pathToFileURL(OURS + "/tools/static.mjs").href), { attachSignaling } = await import(pathToFileURL(OURS + "/tools/signal.mjs").href);
const handler = createStaticHandler(OURS), srv = http.createServer((q, r) => { if (q.url.startsWith("/__blank")) { r.setHeader("content-type", "text/html"); return r.end("<!doctype html><title>device</title>"); } handler(q, r); });
attachSignaling(srv, { log: false }); await new Promise((r) => srv.listen(0, "127.0.0.1", r));
const base = `http://localhost:${srv.address().port}`, link = base + "/__blank.html#room=TEST22&k=abc", [gpu, gb] = (args.tab || "amd:2.5").split(":"), out = {}, errs = [];
const b = await launch(gpu), p = await b.newPage(); p.on("pageerror", (e) => errs.push(String(e).slice(0, 300))); p.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errs.push(m.text().slice(0, 300)); });
const wait = async (f, what, ms = 150000) => { const t = Date.now(); for (;;) { if (await p.evaluate(f)) return; if (Date.now() - t > ms) throw new Error("timeout: " + what); await new Promise((r) => setTimeout(r, 200)); } };
let child = null, said = "";
try {
  await p.goto(link);
  await p.evaluate(async ({ gb, model, strategy, ctx }) => { const { Room } = await import("/room/room.js"); const room = window.room = new Room({ code: "TEST22", key: "abc", name: "tab", model, strategy, context: ctx }); window.logs = []; window.toasts = []; room.on("log", (l) => logs.push(l.level + ": " + l.text)); room.on("toast", (t) => toasts.push(t.text)); room.setSeed(7); await room.join({ pledgeBytes: gb * 2 ** 30 }); }, { gb: +gb, model: args.model || "qwen3.5-0.8b", strategy: args.strategy || "auto", ctx: args.ctx ? +args.ctx : "auto" });
  child = spawn(process.execPath, [OURS + "/native/join.mjs", link, "--gpu", args.gpu || "nvidia", "--memory", args.mem || "4", "--name", "terminal", "--plain", ...(args.ram ? ["--ram", args.ram] : []), ...(args.models ? ["--models", args.models] : [])], { stdio: ["ignore", "pipe", "pipe"] });
  child.stdout.on("data", (d) => (said += d)); child.stderr.on("data", (d) => (said += "[err] " + d)); const gone = new Promise((r) => child.on("exit", (c) => { out.exit = c; r(); }));
  await wait(() => room.peers.length === 1 && room.peers[0].ready && room.peers[0].meta?.probe, "terminal joined", 60000);
  await new Promise((r) => setTimeout(r, 3000));
  out.seen = await p.evaluate(() => { const d = room.state().devices.find((x) => !x.self); return { name: d.name, kind: d.kind, gpu: d.gpu, pledgeGB: +(d.pledgeBytes / 2 ** 30).toFixed(1), maxGB: +(d.maxPledgeBytes / 2 ** 30).toFixed(1), speed: d.speed, link: d.link }; });
  const t0 = Date.now(); await p.evaluate(() => room.start());
  await wait(() => room.phase === "ready", "ready", 240000); out.startS = +((Date.now() - t0) / 1000).toFixed(1);
  out.chain = await p.evaluate(() => { const s = room.state(); return { host: s.devices.find((d) => d.isHost)?.name, window: s.context.window, wire: s.wire, chain: s.devices.filter((d) => d.range).map((d) => `${d.name} ${d.gpu?.label} layers ${d.range[0]}-${d.range[1] - 1} ${d.speed.msPerLayer?.toFixed(2)} ms/layer`) }; });
  out.turns = [];
  for (const q of ["In two sentences, why is the sky blue?", "And at sunset?"].slice(0, +(args.turns || 2))) {
    const n = await p.evaluate(() => room.chat.length); await p.evaluate((q) => { room.ask(q); }, q);
    await wait(`room.chat.length >= ${n + 2} && !room.chat.at(-1).streaming && room.phase === "ready"`, "answer", +(args.patience || 120) * 1000);
    out.turns.push(await p.evaluate(() => { const t = room.chat.at(-1); return { a: t.text.slice(0, 220), ...t.stats }; }));
  }
  if (args.leave) { child.kill("SIGINT"); await new Promise((r) => setTimeout(r, 1500)); out.afterLeave = await p.evaluate(() => ({ peers: room.peers.length, phase: room.phase })); }
} catch (e) { out.error = String(e).slice(0, 900); out.state = await p.evaluate(() => ({ phase: room.phase, logs: logs.slice(-6), toasts: toasts.slice(-4) })).catch(() => null); }
finally { child?.kill(); await b.close().catch(() => {}); srv.close(); if (errs.length) out.errs = errs.slice(0, 5); console.log(JSON.stringify(out, null, 1)); console.log("--- what the terminal printed\n" + said.slice(0, 3500)); process.exit(0); }
