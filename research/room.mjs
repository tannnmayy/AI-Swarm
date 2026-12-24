// The real page in a real room, one Chrome per device on a chosen chip, driven through the interface only.
//   node research/room.mjs --devices=nvidia:2.6,amd:2.4 --model=qwen3.5-4b [--strategy=auto] [--ctx=auto] [--turns=3] [--think=1] [--kill=1:40|--reload=1:40|--reloadhost=40] [--long=8000] [--phone=1] [--shots=name] [--lan=1] [--budget=120]
import { launch, OURS, args, save } from "./lib.mjs"; import { spawn } from "node:child_process"; import path from "node:path"; import fs from "node:fs";
const PORT = 9600 + Math.floor(Math.random() * 300), srv = spawn(process.execPath, ["tools/serve.mjs", String(PORT)], { cwd: OURS, stdio: ["ignore", "pipe", "pipe"] });
await new Promise((r) => { srv.stdout.once("data", r); setTimeout(r, 3000); });
const GB = 2 ** 30, local = (u) => u.replace(/^https?:\/\/[^/]+/, `http://localhost:${PORT - 1}`), t0 = Date.now(), T = () => +((Date.now() - t0) / 1000).toFixed(1), say = (...a) => console.log(T() + "s", ...a), J = JSON.stringify;
const rec = { at: new Date().toISOString(), room: args.devices, model: args.model || "auto", answers: [] };
const specs = (args.devices || "nvidia:5").split(",").map((d) => { const [gpu, gb, kind] = d.split(":"); return { gpu, gb: +gb, kind }; }), dev = [], errs = [];
const stop = async () => { for (const d of dev) await d?.b.close().catch(() => {}); srv.kill(); };
setTimeout(async () => { say("BUDGET SPENT"); await dump(); await stop(); process.exit(2); }, (+args.budget || 150) * 1000).unref();
const st = (p, f = "s=>s") => p.evaluate(`(${f})(__room.state())`);
const until = async (p, f, what, ms = 90000) => { const t = Date.now(); for (;;) { if (await p.evaluate(f).catch(() => false)) return +((Date.now() - t) / 1000).toFixed(1); if (Date.now() - t > ms) throw new Error("waited too long for " + what); await new Promise((r) => setTimeout(r, 60)); } };
const dump = async () => { for (const d of dev) if (d) console.log(d.name, await d.p.evaluate(() => [__room.phase, document.querySelector("#log")?.innerText?.slice(0, 200), [...document.querySelectorAll(".toast")].map((t) => t.textContent), window.__log?.slice(-12)]).then(J, () => "gone")); };
async function open(i, url, back = null) {
  const s = specs[i], b = back?.b || await launch(s.gpu), name = `${["Desk", "Lab", "Old", "Pocket", "Spare"][i]} ${s.gpu}`;
  const ctx = back?.ctx || await b.newContext(s.kind === "phone" ? { ignoreHTTPSErrors: true, viewport: { width: 390, height: 780 }, isMobile: true, hasTouch: true, userAgent: "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36" } : { ignoreHTTPSErrors: true, viewport: { width: 1280, height: 820 } });
  if (!back) await ctx.addInitScript(([n, g]) => { localStorage.setItem("swarm-name", n); localStorage.setItem("swarm-lend", g); }, [name, String(s.gb)]);
  const p = back?.p || await ctx.newPage(); if (!back) { p.on("pageerror", (e) => errs.push(name + " " + String(e).slice(0, 300))); p.on("console", (m) => { if (m.type() === "error") errs.push(name + " " + m.text().slice(0, 300)); }); }
  dev[i] = { b, ctx, p, name }; if (back) await p.reload(); else await p.goto(url); if (i === 0 && !back) { await until(p, `/Using|can't/.test(document.getElementById("join-chip").textContent)`, "chip"); await p.click("#go"); }
  await until(p, `window.__room && !document.getElementById("work").hidden`, "being in the room", 30000);
  await p.evaluate(() => { window.__log = []; __room.on("log", (l) => __log.push(l.level[0] + ": " + l.text)); __room.on("toast", (t) => __log.push("toast: " + t.text));
    window.__line = []; let was = ""; const T0 = Date.now(); __room.on("change", (s) => { const n = s.phase + " " + (s.reading ? s.reading.kind + " " : "") + s.devices.filter((d) => d.range).map((d) => d.name[0] + ":" + (d.away ? "away" : d.load ? d.load.stage[0] + (d.load.stage === "download" ? Math.floor(d.load.pct / 50) * 50 : "") : "-")).join(","); if (n !== was) { was = n; __line.push([Date.now(), n]); } }); __room.on("log", (l) => __line.push([Date.now(), "# " + l.text.slice(0, 90)])); __room.on("toast", (l) => __line.push([Date.now(), "! " + l.text.slice(0, 60)]));
    new PerformanceObserver((l) => { for (const e of l.getEntries()) if (e.duration > 250) __line.push([Math.round(performance.timeOrigin + e.startTime), "~ busy " + Math.round(e.duration)]); }).observe({ type: "longtask", buffered: true }); });
  return p;
}
const shot = (i, n) => (args.shots ? dev[i].p.screenshot({ path: path.join(args.shotdir || OURS, `${args.shots}-${n}.png`) }).catch(() => {}) : null);
try {
  const A = await open(0, `http://localhost:${PORT - 1}/room.html`); say("host page in");
  // --lan: the others open the link as it is shared, over https at this computer's own address
  const shared = await st(A, "s=>s.link"), link = args.lan ? shared : local(shared); if (args.lan) say("others open", shared.split("#")[0]); await Promise.all(specs.slice(1).map((_, i) => open(i + 1, link)));
  await until(A, `__room.state().devices.length===${specs.length}`, "everyone"); say("everyone in", J(await st(A, "s=>s.devices.map(d=>[d.name,d.gpu?.label,(d.pledgeBytes/2**30).toFixed(1)])")));
  if (args.model) { await until(A, `document.querySelector('.model[data-id="${args.model}"]')`, "the model row"); await A.click(`.model[data-id="${args.model}"]`); }
  if (args.strategy) await A.evaluate((s) => __room.setStrategy(s), args.strategy); if (args.ctx) await A.click(`.ctx[data-ctx="${args.ctx}"]`); if (args.exact) await A.evaluate(() => __room.setExact(true));
  await until(A, `!document.querySelector('[data-act=start]').disabled`, "start"); await A.waitForTimeout(300); await shot(0, "setup"); const s0 = Date.now(); await A.click('[data-act="start"]');
  await until(A, `document.body.dataset.phase==="loading"`, "loading", 15000).then((s) => say("loading after", s)); await shot(0, "loading");
  await until(A, `document.body.dataset.phase==="ready"`, "ready", 120000); rec.startS = +((Date.now() - s0) / 1000).toFixed(1); say("ready", rec.startS + "s after start");
  let H = null, hi = 0; for (const [i, d] of dev.entries()) if (await d.p.evaluate(() => __room.isHost)) { H = d.p; hi = i; }
  say(J(await st(H, "s=>({host:s.devices.find(d=>d.isHost).name,window:s.context.window,wire:s.wire,plan:s.plan.predictedTps,cmp:s.plan.compare.map(c=>c.strategy+' '+(c.tokensPerSec||0).toFixed(1)).join(', '),d:s.devices.filter(d=>d.range).map(d=>[d.name,d.range,(d.usedBytes/2**30).toFixed(2),d.speed.msPerLayer?.toFixed(2)]),links:s.devices.filter(d=>d.link).map(d=>[d.link.rttMs,d.link.mbps,d.link.path])})")));
  Object.assign(rec, await st(H, "s=>({host:s.devices.find(d=>d.isHost).name,window:s.context.window,wire:s.wire,predicted:s.plan.predictedTps,devices:s.devices.filter(d=>d.range).map(d=>({name:d.name,gpu:d.gpu?.label,layers:d.range,GB:+(d.usedBytes/2**30).toFixed(2),msPerLayer:d.speed.msPerLayer}))})"));
  const qs = ["Hi! In two sentences, why is the sky blue?", "And at sunset?", "Write a tiny Python function that reverses a string.", "Which of my questions was about code? One short sentence."].slice(0, +(args.turns || 3));
  if (args.long) qs.unshift(doc(+args.long));
  const [who, after] = (args.kill || args.reload || "").split(":").map(Number); if (args.think) await A.evaluate(() => __room.setThink(true));
  for (let q = 0; q < qs.length; q++) {
    const P = dev[q % 2 && args.guests ? 1 : 0].p, t = Date.now(), n = 2 * (q + 1); if (qs[q].length > 20000) { const [head, tail] = [qs[q].slice(0, qs[q].lastIndexOf("\n\n")), qs[q].slice(qs[q].lastIndexOf("\n\n") + 2)]; await P.setInputFiles("#file-pick", [{ name: "logbook.txt", mimeType: "text/plain", buffer: Buffer.from(head) }]); await P.waitForSelector(".file"); say("attached", (await P.innerText("#files")).replace(/\n/g, " "), "|", await P.innerText("#meter")); await P.fill("#ask", tail); } else await P.fill("#ask", qs[q]); await P.press("#ask", "Enter");
    if ((args.kill || args.reload || args.reloadhost) && q === Math.min(1, qs.length - 1)) {
      const k = args.reloadhost ? hi : who; await until(H, `(__room.state().chat.at(-1)?.stats?.tokens||0)>${after || +args.reloadhost || 30}`, "words before the loss", 60000); say("losing", dev[k].name); await shot(0, "before");
      if (args.kill) { await dev[k].b.close(); dev[k] = null; } else { await open(k, link, dev[k]); say(dev[k].name, "is back"); }
      if (!args.reloadhost) { await dev[0].p.waitForTimeout(700); await shot(0, "recovering"); }
    }
    if (args.reloadhost && q === 1) { await H.waitForTimeout(+(args.settle||9000)); say("host page after reload", J(await H.evaluate(() => [__room.phase, __room.state().resume, document.body.innerText.slice(0, 200)]))); await shot(hi, "hostback"); break; }
    await until(A, `(()=>{const s=__room.state();const c=s.chat;return c.length>=${n}&&!c.at(-1).streaming&&s.phase==="ready"})()`, "answer " + q, +(args.patience || 110) * 1000);
    rec.answers.push(await A.evaluate(() => { const m = __room.state().chat.at(-1), s = m.stats; return { tokens: s.tokens, tokensPerSecond: s.tps, read: s.promptTokens, readMs: s.promptMs, guessed: s.guessed, stopped: m.stopped, text: m.text.slice(0, 200) }; }));
    say("Q" + q, J(await A.evaluate((t) => { const m = __room.state().chat.at(-1); return { a: m.text.slice(0, 160), think: m.thinking.length, ...m.stats, sampling: undefined, seed: undefined, stop: m.stopped }; }, t)), "wall", ((Date.now() - t) / 1000).toFixed(1));
  }
  await A.waitForTimeout(300); await shot(0, "end"); if (dev[1]) await shot(1, "end-guest");
  say("same on every page", (await Promise.all(dev.filter(Boolean).map((d) => d.p.evaluate(() => J2(__room.state().chat), 0).catch(() => d.p.evaluate(() => JSON.stringify(__room.state().chat.map((t) => t.text))))))).every((x, _, a) => x === a[0]));
  const H2 = dev[hi]?.p; if (H2) say(J(await H2.evaluate(() => { const s = __room.state(); return { stats: s.stats, ctx: [s.context.used, s.context.limit], arms: [...(__room.host?.guesser.speed || [])].map(([k, v]) => [k, +(v * 1000).toFixed(1)]), log: __log.filter((l) => !/^i: .* left|fine/.test(l)).slice(-10), gpu: __room.engine?.device?.__lastValidationError?.slice(0, 200) }; })));
  if (args.line) for (const [i, d] of dev.entries()) if (d && String(args.line).includes(i)) console.log(d.name + "\n  " + (await d.p.evaluate(() => __line)).sort((a, b) => a[0] - b[0]).map(([t, n]) => ((t - t0) / 1000).toFixed(1) + " " + n).join("\n  "));
  rec.recovered = (await dev[0].p.evaluate(() => __log.filter((l) => /back after/.test(l)))); rec.pageErrors = errs.length;
  rec.same = (await Promise.all(dev.filter(Boolean).map((d) => d.p.evaluate(() => JSON.stringify(__room.state().chat.map((t) => t.text)))))).every((x, _, a) => x === a[0]);
  if (args.out) save(args.out, { ...rec, note: args.note });
} catch (e) { say("STOPPED", String(e).slice(0, 400)); await dump(); await shot(0, "stopped"); }
finally { console.log("page errors:", errs.length ? [...new Set(errs)].slice(0, 8).join("\n  ") : "none"); await stop(); process.exit(0); }
function doc(tokens) {
  const S = ["The harbour master wrote that the tide rose at dawn and the boats left in pairs.", "Rope was counted twice and the lanterns were filled before noon.", "A letter from the north asked for salt, timber and patience.", "Later the wind turned and the nets came in heavy with silver fish.", "Nobody could say who had moved the marker stones by the river mouth.", "The clerk noted three barrels missing and drew a small angry face beside the line."];
  const lines = []; for (let i = 0; lines.length * 17 < tokens; i++) lines.push(`Day ${i + 1}. ${S[(i * 7) % S.length]}`); lines.splice(Math.floor(lines.length * 0.4), 0, "The password for the lighthouse door is PAPAYA-74.");
  return "Here is a logbook.\n\n" + lines.join("\n") + "\n\nWhat is the password for the lighthouse door? Answer with the password only.";
}
