// Whole rooms: several devices joining, planning, loading, talking, failing and coming
// back, with the real planner on a real model's manifest and a toy engine underneath.
//
// Run: node tests/room.test.mjs

import { FakeNet, FakeMesh } from "./helpers/net.mjs";
import { ToyEngine, ToyText } from "./helpers/toy.mjs";
import { Room } from "../room/room.js";
import { SAVED_POINTS } from "../room/conversation.js";
import { loadManifest } from "../engine/manifest.mjs";
import { specFromManifest, roomBytes } from "../scheduler/spec.js";
import { getModel } from "../models/registry.mjs";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

const MODEL = "qwen3.5-0.8b", MB = 2 ** 20;
const NEED = 1.01 * roomBytes(specFromManifest(await loadManifest(MODEL), { ctx: 8192, marks: SAVED_POINTS }), 1);
const shelf = new Map();
globalThis.localStorage = { getItem: (k) => shelf.get(k) ?? null, setItem: (k, v) => shelf.set(k, String(v)), removeItem: (k) => shelf.delete(k) };

// a GPU `slow` times slower than a good one, as scheduler/gpu-probe.mjs would describe it
const probe = (slow) => ({ small: { ms: 0.15 * slow, weights: 11e6, stateMs: 0.02 * slow }, large: { ms: 0.5 * slow, weights: 60e6, stateMs: 0.05 * slow }, stateMs: { 16: 0.02 * slow, 32: 0.05 * slow }, gbps: 150 / slow, stageMs: 0.4 * slow });

function device(net, id, { share = 1, slow = 1, answerLength = 40, vendor = "toy", spare = null, gb = null, kind = "computer", loadFails = null, model = MODEL, context = 8192, webgpu = true, delay = 0 } = {}) {
  const engines = [];
  const io = {
    config: async () => ({ delivery: "auto", models: null }),
    detectCaps: async () => (webgpu ? { webgpu: true, shaderF16: true, label: "Toy GPU " + id, vendor, architecture: "t1", integrated: false, maxBufferSize: 2 ** 32, maxStorageBufferBindingSize: 2 ** 31 } : { webgpu: false, shaderF16: false }),
    probeGpu: async () => probe(slow),
    text: async () => new ToyText(), spare: () => spare,
    deliver: async (m) => ({ ...getModel(m), delivery: { origin: "mirror" } }),
    createEngine: async (d, o) => {
      o.onProgress?.(0.5, 5, 10, "download");
      await null;
      if (loadFails) throw new Error(loadFails);
      const e = Object.assign(new ToyEngine({ ...o, delay, answerLength }), { exact: !!o.exact, offload: o.offload });
      engines.push(e);
      return e;
    },
  };
  const room = new Room({ code: "TEST22", name: id, model, context, kind, mesh: new FakeMesh(net, { id, name: id }), io });
  room._grace = () => 0;
  room.engines = engines; room.said = []; room.on("toast", (t) => room.said.push(t.text));
  const join = room.join.bind(room);
  room.join = () => join({ pledgeBytes: gb ? Math.round(gb * 2 ** 30) : Math.round(NEED * share) });
  return room;
}
const until = async (f, what, ms = 8000) => { const t = Date.now(); while (!f()) { if (Date.now() - t > ms) throw new Error("waited too long for " + what); await new Promise((r) => setTimeout(r, 5)); } };
const words = (room) => room.chat.map((t) => t.role[0] + ":" + t.thinking + "|" + t.text).join("\n");
async function open(n, opts = {}) {
  shelf.clear();                                        // a saved conversation belongs to one test
  const net = new FakeNet(), rooms = [];
  // long enough for the host's next status, which goes out at most every 180 ms
  const quiet = net.quiet.bind(net);
  net.quiet = async () => { await quiet(); await new Promise((r) => setTimeout(r, 230)); await quiet(); };
  for (let i = 0; i < n; i++) { const r = device(net, "device" + "ABCDEF"[i], { ...opts, ...(opts.each?.[i] || {}) }); await r.join(); rooms.push(r); }
  await net.quiet();
  for (const r of rooms) r.setSeed(5);
  return { net, rooms };
}
const talk = async (room, qs = [["Hello there.", false], ["And why is that?", true], ["Say more.", false]]) => { for (const [q, think] of qs) { room.setThink(think); await room.ask(q); await until(() => room.host ? !room.host.busy : true, "the answer"); } };

console.log("\none device");
const { rooms: [solo] } = await open(1);
await solo.start(); await talk(solo);
const REFERENCE = words(solo);
{
  const s = solo.state();
  ok("it runs the model alone", s.phase === "ready" && s.plan.chain.length === 1 && s.devices[0].range.join() === "0,24");
  ok("and answers", s.chat.length === 6 && s.chat.every((t) => (t.text || t.thinking).length > 0 && !t.streaming), REFERENCE.slice(0, 80));
  ok("the page is told what a person wants to know", s.context.window === 8192 && s.context.used > 0 && s.context.limit > 8000 && s.stats.tps > 0 && s.devices[0].gpu.label.startsWith("Toy") && s.model.label === getModel(MODEL).label);
}

console.log("\nthree devices that need each other");
{
  const { net, rooms: [a, b, c] } = await open(3, { share: 0.48 });
  await until(() => a.outlook, "the outlook");
  const row = a.state().models.find((m) => m.id === MODEL);
  ok("before starting, the room knows what it can hold", row.fits && row.devices >= 2 && a.state().models.find((m) => m.id === "qwen3.5-9b").shortBytes > 0, JSON.stringify(row));
  const seen = new Set(); b.on("change", (s) => seen.add(s.phase)); b.on("token", () => seen.add("words"));
  await a.start(); await talk(a); await net.quiet();
  ok("the model is split", a.state().plan.chain.length >= 2 && a.state().devices.filter((d) => d.range).length >= 2, JSON.stringify(a.state().plan?.ranges));
  ok("the words are the ones one device writes", words(a) === REFERENCE);
  ok("everyone sees the same talk", words(b) === REFERENCE && words(c) === REFERENCE, words(b).slice(0, 60));
  ok("and the same room", b.state().phase === "ready" && b.state().host === a.id && JSON.stringify(b.state().plan.ranges) === JSON.stringify(a.state().plan.ranges));
  ok("the others watched it work", seen.has("words") && seen.has("ready"), [...seen].join());
  b.setThink(false); b.ask("What about from here?"); await until(() => a.chat.length === 8 && !a.host.busy, "a question from another device"); await net.quiet();
  ok("anyone can ask, under their own name", a.chat[6].by === "deviceB" && a.chat[7].text.length > 0 && words(b) === words(a));
  const late = device(net, "deviceD"); await late.join(); await net.quiet();
  ok("someone who arrives later sees the whole talk", words(late) === words(a) && late.state().phase === "ready");

  // orders from someone with no right to give them
  const before = a.state().plan.chain.join();
  c.mesh.send(b.id, { t: "deal", deal: 9, model: MODEL, ctx: 8192, range: [0, 1], enc: "f32" }); c.mesh.send(b.id, { t: "please-leave" }); c.mesh.send(a.id, { t: "clear" }); c.mesh.send(b.id, { t: "host-is", id: c.id });
  c.mesh.send(a.id, { t: "ready", deal: a.dealNo }); c.mesh.send(b.id, { t: "token", id: a.chat[7].id, parts: [{ kind: "answer", text: "forged" }] });
  await net.quiet();
  ok("a guest cannot deal, evict, clear, take over or put words in the room's mouth", a.chat.length === 8 && b.phase === "ready" && b.hostId === a.id && !words(b).includes("forged") && a.state().plan.chain.join() === before);
}

console.log("\na device leaves in the middle");
for (const how of ["while an answer is written", "while a prompt is read", "with nothing going on", "because the host asked it to"]) {
  const { net, rooms: [a, b, c] } = await open(3, { share: 0.55 });
  await a.start();
  const victim = [b, c].find((r) => a.order.includes(r.id));
  if (how === "with nothing going on") { a.setThink(false); await a.ask("Hello there."); victim.leave(); await until(() => a.phase === "ready" && !a.order.includes(victim.id), "mending"); }
  else {
    let n = 0; const kind = how.includes("prompt") ? "prompt" : "step", old = victim.mesh.onFrameOut;
    victim.mesh.onFrameOut = () => { if (++n === (kind === "prompt" ? 2 : 20)) { if (how.includes("asked")) a.dropWorker(victim.id); else victim.leave(); } old?.(); };
    a.setThink(false); await a.ask("Hello there.");
  }
  a.setThink(true); await a.ask("And why is that?"); a.setThink(false); await a.ask("Say more."); await net.quiet();
  ok(`${how}: the words do not change`, words(a) === REFERENCE && a.phase === "ready", a.phase + " " + a.said.join("; "));
  ok(`${how}: the layers moved`, !a.order.includes(victim.id) && a.state().plan.ranges.at(-1)[1] === 24);
}

console.log("\na device comes back");
{
  const { net, rooms: [a, b, c] } = await open(3, { share: 0.5 });
  await a.start();
  const victim = [b, c].find((r) => a.order.includes(r.id)), range = a.ranges.get(victim.id).join();
  a._grace = () => 3000;
  let back = null, n = 0;
  victim.mesh.onFrameOut = () => { if (++n === 15) { victim.leave(); back = device(net, victim.id, { share: 0.5 }); setTimeout(() => back.join(), 60); } };
  const phases = new Set(); a.on("change", (s) => { phases.add(s.phase); if (s.phase === "waiting") phases.add("away:" + s.devices.some((d) => d.away?.until)); });
  await talk(a); await net.quiet();
  ok("a reloaded page takes its layers up again", a.ranges.get(victim.id)?.join() === range && back.engine?.lo === +range.split(",")[0]);
  ok("the room said it was waiting, and for whom", phases.has("waiting") && phases.has("away:true"), [...phases].join());
  ok("and the words are still the same", words(a) === REFERENCE);
  ok("the devices that stayed kept their layers loaded", a.engines.length === 1 + 0 || a.engines.length === 2, String(a.engines.length));

  // the host itself: its conversation is on this computer
  const text = words(a);
  a.leave(); await net.quiet();
  ok("without its host the room says so", back.phase === "idle" && back.said.some((t) => /host left/i.test(t)));
  const a2 = device(net, a.id, { share: 0.5 }); net.owner = a.id; await a2.join(); await net.quiet();
  ok("the host's page finds its conversation again", words(a2) === text && a2.state().chat.length === 6);
  await until(() => a2.phase === "ready", "the room starting by itself"); await net.quiet();
  ok("and starts the room again without being asked", a2.isHost && back.phase === "ready" && a2.seed === 5);
  a2.setThink(false); await a2.ask("Where were we?"); await net.quiet();
  ok("and carries on from it", a2.chat.length === 8 && words(a2).startsWith(text) && a2.host.convo.fed.length > 300);
  const whole = words(a2);

  // the host's tab dies in the middle of an answer: no goodbye, only what was stored on the way
  a2._savedAt = 0; const cut = a2.ask("Tell me more about that."); cut?.catch?.(() => {});
  await until(() => (a2.chat.at(-1)?.role === "assistant" && a2.chat.at(-1).streaming && a2.chat.at(-1).text.length > 3) || !a2.host.busy, "some words");
  a2._savedAt = 0; a2._save(); const stored = shelf.get("aiswarm-room"); a2.leave(); await net.quiet(); shelf.set("aiswarm-room", stored);
  const a3 = device(net, a.id, { share: 0.5 }); net.owner = a.id; await a3.join(); await until(() => a3.phase === "ready", "the third start"); await net.quiet();
  ok("a tab that died mid-answer loses only the end of it", words(a3).startsWith(whole) && a3.chat.length === 10 && a3.chat[9].stopped === "failed" && a3.chat[9].text.length > 0);
  await a3.regenerate(); await net.quiet();
  ok("and the answer can be had again", a3.chat.length === 10 && a3.chat[9].stopped === null && a3.phase === "ready", JSON.stringify(a3.chat.at(-1)).slice(0, 120));
}

console.log("\nthe host leaves for good");
{
  const { net, rooms: [a, b, c] } = await open(3, { share: 0.9 });
  await a.start(); a.setThink(false);
  await a.ask("Hello there.", { files: [{ name: "log.txt", text: "The tide rose at dawn." }] }); await net.quiet();
  const text = words(b);
  for (const r of [b, c]) { clearTimeout(r._heir); const old = r._succeed.bind(r); r._succeed = (w) => { r.took = true; return old(w); }; }
  const real = globalThis.setTimeout; globalThis.setTimeout = (f, ms, ...x) => real(f, ms === 12000 ? 300 : ms, ...x);
  a.leave(); await net.quiet(); globalThis.setTimeout = real;
  ok("the others keep the talk on screen", words(b) === text && b.phase === "idle" && b.state().chat.length === 2);
  await until(() => [b, c].some((r) => r.isHost && r.phase === "ready"), "a successor"); await net.quiet();
  const h = [b, c].find((r) => r.isHost), g = h === b ? c : b;
  ok("another device takes over by itself", h && g.phase === "ready" && g.hostId === h.id);
  h.setThink(false); g.ask("Where were we?"); await until(() => h.chat.length === 4 && !h.host.busy, "an answer"); await net.quiet();
  const held = new ToyText().decode(h.host.convo.fed);
  ok("and the talk goes on where it was, for everyone", words(h).startsWith(text) && words(g) === words(h) && held.includes("Hello there.") && held.includes("Where were we?"));
  ok("a document that went with the host is named, not made up", held.includes('<document name="log.txt">') && held.includes("on a device that has left"));
}

console.log("\nwhen things do not fit");
{
  const { rooms: [a] } = await open(1, { share: 0.4 });
  await a.start();
  ok("a room that is too small says how much is missing", a.phase === "idle" && a.said.some((t) => /needs about [\d.]+ GB more/.test(t)), a.said.join());
  const { rooms: [x, y, z] } = await open(3, { share: 0.62, each: { 1: { loadFails: "out of memory" } } });
  x.settings.think = false;
  await x.start(); await x.ask("Hello there.");
  ok("a device that cannot load is planned around", x.phase === "ready" && !x.order.includes(y.id) && x.order.includes(z.id) && x.chat.length === 2, x.phase + " " + x.said.join("; "));
  const { net, rooms: [p, q] } = await open(2, { share: 1.2, each: { 1: { webgpu: false } } });
  await p.start(); await net.quiet(); q.ask("Can I still talk?"); await until(() => p.chat.length === 2 && !p.host.busy, "an answer"); await net.quiet();
  ok("a device without WebGPU is a guest that can still talk", q.state().devices.find((d) => d.self).role === "guest" && words(q) === words(p));
}

console.log("\nthe same arithmetic everywhere");
{
  const { net, rooms: [a, b, c] } = await open(3, { share: 0.55, each: { 0: { vendor: "nvidia" }, 1: { vendor: "amd" }, 2: { vendor: "amd" } } });
  await a.start(); a.setThink(false); const now = () => a.order.map((id) => [a, b, c].find((r) => r.id === id).engine.exact);
  ok("a room with an NVIDIA chip and others uses what they have in common", now().length > 1 && now().every(Boolean));
  await a.ask("Hello there."); [b, c].find((r) => a.order.includes(r.id)).leave(); await until(() => a.phase === "ready" && a.order.length > 0 && a.chain && !a.chain.dead, "mending"); await a.ask("And why is that?");
  ok("and keeps to it when layers move", now().every(Boolean));
  const { rooms: [x, y] } = await open(2, { share: 0.7, vendor: "nvidia" });
  await x.start();
  ok("a room of NVIDIA chips alone keeps the fast way", x.engine.exact === false && (!x.order.includes(y.id) || y.engine.exact === false));
}

console.log("\na model kept partly outside the cards");
{
  // Qwen3.6 35B: three devices with 6 GB cards and memory to spare, then two
  const big = "qwen3.6-35b", GB = 2 ** 30, spare = { ram: 12 * GB, disk: false };
  const { net, rooms: [a, b, c] } = await open(3, { model: big, context: "auto", spare, gb: 5.2 });
  await a.start(); await until(() => [a, b, c].some((r) => r.isHost && r.phase === "ready"), "the start"); await net.quiet();
  const h = [a, b, c].find((r) => r.isHost), at = (id) => [a, b, c].find((r) => r.id === id);
  ok("the room starts, and says where the experts are", h.spill.length > 0 && h.state().plan.why.some((w) => /experts/.test(w)), JSON.stringify([h.spill, h.said]));
  ok("only the devices that have to are told to", h.order.every((id) => { const e = at(id).engine; return !!e.offload === h.spill.includes(id) && (!e.offload || (e.offload.ramBytes === spare.ram && e.offload.budgetBytes === Math.round(5.2 * GB))); }));
  ok("nothing is guessed while experts have to be fetched", h.host.guesser.arms.length === 1);
  h.setThink(false); await h.ask("Hello there.");
  const lost = [a, b, c].find((r) => r !== h && h.order.includes(r.id)) || [a, b, c].find((r) => r !== h);
  lost.leave(); await net.quiet(); await until(() => h.phase === "ready" && !h.order.includes(lost.id), "mending"); await h.ask("Still there?");
  ok("after losing one, the rest still find a way", h.phase === "ready" && h.isHost && h.chat.length === 4 && h.ranges.get(h.order.at(-1))[1] === 40, h.said.join("; "));
}

console.log("\nwho hosts");
{
  const { net, rooms: [slow, fast] } = await open(2, { share: 1.3, each: { 0: { slow: 12 } } });
  await slow.start(); await until(() => fast.phase === "ready", "the hand-over"); await net.quiet();
  ok("the fastest device is given the model, whoever pressed Start", fast.isHost && !slow.isHost && slow.state().host === fast.id && slow.phase === "ready");
  slow.ask("Hello there."); await until(() => fast.chat.length === 2 && !fast.host.busy, "an answer"); await net.quiet();
  ok("and the one who pressed it talks to it", slow.chat.length === 2 && slow.chat[1].text.length > 0);
  ok("a hidden tab counts as slower than it was", (() => { fast.mesh.meta.hidden = true; const s = fast.specs.get(MODEL + "|8192"); const [d] = fast._devices(MODEL, s); fast.mesh.meta.hidden = false; const [e] = fast._devices(MODEL, s); return Math.abs(d.msPerLayer / e.msPerLayer - 3) < 1e-6; })());
}

console.log("\ndocuments");
{
  const { net, rooms: [a, b] } = await open(2, { share: 0.7 });
  await a.start(); a.setThink(false);
  const text = "The harbour master wrote that the tide rose at dawn. ".repeat(40);
  b.setThink(false); b.ask("What did the harbour master write?", { files: [{ name: "log\n\"book\".txt", text }] });
  await until(() => a.chat.length === 2 && !a.host.busy, "an answer about it"); await net.quiet();
  const held = new ToyText().decode(a.host.convo.fed), q = a.host.convo.turns[0];
  ok("a guest's document reaches the model, before the question", held.includes(text.trim()) && held.indexOf("What did the harbour") > held.indexOf("</document>"));
  ok("its name cannot break out of its frame", held.includes(`<document name="log book .txt">`), held.slice(0, 160));
  ok("the others see its name and size, not its text", b.chat[0].files[0].chars === text.length && !JSON.stringify(b.chat).includes("harbour master wrote") && !("text" in b.chat[0].files[0]));
  await a.editTurn(q.id, "Who wrote it?"); await net.quiet();
  ok("changing the question keeps the document", new ToyText().decode(a.host.convo.fed).includes(text.trim()) && a.chat.length === 2 && b.chat[0].text === "Who wrote it?" && b.chat[0].files.length === 1);
  await a.ask("", { files: [{ name: "x", text: "y" }] });
  ok("a document alone is a question too", /summarise this document/i.test(a.chat[2].text));
  const sent = []; const old = a.mesh.broadcast.bind(a.mesh); a.mesh.broadcast = (m) => { if (m.t === "chat") sent.push(m.chat.length); return old(m); };
  await a.ask("One more."); await net.quiet();
  ok("a new question does not send the whole talk again", sent.length > 0 && Math.max(...sent) <= 2 && words(b) === words(a), sent.join());
}

console.log("\na new chat, a stop, another try");
{
  const { net, rooms: [a, b] } = await open(2, { share: 0.7, delay: 1, answerLength: 300 });
  await a.start(); a.setThink(false);
  const p = a.ask("Tell me a long story."); await until(() => a.chat.at(-1)?.text.length > 8, "the first words"); b.stop(); await p; await net.quiet();
  ok("anyone can stop an answer", a.chat[1].stopped === "stopped" && a.phase === "ready" && b.chat[1].stopped === "stopped");
  const first = a.chat[1].text; await a.regenerate(); await net.quiet();
  ok("another try replaces it everywhere", a.chat.length === 2 && a.chat[1].text !== first && words(b) === words(a));
  b.editTurn(a.chat[0].id, "Tell me a short one."); await until(() => a.chat[0].text === "Tell me a short one." && !a.host.busy, "the edit"); await net.quiet();
  ok("a question can be changed from any device", words(b) === words(a) && a.chat.length === 2);
  await a.newChat(); await net.quiet();
  ok("a new chat is new for everyone", a.chat.length === 0 && b.chat.length === 0 && a.state().context.used === 0);
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
