// The Worker in Cloudflare's own runtime, on this computer, with real sockets.
//
//   npm test        in deploy/cloudflare-signal, after npm install
//
// The rules it follows are tested in tests/signal.test.mjs. What can only go wrong here is
// the Durable Object around them: sockets that are all the memory there is, and records
// that have to fit in what a socket may carry.

import { spawn, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const PORT = 8799, HERE = fileURLToPath(new URL(".", import.meta.url)), base = `127.0.0.1:${PORT}`;
const server = spawn(process.execPath, ["node_modules/wrangler/bin/wrangler.js", "dev", "--port", String(PORT), "--local"], { cwd: HERE, env: { ...process.env, CI: "1", WRANGLER_SEND_METRICS: "false" } });
let log = "";
for (const s of [server.stdout, server.stderr]) s.on("data", (d) => { log += d; });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
for (let i = 0; i < 80 && !/Ready on/.test(log); i++) await wait(500);

let pass = 0, fail = 0;
const ok = (name, good, more = "") => { if (good) pass++; else fail++; console.log(`  ${good ? "ok  " : "FAIL"} ${name}${good || !more ? "" : "  " + more}`); };

// one device: a socket, what it was told, and a way to wait for a kind of message
async function device(msg, room = "CF2345") {
  const ws = new WebSocket(`ws://${base}/signal?room=${room}`), got = [];
  ws.onmessage = (e) => got.push(JSON.parse(e.data));
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = () => j(new Error("could not connect")); });
  const say = (m) => ws.send(JSON.stringify(m));
  say({ t: "join", room, ...msg });
  return {
    ws, say,
    async next(t) {
      for (const end = Date.now() + 4000; Date.now() < end; await wait(20)) { const i = got.findIndex((m) => m.t === t); if (i >= 0) return got.splice(i, 1)[0]; }
      throw new Error(`no "${t}"`);
    },
  };
}
// what a device in a room of n others announces about itself
const facts = (n) => {
  const others = Array.from({ length: n }, (_, i) => "dabcdefgh" + i), each = (v) => Object.fromEntries(others.map((id) => [id, v]));
  return { v: 3, kind: "computer", gpu: { label: "NVIDIA RTX 30 series" }, rtts: each(12.3), mbps: each(41.5), measured: { "qwen3.5-4b": 0.51 }, probe: { small: { ms: 0.15 }, large: { ms: 0.5 } }, more: "x".repeat(60 * n) };
};

try {
  const a = await device({ id: "deviceA1", name: "PC", proof: "K", meta: facts(3) }), first = await a.next("welcome");
  ok("the first one in owns the room", first.owner === "deviceA1" && first.name === "PC");
  const b = await device({ id: "deviceB1", name: "PC", proof: "K", meta: facts(3) }), second = await b.next("welcome");
  ok("someone with the link walks in, under a name of its own", second.peers.length === 1 && second.name === "PC 2");
  ok("the first hears of it", (await a.next("peer-join")).id === "deviceB1");
  a.say({ t: "signal", to: "deviceB1", data: { sdp: "x".repeat(6000) } });
  ok("introductions are passed on", (await b.next("signal")).from === "deviceA1");

  const c = await device({ id: "deviceC1", name: "Phone" });
  await c.next("lobby");
  ok("without the link it knocks", (await a.next("knock")).name === "Phone");
  a.say({ t: "admit", id: "deviceC1" });
  ok("and is let in", (await c.next("welcome")).peers.length === 2);

  for (const n of [4, 15, 60]) {
    const meta = facts(n);
    a.say({ t: "meta", meta });
    ok(`${JSON.stringify(meta).length} bytes of facts fit and reach the others`, (await b.next("peer-meta").catch(() => ({}))).id === "deviceA1");
  }

  a.ws.close();
  ok("when the owner goes, the longest here takes over", (await b.next("owner")).id === "deviceB1");
  const back = await device({ id: "deviceA1", name: "PC", proof: "K", meta: facts(3) });
  ok("and gives it back when the owner returns", (await back.next("welcome")).owner === "deviceA1");

  const ice = await (await fetch(`http://${base}/ice`)).json();
  ok("/ice answers without a relay configured", ice.iceServers.length > 0 && ice.turn === false);
  ok("/healthz answers", (await (await fetch(`http://${base}/healthz`)).json()).ok === true);
} catch (e) { fail++; console.log("  FAIL " + e.message + "\n" + log.slice(-1500)); }

console.log(`\n${pass} passed, ${fail} failed\n`);
// wrangler starts the runtime as a child of its own
if (process.platform === "win32") spawnSync("taskkill", ["/PID", String(server.pid), "/T", "/F"]); else server.kill("SIGINT");
process.exit(fail ? 1 : 0);
