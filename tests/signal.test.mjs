// Who gets into a room, who owns it, and what each device is told. The rules first
// (tools/signal-core.mjs, shared by both servers), then the Node server over real sockets.
//
// Run: node tests/signal.test.mjs

import { createServer } from "node:http";
import WebSocket from "ws";
import * as core from "../tools/signal-core.mjs";
import { attachSignaling, signalStats } from "../tools/signal.mjs";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

// a room kept the way either server keeps it: records only, nothing remembered between calls
class Table {
  constructor() { this.m = []; this.n = 0; this.told = {}; this.now = 1000; }
  _apply(self, { out = [], patch = {}, drop = [] }) {
    for (const [id, p] of Object.entries(patch)) Object.assign(this.m.find((x) => x.id === id) || {}, p);
    for (const { to, msg } of out) (this.told[to === "me" ? self : to] ||= []).push(msg);
    for (const id of drop) if (id !== self || !this.replacing) this.leave(id);
  }
  join(msg) {
    const r = core.join(this.m, { room: "ROOM22", ...msg }, { now: this.now++, makeId: () => "auto" + (++this.n) + "xxx" });
    if (!r.me) return r.out[0].msg;
    this.m = this.m.filter((x) => !r.drop.includes(x.id));
    this.m.push(r.me);
    this._apply(r.me.id, { out: r.out, patch: r.patch });
    return r.me;
  }
  say(id, msg) { this._apply(id, core.message(this.m, id, msg, "ROOM22")); }
  leave(id) { const g = this.m.find((x) => x.id === id); this.m = this.m.filter((x) => x !== g); if (g) this._apply(null, core.left(this.m, g, { now: this.now++ })); }
  last(id, t) { return (this.told[id] || []).filter((m) => m.t === t).at(-1); }
}

console.log("\nthe door");
{
  const T = new Table();
  const a = T.join({ id: "deviceA1", name: "Asha", proof: "K" });
  ok("the first one in owns the room", a.owner && a.admitted && T.last("deviceA1", "welcome").owner === "deviceA1");
  const b = T.join({ id: "deviceB1", name: "Ben", proof: "K" });
  ok("someone with the link walks in", b.admitted && !b.owner && T.last("deviceB1", "welcome").peers.length === 1);
  ok("and the others hear about it", T.last("deviceA1", "peer-join").id === "deviceB1");
  const c = T.join({ id: "deviceC1", name: "Chitra" });
  ok("someone with only the code waits outside", !c.admitted && T.last("deviceC1", "lobby").owner.name === "Asha");
  ok("the owner is asked, nobody else", T.last("deviceA1", "knock").name === "Chitra" && !T.last("deviceB1", "knock"));
  T.say("deviceC1", { t: "signal", to: "deviceA1", data: { sdp: 1 } });
  ok("nothing can be sent from outside", !T.last("deviceA1", "signal"));
  T.say("deviceB1", { t: "admit", id: "deviceC1" });
  ok("only the owner can open the door", !T.m.find((x) => x.id === "deviceC1").admitted);
  T.say("deviceA1", { t: "admit", id: "deviceC1" });
  ok("let in, the newcomer hears who is here", T.last("deviceC1", "welcome").peers.length === 2 && T.last("deviceB1", "peer-join").id === "deviceC1");
  const d = T.join({ id: "deviceD1", name: "Dev", proof: "wrong" });
  T.say("deviceA1", { t: "deny", id: "deviceD1" });
  ok("a wrong key does not open it, and no means no", !d.admitted && !!T.last("deviceD1", "denied") && !T.m.some((x) => x.id === "deviceD1"));
  T.say("deviceA1", { t: "door", open: true });
  ok("the owner can leave the door open", T.join({ id: "deviceE1", name: "Esha" }).admitted);
  T.say("deviceB1", { t: "remove", id: "deviceE1" });
  T.say("deviceA1", { t: "remove", id: "deviceC1" });
  ok("only the owner can show someone out", T.m.some((x) => x.id === "deviceE1") && !T.m.some((x) => x.id === "deviceC1") && !!T.last("deviceC1", "removed"));
}

console.log("\ncoming back");
{
  const T = new Table();
  T.join({ id: "deviceA1", name: "Asha", proof: "K" }); T.join({ id: "deviceB1", name: "Ben", proof: "K" }); T.join({ id: "deviceC1", name: "Chitra", proof: "K" });
  T.leave("deviceA1");
  ok("when the owner goes, the longest here takes over", T.last("deviceC1", "owner").id === "deviceB1");
  const a = T.join({ id: "deviceA1", name: "Asha", proof: "K" });
  ok("and gives it back when the owner's page reloads", a.owner && T.last("deviceC1", "owner").id === "deviceA1" && T.m.filter((x) => x.owner).length === 1);
  T.leave("deviceA1");
  const z = T.join({ id: "deviceA1", name: "Not Asha", proof: "other" });
  ok("someone else using that name does not get it", !z.owner && !z.admitted);
  T.leave("deviceA1"); T.now += 11 * 60 * 1000;
  ok("nor does the owner after too long", !T.join({ id: "deviceA1", name: "Asha", proof: "K" }).owner);
  const again = T.join({ id: "deviceC1", name: "Chitra", proof: "K" });
  ok("a reload replaces its own old socket", again.id === "deviceC1" && T.m.filter((x) => x.id === "deviceC1").length === 1);
  const thief = T.join({ id: "deviceC1", name: "Thief", proof: "nope" });
  ok("nobody else can take a name that is in use", thief.id !== "deviceC1" && T.m.filter((x) => x.id === "deviceC1").length === 1);
}

console.log("\nnames");
{
  const T = new Table();
  const [a, b, c] = ["A1", "B1", "C1"].map((x) => T.join({ id: "device" + x, name: "Windows PC", proof: "K" }));
  ok("devices with the same name are told apart", a.name === "Windows PC" && b.name === "Windows PC 2" && c.name === "Windows PC 3");
  ok("and each hears its own", T.last("deviceB1", "welcome").name === "Windows PC 2" && T.last("deviceA1", "peer-join").name === "Windows PC 3");
  T.leave("deviceB1");
  ok("a reload gets the same one back", T.join({ id: "deviceB1", name: "Windows PC", proof: "K" }).name === "Windows PC 2" && T.join({ id: "deviceC1", name: "Windows PC 3", proof: "K" }).name === "Windows PC 3");
}

console.log("\nlimits");
{
  const T = new Table();
  for (let i = 0; i < core.MAX_ROOM; i++) T.join({ id: `device${String(i).padStart(3, "0")}`, name: "d" + i, proof: "K" });
  ok("a room has an end", T.join({ id: "deviceXXX", name: "late", proof: "K" }).why === "room full");
  const t = new Table(), me = t.join({ id: "<img src=x>", name: "a\u0000b" + "c".repeat(100), meta: { big: "x".repeat(20000) } });
  ok("names, ids and facts are cut down to size", /^auto/.test(me.id) && me.name.length <= 40 && !me.name.includes("\u0000") && JSON.stringify(me.meta) === "{}");
  ok("room codes avoid letters that sound or look alike", Array.from({ length: 200 }, () => core.randomCode()).every((c) => c.length === 6 && !/[O0I1]/.test(c)));
}

console.log("\nthe Node server, over sockets");
{
  const http = createServer((_, r) => r.end()), wss = attachSignaling(http, { log: false });
  await new Promise((r) => http.listen(0, "127.0.0.1", r));
  const url = `ws://127.0.0.1:${http.address().port}/signal?room=ABC234`;
  const dev = (msg) => new Promise((resolve) => {
    const ws = new WebSocket(url), d = { ws, got: [], next: (t, ms = 1500) => new Promise((res, rej) => { const have = d.got.findIndex((m) => m.t === t); if (have >= 0) return res(d.got.splice(have, 1)[0]); const to = setTimeout(() => rej(new Error("no " + t)), ms); d.on = (m) => { if (m.t === t) { clearTimeout(to); d.on = null; d.got.splice(d.got.indexOf(m), 1); res(m); } }; }) };
    ws.on("message", (r) => { const m = JSON.parse(r); d.got.push(m); d.on?.(m); });
    ws.on("close", (code) => { d.closed = code; });
    ws.on("open", () => { ws.send(JSON.stringify({ t: "join", room: "abc234", ...msg })); resolve(d); });
  });
  const a = await dev({ id: "deviceA1", name: "Asha", proof: "K", meta: { kind: "computer" } });
  const w = await a.next("welcome");
  ok("a code is a code in either case", w.room === "ABC234" && w.owner === "deviceA1");
  const b = await dev({ id: "deviceB1", name: "Ben" });
  await b.next("lobby");
  a.ws.send(JSON.stringify({ t: "admit", id: (await a.next("knock")).id }));
  ok("knock, admit, welcome", (await b.next("welcome")).peers[0].name === "Asha");
  b.ws.send(JSON.stringify({ t: "signal", to: "deviceA1", data: { sdp: "offer" } }));
  const s = await a.next("signal");
  ok("introductions are passed on as they are", s.from === "deviceB1" && s.data.sdp === "offer");
  b.ws.send(JSON.stringify({ t: "meta", meta: { pledge: 5 } }));
  ok("a device's new facts reach the others", (await a.next("peer-meta")).meta.pledge === 5);
  a.ws.send("not json"); a.ws.send(JSON.stringify({ t: "admit", id: null })); a.ws.send("null");
  b.ws.close();
  ok("a closed socket is a device that left", (await a.next("peer-left")).id === "deviceB1");
  ok("health reports counts and nothing else", JSON.stringify(signalStats()) === JSON.stringify({ rooms: 1, peers: 1 }));
  a.ws.close(); await new Promise((r) => setTimeout(r, 60));
  ok("an empty room is forgotten", signalStats().rooms === 0);
  wss.close(); http.close();
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
