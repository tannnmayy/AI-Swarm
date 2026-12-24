// The rules between devices: who may order what, how long a loading device is waited for,
// and which devices are dealt layers at all.
//
//   node tests/room-protocol.test.mjs

import { fingerprintOf, linkProof, mayReceive, keyProof, newKey, deviceId } from "../room/protocol.js";
import { Room } from "../room/room.js";
import { FakeNet, FakeMesh } from "./helpers/net.mjs";
import { capabilityGap, MODELS } from "../models/registry.mjs";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

console.log("\nwho may order what");
{
  const worker = { hostId: "host", ownerId: "owner", isHost: false, chain: ["w1"] }, host = { ...worker, isHost: true };
  const orders = ["deal", "become-host", "host-is", "stand-by", "please-leave"];
  ok("orders come from the host or the owner", orders.every((t) => mayReceive(t, "host", worker) && mayReceive(t, "owner", worker)));
  ok("and from nobody else", orders.every((t) => !mayReceive(t, "guest", worker) && !mayReceive(t, "w1", worker)));
  ok("before there is a host, only the owner can start one", mayReceive("deal", "owner", { ...worker, hostId: null }) && !mayReceive("deal", "guest", { ...worker, hostId: null }));
  ok("only the host speaks for the conversation", ["turn", "token"].every((t) => mayReceive(t, "host", worker) && !mayReceive(t, "owner", worker) && !mayReceive(t, "guest", worker)));
  ok("only devices holding layers report on them", ["progress", "ready", "cannot-load", "stage-failed"].every((t) => mayReceive(t, "w1", host) && !mayReceive(t, "guest", host) && !mayReceive(t, "w1", worker)));
  ok("anyone may ask, stop and try again", ["ask", "stop", "regenerate", "edit"].every((t) => mayReceive(t, "guest", host)));
  ok("only the owner clears the conversation", mayReceive("clear", "owner", host) && !mayReceive("clear", "guest", host));
  ok("a message nobody has heard of is refused", !mayReceive("launch", "host", worker) && !mayReceive(undefined, "host", worker) && !mayReceive("constructor", "host", worker));
}

console.log("\nkeys and names");
{
  const a = newKey(), b = newKey();
  ok("keys are long and never the same", a.length === 32 && a !== b);
  const p = await keyProof("ABC234", a);
  ok("the server is given a proof, not the key", p.length === 64 && !p.includes(a) && p === await keyProof("ABC234", a));
  ok("which only works for that room", p !== await keyProof("ABC235", a) && await keyProof("ABC234", null) === null);
  ok("two devices never share a name", new Set(Array.from({ length: 500 }, deviceId)).size === 500);
}

console.log("\nwaiting for layers: silence, not elapsed time");
{
  const net = new FakeNet(), room = new Room({ code: "T", name: "h", mesh: new FakeMesh(net, { id: "h", name: "h" }) });
  // the watchdog looks every two seconds; make time pass instead of waiting for it
  const realNow = Date.now, realSet = globalThis.setInterval;
  let clock = realNow(), tick = null;
  Date.now = () => clock; globalThis.setInterval = (f) => { tick = f; return 0; };
  const pass_ = (s) => { for (let i = 0; i < s; i += 2) { clock += 2000; tick(); } };
  try {
    let how = "waiting";
    const w = room._everyone(["slow", "fast"]).then(() => { how = "ready"; }, (e) => { how = e.message; });
    room._waiting.done("fast");
    for (let m = 0; m < 6; m++) { pass_(60); room._waiting?.heard("slow"); }
    await null;
    ok("a device that keeps reporting is waited for, however long it takes", how === "waiting", how);
    room._waiting.done("slow"); await w;
    ok("and the wait ends when the last one is ready", how === "ready", how);
    const x = room._everyone(["gone"]).then(() => { how = "ready"; }, (e) => { how = e.message; });
    pass_(100); await x;
    ok("a device that has gone quiet is not", /stopped responding/.test(how), how);
    ok("nobody to wait for is no wait at all", await room._everyone([]) === undefined);
  } finally { Date.now = realNow; globalThis.setInterval = realSet; }
}

console.log("\ncapability gate: do not deal layers to a device that cannot run them");
{
  const gpu = MODELS["qwen3.5-4b"], cpu = MODELS["smollm2-135m"];
  ok("a GPU model is refused on a device with no WebGPU", capabilityGap(gpu, { webgpu: false }) === "this device has no WebGPU");
  ok("a model that needs shader-f16 is refused on a GPU without it",
     /shader-f16/.test(capabilityGap({ capabilityRequirements: { webgpu: true, shaderF16: true } }, { webgpu: true, shaderF16: false }) || ""));
  ok("a GPU model is allowed on a capable device", capabilityGap(gpu, { webgpu: true, shaderF16: false }) === null);
  // undefined is "not probed yet", which must not disqualify a device before its
  // adapter request has resolved.
  ok("an unprobed device is not disqualified", capabilityGap(gpu, {}) === null);
  ok("the CPU model runs anywhere", capabilityGap(cpu, { webgpu: false }) === null);
}

console.log("\nsomeone in the middle");
{
  const sdp = (f) => `v=0\r\na=ice-ufrag:x\r\na=fingerprint:sha-256 ${f}\r\na=setup:actpass\r\n`;
  const A = fingerprintOf(sdp("AA:01")), B = fingerprintOf(sdp("BB:02")), M = fingerprintOf(sdp("CC:03")), key = "k".repeat(32), room = { code: "ROOM22", lane: 0 };
  ok("fingerprints are read out of a description", A === "sha-256 aa:01" && fingerprintOf("v=0") === null);
  const sent = await linkProof(key, { ...room, from: "a", to: "b", mine: A, theirs: B }), check = (mine, theirs, over = {}) => linkProof(key, { ...room, from: "a", to: "b", mine: theirs, theirs: mine, ...over });
  ok("two devices that see each other agree", sent.length === 64 && sent === await check(B, A));
  ok("with someone in between they do not", sent !== await check(B, M) && await linkProof(key, { ...room, from: "a", to: "b", mine: A, theirs: M }) !== await check(B, M));
  ok("a proof cannot be sent back or used for another room or lane", sent !== await linkProof(key, { ...room, from: "b", to: "a", mine: B, theirs: A }) && sent !== await check(B, A, { code: "ROOM23" }) && sent !== await check(B, A, { lane: 1 }));
  ok("another key proves nothing", sent !== await linkProof("x", { ...room, from: "a", to: "b", mine: A, theirs: B }) && await linkProof(null, { ...room, from: "a", to: "b", mine: A, theirs: B }) === null);
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
