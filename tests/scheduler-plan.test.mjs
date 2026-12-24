// The planner on models whose layers differ, and the choice of context window.
//
//   node tests/scheduler-plan.test.mjs
//
// tests/plan.test.mjs covers the original case, identical layers, where the best split
// can be checked against a greedy rule. With two kinds of layer there is no such rule, so
// here the answer is checked the slow way: every group of devices, in every order, cut in
// every possible place.

import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { plan, compareAll, STRATEGIES, DEFAULT_STRATEGY } from "../scheduler/plan.js";
import { rttLookup, memoryFor, layerCap, canHost } from "../scheduler/cost.js";
import { specFromManifest, roomBytes } from "../scheduler/spec.js";
import { pickContext, LADDER } from "../scheduler/context.js";
import { spillPlan } from "../scheduler/spill.js";
import { suggestSpare } from "../scheduler/pledge.js";
import { offloadPlan } from "../engine/offload.mjs";
import { moeManifest } from "./scheduler.fixtures.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const GB = 2 ** 30;
let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => {
  if (cond) { pass++; console.log("  ok   " + name); }
  else { fail++; console.log("  FAIL " + name + (extra ? "\n         " + extra : "")); }
};

// A seeded generator, so a failure can be replayed.
let state = 20261224;
const rnd = () => ((state = Math.imul(state, 1664525) + 1013904223 >>> 0) / 2 ** 32);
const between = (a, b) => a + (b - a) * rnd();
const pick = (a) => a[Math.floor(rnd() * a.length)];

const load = async (id) => JSON.parse(await readFile(join(ROOT, `models/manifests/${id}.json`), "utf8"));
const m4 = await load("qwen3.5-4b"), m9 = await load("qwen3.5-9b"), moe = moeManifest();

const links = (devices, lo, hi) => {
  const m = {};
  for (const a of devices) for (const b of devices) if (a.id < b.id) { const v = between(lo, hi); (m[a.id] ||= {})[b.id] = v; (m[b.id] ||= {})[a.id] = v; }
  return rttLookup(m);
};
const slack = (spec) => 1e-6 * spec.layers ** 2 + 1e-9;           // plan.js BALANCE_EPS

// A made-up model whose layers differ in every way at once.
const mixed = (L, attention = [20, 400]) => {
  const bytesOf = [], stateOf = [], work = [];
  for (let i = 0; i < L; i++) { bytesOf.push(between(40, 160) * 2 ** 20); stateOf.push((i % 4 === 3 ? between(...attention) : between(2, 6)) * 2 ** 20); work.push(between(0.5, 1.6)); }
  const mean = work.reduce((a, b) => a + b, 0) / L;
  return {
    label: "mixed", layers: L, hidden: 2048, maxSeq: 8192, bytesOf, stateOf, workOf: work.map((w) => w / mean),
    layerBytes: 1e8, kvBytesPerLayer: 1e7, headRatio: between(2, 12), embedBytes: between(100, 900) * 2 ** 20,
    scratchBytes: 30 * 2 ** 20, wireBytes: 8192,
  };
};

console.log("\nthe best plan, checked against every possible one");
{
  const permutations = (a) => (a.length <= 1 ? [a] : a.flatMap((x, i) => permutations([...a.slice(0, i), ...a.slice(i + 1)]).map((r) => [x, ...r])));
  const cuts = (L, k) => { if (k === 1) return [[L]]; const out = []; for (let c = 1; c <= L - k + 1; c++) for (const r of cuts(L - c, k - 1)) out.push([c, ...r]); return out; };
  let bad = null, rooms = 0, split = 0, infeasible = 0, large = 0;
  const table = {};
  for (let t = 0; t < 200 && !bad; t++) {
    // 160 small rooms, then 40 of six devices that hold one to three layers each, which
    // forces the long chains the search solves in one piece
    const big = t >= 160, L = big ? 8 : 11, n = big ? 6 : 2 + Math.floor(rnd() * 3), spec = mixed(L, big ? [10, 60] : undefined);
    const byParts = table[L] ||= [1, 2, 3, 4, 5, 6].map((k) => cuts(L, k));
    const devices = Array.from({ length: n }, (_, i) => ({ id: "d" + i, name: "D" + i, msPerLayer: between(0.4, 9),
      budgetBytes: big ? spec.scratchBytes + between(130, 220) * 2 ** 20 + (i % 2 ? spec.embedBytes : 0) : between(0.4, 2.4) * GB, stageMs: rnd() < 0.5 ? between(0, 3) : undefined }));
    const rtt = links(devices, 0, 14);
    let best = Infinity;
    for (let mask = 1; mask < 1 << n; mask++) {
      for (const order of permutations(devices.filter((_, i) => mask & (1 << i)))) {
        const k = order.length;
        let hops = 0;
        if (k > 1) order.forEach((d, i) => { hops += rtt(d.id, order[(i + 1) % k].id) / 2; });
        for (const cut of byParts[k - 1]) {
          let at = 0, ms = hops + spec.headRatio * order[0].msPerLayer, fits = true;
          for (let i = 0; i < k && fits; i++) {
            let need = spec.scratchBytes + (i === 0 ? spec.embedBytes : 0), work = 0;
            for (let l = at; l < at + cut[i]; l++) { need += spec.bytesOf[l] + spec.stateOf[l]; work += spec.workOf[l]; }
            fits = need <= order[i].budgetBytes;
            ms += work * order[i].msPerLayer + (k > 1 ? order[i].stageMs || 0 : 0);
            at += cut[i];
          }
          if (fits && ms < best) best = ms;
        }
      }
    }
    const p = plan(spec, devices, rtt, { strategy: "optimal" });
    rooms++;
    if (!Number.isFinite(best)) { infeasible++; if (p) bad = { t, why: "planned a room nothing fits in" }; continue; }
    if (!p || p.predicted.totalMs > best + slack(spec) || p.predicted.totalMs < best - 1e-6) bad = { t, n, best, got: p?.predicted.totalMs, chain: p?.chain, counts: p?.counts, proven: p?.proven };
    else { if (p.chain.length > 1) split++; if (p.chain.length > 4) large++; }
  }
  ok(`equals brute force on ${rooms} random rooms (${split} split, ${large} of them over five or six devices, ${infeasible} with no answer)`, !bad && split > 50 && large > 9 && infeasible > 5, JSON.stringify(bad));
}

console.log("\nevery strategy, on real models with memory limits");
{
  const specs = [m4, m9, moe].flatMap((m) => [8192, 65536].map((ctx) => specFromManifest(m, { ctx })));
  const names = [...STRATEGIES, "auto"];
  let bad = null, plans = 0, worst = 0, autoWins = { fastest: 0, optimal: 0 };
  for (let t = 0; t < 260 && !bad; t++) {
    const spec = pick(specs), n = 1 + Math.floor(rnd() * 6), need = roomBytes(spec, 1) / GB;
    const devices = Array.from({ length: n }, (_, i) => ({
      id: "d" + i, name: "D" + i, kind: rnd() < 0.2 ? "phone" : "computer", msPerLayer: 0.3 * 40 ** rnd(),
      budgetBytes: between(0.15, 1.5) * need / Math.sqrt(n) * GB, gbps: rnd() < 0.5 ? between(15, 300) : undefined,
      stageMs: rnd() < 0.5 ? between(0, 4) : undefined, canHost: rnd() < 0.1 ? false : undefined,
      ramBytes: rnd() < 0.3 ? between(0.1, 4) * GB : undefined, maxBindBytes: rnd() < 0.3 ? pick([128, 256, 1024, 2048, 4096]) * 2 ** 20 : undefined,
    }));
    const rtt = links(devices, 0.5, 60), got = {};
    for (const s of names) {
      const p = plan(spec, devices, rtt, { strategy: s });
      if (!p) continue;
      got[s] = p; plans++;
      const at = (id) => devices.find((d) => d.id === id);
      const fits = p.chain.every((id, i) => p.counts[i] >= 1 && memoryFor(spec, p.counts[i], i === 0, p.ranges[i][0]) <= at(id).budgetBytes + 1
        && p.counts[i] <= layerCap(spec, at(id), i === 0, p.ranges[i][0]));
      const covers = p.ranges[0][0] === 0 && p.ranges.at(-1)[1] === spec.layers && p.ranges.every((r, i) => !i || r[0] === p.ranges[i - 1][1]);
      if (!fits || !covers || !canHost(spec, at(p.host)) || new Set(p.chain).size !== p.chain.length) { bad = { s, t, fits, covers, counts: p.counts }; break; }
      const listed = p.predicted.perDevice.reduce((x, d) => x + d.layers, 0);
      if (listed !== spec.layers || !p.why.length) { bad = { s, why: "report does not match the plan" }; break; }
    }
    if (bad || !got.optimal) { if (!bad && Object.keys(got).length) bad = { t, why: "a baseline fits where the search found nothing", got: Object.keys(got) }; continue; }
    for (const s of names) if (got[s]) {
      const gap = got.auto.predicted.totalMs - got[s].predicted.totalMs;
      if (gap > slack(spec)) { bad = { t, s, gap, why: "auto was beaten" }; break; }
      if (s === "fastest") worst = Math.max(worst, got[s].predicted.totalMs / got.auto.predicted.totalMs);
    }
    autoWins[got.auto.picked]++;
  }
  ok(`${plans} plans are contiguous, fit their devices and respect what each may do`, !bad, JSON.stringify(bad));
  ok(`auto is never beaten by any strategy (fastest-first was enough ${autoWins.fastest} times, searching won ${autoWins.optimal})`, !bad && autoWins.optimal > 0 && autoWins.fastest > autoWins.optimal);
  console.log(`       at worst, fastest-first alone would have cost ${worst.toFixed(2)}x`);
}

console.log("\nfastest first");
{
  // With no network to pay for, filling the fastest device first cannot be improved on.
  let bad = null, worst = 0, close = 0, seen = 0;
  const flat = { label: "flat", layers: 30, hidden: 1024, headRatio: 6, layerBytes: 9e7, kvBytesPerLayer: 2e7, embedBytes: 3e8, scratchBytes: 3e7, wireBytes: 0 };
  const hybrids = [specFromManifest(m9, { ctx: 32768 }), specFromManifest(m4, { ctx: 131072 })];
  for (let t = 0; t < 400; t++) {
    const spec = t % 2 ? flat : hybrids[(t >> 1) % 2], need = roomBytes(spec, 1) / GB, n = 1 + Math.floor(rnd() * 6);
    const devices = Array.from({ length: n }, (_, i) => ({ id: "d" + i, name: "D" + i, kind: "computer", msPerLayer: between(0.3, 9), budgetBytes: between(0.2, 1.4) * need / Math.sqrt(n) * GB }));
    const f = plan(spec, devices, () => 0, { strategy: "fastest" }), o = plan({ ...spec, wireBytes: 0 }, devices, () => 0, { strategy: "optimal" });
    if (!f !== !o) { bad = { t, f: !!f, o: !!o }; break; }
    if (!f) continue;
    const ratio = f.predicted.totalMs / o.predicted.totalMs;
    if (spec === flat && ratio > 1 + 1e-4) { bad = { t, ratio }; break; }
    if (spec !== flat) { seen++; if (ratio < 1.03) close++; }
    worst = Math.max(worst, ratio);
  }
  ok("equals the exact search when links are free and layers alike", !bad, JSON.stringify(bad));
  ok(`and is within 3% of it in ${close} of ${seen} rooms when layers differ (worst ${((worst - 1) * 100).toFixed(1)}%)`, close > 0.95 * seen && worst < 1.25);

  const spec = specFromManifest(m9, { ctx: 32768 });
  const room = [
    { id: "phone", name: "Phone", kind: "phone", msPerLayer: 0.2, budgetBytes: 1.5 * GB },
    { id: "slow", name: "Old laptop", kind: "computer", msPerLayer: 8, budgetBytes: 6 * GB },
    { id: "pc", name: "Gaming PC", kind: "computer", msPerLayer: 0.5, budgetBytes: 6 * GB },
    { id: "mid", name: "Work laptop", kind: "computer", msPerLayer: 3, budgetBytes: 6 * GB },
  ];
  const p = plan(spec, room, () => 6, { strategy: "fastest" });
  ok("fills the fast computer, then the next one, and leaves the rest out", p.chain.join() === "pc,mid" && p.counts[0] > p.counts[1] && p.dropped.length === 2, JSON.stringify([p.chain, p.counts]));
  ok("a phone comes after computers even when it measures faster", !p.chain.includes("phone"));
  ok("says so in words", /Filled in order of speed: Gaming PC/.test(p.why[0]) && p.why.some((w) => /Not needed: .*Phone/.test(w)), p.why.join(" | "));
  const tight = plan(spec, room.map((d) => ({ ...d, budgetBytes: Math.min(d.budgetBytes, 2.1 * GB) })), () => 6, { strategy: "fastest" });
  ok("but takes the phone when the model does not fit without it", tight === null || tight.chain.includes("phone"), tight && tight.chain.join());
  // Holding the output head costs a card memory that layers could use. When the fast card is
  // small enough, the next device hosts and the fast one does nothing but layers.
  const small = plan(spec, room.map((d) => (d.id === "pc" ? { ...d, budgetBytes: 4.6 * GB } : d)), () => 6, { strategy: "fastest" });
  ok("lets the next device host when that leaves the fast card more layers", small.host === "mid" && small.counts[small.chain.indexOf("pc")] > 25, JSON.stringify([small.chain, small.counts]));
  const solo = plan(spec, [{ ...room[2], budgetBytes: 12 * GB }, room[3]], () => 6, { strategy: "auto" });
  ok("runs alone on a device that can hold it all", solo.chain.length === 1 && solo.picked === "fastest" && solo.strategy === "auto");
  ok("auto is the default, and names what it compared", DEFAULT_STRATEGY === "auto" && /^Fastest first\./.test(solo.why[0]));
}

console.log("\nwhen searching beats filling");
{
  // Two sites: the quickest device sits behind a slow link.
  const spec = specFromManifest(m4, { ctx: 32768 });
  const room = [
    { id: "far", name: "Far desktop", kind: "computer", msPerLayer: 0.5, budgetBytes: 2.2 * GB },
    { id: "a", name: "Laptop A", kind: "computer", msPerLayer: 0.7, budgetBytes: 3 * GB },
    { id: "b", name: "Laptop B", kind: "computer", msPerLayer: 0.7, budgetBytes: 3 * GB },
  ];
  const rtt = rttLookup({ far: { a: 140, b: 140 }, a: { b: 3 } });
  const p = plan(spec, room, rtt, { strategy: "auto" }), f = plan(spec, room, rtt, { strategy: "fastest" });
  ok("a fast device across a slow link is left out", !p.chain.includes("far") && p.picked === "optimal" && f.chain.includes("far"), JSON.stringify([p.chain, f.chain]));
  ok("and the reason is a number", /^Searched every arrangement: this one takes [\d.]+ ms per token, against [\d.]+/.test(p.why[0]) && p.why.some((w) => /^Dropped Far desktop: with it/.test(w)), p.why.join(" | "));
  const rows = compareAll(spec, room, rtt);
  ok("the comparison table lists every strategy once", rows.length === STRATEGIES.length && new Set(rows.map((r) => r.strategy)).size === rows.length && rows[0].relative === 1);
}

console.log("\nspeed");
{
  const base = specFromManifest(m9, { ctx: 32768 }), twice = (a) => [...a, ...a];
  const spec = { ...base, layers: 64, bytesOf: twice(base.bytesOf), stateOf: twice(base.stateOf), workOf: twice(base.workOf), bindOf: twice(base.bindOf) };
  const times = [];
  let proven = 0, planned = 0;
  for (let t = 0; t < 22; t++) {
    const devices = Array.from({ length: 12 }, (_, i) => ({ id: "d" + i, name: "D" + i, kind: rnd() < 0.2 ? "phone" : "computer", msPerLayer: 0.4 * 15 ** rnd(), budgetBytes: between(1.2, 8) * GB }));
    const rtt = links(devices, 2, 40), t0 = performance.now(), p = plan(spec, devices, rtt, { strategy: "auto" });
    if (t > 1) times.push(performance.now() - t0);                 // the first two compile the planner
    if (p) { planned++; if (p.proven) proven++; }
  }
  times.sort((a, b) => a - b);
  ok(`12 devices and 64 layers plan in ${times[times.length >> 1].toFixed(0)} ms, ${times.at(-1).toFixed(0)} at worst`, times[times.length >> 1] < 50);
  ok(`and ${proven} of ${planned} are proven best within that time`, proven >= planned * 0.6 && planned > 15);
  const crowd = Array.from({ length: 20 }, (_, i) => ({ id: "d" + i, name: "D" + i, msPerLayer: 0.4 + i * 0.1, budgetBytes: 3 * GB }));
  const t0 = performance.now(), big = plan(spec, crowd, () => 5, { strategy: "auto" });
  ok("a room past the exact limit still gets a plan, and does not claim proof", !!big && !big.proven && performance.now() - t0 < 300);
}

console.log("\nchoosing the window");
{
  const make = (ctx) => specFromManifest(m9, { ctx });
  const laptops = (n, gb) => Array.from({ length: n }, (_, i) => ({ id: "l" + i, name: "Laptop " + i, kind: "computer", msPerLayer: 1 + i * 0.05, budgetBytes: gb * GB }));
  const lan = () => 5;

  const roomy = pickContext(make, laptops(3, 6), lan);
  ok("three laptops lending 6 GB each hold a 9B with 131,072 tokens", roomy.ctx >= 131072, JSON.stringify(roomy.options.map((o) => [o.ctx, o.fits, o.sameSpeed, o.devices])));
  const one = pickContext(make, laptops(1, 12), lan);
  ok("one big device takes the longest window it can hold alone", one.ctx === 131072 && one.plan.chain.length === 1, String(one.ctx));

  // Two devices side by side suffice at the base; a longer window would need the far one.
  const edge = [...laptops(2, 3.6), { id: "far", name: "Third", kind: "computer", msPerLayer: 1, budgetBytes: 6 * GB }];
  const far = rttLookup({ l0: { l1: 4, far: 60 }, l1: { far: 60 } });
  const kept = pickContext(make, edge, far);
  const longer = kept.options.filter((o) => o.ctx > kept.ctx);
  ok("stops before a window that would bring in a slower link", !kept.plan.chain.includes("far") && longer.length > 0 && longer.every((o) => !o.sameSpeed) && longer[0].fits && longer[0].plan.chain.includes("far"),
    JSON.stringify(kept.options.map((o) => [o.ctx, o.fits, o.sameSpeed, o.plan?.chain])));
  ok("unless someone asks for it", pickContext(make, edge, far, { choice: longer[0].ctx }).ctx === longer[0].ctx);

  // A 6 GB card and a slow office PC: past 16K the slow one has to take layers.
  const uneven = [
    { id: "card", name: "Gaming laptop", kind: "computer", msPerLayer: 0.77, budgetBytes: 5 * GB, gbps: 240 },
    { id: "office", name: "Office PC", kind: "computer", msPerLayer: 7, budgetBytes: 6 * GB, gbps: 30 },
  ];
  const worth = pickContext(make, uneven, lan), row = (c) => worth.options.find((o) => o.ctx === c);
  ok("takes 32K even when it costs a little speed", worth.ctx === 32768 && !row(32768).sameSpeed && row(32768).tokensPerSec > 0.85 * row(8192).tokensPerSec, JSON.stringify(worth.options.map((o) => [o.ctx, o.tokensPerSec?.toFixed(1)])));
  ok("and stops where the next step would cost a lot", row(65536).fits && row(65536).tokensPerSec < 0.85 * row(32768).tokensPerSec);

  const over = pickContext(make, laptops(2, 3.6), lan, { choice: 262144 });
  ok("a choice that does not fit is cut to the longest that does, and says so", over.reduced && over.ctx < 262144 && over.options.find((o) => o.ctx === over.ctx).fits);
  ok("a choice between the usual steps is honoured", pickContext(make, laptops(3, 6), lan, { choice: 50000 }).ctx === 50000);
  const none = pickContext(make, laptops(1, 2), lan);
  ok("a room too small for the model says how much is missing", none.ctx === null && none.options.every((o) => !o.fits) && none.options[0].shortBytes > GB, JSON.stringify(none.options[0]));
  const small = pickContext(make, laptops(2, 3.1), lan);
  ok("a room just too small for the ladder gets a shorter window instead of a refusal", small.ctx !== null && small.ctx <= 8192, JSON.stringify(small.options.map((o) => [o.ctx, o.fits])));
  ok("never offers more than the model was trained for", pickContext((ctx) => ({ ...make(ctx), contextMax: 40960 }), laptops(3, 6), lan).options.every((o) => o.ctx <= 40960));
  ok("an empty room has no window and no crash", pickContext(make, [], lan).ctx === null);
  ok("needs grow with the window, and every step is listed", roomy.options.length === LADDER.length && roomy.options.every((o, i, a) => !i || o.needBytes > a[i - 1].needBytes));
}

console.log("\na mixture of experts that no cards can hold");
{
  const m = JSON.parse(await readFile(new URL("../models/manifests/qwen3.6-35b.json", import.meta.url), "utf8")), make = (ctx) => specFromManifest(m, { ctx, marks: 5, drafter: false });
  const pc = (id, gb, ms, ram = 0, disk = false) => ({ id, name: id, kind: "computer", budgetBytes: gb * GB, msPerLayer: ms, stageMs: 1, maxBindBytes: 2 ** 31, spare: ram || disk ? { ram: ram * GB, disk } : null });
  const four = ["a", "b", "c", "d"].map((x) => pc(x, 5, 0.7)), rich = four.map((d) => ({ ...d, spare: { ram: 6 * GB } }));
  const lan = () => 5;
  ok("four 6 GB cards are not enough by themselves", pickContext(make, four, lan).ctx === null && spillPlan(m, make, four, lan) === null);
  const s = spillPlan(m, make, rich, lan);
  ok("with some of each computer's memory they are", s && s.ctx === 32768 && s.spill.length > 0 && s.plan.ranges.at(-1)[1] === 40, JSON.stringify(s?.plan.ranges));
  ok("and no device is asked for more than it can do", s.plan.chain.every((id, i) => offloadPlan({ manifest: m, range: s.plan.ranges[i], ctx: s.ctx, hasHead: i === 0, budgetBytes: 5 * GB, ramBytes: 6 * GB }).fits));
  const lone = spillPlan(m, make, [pc("t", 5.2, 0.6, 1.5, true)], lan);
  ok("one 6 GB card with the file on its disk can run it alone", lone?.plan.chain.length === 1 && lone.spill[0] === "t");
  const laptops6 = ["a", "b", "c", "d"].map((x) => pc(x, 6, 5));
  ok("four laptops lending 6 GB each hold it on their chips", pickContext(make, laptops6, lan).plan?.chain.length === 4);
  ok("a page offers memory only beside a card of its own", suggestSpare({ caps: { integrated: false }, deviceMemoryGB: 16 }).ram > 6 * GB && suggestSpare({ caps: { integrated: true }, deviceMemoryGB: 32 }) === null && suggestSpare({ caps: { integrated: false }, deviceMemoryGB: 32, kind: "phone" }) === null);
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
