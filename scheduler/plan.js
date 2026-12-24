// The planner: which devices run the model, in what order, holding which layers.
//
// Six strategies behind one interface, so the room can switch between them live and
// the comparison in the pitch is a measurement rather than an argument:
//
//   solo      everything on the fastest capable device        (the honest ceiling)
//   even      equal split, join order                          (naive baseline)
//   memory    proportional to memory, sorted by memory desc    (what exo does)
//   compute   proportional to measured speed, join order       (network-blind)
//   fastest   fill the fastest device first, then the next, until the model is placed
//   optimal   subset + chain order + layer cut + host, searched exactly
//
// "auto", what a room runs unless someone chooses otherwise, takes whichever of the last
// two predicts the quicker token and says so.
//
// `memory` is a faithful reproduction of exo's documented ring memory-weighted
// partitioning, not a strawman: it is the thing to beat, so it is implemented
// properly and given the same feasibility repair as everything else.
//
// The optimal solver decomposes cleanly:
//
//   - The chain is a CYCLE (host -> workers -> host), and a cycle's cost does not
//     depend on where you start. One Held-Karp pass over all subsets at once gives the
//     cheapest cycle through every possible group of devices.
//   - What a group costs in compute has a tight lower bound that needs no search: give
//     every device its lightest layer, then pour the rest into the fastest ones. With
//     identical layers that bound IS the optimum; with a hybrid model's two kinds of
//     layer it is off by a percent or two, because ranges must be contiguous.
//
// So every (group, host) pair is bounded first, and only those whose bound beats the
// best plan found so far get the real allocation, a DP over cut points. When the list
// runs out, the best plan is proven best. A room of twelve takes tens of milliseconds;
// prima.cpp's Halda needs an ILP solver and reports 10-12 ms for smaller ones.

import {
  modelSpec, layerCap, canHost, predict, hostOverheadMs, hopMs, memoryFor, layerSums, stageMs,
} from "./cost.js";

export const STRATEGIES = ["solo", "even", "memory", "compute", "fastest", "optimal"];
export const DEFAULT_STRATEGY = "auto";

// The search is over every subset of the room, so its size doubles with each device.
// Twelve is also the most a room admits (tools/signal.mjs). Beyond it, the twelve most
// useful devices are searched exactly rather than all of them approximately.
const EXACT_LIMIT = 12;

// How long the search may go on proving that its best plan is the best. Planning runs on
// the page's own thread, every time a device joins, so it must never be felt.
const SEARCH_MS = 25;

// ---------------------------------------------------------------- allocation

// Exact contiguous layer allocation over an ordered chain.
//
// DP[i][l] = cheapest way to cover the first l layers with the first i devices.
// Every device in the chain must take at least one layer: a device holding zero pays
// its hops for no work, which is strictly worse than not being in the chain at all.
// Dropping it is the subset search's job, not this function's.
//
// Layers may differ: a hybrid model's attention layers carry a K and V that grow with the
// window and its recurrent layers do not, so what a device can hold depends on where in
// the model its run starts, and a layer's time follows its own work. Both come from the
// spec (bytesOf, stateOf, workOf); `weights` overrides the work for a caller with its own
// numbers. For a uniform model every layer counts 1 and the result does not depend on the
// order of the workers -- which the tests assert.

// Tie-break weight. With a linear objective, equally fast devices make [1,1,28] and
// [10,10,10] cost exactly the same, and a plain DP will happily return the first.
// They are not equally good: the lopsided one puts 28 layers of memory on one device
// and collapses if that device turns out slightly slower than measured. Adding a
// small penalty on the sum of squared loads makes the DP prefer balance among ties.
//
// The weight has to be small enough that it can never outvote a real difference in
// predicted time. Worst-case penalty spread is ~L^2 = 900, so at 1e-6 the largest
// influence is 9e-4 ms, far below any difference worth acting on.
const BALANCE_EPS = 1e-6;

export function allocate(spec, chain, L, weights = null) {
  const n = chain.length;
  if (n > L) return null;                                    // more devices than layers
  let W = layerSums(spec).work;
  if (weights) { W = new Float64Array(L + 1); for (let l = 0; l < L; l++) W[l + 1] = W[l] + weights[l]; }

  const counts = cover(spec, chain, L, (i, l, c) => chain[i].msPerLayer * (W[l + c] - W[l]) + BALANCE_EPS * c * c);
  if (!counts) return null;

  // Report the true predicted cost, not the tie-broken one the search minimised.
  let costMs = 0;
  for (let i = 0, l = 0; i < n; i++) { costMs += chain[i].msPerLayer * (W[l + counts[i]] - W[l]); l += counts[i]; }
  return { counts, costMs, caps: chain.map((d, i) => layerCap(spec, d, i === 0)) };
}

// The cheapest way to cover layers 0..L-1 with one contiguous run per device, in chain
// order, every device holding at least one layer and none more than it can.
// costOf(i, from, count) is what device i charges for a run; the callers differ only in
// what they minimise.
function cover(spec, chain, L, costOf) {
  const n = chain.length, W1 = L + 1;
  const dp = new Float64Array((n + 1) * W1).fill(Infinity), take = new Int16Array((n + 1) * W1);
  dp[0] = 0;
  for (let i = 0; i < n; i++) {
    const fixedCap = spec.bytesOf ? -1 : layerCap(spec, chain[i], i === 0);
    const runs = fixedCap < 0 ? runCaps(spec, chain[i], i === 0) : null;
    // Device i starts no earlier than layer i and leaves one layer for each device after it.
    for (let l = i; l <= L - (n - i); l++) {
      const base = dp[i * W1 + l];
      if (base === Infinity) continue;
      const most = Math.min(runs ? runs[l] : fixedCap, L - l - (n - i - 1));
      for (let c = 1; c <= most; c++) {
        const cost = base + costOf(i, l, c), at = (i + 1) * W1 + l + c;
        if (cost < dp[at]) { dp[at] = cost; take[at] = c; }
      }
    }
  }
  if (dp[n * W1 + L] === Infinity) return null;
  const counts = new Array(n);
  for (let i = n, l = L; i > 0; i--) { counts[i - 1] = take[i * W1 + l]; l -= counts[i - 1]; }
  return counts;
}

// For one device, the longest run it can hold starting at each layer. Two pointers, so a
// whole table costs about what one layerCap() call does; cached per (spec, device).
const runsOf = new WeakMap();
function runCaps(spec, device, isHost) {
  let bySpec = runsOf.get(device);
  if (!bySpec) runsOf.set(device, bySpec = new WeakMap());
  let e = bySpec.get(spec);
  // The room edits a device's pledge in place when someone moves the slider.
  if (!e || e.budget !== device.budgetBytes || e.bind !== device.maxBindBytes) {
    bySpec.set(spec, e = { budget: device.budgetBytes, bind: device.maxBindBytes, host: null, worker: null });
  }
  const key = isHost ? "host" : "worker";
  if (e[key]) return e[key];
  const { need } = layerSums(spec), L = spec.layers, bind = device.maxBindBytes || Infinity;
  const free = device.budgetBytes - (isHost ? spec.embedBytes : 0) - spec.scratchBytes;
  const out = new Int16Array(L + 1);
  for (let l = 0, end = 0; l < L; l++) {
    if (end < l) end = l;
    while (end < L && need[end + 1] - need[l] <= free && !(spec.bindOf?.[end] > bind)) end++;
    out[l] = end - l;
  }
  return e[key] = out;
}

// ---------------------------------------------------------------- tour

// Held-Karp: the exact minimum-cost Hamiltonian cycle. Returns the visiting order.
// Cycle cost is independent of the starting node, so the caller rotates the result to
// put whichever device it elected host at the front.
export function bestTour(ids, dist) {
  const n = ids.length;
  if (n <= 1) return { cost: 0, order: ids.slice() };
  if (n === 2) return { cost: dist(ids[0], ids[1]) + dist(ids[1], ids[0]), order: ids.slice() };

  const full = (1 << n) - 1;
  const INF = Infinity;
  const dp = new Float64Array((full + 1) * n).fill(INF);
  const parent = new Int32Array((full + 1) * n).fill(-1);
  const at = (mask, j) => mask * n + j;

  dp[at(1, 0)] = 0;
  for (let mask = 1; mask <= full; mask++) {
    if (!(mask & 1)) continue;                       // every path starts at node 0
    for (let j = 0; j < n; j++) {
      const cur = dp[at(mask, j)];
      if (cur === INF || !(mask & (1 << j))) continue;
      for (let k = 0; k < n; k++) {
        if (mask & (1 << k)) continue;
        const nm = mask | (1 << k);
        const cost = cur + dist(ids[j], ids[k]);
        if (cost < dp[at(nm, k)]) { dp[at(nm, k)] = cost; parent[at(nm, k)] = j; }
      }
    }
  }

  let best = INF, endAt = -1;
  for (let j = 1; j < n; j++) {
    const c = dp[at(full, j)] + dist(ids[j], ids[0]);
    if (c < best) { best = c; endAt = j; }
  }
  if (endAt < 0) return { cost: INF, order: ids.slice() };

  const order = [];
  for (let mask = full, j = endAt; j >= 0; ) {
    order.push(ids[j]);
    const p = parent[at(mask, j)];
    mask ^= 1 << j;
    j = p;
  }
  order.reverse();
  return { cost: best, order };
}

// Nearest-neighbour then 2-opt, for rooms too large to solve exactly.
function heuristicTour(ids, dist) {
  const left = ids.slice(1);
  const order = [ids[0]];
  while (left.length) {
    let bi = 0, bd = Infinity;
    for (let i = 0; i < left.length; i++) {
      const d = dist(order[order.length - 1], left[i]);
      if (d < bd) { bd = d; bi = i; }
    }
    order.push(left.splice(bi, 1)[0]);
  }
  const cycle = (o) => o.reduce((s, id, i) => s + dist(id, o[(i + 1) % o.length]), 0);
  let best = cycle(order), improved = true;
  while (improved) {
    improved = false;
    for (let i = 1; i < order.length - 1; i++) {
      for (let j = i + 1; j < order.length; j++) {
        const cand = order.slice(0, i).concat(order.slice(i, j + 1).reverse(), order.slice(j + 1));
        const c = cycle(cand);
        if (c < best - 1e-9) { order.splice(0, order.length, ...cand); best = c; improved = true; }
      }
    }
  }
  return { cost: best, order };
}

// ---------------------------------------------------------------- helpers

const rangesFrom = (counts) => {
  const out = [];
  let at = 0;
  for (const c of counts) { out.push([at, at + c]); at += c; }
  return out;
};

// Largest-remainder apportionment, then repaired against real memory caps. Used by the
// baselines so they produce plans that actually run -- comparing against a strategy
// that crashes would prove nothing.
function proportional(spec, chain, L, weightOf) {
  const n = chain.length;
  if (n > L) return null;
  const w = chain.map(weightOf);
  const tot = w.reduce((a, b) => a + b, 0) || 1;
  const exact = w.map((x) => (L * x) / tot);
  const counts = exact.map(Math.floor);
  const order = exact.map((e, i) => ({ i, frac: e - counts[i] })).sort((a, b) => b.frac - a.frac);
  let rem = L - counts.reduce((a, b) => a + b, 0);
  for (let k = 0; rem > 0; k++, rem--) counts[order[k % n].i]++;

  // With layers of different sizes a share that does not fit cannot be repaired one count
  // at a time (moving a boundary changes what both neighbours hold), so take the feasible
  // split closest to the share the strategy asked for.
  if (spec.bytesOf) {
    const near = cover(spec, chain, L, (i, from, c) => (c - counts[i]) ** 2);
    return near && { counts: near, repaired: near.some((c, i) => c !== counts[i]) };
  }

  const caps = chain.map((d, i) => layerCap(spec, d, i === 0));
  if (caps.reduce((a, b) => a + b, 0) < L) return null;

  // every device in the chain must hold something, and nothing may exceed its cap
  let repaired = false;
  for (let i = 0; i < n; i++) if (counts[i] === 0 && caps[i] > 0) { counts[i] = 1; repaired = true; }
  for (let guard = 0; guard < 1000; guard++) {
    let over = -1, under = -1;
    for (let i = 0; i < n; i++) {
      if (counts[i] > caps[i]) over = i;
      if (counts[i] < caps[i] && under < 0) under = i;
    }
    if (over < 0) break;
    if (under < 0) return null;
    counts[over]--; counts[under]++; repaired = true;
  }
  if (counts.reduce((a, b) => a + b, 0) !== L) return null;
  if (counts.some((c, i) => c > caps[i] || c < 1)) return null;
  return { counts, repaired };
}

function build(spec, chain, counts, all, rtt, why, extra = {}) {
  const byId = new Map(all.map((d) => [d.id, d]));
  const ids = chain.map((d) => d.id);
  const pred = predict(spec, { chain: ids, counts }, byId, rtt);
  const kept = new Set(ids);
  return {
    host: ids[0],
    chain: ids,
    counts,
    ranges: rangesFrom(counts),
    dropped: all.filter((d) => !kept.has(d.id)).map((d) => d.id),
    predicted: pred,
    why,
    ...extra,
  };
}

// ---------------------------------------------------------------- strategies

function planSolo(spec, devices, rtt) {
  const hosts = devices.filter((d) => canHost(spec, d) && layerCap(spec, d, true) >= spec.layers);
  if (!hosts.length) return null;
  const h = hosts.slice().sort((a, b) => a.msPerLayer - b.msPerLayer)[0];
  return build(spec, [h], [spec.layers], devices, rtt, [
    `${h.name} holds all ${spec.layers} layers alone, so there are no hops at all.`,
  ]);
}

function planWeighted(spec, devices, rtt, { order, weightOf, label }) {
  const chain = order(devices.slice());
  if (!chain.length) return null;
  if (!canHost(spec, chain[0])) {
    const h = chain.findIndex((d) => canHost(spec, d));
    if (h < 0) return null;
    chain.unshift(chain.splice(h, 1)[0]);
  }
  const a = proportional(spec, chain, spec.layers, weightOf);
  if (!a) return null;
  const why = [label];
  if (a.repaired) why.push("Some shares did not fit in memory and were moved; this is what the strategy does in practice.");
  return build(spec, chain, a.counts, devices, rtt, why);
}

// The cheapest cycle through EVERY subset of the room, in one Held-Karp pass. Each
// subset's path starts at its lowest-numbered member, which loses nothing: a cycle has
// no beginning. D[j * n + k] is the one-way cost from j to k.
function allTours(D, n) {
  const size = 1 << n;
  const dp = new Float64Array(size * n).fill(Infinity), parent = new Int8Array(size * n).fill(-1);
  const cost = new Float64Array(size), last = new Int8Array(size);
  for (let i = 0; i < n; i++) dp[(1 << i) * n + i] = 0;
  for (let mask = 1; mask < size; mask++) {
    const first = 31 - Math.clz32(mask & -mask);
    let best = Infinity, end = first;
    for (let j = first; j < n; j++) {
      const cur = dp[mask * n + j];
      if (cur === Infinity) continue;
      const back = j === first ? (mask === 1 << first ? 0 : Infinity) : cur + D[j * n + first];
      if (back < best) { best = back; end = j; }
      for (let k = first + 1; k < n; k++) {
        if (mask & (1 << k)) continue;
        const at = (mask | (1 << k)) * n + k, c = cur + D[j * n + k];
        if (c < dp[at]) { dp[at] = c; parent[at] = j; }
      }
    }
    cost[mask] = best; last[mask] = end;
  }
  const order = (mask) => {
    const out = [];
    for (let m = mask, j = last[mask]; j >= 0;) { out.push(j); const p = parent[m * n + j]; m ^= 1 << j; j = p; }
    return out.reverse();
  };
  return { cost, order };
}

// A lower bound on what a group of devices must spend computing one token, and the pieces
// it is made of. Ignores only that ranges have to be contiguous, so for identical layers
// it is the exact optimum.
function computeBound(spec, devices) {
  const { work } = layerSums(spec), L = spec.layers, total = work[L];
  let lightest = Infinity;
  for (let i = 0; i < L; i++) lightest = Math.min(lightest, work[i + 1] - work[i]);
  // the most work each device could hold in one run, wherever that run starts
  const asWorker = devices.map((d) => {
    if (!spec.bytesOf) return layerCap(spec, d, false);
    const runs = runCaps(spec, d, false);
    let most = 0;
    for (let l = 0; l < L; l++) most = Math.max(most, work[l + runs[l]] - work[l]);
    return most;
  });
  const asHost = devices.map((d) => (canHost(spec, d) ? work[Math.min(L, layerCap(spec, d, true))] : 0));
  const bySpeed = devices.map((_, i) => i).sort((x, y) => devices[x].msPerLayer - devices[y].msPerLayer);
  return (mask, host) => {
    let left = total, ms = 0;
    for (const i of bySpeed) {
      if (!(mask & (1 << i))) continue;
      if ((i === host ? asHost[i] : asWorker[i]) < lightest) return Infinity;   // it cannot take part at all
      left -= lightest; ms += lightest * devices[i].msPerLayer;
    }
    if (left < -1e-9) return Infinity;                                          // more devices than layers
    for (const i of bySpeed) {
      if (left <= 1e-9) break;
      if (!(mask & (1 << i))) continue;
      const more = Math.min(left, (i === host ? asHost[i] : asWorker[i]) - lightest);
      left -= more; ms += more * devices[i].msPerLayer;
    }
    return left > 1e-9 ? Infinity : ms;
  };
}

// Every order of a short list; the search uses it only for groups small enough to try them all.
const orders = (a) => (a.length <= 1 ? [a] : a.flatMap((x, i) => orders([...a.slice(0, i), ...a.slice(i + 1)]).map((r) => [x, ...r])));
const TRY_ALL_ORDERS = 4;                // workers: 24 orders, each cut separately
const SOLVE_ORDER = 6;                   // workers: order and cut solved together, below

const now = () => (typeof performance !== "undefined" ? performance : Date).now();
const distance = (spec, rtt) => (a, b) => hopMs(spec, rtt(a, b), rtt.mbps ? rtt.mbps(a, b) : 0);

// The best order AND the best cut for one group, solved together. State: which workers are
// already placed, which came last, and how many layers are covered. Exact, but a few
// milliseconds for a large group, so the search calls it only for groups that could still
// win and are too big to try order by order.
function arrangeExactly(spec, [host, ...workers], { link, other, below }) {
  const { work } = layerSums(spec), L = spec.layers, k = workers.length, W1 = L + 1, all = (1 << k) - 1;
  const cost = new Float64Array((all + 1) * k * W1).fill(Infinity);
  const count = new Int16Array(cost.length), prev = new Int8Array(cost.length).fill(-1);
  const at = (mask, j, l) => (mask * k + j) * W1 + l;
  const runs = workers.map((d) => runCaps(spec, d, false));
  const between = workers.map((a) => workers.map((b) => (a === b ? 0 : link(a, b))));
  const out = workers.map((d) => link(host, d)), home = workers.map((d) => link(d, host));
  const ceiling = below - other;

  // Give worker j a run starting at layer l, on top of a partial arrangement.
  const extend = (mask, j, l, base, from) => {
    const left = k - popcount(mask), most = Math.min(runs[j][l], L - l - left), ms = workers[j].msPerLayer;
    for (let c = 1; c <= most; c++) {
      const v = base + ms * (work[l + c] - work[l]) + BALANCE_EPS * c * c;
      if (v >= ceiling) break;
      const i = at(mask, j, l + c);
      if (v < cost[i]) { cost[i] = v; count[i] = c; prev[i] = from; }
    }
  };
  const mine = Math.min(layerCap(spec, host, true), L - k);
  for (let c = 1; c <= mine; c++) {
    const base = host.msPerLayer * work[c] + BALANCE_EPS * c * c;
    for (let j = 0; j < k; j++) extend(1 << j, j, c, base + out[j], -1);
  }
  for (let mask = 1; mask < all; mask++) {
    for (let j = 0; j < k; j++) {
      if (!(mask & (1 << j))) continue;
      for (let l = 0; l < L; l++) {
        const base = cost[at(mask, j, l)];
        if (base === Infinity) continue;
        for (let m = 0; m < k; m++) if (!(mask & (1 << m))) extend(mask | (1 << m), m, l, base + between[j][m], j);
      }
    }
  }
  let end = -1, least = Infinity;
  for (let j = 0; j < k; j++) { const v = cost[at(all, j, L)] + home[j]; if (v < least) { least = v; end = j; } }
  if (end < 0) return null;

  const chain = [], counts = [];
  let l = L;
  for (let mask = all, j = end; j >= 0;) {
    const i = at(mask, j, l), p = prev[i];
    chain.unshift(workers[j]); counts.unshift(count[i]);
    l -= count[i]; mask ^= 1 << j; j = p;
  }
  chain.unshift(host); counts.unshift(l);
  let costMs = 0, tourMs = 0;
  chain.reduce((from, d, i) => { costMs += d.msPerLayer * (work[from + counts[i]] - work[from]); tourMs += link(d, chain[(i + 1) % chain.length]); return from + counts[i]; }, 0);
  const total = other + tourMs + costMs;
  return total < below ? { chain, counts, tourMs, total } : null;
}
const popcount = (x) => { let n = 0; for (; x; x &= x - 1) n++; return n; };

// Cut the model over one group of devices, host first. `chain` is in the order that is
// best for the network; with identical layers that is the only order worth trying. When
// layers differ the cut depends on the order too, so try every order while there are few
// workers, and at least both directions round the loop when there are many.
//
//   hops(chain)  network ms of an order      other  head and stage costs, order-independent
//   floor        the compute bound           below  only an arrangement cheaper than this counts
//
// Returns the cheapest { chain, counts, tourMs, total, tried }, or null.
function arrange(spec, chain, { hops, other, floor, below = Infinity }) {
  let chains = [chain];
  if (spec.bytesOf && chain.length > 2) {
    const [host, ...workers] = chain;
    chains = workers.length <= TRY_ALL_ORDERS ? orders(workers).map((w) => [host, ...w]) : [chain, [host, ...workers.slice().reverse()]];
  }
  let best = null, tried = 0;
  for (const c of chains) {
    const tourMs = c.length > 1 ? hops(c) : 0;
    if (other + tourMs + floor >= Math.min(below, best ? best.total : Infinity) - 1e-9) continue;
    tried++;
    const cut = allocate(spec, c, spec.layers);
    if (!cut) continue;
    const total = other + tourMs + cut.costMs;
    if (total < Math.min(below, best ? best.total : Infinity)) best = { chain: c, counts: cut.counts, tourMs, total };
  }
  return best && { ...best, tried };
}

// `start`, when given, is an arrangement already in hand (fillFastest's). It costs nothing
// to try to beat it, and most groups can be ruled out against it at a glance.
function planOptimal(spec, devices, rtt, start = fillFastest(spec, devices, rtt)) {
  if (!devices.length) return null;
  const t0 = now();
  const pool = devices.length <= EXACT_LIMIT ? devices : shortlist(devices);
  const n = pool.length, dist = distance(spec, rtt);
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) D[i * n + j] = dist(pool[i].id, pool[j].id);
  const tours = allTours(D, n), bound = computeBound(spec, pool);
  const hosts = pool.map((d, i) => i).filter((i) => canHost(spec, pool[i]));
  if (!hosts.length) return null;
  const headMs = pool.map((d) => hostOverheadMs(spec, d.msPerLayer, d));

  // What each (group, host) pair costs at best: network + head + fixed stage costs + compute.
  const fixed = (mask, h) => {
    let ms = headMs[h] + tours.cost[mask];
    if (mask & (mask - 1)) for (let i = 0; i < n; i++) if (mask & (1 << i)) ms += pool[i].stageMs || 0;
    return ms;
  };
  // The allocator trades up to L^2 millionths of a millisecond for balance (BALANCE_EPS);
  // chasing a bound closer than that would only re-check ties.
  const slack = BALANCE_EPS * spec.layers ** 2;
  // An arrangement over devices outside the pool (a room past the limit) is no yardstick.
  let best = start && start.chain.every((d) => pool.includes(d)) ? { ...start, host: start.chain[0] } : null;
  const ceiling = best ? best.total - slack : Infinity;
  const least = layerSums(spec).work[spec.layers] * Math.min(...pool.map((d) => d.msPerLayer));
  const masks = [], who = [], floor = [];
  let first = -1, bounded = 0;
  for (let mask = 1; mask < 1 << n; mask++) {
    for (const h of hosts) {
      if (!(mask & (1 << h))) continue;
      bounded++;
      const paid = fixed(mask, h);
      if (paid + least >= ceiling) continue;                          // too much network, however fast the devices
      const lb = paid + bound(mask, h);
      if (!(lb < ceiling)) continue;                                  // too slow, or it does not fit
      masks.push(mask); who.push(h); floor.push(lb);
      if (first < 0 || lb < floor[first]) first = floor.length - 1;
    }
  }
  if (first < 0 && !best) return null;

  let checked = 0;
  const seat = new Map(pool.map((d, i) => [d, i]));
  const link = (a, b) => D[seat.get(a) * n + seat.get(b)];
  const hops = (chain) => { let ms = 0; for (let i = 0; i < chain.length; i++) ms += link(chain[i], chain[(i + 1) % chain.length]); return ms; };
  const consider = (k, exactly = false) => {
    const h = who[k], cycle = tours.order(masks[k]), at = cycle.indexOf(h), tour = tours.cost[masks[k]];
    const chain = cycle.slice(at).concat(cycle.slice(0, at)).map((i) => pool[i]);
    const other = fixed(masks[k], h) - tour, below = best ? best.total : Infinity;
    const got = exactly ? arrangeExactly(spec, chain, { link, other, below })
      : arrange(spec, chain, { hops, other, floor: floor[k] - tour - other, below });
    checked++;
    if (got) best = { ...got, host: pool[h] };
  };

  if (first >= 0) consider(first);
  let open = [];
  for (let k = 0; k < floor.length; k++) if (k !== first && (!best || floor[k] < best.total - slack)) open.push(k);
  open.sort((x, y) => floor[x] - floor[y]);
  let proven = true;
  for (const k of open) {
    if (best && floor[k] >= best.total - slack) break;               // sorted: nothing left can win
    if (best && now() - t0 > SEARCH_MS) { proven = false; break; }
    consider(k);
  }
  if (!best) return null;
  // Groups too large to have been tried in every order, that could still hold something
  // better than what was found.
  if (spec.bytesOf) {
    for (const k of first < 0 ? [] : [first, ...open].sort((x, y) => floor[x] - floor[y])) {
      if (floor[k] >= best.total - slack) break;
      const workers = popcount(masks[k]) - 1;
      if (workers <= TRY_ALL_ORDERS) continue;
      if (workers > SOLVE_ORDER || now() - t0 > SEARCH_MS) { proven = false; break; }
      consider(k, true);
    }
  }

  // What the room would pay at best with one more device in the chain: the reason to give
  // someone who asks why theirs was left out.
  const inside = best.chain.reduce((m, d) => m | (1 << pool.indexOf(d)), 0);
  const withDevice = (d) => {
    const i = pool.indexOf(d);
    if (i < 0) return null;
    return Math.min(...hosts.map((h) => ((inside | (1 << i)) & (1 << h) ? fixed(inside | (1 << i), h) + bound(inside | (1 << i), h) : Infinity)));
  };
  return build(spec, best.chain, best.counts, devices, rtt, explain(spec, best, devices, withDevice), {
    searched: bounded, checked,
    exactTour: devices.length <= EXACT_LIMIT, proven: proven && devices.length <= EXACT_LIMIT,
  });
}

// A room past the exact limit: its nine fastest devices, and the three of the rest that
// lend the most memory, because a model that does not fit needs memory before speed.
function shortlist(devices) {
  const quick = devices.slice().sort((a, b) => a.msPerLayer - b.msPerLayer);
  const rest = quick.splice(EXACT_LIMIT - 3).sort((a, b) => b.budgetBytes - a.budgetBytes);
  return quick.concat(rest.slice(0, 3));
}

// Fill the fastest device first, then the next fastest, until the model is placed. Phones
// come after computers whatever they measure: a phone that heats up slows down within
// minutes, and one that is put in a pocket is gone. Devices the model does not need stay
// out, since each one in the chain costs every token a trip across the network.
//
// Only the host needs a choice. The fastest device usually is it, but the host also holds
// the output head, and on a small graphics card that can push ten layers onto something
// slower -- so every eligible host is filled the same way and the quickest result kept.
const before = (a, b) => (a.kind === "phone") - (b.kind === "phone") || a.msPerLayer - b.msPerLayer;

function fillFastest(spec, devices, rtt) {
  const dist = distance(spec, rtt);
  const hops = (chain) => chain.reduce((ms, d, i) => ms + dist(d.id, chain[(i + 1) % chain.length].id), 0);
  const line = devices.slice().sort(before);
  let best = null;
  for (const h of line) {
    if (!canHost(spec, h)) continue;
    const others = line.filter((d) => d !== h);
    // Whatever is faster than this host is worth filling before it; the rest only if needed.
    // One device past the first group that fits is still tried: when layers come in two
    // sizes, a spare seat can let every faster device be filled to the brim.
    for (let k = others.filter((d) => before(d, h) < 0).length, fitted = 0; k <= others.length && fitted < 2; k++) {
      const group = [h, ...others.slice(0, k)];
      if (group.length > spec.layers) break;
      const floor = computeBound(spec, group)((1 << group.length) - 1, 0);
      if (!Number.isFinite(floor)) continue;                          // not enough memory yet
      const ids = group.map((d) => d.id), byId = new Map(group.map((d) => [d.id, d]));
      const tour = ids.length <= EXACT_LIMIT ? bestTour(ids, dist) : heuristicTour(ids, dist);
      const at = tour.order.indexOf(h.id);
      const got = arrange(spec, tour.order.slice(at).concat(tour.order.slice(0, at)).map((id) => byId.get(id)),
        { hops, floor, other: hostOverheadMs(spec, h.msPerLayer, h) + group.reduce((ms, d) => ms + stageMs(d, group.length), 0) });
      if (!got) continue;                                             // fits on paper, not in one run each
      fitted++;
      if (!best || got.total < best.total) best = got;
      if (!spec.bytesOf) break;                                       // identical layers: a spare seat changes nothing
    }
  }
  return best;
}

function planFastest(spec, devices, rtt, best = fillFastest(spec, devices, rtt)) {
  if (!best) return null;
  const filled = best.chain.slice().sort(before), kept = new Set(best.chain);
  const why = [
    filled.length === 1
      ? `${filled[0].name} is filled first and holds the whole model, so nothing crosses the network.`
      : `Filled in order of speed: ${filled.map((d) => `${d.name} (${perLayer(d)})`).join(", then ")}.`,
    `Host: ${best.chain[0].name}, which also runs the output head, worth ${spec.headRatio.toFixed(1)} layers.`,
  ];
  const spare = devices.filter((d) => !kept.has(d));
  if (spare.length) why.push(`Not needed: ${spare.map((d) => d.name).join(", ")}. The model is placed without ${spare.length > 1 ? "them" : "it"}.`);
  if (best.chain.length > 1) why.push(`The chain runs ${best.chain.map((d) => d.name).join(" → ")} and back, the shortest way round these devices.`);
  return build(spec, best.chain, best.counts, devices, rtt, why);
}

const perLayer = (d) => `${d.msPerLayer.toFixed(2)} ms per layer`;

// The reasoning, in words. A plan nobody can interrogate is a plan nobody trusts, and
// "why did it leave my phone out" is the first question asked.
function explain(spec, best, devices, withDevice) {
  const why = [];
  const able = devices.filter((d) => canHost(spec, d));
  const faster = able.filter((d) => d.msPerLayer < best.host.msPerLayer).length;

  why.push(
    `Host: ${best.host.name} at ${perLayer(best.host)}, ` +
    (faster === 0
      ? `the fastest of ${able.length} device${able.length > 1 ? "s" : ""} able to hold the output head.`
      : `chosen over ${faster} faster device${faster > 1 ? "s" : ""} because of memory or link cost.`) +
    ` The head alone is ${spec.headRatio.toFixed(1)} layers of work and runs here.`
  );

  if (best.chain.length === 1) {
    why.push("Running solo. Splitting would add hops without reducing total compute, because each token passes through every layer in turn.");
  } else {
    why.push(`Chain: ${best.chain.map((d) => d.name).join(" → ")} → back to host. ${best.chain.length} devices, ${best.chain.length} hops, ${best.tourMs.toFixed(1)} ms of network per token.`);
  }

  const kept = new Set(best.chain.map((d) => d.id));
  for (const d of devices) {
    if (kept.has(d.id)) continue;
    const ms = withDevice(d);
    why.push(ms == null || !Number.isFinite(ms)
      ? `Dropped ${d.name}: the ${(d.budgetBytes / 2 ** 30).toFixed(1)} GB it lends does not hold a layer that is still needed.`
      : `Dropped ${d.name}: with it in the chain a token would take at least ${ms.toFixed(1)} ms instead of ${best.total.toFixed(1)}.`);
  }

  const slowest = best.chain.reduce((a, b) => (a.msPerLayer > b.msPerLayer ? a : b));
  const fastest = best.chain.reduce((a, b) => (a.msPerLayer < b.msPerLayer ? a : b));
  if (best.chain.length > 1 && slowest.msPerLayer > fastest.msPerLayer * 1.25) {
    const i = best.chain.indexOf(slowest), j = best.chain.indexOf(fastest);
    why.push(
      `${fastest.name} is ${(slowest.msPerLayer / fastest.msPerLayer).toFixed(1)}× faster than ${slowest.name}, ` +
      `so it holds ${best.counts[j]} layers against ${best.counts[i]}.`
    );
  }
  return why;
}

// ---------------------------------------------------------------- entry point

// devices: [{ id, name, msPerLayer, budgetBytes }], and where the device knows it
//          kind          "computer" | "phone" | "terminal"; "fastest" fills phones last
//          ramBytes      ordinary memory it can spare, which a host needs for the embedding
//          maxBindBytes  the largest buffer its GPU binds
//          canHost       false: never the host, whatever its memory says
//          gbps, stageMs what the GPU probe measured besides speed (cost.js)
// rtt:     (a, b) -> ms, optionally with an .mbps(a, b) for link bandwidth
export function plan(spec, devices, rtt, { strategy = "optimal" } = {}) {
  if (!devices.length) return null;
  const t0 = (typeof performance !== "undefined" ? performance : Date).now();
  let p = null;

  switch (strategy) {
    case "solo":
      p = planSolo(spec, devices, rtt);
      break;

    case "even":
      p = planWeighted(spec, devices, rtt, {
        order: (d) => d,                                  // join order, as found
        weightOf: () => 1,
        label: "Equal split in join order. Ignores how fast each device is and how far apart they are.",
      });
      break;

    case "memory":
      p = planWeighted(spec, devices, rtt, {
        order: (d) => d.sort((a, b) => b.budgetBytes - a.budgetBytes),
        weightOf: (d) => d.budgetBytes,
        label: "Layers in proportion to memory, biggest device first — exo's ring memory-weighted partitioning. Nothing here measures speed or distance.",
      });
      break;

    case "compute":
      p = planWeighted(spec, devices, rtt, {
        order: (d) => d,
        weightOf: (d) => 1 / Math.max(d.msPerLayer, 1e-6),
        label: "Layers in proportion to measured speed, but in join order and blind to the network.",
      });
      break;

    case "fastest":
      p = planFastest(spec, devices, rtt);
      break;

    case "optimal":
      p = planOptimal(spec, devices, rtt);
      break;

    case "auto":
      p = planAuto(spec, devices, rtt);
      break;

    default:
      throw new Error("unknown strategy: " + strategy);
  }

  if (!p) return null;
  p.strategy = strategy;
  p.solveMs = (typeof performance !== "undefined" ? performance : Date).now() - t0;
  return p;
}

// The room's default: fill the fastest device first, unless searching every arrangement
// finds a quicker one. Usually they agree, and then the simple reason is the one to give.
function planAuto(spec, devices, rtt) {
  const start = fillFastest(spec, devices, rtt);
  const simple = planFastest(spec, devices, rtt, start), searched = planOptimal(spec, devices, rtt, start);
  if (!simple || !searched) return simple || searched;
  const a = simple.predicted.totalMs, b = searched.predicted.totalMs;
  if (a <= b + BALANCE_EPS * spec.layers ** 2) {
    return { ...simple, picked: "fastest", searched: searched.searched, proven: searched.proven,
      why: ["Fastest first. Searching every other arrangement of this room found nothing quicker.", ...simple.why] };
  }
  return { ...searched, picked: "optimal",
    why: [`Searched every arrangement: this one takes ${b.toFixed(1)} ms per token, against ${a.toFixed(1)} for filling the fastest device first.`, ...searched.why] };
}

// Run every strategy over the same room. This is the benchmark from the deck: same
// devices, same model, one number each.
export function compareAll(spec, devices, rtt) {
  const rows = [];
  for (const s of STRATEGIES) {
    let p = null;
    try { p = plan(spec, devices, rtt, { strategy: s }); } catch { /* infeasible */ }
    rows.push({
      strategy: s,
      feasible: !!p,
      totalMs: p?.predicted.totalMs ?? null,
      tokensPerSec: p?.predicted.tokensPerSec ?? null,
      devices: p?.chain.length ?? 0,
      host: p ? p.predicted.perDevice[0].name : null,
      plan: p,
    });
  }
  const feasible = rows.filter((r) => r.feasible);
  const bestMs = Math.min(...feasible.map((r) => r.totalMs));
  for (const r of rows) r.relative = r.feasible ? r.totalMs / bestMs : null;
  return rows.sort((a, b) => (a.totalMs ?? Infinity) - (b.totalMs ?? Infinity));
}

export { modelSpec, layerCap, canHost, memoryFor, predict };
