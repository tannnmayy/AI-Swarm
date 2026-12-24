// Rooms whose graphics chips cannot hold a mixture-of-experts model between them.
//
// Nearly all of such a model is experts, and a word uses 8 of the 256 in each layer. So a
// device with a graphics card of its own can keep most of its layers' experts in the
// computer's memory, or on its disk, and only the recently used ones on the card
// (engine/offload.mjs). It then holds more layers than its card has room for, and runs
// each of them more slowly.
//
// The planner knows memory and speed, not where bytes are kept. So such a device is
// described to it as one with more memory and a slower chip, the plan is made as always,
// and then every share is checked against what that device can really do with it.

import { plan as solve } from "./plan.js";
import { memoryFor } from "./cost.js";
import { offloadPlan } from "../engine/offload.mjs";

export const canSpill = (d) => (d.spare?.ram || 0) > 1e9 || !!d.spare?.disk;

const share = (manifest, d, range, ctx, hasHead) => offloadPlan({
  manifest, range, ctx, hasHead, budgetBytes: d.realBytes ?? d.budgetBytes, ramBytes: d.spare?.ram || 0, disk: !!d.spare?.disk,
  rates: { layerMs: d.realMs ?? d.msPerLayer },
});

// The device as the planner should see it: as many layers as it can run one way or another.
function stretched(manifest, spec, d, ctx) {
  if (!canSpill(d)) return d;
  const most = (host) => { for (let n = spec.layers; n > 0; n--) { const p = share(manifest, d, [0, n], ctx, host); if (p.fits) return [n, p]; } return [0, null]; };
  const [n, p] = most(false), [h] = most(true);
  if (!n || !p.offload) return d;
  // as a worker, or as the host with fewer layers and the output head
  const bytes = Math.max(memoryFor(spec, n, false, 0), h ? memoryFor(spec, h, true, 0) : 0);
  return { ...d, realBytes: d.budgetBytes, realMs: d.msPerLayer, budgetBytes: Math.ceil(bytes * 1.001), msPerLayer: Math.max(d.msPerLayer, p.estimate.msPerToken / n) };
}

// makeSpec(ctx) as in scheduler/context.js. windows: the ones to try, best first.
// Returns { ctx, spec, plan, spill: [ids of devices that keep experts off their card] } or null.
export function spillPlan(manifest, makeSpec, devices, rtt, { windows = [32768, 16384, 8192], strategy = "auto" } = {}) {
  if (!devices.some(canSpill)) return null;
  for (const ctx of windows) {
    const spec = makeSpec(ctx);
    if (!spec.experts) return null;
    let room = devices.map((d) => stretched(manifest, spec, d, ctx));
    for (let tries = 0; tries < 24; tries++) {
      let p = null;
      try { p = solve(spec, room, rtt, { strategy }); } catch { /* infeasible */ }
      if (!p) break;
      const by = new Map(room.map((d) => [d.id, d])), spill = [];
      let wrong = null;
      for (let i = 0; i < p.chain.length && !wrong; i++) {
        const d = by.get(p.chain[i]);
        if (d.realBytes === undefined) continue;
        const s = share(manifest, d, p.ranges[i], ctx, i === 0);
        if (!s.fits) wrong = d; else if (s.offload) spill.push(d.id);
      }
      if (!wrong) return { ctx, spec, plan: p, spill };
      // promised a little more than it can do: one layer less, and again
      room = room.map((d) => (d === wrong ? { ...d, budgetBytes: d.budgetBytes - spec.layerBytes - spec.kvBytesPerLayer } : d));
    }
  }
  return null;
}
