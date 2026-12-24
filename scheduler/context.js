// How long a conversation can this room hold?
//
// A longer window costs memory, not speed: a token only ever reads the positions already
// filled. So the question is never "how much context is reasonable", it is "what is the
// longest window these devices can hold, and what does it cost". It can cost two things.
// The extra memory can push layers onto a slower device, or it can force one more device
// into the chain, which costs every token a trip across the network. Up to that point the
// longer window is free, and the room should simply have it.
//
// Past that point it is a trade, and the room makes it in favour of memory. Text that
// arrives faster than it can be read is no use to anyone, while a conversation that has
// forgotten its own beginning is broken. So up to a comfortable length a longer window may
// cost speed as long as writing stays quicker than reading; beyond it, only a little.
// Anyone who wants the last token of speed can pick a shorter one.
//
// Pure, like the planner it calls: the page asks on every change to the roster.

import { plan, DEFAULT_STRATEGY } from "./plan.js";
import { roomBytes } from "./spec.js";

export const LADDER = [8192, 16384, 32768, 65536, 131072, 262144];

// Tried only when the room cannot hold the shortest window of the ladder. A short
// conversation is worth having; a refusal is not.
const SMALLER = [4096, 2048];

// Within this of the shortest window's speed, a longer one counts as free.
const SAME_SPEED = 0.05;

// Up to ENOUGH, about twenty-five pages of conversation, a room gives up speed for a longer
// window, and takes in another device if it must, while it still writes READABLE tokens a
// second. (People read about four words a second, which is five to six tokens.) A room that
// never reaches that speed holds on to three quarters of what it has. Beyond ENOUGH a
// doubling may cost a tenth, with the devices already in it.
const ENOUGH = 32768, READABLE = 7, WORTH_BELOW = 1.25, WORTH_ABOVE = 1.1, WORTH_TOTAL = 1.5;

// Pick a context window for a room.
//
//   makeSpec(ctx)  the model's cost at that window (scheduler/spec.js)
//   choice         "auto", or a number of tokens someone asked for
//   ladder, base   the windows to offer, and the one whose speed the others are held to
//                  (by default the shortest that fits)
//
// Returns
//   ctx       the window to run, or null when the room cannot hold even the shortest
//   plan      the placement for it, spec its cost
//   options   one row per window: { ctx, needBytes, shortBytes, fits, sameSpeed,
//             devices, tokensPerSec, plan }
//   reduced   the choice did not fit, and ctx is the longest window below it that does
export function pickContext(makeSpec, devices, rtt, {
  ladder = LADDER, base = null, strategy = DEFAULT_STRATEGY, choice = "auto", contextMax = null,
} = {}) {
  const have = devices.reduce((s, d) => s + d.budgetBytes, 0);
  const wanted = typeof choice === "number" && choice > 0 ? Math.floor(choice) : null;
  const limit = contextMax || makeSpec(ladder[0]).contextMax || Infinity;

  const look = (ctx) => {
    const spec = makeSpec(ctx);
    let p = null;
    try { p = devices.length ? plan(spec, devices, rtt, { strategy }) : null; } catch { /* infeasible */ }
    const needBytes = roomBytes(spec, p ? p.chain.length : 1);
    return {
      ctx, spec, plan: p, fits: !!p, needBytes,
      // What is missing, for a room that is short. A plan can also fail with enough
      // memory in total (nobody can be host, or the pieces do not divide), and then
      // the shortfall is honestly zero and the reason is elsewhere.
      shortBytes: p ? 0 : Math.max(0, needBytes - have),
      devices: p ? p.chain.length : 0,
      tokensPerSec: p ? p.predicted.tokensPerSec : null,
      totalMs: p ? p.predicted.totalMs : null,
      sameSpeed: false,
    };
  };

  const steps = [...new Set([...ladder, ...(wanted ? [wanted] : [])])].filter((c) => c <= limit).sort((a, b) => a - b);
  if (!steps.length) steps.push(limit);
  let rows = steps.map(look);
  if (!rows.some((r) => r.fits)) {
    for (const c of SMALLER) {
      if (c >= rows[0].ctx) continue;
      const r = look(c);
      rows = [r, ...rows];
      if (r.fits) break;
    }
  }

  const fitting = rows.filter((r) => r.fits);
  const from = (base && fitting.find((r) => r.ctx === base)) || fitting[0] || null;
  for (const r of fitting) r.sameSpeed = r.devices <= from.devices && r.totalMs <= from.totalMs * (1 + SAME_SPEED);

  let got = null, reduced = false;
  if (wanted) {
    got = fitting.find((r) => r.ctx === wanted) || null;
    if (!got) {
      got = fitting.filter((r) => r.ctx < wanted).pop() || fitting[0] || null;
      reduced = !!got;
    }
  } else {
    // Walk up from the shortest window that fits, and stop at the first step not worth it.
    for (const r of fitting) {
      if (!got || r.ctx <= from.ctx) { got = r; continue; }
      const doublings = Math.log2(r.ctx / got.ctx);
      if (r.ctx <= ENOUGH) {
        if (r.tokensPerSec < READABLE && r.totalMs > got.totalMs * WORTH_BELOW ** doublings) break;
      } else if (r.devices > got.devices || r.totalMs > got.totalMs * WORTH_ABOVE ** doublings || r.totalMs > Math.max(from.totalMs * WORTH_TOTAL, got.totalMs)) break;
      got = r;
    }
  }

  return {
    ctx: got ? got.ctx : null,
    plan: got ? got.plan : null,
    spec: got ? got.spec : null,
    reduced,
    options: rows.map(({ spec, totalMs, ...row }) => row),
  };
}
