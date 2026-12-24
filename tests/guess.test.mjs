// Where guesses come from and how the room settles on how many to make (room/guess.js).
// That guessing never changes the text is tests/chain.test.mjs.
//
// Run: node tests/guess.test.mjs

import { Guesser, lookAhead } from "../room/guess.js";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

console.log("\nguesses from the text itself");
{
  const said = [9, 1, 2, 3, 4, 5, 6, 7, 8, 40, 41];
  ok("what followed the same words before is offered", lookAhead([...said, 1, 2, 3], 4).join() === "4,5,6,7");
  ok("two words in common are not enough", lookAhead([...said, 2, 3], 4).length === 0 || lookAhead([...said, 50, 2, 3], 4).length === 0);
  ok("of several places, the most recent of the best matches", lookAhead([1, 2, 3, 70, 71, 1, 2, 3, 80, 81, 1, 2, 3], 2).join() === "80,81");
  ok("a longer match beats a nearer one", lookAhead([5, 6, 1, 2, 3, 70, 71, 1, 2, 3, 80, 5, 6, 1, 2, 3], 1).join() === "70");
  ok("nothing to offer in a short or new text", !lookAhead([1, 2, 3], 4).length && !lookAhead([1, 2, 3, 4, 5, 6], 4).length);
}

// A chain whose steps take `cost(depth)` ms and get `right(depth)` guesses right on average.
// Returns how long it takes to write n tokens, next to always using the best depth.
function write(n, opts) {
  // several runs: with one, luck decides more than the rule being tested
  const runs = Array.from({ length: 12 }, (_, i) => once(n, opts, 7 + 1000 * i));
  return { ...runs[0], loss: runs.reduce((a, r) => a + r.loss, 0) / runs.length, runs };
}
function once(n, { solo = false, cost, right }, seed) {
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < 5; i++) rnd();
  const G = new Guesser({ canDraft: true, solo }), used = {};
  let tokens = 0, ms = 0;
  while (tokens < n) {
    const k = G.depth(); let got = 1; for (let i = 0; i < k && rnd() < right; i++) got++;
    const t = cost(k); ms += t; tokens += got; used[k] = (used[k] || 0) + 1; G.note(k, got, t); void G.worthIt;
  }
  const rate = (k) => { let e = 1; for (let i = 1; i <= k; i++) e += right ** i; return e / cost(k); };
  const best = Math.max(...(solo ? [0, 2, 3] : [0, 3, 5, 7]).map(rate));
  return { G, used, loss: ms / (tokens / best) - 1 };
}

console.log("\nhow many to guess");
{
  const wan = write(400, { cost: (k) => 120 + 4 * k, right: 0.75 });          // a long way round: every lap is mostly waiting
  ok("far apart, it guesses deep", (wan.used[7] || 0) > 0.6 * Object.values(wan.used).reduce((a, b) => a + b), JSON.stringify(wan.used));
  ok("and loses little to finding out", wan.loss < 0.1, wan.loss.toFixed(3));
  const slowHost = write(80, { cost: (k) => 75 + 45 * k, right: 0.6 });       // drafts cost the host more than the network saves
  ok("where guessing cannot win it never tries the deep ones", slowHost.runs.every((r) => !r.used[7] && (r.used[5] || 0) <= 2), JSON.stringify(slowHost.used));
  ok("so even a short answer hardly notices", slowHost.loss < 0.12, slowHost.loss.toFixed(3));
  const alone = write(400, { solo: true, cost: (k) => (k ? 14 + 3 * k : 7.5), right: 0.4 });
  ok("a fast chip alone stops guessing altogether", alone.G.arms.length === 1 && alone.loss < 0.06, JSON.stringify(alone.used) + alone.loss.toFixed(3));
  const G = new Guesser({ canDraft: true, solo: false, enabled: false });
  ok("switched off means off", G.depth() === 0 && !G.worthIt);
}
{
  // the network gets slow half way through
  const G = new Guesser({ canDraft: true, solo: false }); let lap = 20; const right = 0.8; let seed = 3; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const go = (n) => { const used = {}; for (let i = 0; i < n; i++) { const k = G.depth(); let got = 1; for (let j = 0; j < k && rnd() < right; j++) got++; G.note(k, got, lap + 30 * k); used[k] = (used[k] || 0) + 1; void G.worthIt; } return used; };
  go(30); lap = 400; const after = go(200);
  ok("it notices when guessing starts to pay", G.best() !== 0, JSON.stringify(after));
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
