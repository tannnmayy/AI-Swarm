// The sampler, on its own.
//
//   node tests/sampling.test.mjs
//
// Two properties matter more than any other. Temperature 0 must be the room's old
// greedy argmax exactly, or every recorded golden stops meaning anything. And a
// draw must be a pure function of (logits, settings, seed, position), or a room
// that recovers from a departure mid-answer would sample a different word than
// the uninterrupted run did.

import { sampleToken, nucleus, uniformAt, newSeed, describeSampling, GREEDY } from "../room/sampling.js";
import { argmax } from "../engine/cpu.mjs";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => {
  if (cond) { pass++; console.log("  ok   " + name); }
  else { fail++; console.log("  FAIL " + name + (extra ? "\n         " + extra : "")); }
};

// Deterministic test data: a small LCG, so a failure reproduces.
let s = 0x2545f491;
const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const fromProbs = (p) => Float32Array.from(p.map(Math.log));

// ---------------------------------------------------------------- greedy
console.log("\ngreedy");
{
  let same = true;
  for (let t = 0; t < 500 && same; t++) {
    const l = Float32Array.from({ length: 1 + Math.floor(rnd() * 300) }, () => Math.round(gauss() * 4));
    same = sampleToken(l, GREEDY) === argmax(l);
  }
  ok("temperature 0 is the room's argmax, ties included, over 500 random vectors", same);
  ok("top-k and top-p do not change a greedy pick",
     sampleToken(fromProbs([0.1, 0.6, 0.3]), { temperature: 0, topK: 1, topP: 0.1 }) === 1);
  ok("missing settings mean greedy", sampleToken(fromProbs([0.2, 0.5, 0.3])) === 1);
  const nanAt0 = Float32Array.from([NaN, 1, 3, -Infinity]);
  ok("NaN and -Infinity never win", sampleToken(nanAt0, GREEDY) === 2 &&
     sampleToken(nanAt0, { temperature: 1, topK: 4 }, { seed: 1, pos: 1 }) !== 0);
}

// ---------------------------------------------------------------- randomness
console.log("\nrandomness is a function of (seed, position)");
{
  ok("the same seed and position give the same number", uniformAt(1234, 77) === uniformAt(1234, 77));
  let inRange = true;
  const seenU = new Set();
  for (let p = 0; p < 100000; p++) { const u = uniformAt(42, p); if (!(u >= 0 && u < 1)) inRange = false; seenU.add(u); }
  ok("numbers lie in [0, 1)", inRange);
  ok("100,000 consecutive positions give 100,000 distinct numbers", seenU.size === 100000, `${seenU.size}`);

  // Chi-square over 64 buckets: for 63 degrees of freedom, 110 is a p < 1e-4 bound.
  const B = 64, N = 200000, counts = new Array(B).fill(0);
  for (let p = 0; p < N; p++) counts[Math.floor(uniformAt(987654321, p) * B)]++;
  const exp = N / B;
  const chi = counts.reduce((a, c) => a + (c - exp) ** 2 / exp, 0);
  ok("uniform across 64 buckets (chi-square)", chi < 110, `chi-square ${chi.toFixed(1)}`);

  let corr = 0;
  for (let p = 0; p < 50000; p++) corr += (uniformAt(7, p) - 0.5) * (uniformAt(7, p + 1) - 0.5);
  ok("neighbouring positions are uncorrelated", Math.abs(corr / 50000) < 0.003, (corr / 50000).toExponential(2));

  let differ = 0;
  for (let p = 0; p < 1000; p++) if (uniformAt(1, p) !== uniformAt(2, p)) differ++;
  ok("a different seed gives different numbers", differ === 1000);
  const a = newSeed(), b = newSeed();
  ok("newSeed() gives 32-bit integers", Number.isInteger(a) && a >= 0 && a < 2 ** 32 && a !== b);
}

// ---------------------------------------------------------------- filters
console.log("\ntruncation");
{
  const l = fromProbs([0.5, 0.3, 0.15, 0.05]);
  const ids = (params) => nucleus(l, params).ids.join(",");
  ok("top-k keeps the k most likely, best first", ids({ temperature: 1, topK: 2 }) === "0,1");
  ok("top-p keeps the smallest prefix reaching p (0.8 -> 0.5 + 0.3)", ids({ temperature: 1, topP: 0.8 }) === "0,1");
  ok("top-p includes the token that crosses p (0.81)", ids({ temperature: 1, topP: 0.81 }) === "0,1,2");
  ok("min-p drops tokens under min-p x the best (0.2 x 0.5 = 0.1)", ids({ temperature: 1, minP: 0.2 }) === "0,1,2");
  ok("no truncation keeps everything", ids({ temperature: 1 }) === "0,1,2,3");
  const { probs } = nucleus(l, { temperature: 1, topK: 2 });
  // 1e-6, not tighter: the logits are float32, so log(0.5) and log(0.3) are already
  // rounded before the sampler ever sees them.
  ok("a truncated distribution is renormalised", Math.abs(probs[0] - 0.625) < 1e-6 && Math.abs(probs[1] - 0.375) < 1e-6,
     JSON.stringify(probs));
  const cold = nucleus(l, { temperature: 0.5 }).probs[0], warm = nucleus(l, { temperature: 2 }).probs[0];
  ok("lower temperature sharpens, higher flattens", cold > 0.5 && warm < 0.5, `${cold.toFixed(3)} / ${warm.toFixed(3)}`);
  const ties = Float32Array.from([1, 3, 3, 0, 3]);
  ok("top-k breaks ties toward the lower index", nucleus(ties, { temperature: 1, topK: 2 }).ids.join(",") === "1,2");

  let inTop = true;
  for (let p = 0; p < 4000 && inTop; p++) {
    const t = sampleToken(l, { temperature: 1.5, topK: 2 }, { seed: 99, pos: p });
    inTop = t === 0 || t === 1;
  }
  ok("draws never leave the top-k", inTop);
  let inNucleus = true;
  for (let p = 0; p < 4000 && inNucleus; p++) inNucleus = sampleToken(l, { temperature: 1, topP: 0.8 }, { seed: 5, pos: p }) < 2;
  ok("draws never leave the nucleus", inNucleus);
}

// ---------------------------------------------------------------- the draw
console.log("\ndraws follow the distribution");
{
  const p = [0.5, 0.3, 0.15, 0.05], l = fromProbs(p);
  const N = 40000, counts = [0, 0, 0, 0];
  for (let i = 0; i < N; i++) counts[sampleToken(l, { temperature: 1 }, { seed: 31337, pos: i })]++;
  const worst = Math.max(...counts.map((c, i) => Math.abs(c / N - p[i])));
  ok("40,000 draws land within 1.5% of the target probabilities", worst < 0.015,
     counts.map((c) => (c / N).toFixed(3)).join(" "));
  const again = [];
  for (let i = 0; i < 200; i++) again.push(sampleToken(l, { temperature: 1 }, { seed: 31337, pos: i }));
  const replay = [];
  for (let i = 199; i >= 0; i--) replay[i] = sampleToken(l, { temperature: 1 }, { seed: 31337, pos: i });
  ok("asking again, in any order, gives the same tokens", again.every((t, i) => t === replay[i]));
}

// ---------------------------------------------------------------- penalty
console.log("\npresence penalty");
{
  const l = fromProbs([0.6, 0.3, 0.1]);
  const seen = new Set([0]);
  ok("a heavily penalised token is never drawn", (() => {
    for (let p = 0; p < 2000; p++) if (sampleToken(l, { temperature: 1, presencePenalty: 50 }, { seed: 3, pos: p, seen }) === 0) return false;
    return true;
  })());
  ok("and greedy moves to the next best", sampleToken(l, { temperature: 0, presencePenalty: 50 }, { seen }) === 1);
  const before = l[0];
  nucleus(l, { temperature: 1, presencePenalty: 2 }, { seen });
  ok("the caller's logits are not modified", l[0] === before);
}

// ---------------------------------------------------------------- a real vocabulary
console.log("\nat Qwen3's vocabulary size");
{
  const V = 151936, l = new Float32Array(V);
  for (let i = 0; i < V; i++) l[i] = gauss() * 2.5;
  for (let i = 0; i < 40; i++) l[Math.floor(rnd() * V)] += 8 + rnd() * 6;     // a few strong candidates
  const qwen = { temperature: 0.6, topP: 0.95, topK: 20 };
  const t0 = performance.now();
  const picks = new Set();
  for (let p = 0; p < 50; p++) picks.add(sampleToken(l, qwen, { seed: 11, pos: p }));
  const perCall = (performance.now() - t0) / 50;
  console.log(`  ..   Qwen3 settings over ${V} logits: ${perCall.toFixed(2)} ms per token`);
  ok("sampling a full vocabulary stays cheap next to a token's lap", perCall < 25, `${perCall.toFixed(2)} ms`);
  ok("and actually varies its choice", picks.size > 1, `${picks.size} distinct`);
  const t1 = performance.now();
  sampleToken(l, { temperature: 0.7 }, { seed: 11, pos: 1 });
  console.log(`  ..   top-k off (threshold + sort): ${(performance.now() - t1).toFixed(2)} ms`);
}

// ---------------------------------------------------------------- labels
console.log("\nlabels");
ok("greedy is labelled greedy", describeSampling(GREEDY) === "greedy");
ok("settings are labelled in order",
   describeSampling({ temperature: 0.6, topP: 0.95, topK: 20 }) === "temperature 0.6 · top-p 0.95 · top-k 20");

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
