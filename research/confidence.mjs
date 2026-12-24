// How sure are the drift rates? Positions of one answer are not independent, so whole
// questions are drawn again and again (bootstrap) and the middle 95% of the results kept.
//
//   node research/confidence.mjs [research/data/2026-12-24-drift-v2.jsonl]

import { readFile } from "node:fs/promises";
const file = process.argv[2] || new URL("data/2026-12-24-drift-v2.jsonl", import.meta.url);
let seed = 1; const rnd = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
for (const line of (await readFile(file, "utf8")).trim().split("\n")) {
  const r = JSON.parse(line), out = [];
  for (const how of ["plain", "thinking"]) {
    const q = r.each.map((e) => [e[how].reduce((a, b) => a + b, 0), e[how].length]), rates = [];
    for (let k = 0; k < 4000; k++) { let s = 0, n = 0; for (let i = 0; i < q.length; i++) { const [a, b] = q[(rnd() * q.length) | 0]; s += a; n += b; } rates.push(1e6 * s / n); }
    rates.sort((a, b) => a - b);
    out.push(`${(1e6 * q.reduce((a, x) => a + x[0], 0) / q.reduce((a, x) => a + x[1], 0)).toFixed(1)} (${rates[100].toFixed(0)} to ${rates[3899].toFixed(0)})`);
  }
  console.log([r.model, r.exactKernels ? "ordinary" : "8-bit", r.case, r.each.length + " questions", ...out].join(" | "));
}
