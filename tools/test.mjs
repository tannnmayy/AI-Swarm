// Run the test files, several at a time.
//
//   node tools/test.mjs            every file in tests/, ui/tests/ and native/test/
//   node tools/test.mjs room wire  only files whose name contains one of these
//
// Each file is a plain program that prints its checks and exits non-zero on failure, so
// any of them can also be run on its own. What a passing file printed is summed up in one
// line; what a failing one printed is shown whole.

import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { readdir } from "node:fs/promises";
import { availableParallelism } from "node:os";
import { fileURLToPath } from "node:url";
import { basename, join } from "node:path";

const ROOT = fileURLToPath(new URL("..", import.meta.url)), want = process.argv.slice(2);
// the terminal client has its own dependencies; without them its tests have nothing to run on
const DIRS = ["tests", "ui/tests", ...(existsSync(join(ROOT, "native/node_modules")) ? ["native/test"] : [])];
const files = [];
for (const dir of DIRS) for (const f of (await readdir(join(ROOT, dir)).catch(() => [])).sort()) if (f.endsWith(".test.mjs") && (!want.length || want.some((w) => f.includes(w)))) files.push(join(dir, f));
if (!files.length) { console.error("no test file matches " + want.join(", ")); process.exit(1); }

const run = (f) => new Promise((resolve) => {
  const t = Date.now(), p = spawn(process.execPath, [join(ROOT, f)], { env: process.env });
  let out = "";
  p.stdout.on("data", (d) => { out += d; }); p.stderr.on("data", (d) => { out += d; });
  p.on("close", (code) => resolve({ f, code, out, s: (Date.now() - t) / 1000, ok: (out.match(/^( {2}ok|✔) /gm) || []).length, fail: (out.match(/^ {2}FAIL /gm) || []).length }));
});

let next = 0, checks = 0; const bad = [];
const t0 = Date.now();
await Promise.all(Array.from({ length: Math.max(1, Math.min(6, availableParallelism() >> 1)) }, async () => {
  while (next < files.length) {
    const r = await run(files[next++]);
    checks += r.ok;
    if (r.code !== 0) bad.push(r);
    console.log(`  ${r.code === 0 ? "ok  " : "FAIL"} ${basename(r.f, ".test.mjs").padEnd(18)} ${String(r.ok).padStart(4)} checks  ${r.s.toFixed(1)} s${r.fail ? `  ${r.fail} failed` : ""}`);
  }
}));
for (const r of bad) console.log(`\n---- ${r.f}\n${r.out}`);
console.log(`\n${files.length} files, ${checks} checks passed${bad.length ? `, ${bad.length} file${bad.length > 1 ? "s" : ""} failed` : ""}, ${((Date.now() - t0) / 1000).toFixed(0)} s\n`);
process.exit(bad.length ? 1 : 0);
