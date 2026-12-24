// Re-import the WebGPU engine this project builds on.
//
//   node tools/vendor-engine.mjs <path to a Pooled checkout>
//
// Copies exactly the files our two GPU engines need (the import closure of SEEDS)
// from Pooled's engine/ into engine/upstream/, prepending a three-line attribution
// header to each and changing nothing else. Keeping the copy mechanical is the
// point: an upstream fix is picked up by re-running this, and the line between
// imported code and our own never blurs. UPSTREAM.md records the pinned commit.
//
// The checkout must be clean and its files must have LF line endings
// (git config core.autocrlf false), or every hash below would depend on the
// machine that ran the copy.

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const OUT = path.join(ROOT, "engine", "upstream");

// What our adapters import directly; everything these import comes along.
const SEEDS = [
  "engine/engine.js",            // tokenizer, sampling helpers, the dense engine's front door
  "engine/dense.js",             // Qwen3 0.6B / 1.7B / 4B
  "engine/qwen35.js",            // Qwen3.5 / 3.6 / 3.8: Gated DeltaNet + attention, dense or MoE
  "engine/gguf.js",              // the file format, range by range
  "engine/preset.js",            // the options a room runs the hybrid engine with
  "engine/autotune.js",
  "engine/coop-tune-options.js",
  "engine/selftest.js",
  "engine/expert_store.js",      // MoE experts kept in RAM or on disk
  "engine/expert_opfs.js",       // ... on a browser's private disk
];
// Models this project does not run; their modules are left behind even where a
// shared file mentions them in a lazy import.
const SKIP = /qwen4exp|ngram|qsa/;

const src = process.argv[2];
if (!src || !fs.existsSync(path.join(src, "engine", "qwen35.js"))) {
  console.error("usage: node tools/vendor-engine.mjs <path to a Pooled checkout>");
  process.exit(1);
}
const git = (...a) => execFileSync("git", ["-C", src, ...a], { encoding: "utf8" }).trim();
const commit = git("rev-parse", "HEAD");
if (git("status", "--porcelain", "--", "engine")) {
  console.error("that checkout has local changes under engine/; refusing to vendor modified files");
  process.exit(1);
}

const IMPORT = /(?:^|\n)\s*(?:import|export)[^;"']*?from\s*["'](\.[^"']+)["']|import\(\s*["'](\.[^"']+)["']\s*\)|new URL\(\s*["'](\.[^"']+\.m?js)["']/g;
const files = new Map(), skipped = new Set();
const walk = (rel) => {
  const file = path.posix.normalize(rel);
  if (files.has(file)) return;
  if (SKIP.test(file)) { skipped.add(file); return; }
  const text = fs.readFileSync(path.join(src, file), "utf8");
  if (text.includes("\r\n")) throw new Error(`${file} has CRLF line endings; check it out with core.autocrlf false`);
  files.set(file, text);
  for (const m of text.matchAll(IMPORT)) walk(path.posix.join(path.posix.dirname(file), m[1] || m[2] || m[3]));
};
SEEDS.forEach(walk);
for (const f of files.keys()) {
  if (!f.startsWith("engine/")) throw new Error(`${f} is outside engine/: the closure is no longer self-contained`);
}

const header = `// Imported from Pooled (formerly SwarmLLM) — https://github.com/Nehanth/pooled
// Copyright (c) 2026 Nehanth Narendrula. MIT License; see THIRD_PARTY_NOTICES.md.
// Upstream commit ${commit}. Functionally unmodified; this header is the only addition.

`;

// Files from an earlier import that this one no longer needs are removed, so the
// directory is always one commit's worth of code and never a mixture.
for (const f of fs.readdirSync(OUT, { recursive: true })) {
  const p = path.join(OUT, String(f));
  if (fs.statSync(p).isFile() && path.basename(p) !== "LICENSE") fs.rmSync(p);
}
let lines = 0;
for (const [f, text] of files) {
  const to = path.join(OUT, f.slice("engine/".length));
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.writeFileSync(to, header + text);
  lines += text.split("\n").length - 1;
}
fs.copyFileSync(path.join(src, "LICENSE"), path.join(OUT, "LICENSE"));

console.log(`engine/upstream: ${files.size} files, ${lines} lines, from ${commit}`);
for (const f of [...files.keys()].sort()) console.log("  " + f.slice("engine/".length));
if (skipped.size) console.log(`left behind (models this project does not run): ${[...skipped].join(", ")}`);
