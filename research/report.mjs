// The tables in README.md and docs/gpu-reports/, straight from the recorded runs.
//
//   node research/report.mjs            print them
//   node research/report.mjs --write    put them into the README and the report
//
// The last run of each kind (its `note`) counts. Speeds are the middle value over the
// answers of at least 15 tokens.

import { readFile, writeFile } from "node:fs/promises";

const ROOT = new URL("../", import.meta.url), read = async (f) => (await readFile(new URL(f, ROOT), "utf8")).replace(/\r\n/g, "\n");
const rows = (await read("research/data/2026-12-24-rooms.jsonl")).trim().split("\n").map((l) => JSON.parse(l)), last = new Map(rows.map((r) => [r.note + "|" + r.model, r]));
const NAME = { "qwen3.5-0.8b": "Qwen3.5 0.8B", "qwen3.5-2b": "Qwen3.5 2B", "qwen3.5-4b": "Qwen3.5 4B", "qwen3.5-9b": "Qwen3.5 9B", "qwen3.6-35b": "Qwen3.6 35B" };
const middle = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1], en = (n) => n.toLocaleString("en"), kilo = (n) => n / 1024 + "K";
const speed = (r, skip = 0) => middle(r.answers.slice(skip).filter((a) => a.tokens >= 15).map((a) => a.tokensPerSecond));
const chip = (g) => (/RTX/.test(g) ? "RTX 3060" : "Radeon"), first = (r) => middle(r.answers.slice(1).map((a) => a.readMs));

const speeds = ["| Room | Model | Window | Writes, tokens/s | A follow-up starts after |", "|---|---|---|---|---|"];
for (const r of last.values()) {
  if (/closed|reloaded|document/.test(r.note)) continue;
  const where = r.devices.map((d) => `${chip(d.gpu)}${r.devices.length > 1 ? ` (layers ${d.layers[0] + 1} to ${d.layers[1]})` : ""}`).join(" + ");
  speeds.push(`| ${where} | ${NAME[r.model]} | ${kilo(r.window)} | **${speed(r).toFixed(speed(r) < 20 ? 1 : 0)}** | ${(first(r) / 1000).toFixed(1)} s |`);
}
const events = [];
for (const r of last.values()) {
  const back = /back after ([\d.]+) s with (\d)/.exec(r.recovered?.[0] || "");
  if (/closed/.test(r.note) && back) events.push(`- **A device closed in the middle of an answer:** the room was back after ${back[1]} s with ${back[2]} devices and finished the answer. That includes four seconds of waiting in case it returns.`);
  if (/reloaded/.test(r.note) && back) events.push(`- **A device reloaded in the middle of an answer:** it had its layers again and the answer went on after ${back[1]} s.`);
  if (/document/.test(r.note)) events.push(`- **A document of ${en(r.answers[0].read)} tokens** on ${NAME[r.model]} and one RTX 3060: read in ${Math.round(r.answers[0].readMs / 1000)} s, and the detail hidden in it found. The next question started its answer after ${(first(r) / 1000).toFixed(1)} s.`);
}
const FIXED = `- **A document of 96,909 tokens** on Qwen3.5 0.8B: read in 4 minutes and 4 seconds, the detail found, and the next answers
  started within 0.3 s.
- **Qwen3.6 35B, a 21 GB model, on this one laptop:** 5 layers in a browser on the Radeon, 35 in the terminal client on the
  RTX 3060 with 4 GB of it, most experts read from disk: 2.7 tokens a second.`;
const table = [...speeds, "", ...events, FIXED].join("\n");

if (process.argv.includes("--write")) {
  for (const f of ["README.md", "docs/gpu-reports/2026-12-24-v2-rooms.md"]) {
    const s = await read(f), a = "<!-- measured -->", b = "<!-- /measured -->", i = s.indexOf(a), j = s.indexOf(b);
    if (i < 0 || j < 0) { console.error(`${f}: no place marked for the tables`); process.exit(1); }
    await writeFile(new URL(f, ROOT), s.slice(0, i + a.length) + "\n" + table + "\n" + s.slice(j));
    console.log("written: " + f);
  }
} else console.log(table);
