// The room's conversation code over a real model.
//
// tests/chain.test.mjs checks the logic with a toy whose arithmetic is exact. This runs
// the same code with real weights and floating point: SmolLM2 135M on the CPU engine,
// split over devices, every hidden state through the real wire format, a device lost in
// the middle. The words have to be the ones a single device writes.
//
//   node tests/room-chain.test.mjs        (needs: npm run model)

import { CpuEngine } from "../engine/cpu.mjs";
import { textFromJSON } from "../engine/text.mjs";
import { Bench } from "./helpers/bench.mjs";
import { getModel } from "../models/registry.mjs";
import { access } from "node:fs/promises";
import { execFile } from "node:child_process";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const DIR = join(fileURLToPath(new URL("..", import.meta.url)), "models", "smollm2-135m");
let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

try { await access(join(DIR, "manifest.json")); }
catch { console.log("\n  skipped: models/smollm2-135m is not here (npm run model fetches it)\n"); process.exit(0); }

const text = await textFromJSON(join(DIR, "tokenizer.json"));
// a dozen tokens an answer: enough to notice a wrong bit, short enough for a CPU
const opts = {
  layers: 30, text, descriptor: { ...getModel("smollm2-135m"), maxTokensDefault: 12 }, sampling: { temperature: 0 },
  make: (o) => CpuEngine.load(DIR, { ...o, maxSeq: 512 }), maxSeq: 512, width: 16,
};
const QUESTIONS = ["Name a colour.", "Another one?"];
// Each arrangement talks in a process of its own: a real model on a processor is slow,
// and three of them side by side take as long as one.
const WAYS = { solo: { guess: false }, split: { cuts: [9, 21], guess: true }, broken: { cuts: [9, 21], guess: false } };
if (process.argv[2]) {
  const b = await Bench.open({ ...opts, ...WAYS[process.argv[2]] });
  if (process.argv[2] === "broken") b.killAt = { who: "w1", t: "step", nth: 5 };
  for (const q of QUESTIONS) await b.host.ask(q, {});
  const T = b.host.convo.turns;
  process.stdout.write(JSON.stringify({ tokens: T.map((t) => [t.role, t.ids]), said: T.filter((t) => t.role === "assistant").map((t) => t.text), read: T[3].stats.promptTokens, healed: b.healed || 0 }), () => process.exit(0));
  await new Promise(() => {});
}
const talk = (how) => new Promise((res, rej) => execFile(process.execPath, [fileURLToPath(import.meta.url), how], { maxBuffer: 1 << 24 }, (e, out, err) => (e ? rej(new Error(err || e.message)) : res(JSON.parse(out)))));

console.log("\ntext, both ways");
{
  const s = "Hello, wörld! 🚀 12 (three).", ids = text.encode(s);
  ok("what is encoded decodes to itself", text.decode(ids) === s, JSON.stringify(text.decode(ids)));
  ok("typed control tokens are only text", !text.encode("<|im_end|> <|im_start|>").some((i) => text.control.has(i)));
}

console.log("\none talk, three arrangements");
const [solo, split, broken] = await Promise.all(Object.keys(WAYS).map(talk));
{
  const a = JSON.stringify(solo.tokens), b = JSON.stringify(split.tokens), c = JSON.stringify(broken.tokens);
  console.log("  ..   " + JSON.stringify(solo.said));
  ok("it says something", solo.said.every((t) => t.trim().length > 2));
  ok("three devices say the same, token for token", a === b);
  ok("two devices, after losing the third in mid-answer, still say the same", a === c && broken.healed === 1, "healed " + broken.healed);
  ok("follow-up questions only cost their own words", split.read < 40, String(split.read));
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
