// The loop that keeps a waiting graphics card at full speed (engine/awake.mjs): when it
// starts, when it stops, and that a chip it does not help is left alone.
//
// Run: node tests/awake.test.mjs

import { Awake } from "../engine/awake.mjs";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };

// A chip under a clock of our own. `doze(warm)` is how long a turn takes on it, given for
// how long the loop has been keeping it busy.
function chip({ fullMs, turnMs }) {
  let t = 0, busySince = null, tasks = 0;
  const A = new Awake(null, { fullMs, now: () => t, task: async () => { tasks++; busySince ??= t; await new Promise((r) => setImmediate(r)); } });
  return {
    A, get tasks() { return tasks; }, pass: (ms) => { t += ms; },
    // n turns, 90 ms apart, the event loop running in between
    async turns(n) { for (let i = 0; i < n; i++) { t += 90; const ms = turnMs(A.lanes ? t - busySince : 0); t += ms; A.turn(ms); if (!A.lanes) busySince = null; await new Promise((r) => setImmediate(r)); } },
    async idle(ms) { t += ms; for (let i = 0; i < 6; i++) await new Promise((r) => setImmediate(r)); },
  };
}

console.log("\na graphics card that dozes between turns");
{
  const c = chip({ fullMs: 11, turnMs: (warm) => (warm > 1000 ? 11 : 26) });
  await c.turns(8);
  ok("slow turns are noticed and the loop starts", c.A.state === "trying" && c.A.lanes > 0);
  await c.turns(40);
  ok("it helped, so it stays", c.A.state === "on" && c.A.before === 26 && c.A.after === 11, JSON.stringify([c.A.state, c.A.before, c.A.after]));
  await c.idle(2000);
  const at = c.tasks; await c.idle(50);
  ok("nothing runs once the answer is over", c.A.lanes === 0 && c.tasks === at);
  await c.turns(1);
  ok("the next answer has it from the first word", c.A.lanes > 0 && c.A.state === "on");
  c.A.close(); await c.idle(0);
  ok("closing stops it", c.A.lanes === 0);
}

console.log("\nchips it does nothing for");
{
  const slow = chip({ fullMs: 30, turnMs: () => 46 });
  await slow.turns(60);
  ok("no gain, so it is switched off for good", slow.A.state === "useless" && slow.A.lanes === 0, slow.A.state);
  const n = slow.tasks; await slow.turns(30);
  ok("and not tried again", slow.tasks === n);
  const quick = chip({ fullMs: 11, turnMs: () => 12 });
  await quick.turns(60);
  ok("a chip already at full speed is never given it", quick.A.state === "watching" && quick.tasks === 0);
}

console.log("\nwhat counts as a turn");
{
  const c = chip({ fullMs: 11, turnMs: () => 26 });
  for (let i = 0; i < 50; i++) c.A.turn(null);
  ok("prompts and guesses are not compared with single tokens", c.A.state === "watching" && c.A.turns.length === 0);
  const dead = new Awake(null, { fullMs: 1, now: () => 0, task: async () => { throw new Error("device lost"); } });
  for (let i = 0; i < 9; i++) dead.turn(50);
  await new Promise((r) => setImmediate(r));
  ok("a lost device ends it quietly", dead.closed && dead.lanes === 0);
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
