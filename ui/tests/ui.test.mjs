// The parts of the interface that can be checked without a browser.
//
//   node ui/tests/ui.test.mjs
//
// Three kinds of thing: text from other people's devices must never become markup,
// the renderer must survive every half-written answer it will be shown, and the
// pages must stay whole (every file they name exists, every button has a handler,
// nothing is fetched from another site).

import { readdirSync, readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { html, bytes, kilo, raw, rate, seconds } from "../dom.js";
import { drawBlock, highlight, split } from "../markdown.js";
import { mathML } from "../math.js";
import { Colours, spread } from "../swarm-map.js";
import { mainView, tidy } from "../view.js";
import { solve } from "../figures/planner.js";
import { stopsFor } from "../panels.js";
import { timeLeft } from "../chat.js";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
let pass = 0, fail = 0;
const ok = (name, good, more = "") => { if (good) pass++; else fail++; console.log(`  ${good ? "ok  " : "FAIL"} ${name}${good || !more ? "" : "  " + more}`); };
const md = (s) => split(s).map(drawBlock).join("");

console.log("\nmarkup is escaped unless it was built here");
{
  const evil = `<img src=x onerror="alert(1)">`;
  ok("a value in a template is text", String(html`<b title="${evil}">${evil}</b>`) === `<b title="&lt;img src=x onerror=&quot;alert(1)&quot;&gt;">&lt;img src=x onerror=&quot;alert(1)&quot;&gt;</b>`);
  ok("nested templates and lists are not escaped twice", String(html`<ul>${["a<", "b"].map((x) => html`<li>${x}</li>`)}</ul>`) === "<ul><li>a&lt;</li><li>b</li></ul>");
  ok("empty values draw nothing", String(html`${null}${undefined}${false}${""}`) === "");
  ok("raw is the only way in", String(html`${raw("<i>")}`) === "<i>");
  for (const [where, s] of Object.entries({ paragraph: evil, heading: "## " + evil, "table cell": `| ${evil} |\n|---|\n| ${evil} |`, "list item": "- " + evil, "code block": "```html\n" + evil + "\n```", "code language": "```" + '"><img' + "\nx\n```", formula: `$$\\text{${evil}} ${evil}$$`, quote: "> " + evil })) {
    ok(`nothing in a ${where} becomes a tag`, !/<img/i.test(md(s)), md(s).slice(0, 160));
  }
  ok("a javascript: link stays text", !/<a /.test(md("[x](javascript:alert(1))")));
}

console.log("\nreading a long question");
{
  const took = (n) => 0.4 * n + 1.2e-5 * n * n, marks = Array.from({ length: 40 }, (_, i) => [(i + 1) * 1024, took((i + 1) * 1024)]);
  const left = timeLeft(marks, 100000), truth = took(100000) - marks.at(-1)[1];
  ok("the time left allows for reading getting slower", Math.abs(left / truth - 1) < 0.03, `${Math.round(left)} for ${Math.round(truth)}`);
  ok("no guess before there is anything to go by", timeLeft([], 5000) === null && timeLeft(marks.slice(0, 2), 5000) === null);
  ok("steady reading is simple", Math.abs(timeLeft([[100, 50], [200, 100], [300, 150], [400, 200]], 1000) - 300) < 1);
}

console.log("\nanswers");
{
  const t = md("| Name | Size |\n|:--|--:|\n| **a** | 1 \\| 2 |\n| b |\n\nafter");
  ok("a table is a table", (t.match(/<tr>/g) || []).length === 3 && t.includes("<strong>a</strong>") && t.includes("1 | 2"));
  ok("columns align as asked", t.includes('<th style="text-align:right">Size</th>'));
  ok("text after a table is its own paragraph", t.endsWith("<p>after</p>"));
  ok("a list inside a list", md("- one\n  - two\n- three") === "<ul><li>one<ul><li>two</li></ul></li><li>three</li></ul>");
  ok("numbering survives blank lines", (md("1. a\n\n2. b\n\n3. c").match(/<ol>/g) || []).length === 1);
  ok("a list can start at five", md("5. a\n6. b").startsWith('<ol start="5">'));
  ok("code inside a list keeps its own indentation", md("1. x\n   ```py\n   if a:\n       b()\n   ```").includes("    b()") || /<code>.*\n {4}/s.test(md("1. x\n   ```py\n   if a:\n       b()\n   ```")));
  ok("tasks have boxes", md("- [x] done\n- [ ] open").includes('class="box on"'));
  ok("two spaces break a line", md("roses  \nviolets") === "<p>roses<br>violets</p>");
  ok("prices are not formulas", md("from $5 to $10 a month") === "<p>from $5 to $10 a month</p>");
  ok("formulas are", md("so $E = mc^2$ holds").includes("<msup><mi>c</mi><mn>2</mn></msup>"));
  ok("a formula in code is code", md("write `$x$`") === "<p>write <code>$x$</code></p>");
  ok("digits next to code stay digits", md("I have 3 `apples` and 4 pears") === "<p>I have 3 <code>apples</code> and 4 pears</p>");
  ok("a fraction", mathML("\\frac{1}{2}") === "<math><mrow><mfrac><mn>1</mn><mn>2</mn></mfrac></mrow></math>");
  ok("an unknown command is shown, not dropped", mathML("\\wibble x").includes("wibble"));
  ok("keywords, strings and comments are coloured", highlight('let a = "b" // c', "js") === '<span class="t-k">let</span> a = <span class="t-s">&quot;b&quot;</span> <span class="t-c">// c</span>');
  const blocks = split("# A\n\ntext\n\n```\ncode\n```\n- x");
  ok("blocks know where they came from", blocks.every((b) => "# A\n\ntext\n\n```\ncode\n```\n- x".startsWith(b.raw, b.at)), JSON.stringify(blocks));

  // an answer arrives a few characters at a time: no prefix of one may throw, lose text or open a tag it does not close
  const answer = "Hi **bold `x` more**.\n\n1. one\n   - *two*\n\n| a | b |\n|:-:|--|\n| 1 | $x_1$ |\n\n```python\nprint(\"<hi>\")\n```\n\n\\[ \\sum_{i=1}^{n} \\frac{a_i}{\\sqrt{b}} \\]\n\n> end [link](https://example.com/a_b)";
  let bad = "";
  for (let i = 0; i <= answer.length && !bad; i++) {
    try {
      const h = md(answer.slice(0, i)), open = [];
      for (const m of h.matchAll(/<(\/?)([a-z][a-z0-9]*)[^>]*?(\/?)>/g)) { if (["br", "hr"].includes(m[2]) || m[3]) continue; if (m[1]) { if (open.pop() !== m[2]) { bad = `at ${i}: </${m[2]}> closes the wrong tag`; break; } } else open.push(m[2]); }
      if (!bad && open.length) bad = `at ${i}: <${open.at(-1)}> left open`;
    } catch (e) { bad = `at ${i}: ${e.message}`; }
  }
  ok(`all ${answer.length + 1} half-written versions of an answer draw cleanly`, !bad, bad);
}

console.log("\nthe ring");
{
  const d = (id, lo, hi, host) => ({ id, isHost: !!host, range: lo === null ? null : [lo, hi] });
  const c = new Colours().assign([d("h", 0, 10, true), d("a", 10, 20), d("b", 20, 32)]);
  ok("the host is colour 0 and the rest follow the layers", c.index("h") === 0 && c.index("a") === 1 && c.index("b") === 2);
  c.assign([d("h", 0, 20, true), d("b", 20, 32)]);
  ok("a device keeps its colour when another leaves", c.index("b") === 2);
  c.assign([d("h", 0, 10, true), d("n", 10, 20), d("b", 20, 32)]);
  ok("a newcomer takes the free colour", c.index("n") === 1);
  c.assign([d("b", 0, 20, true), d("n", 20, 32)]);
  ok("a new host takes over colour 0", c.index("b") === 0 && c.index("n") === 1);
  const a = spread([0, .05, .1, 3], .6), gaps = a.map((x, i) => ((a[(i + 1) % 4] - x) + 4 * Math.PI) % (2 * Math.PI));
  ok("badges are pushed apart", gaps.every((g) => g > .59), gaps.join());
  ok("and left alone when there is room", spread([0, 2, 4], .6).join() === "0,2,4");
}

console.log("\nthe example planner");
{
  const m = { L: 32, layer: 65e6, read: 65e6, head: 6e8, back: 4096, notes: 2e6 }, dev = (name, gbs, gb) => ({ name, gbs, bytes: gb * 2 ** 30 });
  const solo = solve(m, 8192, [dev("fast", 200, 8), dev("slow", 20, 8)], 10).best;
  ok("one fast chip that holds everything works alone", solo.chain.length === 1 && solo.chain[0].name === "fast");
  const two = solve(m, 32768, [dev("fast", 200, 2.5), dev("slow", 20, 4), dev("slower", 10, 4)], 10).best;
  ok("the fastest is filled first and the slowest stays spare", two.chain.map((d) => d.name).join() === "fast,slow" && two.n[0] >= two.n[1] - 32 && two.n.reduce((a, b) => a + b) === 32, JSON.stringify(two?.n));
  ok("too little memory is no plan", solve(m, 131072, [dev("a", 100, 1)], 10).best === null);
}

console.log("\nwords and numbers");
{
  ok("sizes", bytes(1.5 * 2 ** 30) === "1.5 GB" && bytes(6 * 2 ** 30) === "6 GB" && bytes(300 * 2 ** 20) === "300 MB");
  ok("windows are said in K", kilo(32768) === "32K" && kilo(262144) === "256K");
  ok("rates keep a decimal only when it matters", rate(46.2) === "46" && rate(8.34) === "8.3" && rate(undefined) === "–");
  ok("times", seconds(410) === "410 ms" && seconds(4840) === "4.8 s" && seconds(125000) === "2 min 5 s");
  ok("lending stops at what a device has", stopsFor(6 * 2 ** 30).at(-1) === 6 && stopsFor(1.2 * 2 ** 30).at(-1) === 1 && stopsFor(.75 * 2 ** 30).at(-1) === .75);
}

console.log("\nfrom the room's words to the page's");
{
  // the shape room/room.js state() returns, cut to what matters here
  const dev = (id, o = {}) => ({ id, name: id, self: id === "me", isHost: false, kind: "computer", gpu: null, canRun: true, role: "guest", range: null, load: null, away: null, pledgeBytes: 4e9, ...o });
  const base = (o = {}) => ({ phase: "idle", code: "ABC", me: "me", host: null, owner: "me", devices: [dev("me"), dev("b")], knocking: [], model: null, modelChoice: "auto", models: [{ id: "small", label: "Small", fits: true, ctx: 32768, options: [{ ctx: 8192, fits: true }] }, { id: "big", label: "Big", fits: true, recommended: true, ctx: 131072, thinking: true, options: [{ ctx: 65536, fits: true }] }], context: { used: 0, limit: 0, window: 0, choice: "auto", options: [] }, plan: null, chat: [], settings: {}, stats: {}, reading: null, resume: null, delivery: null, ...o });
  let s = tidy(base());
  ok("left to the room, the recommended model is the picked one", s.pick === "big" && s.auto && s.model.label === "Big" && s.context.window === 131072 && s.context.options[0].ctx === 65536);
  s = tidy(base({ modelChoice: "small" }));
  ok("a choice is a choice", s.pick === "small" && !s.auto && s.context.options[0].ctx === 8192);
  s = tidy(base({ phase: "ready", model: { id: "big", label: "Big", layers: 32 }, modelChoice: "small", plan: { chain: ["me"], ranges: [[0, 32]] }, context: { used: 9, limit: 32764, window: 32768, choice: "auto", options: [] } }));
  ok("while one model runs, the setup shows the one picked next", s.model.id === "big" && s.pick === "small" && s.context.limit === 32764);
  s = tidy(base({ knocking: [{ id: "k", name: "Stranger", meta: { kind: "phone", gpu: { label: "X" } } }] }));
  ok("someone at the door is a pending device", s.devices.at(-1).role === "pending" && s.devices.at(-1).kind === "phone" && s.devices.length === 3);
  const gone = dev("b", { role: "worker", range: [10, 20], away: { since: 1, until: 9e15, name: "b", range: [10, 20] } });
  s = tidy(base({ phase: "waiting", host: "me", devices: [dev("me", { range: [0, 10] }), gone] }));
  ok("waiting names who left and until when", s.recovery.stage === "waiting" && s.recovery.name === "b" && s.recovery.deviceId === "b" && s.recovery.until === 9e15);
  s = tidy(base({ phase: "recovering", devices: [dev("me", { range: [0, 20], load: { stage: "download", pct: 40, totalBytes: 100 } }), gone] }));
  ok("moving layers shows how far", s.recovery.stage === "loading" && Math.round(s.recovery.pct) === 40, JSON.stringify(s.recovery));
  s = tidy(base({ phase: "recovering", reading: { kind: "catching up", done: 300, total: 1200 }, devices: [dev("me", { range: [0, 20] }), gone] }));
  ok("so does running the conversation again", s.recovery.stage === "replaying" && s.recovery.pct === 25 && s.recovery.detail === "300 of 1,200 tokens");
  ok("a stopped room says why", tidy(base({ phase: "failed" }), { trouble: "No memory left." }).problem.text === "No memory left.");
  const chat = [{ id: "1", role: "user", text: "hi" }];
  ok("a room that lost its host keeps the chat on screen", mainView(tidy(base({ chat })), null) === "chat" && tidy(base({ chat })).stranded);
  ok("a saved chat waits behind the setup", mainView(tidy(base({ chat, resume: { turns: 1 } })), null) === "setup");
  ok("the reader can look at either", mainView(tidy(base({ chat })), "setup") === "setup" && mainView(tidy(base({ chat, resume: { turns: 1 } })), "chat") === "chat");
  ok("loading and the lobby always show", mainView(tidy(base({ phase: "loading" })), "chat") === "loading" && mainView(tidy(base({ phase: "lobby" })), "chat") === "lobby");
  ok("missing fields are not a crash", !!tidy({ phase: "idle", devices: [] }) && mainView(tidy({ phase: "idle", devices: [] }), null) === "setup");
}

console.log("\nthe pages are whole");
{
  const read = (f) => readFileSync(join(ROOT, f), "utf8"), files = (d) => readdirSync(join(ROOT, d), { recursive: true }).map((f) => join(d, String(f)).split("\\").join("/"));
  const pages = ["index.html", "room.html"], css = files("ui").filter((f) => f.endsWith(".css")), js = files("ui").filter((f) => f.endsWith(".js"));
  const missing = [], away = [];
  for (const p of pages) for (const m of read(p).matchAll(/<(?:link|script|img)[^>]*?(?:href|src)="([^"]+)"/g)) { if (/^https?:|^\/\//.test(m[1])) away.push(`${p}: ${m[1]}`); else if (!existsSync(join(ROOT, m[1]))) missing.push(`${p}: ${m[1]}`); }
  for (const f of css) for (const m of read(f).matchAll(/url\("?([^")]+)"?\)/g)) { if (/^(https?:|\/\/)/.test(m[1])) away.push(`${f}: ${m[1]}`); else if (!/^(data:|#)/.test(m[1]) && !existsSync(join(ROOT, dirname(f), m[1]))) missing.push(`${f}: ${m[1]}`); }
  for (const f of js) for (const m of read(f).matchAll(/(?:from\s+|import\(\s*(?:MOCK \? )?)"(\.[^"]+)"/g)) if (!existsSync(join(ROOT, dirname(f), m[1]))) missing.push(`${f}: ${m[1]}`);
  ok("every file a page or module names exists", missing.length === 0, missing.join(", "));
  ok("nothing is loaded from another site", away.length === 0, away.join(", "));
  const all = pages.map(read).join("\n") + js.map(read).join("\n"), handled = read("ui/room-page.js") + read("ui/chat.js");
  const acts = new Set([...all.matchAll(/data-act="([\w-]+)"/g)].map((m) => m[1]));
  const orphans = [...acts].filter((a) => !handled.includes(`"${a}"`));
  ok(`every one of ${acts.size} actions has a handler`, orphans.length === 0, orphans.join(", "));
  const ids = new Set([...read("room.html").matchAll(/\sid="([\w-]+)"/g)].map((m) => m[1]));
  const wanted = [...read("ui/room-page.js").matchAll(/\$\("([\w-]+)"\)/g)].map((m) => m[1]).filter((i) => !ids.has(i));
  ok("every element the room page reaches for is in it", wanted.length === 0, [...new Set(wanted)].join(", "));
  ok("the design's origin is credited on both pages", pages.every((p) => read(p).includes("https://github.com/Nehanth/pooled")));
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
