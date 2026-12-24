// An answer on the page: Markdown in, blocks out, redrawn only where it changed.
//
// room/markdown.js does the escaping and the inline work and is reused for all of
// it. This adds what long answers need on top: tables, nested lists, highlighted
// code with a copy button, formulas (math.js), and drawing block by block, so a
// 3,000-word answer costs the same per word at the end as at the start and text the
// reader has selected in a finished paragraph stays selected.

import { render } from "../room/markdown.js";
import { esc } from "./dom.js";
import { mathML } from "./math.js";

// ---------------------------------------------------------------- inline
const HOLD = "\uE000", HOLD_END = "\uE001";       // private-use characters: no answer contains them
// Formulas are lifted out before the Markdown pass, or its emphasis rules would eat
// their underscores and asterisks, and put back after. Code spans are left alone.
function withMath(src, draw) {
  const held = [];
  const hold = (tex, block) => HOLD + (held.push(mathML(tex, block)) - 1) + HOLD_END;
  const lifted = src.split(/(`[^`\n]+`)/).map((s, i) => (i % 2 ? s : s
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => hold(t, true))
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, t) => hold(t, true))
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, t) => hold(t, false))
    // "$5 to $10" is money: a formula has no space inside its dollars, and something a price would not have
    .replace(/(^|[^\\$\w])\$(?!\s)([^$\n]+?)(?<!\s)\$(?![\d$])/g, (all, pre, t) => (/[\\^_=+<>]|^[a-zA-Z]$/.test(t) ? pre + hold(t, false) : all))
  )).join("");
  return draw(lifted).replace(new RegExp(HOLD + "(\\d+)" + HOLD_END, "g"), (_, i) => held[+i]);
}
// Text that must not start a block of its own: a list item, a table cell.
const inline = (s) => withMath(s, (t) => render("\u200b" + t.replace(/\s*\n\s*/g, " ")).replace(/^<p>\u200b?|<\/p>$/g, ""));

// ---------------------------------------------------------------- blocks
const FENCE = /^(\s*)(```+|~~~+)\s*([\w+#.-]*).*$/;
const ITEM = /^(\s*)([-*+]|\d{1,4}[.)])\s+(.*)$/;
const RULE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const isRow = (l) => l !== undefined && l.includes("|") && l.trim() !== "";

// The source cut into top-level blocks: [{ kind, raw, at }], `at` its offset.
export function split(src) {
  const lines = src.split("\n"), out = [];
  let at = 0, i = 0;
  const take = (kind, from, to) => { const raw = lines.slice(from, to).join("\n"); out.push({ kind, raw, at }); };
  const step = (from, to) => { for (let k = from; k < to; k++) at += lines[k].length + 1; };
  while (i < lines.length) {
    const l = lines[i];
    let j = i + 1, kind = "text";
    if (!l.trim()) { step(i, j); i = j; continue; }
    const f = FENCE.exec(l);
    if (f) {
      kind = "code";
      while (j < lines.length && !(lines[j].trim().startsWith(f[2]) && !lines[j].trim().slice(f[2].length).trim())) j++;
      j = Math.min(lines.length, j + 1);
    } else if (/^\s*(\$\$|\\\[)/.test(l)) {
      kind = "math";
      const end = l.includes("$$") ? "$$" : "\\]";
      if (l.indexOf(end, l.search(/\S/) + 2) < 0) { while (j < lines.length && !lines[j].includes(end)) j++; j = Math.min(lines.length, j + 1); }
    } else if (isRow(l) && j < lines.length && RULE.test(lines[j]) && lines[j].includes("-")) {
      kind = "table";
      while (isRow(lines[j])) j++;
    } else if (ITEM.test(l)) {
      kind = "list";
      // an item, its indented continuation, and items after a blank line are one list
      while (j < lines.length) {
        if (ITEM.test(lines[j]) || /^\s{2,}\S/.test(lines[j])) { j++; continue; }
        if (!lines[j].trim() && j + 1 < lines.length && (ITEM.test(lines[j + 1]) || /^\s{2,}\S/.test(lines[j + 1]))) { j++; continue; }
        if (lines[j].trim() && lines[j - 1].trim() && !FENCE.test(lines[j]) && !/^#{1,6}\s/.test(lines[j])) { j++; continue; }   // a lazy continuation line
        break;
      }
    } else if (/^#{1,6}\s/.test(l) || /^\s*(---+|\*\*\*+|___+)\s*$/.test(l)) {
      kind = "text";
    } else if (/^\s*>/.test(l)) {
      while (j < lines.length && /^\s*>/.test(lines[j])) j++;
    } else {
      while (j < lines.length && lines[j].trim() && !FENCE.test(lines[j]) && !ITEM.test(lines[j]) && !/^#{1,6}\s|^\s*>|^\s*(\$\$|\\\[)/.test(lines[j]) && !(isRow(lines[j]) && RULE.test(lines[j + 1] || ""))) j++;
    }
    take(kind, i, j);
    step(i, j);
    i = j;
  }
  return out;
}

function list(raw) {
  // -> [{ indent, ordered, start, text, children }]
  const root = [], stack = [{ indent: -1, items: root }];
  let last = null, code = null, pad = 0;
  for (const l of raw.split("\n")) {
    if (code) { code.push(l.slice(Math.min(pad, l.search(/\S|$/)))); if (l.trim().startsWith("```")) { last.parts.push({ code: code.join("\n") }); code = null; } continue; }
    const m = ITEM.exec(l);
    if (m) {
      const indent = m[1].replace(/\t/g, "    ").length;
      while (stack.length > 1 && indent <= stack.at(-1).indent - 1) stack.pop();
      if (last && indent > last.indent + 1) stack.push({ indent, items: last.children });
      last = { indent, ordered: /\d/.test(m[2]), start: parseInt(m[2], 10), parts: [{ text: m[3] }], children: [] };
      stack.at(-1).items.push(last);
    } else if (last && /^\s*```/.test(l)) { pad = l.search(/\S/); code = [l.trim()]; }
    else if (last && l.trim()) { const p = last.parts.at(-1); if (p.text !== undefined) p.text += (/ {2}$/.test(p.text) ? "\n" : " ") + l.trim(); else last.parts.push({ text: l.trim() }); }
  }
  if (code) last.parts.push({ code: code.join("\n") });
  const draw = (items) => {
    let out = "";
    for (let i = 0; i < items.length; ) {
      const ordered = items[i].ordered, from = i;
      while (i < items.length && items[i].ordered === ordered) i++;
      const start = ordered && items[from].start > 1 ? ` start="${items[from].start}"` : "";
      out += `<${ordered ? "ol" + start : "ul"}>${items.slice(from, i).map((x) => {
        const body = x.parts.map((p) => (p.code !== undefined ? codeBlock(p.code) : inline(p.text))).join("");
        const task = /^\[([ xX])\]\s+/.exec(x.parts[0].text || "");
        return `<li${task ? ' class="task"' : ""}>${task ? `<span class="box${task[1] === " " ? "" : " on"}"></span>` + inline(x.parts[0].text.slice(task[0].length)) : body}${x.children.length ? draw(x.children) : ""}</li>`;
      }).join("")}</${ordered ? "ol" : "ul"}>`;
    }
    return out;
  };
  return draw(root);
}

function table(raw) {
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));
  const [head, rule, ...body] = raw.split("\n").filter((l) => l.trim());
  const side = cells(rule).map((c) => (/^:-+:$/.test(c) ? "center" : /-:$/.test(c) ? "right" : ""));
  const row = (l, tag) => `<tr>${cells(l).slice(0, side.length).map((c, i) => `<${tag}${side[i] ? ` style="text-align:${side[i]}"` : ""}>${inline(c)}</${tag}>`).join("")}</tr>`;
  return `<div class="md-table" tabindex="0" role="region" aria-label="Table"><table><thead>${row(head, "th")}</thead><tbody>${body.map((l) => row(l, "td")).join("")}</tbody></table></div>`;
}

function codeBlock(raw) {
  const lines = raw.split("\n"), f = FENCE.exec(lines[0]);
  const closed = lines.length > 1 && lines.at(-1).trim().startsWith(f[2]);
  const pad = f[1].length, body = lines.slice(1, closed ? -1 : undefined).map((l) => (pad && l.slice(0, pad).trim() === "" ? l.slice(pad) : l)).join("\n");
  const lang = f[3].toLowerCase();
  return `<div class="md-code"><div class="md-code-bar" data-skip><span>${esc(LABEL[lang] || lang || "code")}</span><button type="button" data-act="copy-code">Copy</button></div><pre tabindex="0"><code>${highlight(body, lang)}</code></pre></div>`;
}

export function drawBlock(b) {
  if (b.kind === "code") return codeBlock(b.raw);
  if (b.kind === "table") return table(b.raw);
  if (b.kind === "list") return list(b.raw);
  if (b.kind === "math") return withMath(b.raw, (t) => `<p class="md-math">${esc(t)}</p>`);
  // two spaces at a line's end are a line break: poems and addresses rely on it
  if (/ {2}\n/.test(b.raw)) return `<p>${b.raw.split(/ {2}\n/).map((s) => inline(s)).join("<br>")}</p>`;
  return withMath(b.raw, render);
}

// ---------------------------------------------------------------- code colours
const LABEL = { js: "JavaScript", javascript: "JavaScript", ts: "TypeScript", typescript: "TypeScript", py: "Python", python: "Python", sh: "Shell", bash: "Shell", shell: "Shell", powershell: "PowerShell", html: "HTML", css: "CSS", json: "JSON", java: "Java", c: "C", cpp: "C++", cs: "C#", csharp: "C#", go: "Go", rust: "Rust", rs: "Rust", sql: "SQL", php: "PHP", ruby: "Ruby", kotlin: "Kotlin", swift: "Swift", yaml: "YAML", yml: "YAML", text: "text", md: "Markdown", markdown: "Markdown" };
const WORDS = new Set(("abstract and as assert async await begin bool boolean break case catch char class const continue def default defer del do double elif else elsif end enum except export extends final finally float fn for from func function global go goto if impl implements import in include inline instanceof int interface is lambda let long loop match mod module mut namespace new nil none not null of operator or override package pass private protected pub public raise readonly return self short signed sizeof static string struct super switch template this throw throws trait true false try type typedef typeof union unless unsafe unsigned until use using val var virtual void volatile when where while with yield select insert update delete into values join left right inner outer on group by order having limit create table drop alter index echo then fi done esac None True False").split(" "));
export function highlight(src, lang = "") {
  if (["text", "plain", "txt", "md", "markdown", ""].includes(lang)) return esc(src);
  const hash = /^(py|python|sh|bash|shell|powershell|ruby|rb|yaml|yml|r|toml|make|dockerfile)$/.test(lang), sql = lang === "sql", tag = /^(html|xml|svg|vue)$/.test(lang);
  const re = tag
    ? /(<!--[\s\S]*?(?:-->|$))|("(?:[^"\n])*"?|'(?:[^'\n])*'?)|(<\/?[a-zA-Z][\w-]*|\/?>)/g
    : new RegExp([
        "(" + [hash ? "#[^\\n]*" : "\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?(?:\\*\\/|$)", sql ? "--[^\\n]*" : ""].filter(Boolean).join("|") + ")",
        "(\"\"\"[\\s\\S]*?(?:\"\"\"|$)|'''[\\s\\S]*?(?:'''|$)|`(?:\\\\.|[^`\\\\])*`?|\"(?:\\\\.|[^\"\\\\\\n])*\"?|'(?:\\\\.|[^'\\\\\\n])*'?)",
        "(\\b\\d[\\w.]*\\b)", "([A-Za-z_$][\\w$]*)(?=(\\s*\\()?)",
      ].join("|"), "g");
  let out = "", at = 0;
  for (const m of src.matchAll(re)) {
    out += esc(src.slice(at, m.index));
    const s = esc(m[0]);
    const cls = m[1] ? "c" : m[2] ? "s" : tag ? "k" : m[3] ? "n" : WORDS.has(sql ? m[4].toLowerCase() : m[4]) ? "k" : m[5] ? "f" : "";
    out += cls ? `<span class="t-${cls}">${s}</span>` : s;
    at = m.index + m[0].length;
  }
  return out + esc(src.slice(at));
}

// ---------------------------------------------------------------- live answers
// While text is still arriving, a bold run or a code span is usually open. Close it
// for the drawing, so the reader sees bold text grow instead of asterisks appearing
// and vanishing.
function closeOpen(raw) {
  const ticks = (raw.match(/`/g) || []).length;
  if (ticks % 2) return raw + "`";
  const stars = (raw.match(/\*\*/g) || []).length;
  if (stars % 2) return /\*\*\s*$/.test(raw) ? raw.replace(/\*\*\s*$/, "") : raw.replace(/\s+$/, "") + (/[^*]\*$/.test(raw) ? "*" : "**");
  return raw;
}

const marks = globalThis.CSS?.highlights && typeof Highlight === "function" ? new Highlight() : null;
if (marks) CSS.highlights.set("guessed", marks);
export const canMark = !!marks;

export class LiveMarkdown {
  constructor(root) { this.root = root; this.root.classList.add("md"); this.shown = []; this.spans = []; }

  // spans: [[from, to], ...] offsets into `src` of words that were guessed ahead
  set(src, { streaming = false, spans = this.spans } = {}) {
    this.src = src;
    this.spans = spans;
    const next = split(src);
    for (let i = 0; i < next.length; i++) {
      const b = next[i], live = streaming && i === next.length - 1, had = this.shown[i];
      const key = b.kind + (live ? "~" : "") + b.raw;
      if (had && had.key === key && had.at === b.at) continue;
      const el = had?.el || document.createElement("div");
      if (!had || had.key !== key) {
        el.className = "md-b";
        el.innerHTML = drawBlock(live && b.kind !== "code" && b.kind !== "math" ? { ...b, raw: closeOpen(b.raw) } : b);
      }
      if (!had) this.root.append(el);
      this.unmark(had);
      this.shown[i] = { key, at: b.at, end: b.at + b.raw.length, el, ranges: null };
      this.mark(this.shown[i]);
    }
    while (this.shown.length > next.length) { const gone = this.shown.pop(); this.unmark(gone); gone.el.remove(); }
  }

  destroy() { for (const b of this.shown) this.unmark(b); this.shown = []; }
  unmark(b) { if (b?.ranges && marks) for (const r of b.ranges) marks.delete(r); }

  // Find the guessed words in what was drawn. The visible text is the source minus
  // its punctuation of asterisks and hashes, in the same order, so walking both at
  // once lines them up without the renderer having to know about guesses at all.
  mark(b) {
    if (!marks || !this.spans.length || b.at > this.spans.at(-1)[1] || b.end < this.spans[0][0]) return;
    b.ranges = [];
    const walk = document.createTreeWalker(b.el, NodeFilter.SHOW_TEXT, { acceptNode: (n) => (n.parentElement.closest("[data-skip], math") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT) });
    let p = b.at, s = 0;
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      let from = -1;
      const t = n.nodeValue;
      const end = (at) => { if (from >= 0 && t.slice(from, at).trim()) { const r = new StaticRange({ startContainer: n, startOffset: from, endContainer: n, endOffset: at }); marks.add(r); b.ranges.push(r); } from = -1; };
      for (let k = 0; k < t.length; k++) {
        const ch = t[k];
        let q = p;
        while (q < b.end && q - p < 80 && this.src[q] !== ch) q++;
        if (this.src[q] === ch && q < b.end) p = q; else continue;
        while (s < this.spans.length && this.spans[s][1] <= p) s++;
        const inside = s < this.spans.length && p >= this.spans[s][0];
        if (inside && from < 0) from = k; else if (!inside && from >= 0) end(k);
        p++;
      }
      end(t.length);
    }
  }
}
