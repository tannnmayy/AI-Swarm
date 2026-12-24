// The page's few DOM helpers: templates that escape by default, and a patch that
// changes only what differs.
//
// Names, code and answers in a room come from other people's devices, so the safe
// path has to be the short one: `html` escapes every interpolated value unless it
// is itself the result of `html` (or explicitly `raw`). Nothing in ui/ builds markup
// by gluing strings.
//
// `patch` exists because state arrives as a whole, many times a second. Replacing
// innerHTML would drop focus, close open <details>, restart animations and lose the
// reader's text selection; diffing the new tree against the old one keeps all four.

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ESC[c]);

class Markup { constructor(s) { this.s = s; } toString() { return this.s; } }
export const raw = (s) => new Markup(String(s));
const text = (v) => (v == null || v === false || v === true ? "" : Array.isArray(v) ? v.map(text).join("") : v instanceof Markup ? v.s : esc(v));
export const html = (parts, ...values) => new Markup(parts.reduce((out, p, i) => out + p + (i < values.length ? text(values[i]) : ""), ""));

export const $ = (id) => document.getElementById(id);

export function fragment(markup) {
  const t = document.createElement("template");
  t.innerHTML = String(markup);
  return t.content;
}
export const element = (markup) => fragment(markup).firstElementChild;

// Make `root`'s children match `markup`. Elements are matched by data-key when they
// have one, else by position and tag. An element marked data-own manages its own
// contents: its attributes are updated, its children are left alone.
export function patch(root, markup) {
  morph(root, fragment(markup));
}

function sameKind(a, b) {
  return a.nodeType === b.nodeType && a.nodeName === b.nodeName && (a.dataset?.key || "") === (b.dataset?.key || "");
}

function morph(from, to) {
  const keyed = new Map();
  for (const n of from.children || []) if (n.dataset.key) keyed.set(n.dataset.key, n);
  let at = from.firstChild;
  for (const want of [...to.childNodes]) {
    const key = want.nodeType === 1 ? want.dataset.key : "";
    let have = key ? keyed.get(key) : at;
    // an unkeyed node must not swallow a keyed sibling that is still wanted further on
    while (!key && have && have.nodeType === 1 && have.dataset.key) have = have.nextSibling;
    if (!have || !sameKind(have, want)) { from.insertBefore(want, at); continue; }
    if (have !== at) from.insertBefore(have, at); else at = at.nextSibling;
    update(have, want);
  }
  while (at) { const next = at.nextSibling; at.remove(); at = next; }
}

function update(have, want) {
  if (have.nodeType !== 1) { if (have.nodeValue !== want.nodeValue) have.nodeValue = want.nodeValue; return; }
  for (const { name, value } of want.attributes) if (have.getAttribute(name) !== value) have.setAttribute(name, value);
  for (const { name } of [...have.attributes]) {
    if (want.hasAttribute(name)) continue;
    // whether a disclosure is open belongs to the reader once it is on the page
    if (name === "open" && have.nodeName === "DETAILS") continue;
    have.removeAttribute(name);
  }
  if (have.hasAttribute("data-own")) return;
  // A control in use is never overwritten; one that is not follows the state.
  if (have.nodeName === "INPUT" && document.activeElement !== have) {
    if (have.type === "checkbox" || have.type === "radio") have.checked = want.hasAttribute("checked");
    else if (want.hasAttribute("value") && have.value !== want.getAttribute("value")) have.value = want.getAttribute("value");
  }
  if (have.nodeName === "SELECT") {
    morph(have, want);
    const chosen = [...want.options].findIndex((o) => o.hasAttribute("selected"));
    if (chosen >= 0 && document.activeElement !== have) have.selectedIndex = chosen;
    return;
  }
  morph(have, want);
}

// ---------------------------------------------------------------- numbers for people
export const GB = 2 ** 30;
export function bytes(b) {
  if (!Number.isFinite(b)) return "–";
  if (b >= 100 * GB) return Math.round(b / GB) + " GB";
  if (b >= GB) return (b / GB).toFixed(1).replace(/\.0$/, "") + " GB";
  if (b >= 2 ** 20) return Math.round(b / 2 ** 20) + " MB";
  return Math.max(0, Math.round(b / 1024)) + " KB";
}
export const count = (n) => Math.round(n).toLocaleString("en-US");
// 32768 -> "32K": windows are powers of two and people say them this way
export const kilo = (n) => (n >= 1024 ? (n / 1024).toFixed(n % 1024 && n < 10240 ? 1 : 0) + "K" : String(n));
export function rate(tps) {
  if (!Number.isFinite(tps)) return "–";
  return tps >= 20 ? String(Math.round(tps)) : tps.toFixed(1);
}
export function seconds(ms) {
  if (!Number.isFinite(ms)) return "–";
  if (ms < 950) return Math.round(ms) + " ms";
  if (ms < 9950) return (ms / 1000).toFixed(1) + " s";
  if (ms < 90_000) return Math.round(ms / 1000) + " s";
  return Math.floor(ms / 60_000) + " min " + Math.round((ms % 60_000) / 1000) + " s";
}
export const plural = (n, one, many = one + "s") => `${count(n)} ${n === 1 ? one : many}`;
// counted from 1, as people count: a model of 32 layers has layers 1 to 32
export const layersText = (r) => (r[1] - r[0] === 1 ? `layer ${r[1]}` : `layers ${r[0] + 1}–${r[1]}`);

export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export function remember(key, value) {
  try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch { /* private mode */ }
  return value === undefined ? null : value;
}

// Copying needs a secure page and sometimes a permission; the old way still works
// where the new one is refused, which on a LAN demo is worth the six lines.
export async function copy(textToCopy) {
  try { await navigator.clipboard.writeText(textToCopy); return true; } catch { /* fall through */ }
  const t = element(html`<textarea class="sr" readonly></textarea>`);
  t.value = textToCopy;
  document.body.append(t);
  t.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { /* refused */ }
  t.remove();
  return ok;
}
