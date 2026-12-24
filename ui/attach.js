// Documents that go with a question.
//
// A window of a hundred thousand tokens is only useful if a hundred thousand tokens can be
// put into it without a fight. A text box is a poor place for a whole report: it freezes,
// and the question disappears under it. So files are added by button, by dropping them on
// the page or by pasting, a long paste becomes a file by itself, and each one shows how
// much of the window it will take before anything is sent.
//
// Files are read here, in the page. They go to the device that runs the conversation and
// to nobody else.

import { count, html, patch } from "./dom.js";
import { icon } from "./icons.js";

const LONG_PASTE = 6000;                       // characters; more than this is a document
const LARGEST = 6e6;                           // characters; beyond any window there is
// Measured on English prose and code with these models' vocabulary: three to four
// characters a token. Close enough to say whether something fits.
export const tokensIn = (text) => Math.ceil(text.length / 3.8);

// A .docx is a zip file with the text in one XML part.
async function fromWord(bytes) {
  const dv = new DataView(bytes), u8 = new Uint8Array(bytes);
  let end = bytes.byteLength - 22;
  while (end >= 0 && dv.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) return null;
  let at = dv.getUint32(end + 16, true);
  for (let i = dv.getUint16(end + 10, true); i > 0; i--) {
    const size = dv.getUint32(at + 20, true), nameLen = dv.getUint16(at + 28, true), extra = dv.getUint16(at + 30, true), note = dv.getUint16(at + 32, true), head = dv.getUint32(at + 42, true);
    const name = new TextDecoder().decode(u8.subarray(at + 46, at + 46 + nameLen));
    if (name === "word/document.xml") {
      const from = head + 30 + dv.getUint16(head + 26, true) + dv.getUint16(head + 28, true), body = u8.subarray(from, from + size);
      const xml = dv.getUint16(at + 10, true) === 0 ? new TextDecoder().decode(body) : await new Response(new Blob([body]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).text();
      const plain = xml.replace(/<w:tab\/>/g, "\t").replace(/<w:br[^>]*\/>/g, "\n").replace(/<\/w:p>/g, "\n").replace(/<[^>]+>/g, "");
      return plain.replace(/&(lt|gt|quot|apos|amp);/g, (_, k) => ({ lt: "<", gt: ">", quot: '"', apos: "'", amp: "&" })[k]).trim();
    }
    at += 46 + nameLen + extra + note;
  }
  return null;
}

// The text of a file, or a reason a person can act on.
export async function readText(name, bytes) {
  const u8 = new Uint8Array(bytes), sig = String.fromCharCode(...u8.subarray(0, 4));
  if (!u8.length) throw new Error(`${name} is empty.`);
  if (sig === "%PDF") throw new Error(`${name} is a PDF. Open it, select the text and paste it here.`);
  if (sig.startsWith("PK")) {
    const text = await fromWord(bytes).catch(() => null);
    if (text) return text;
    throw new Error(`${name} is not a text document.`);
  }
  if (u8[0] === 0xff && u8[1] === 0xfe) return new TextDecoder("utf-16le").decode(u8);
  if (u8[0] === 0xfe && u8[1] === 0xff) return new TextDecoder("utf-16be").decode(u8);
  if (u8.subarray(0, 65536).includes(0)) throw new Error(`${name} is not a text document.`);
  try { return new TextDecoder("utf-8", { fatal: true }).decode(u8); }
  catch { return new TextDecoder("windows-1252").decode(u8); }       // older Windows programs
}

export class Attachments {
  constructor({ box, changed, say }) { this.box = box; this.changed = changed; this.say = say; this.list = []; this.n = 0; }
  get tokens() { return this.list.reduce((a, f) => a + f.tokens, 0); }

  addText(name, text) {
    text = text.replace(/\r\n?/g, "\n").trim();
    if (!text) return this.say(`${name} has no text in it.`, "error");
    if (text.length > LARGEST) return this.say(`${name} is longer than any window here can hold.`, "error");
    const taken = new Set(this.list.map((f) => f.name));
    let unique = name; for (let k = 2; taken.has(unique); k++) unique = name.replace(/(\.[^.]+)?$/, ` ${k}$1`);
    this.list.push({ id: ++this.n, name: unique.slice(0, 120), text, tokens: tokensIn(text) });
    this.draw();
  }
  async add(files) {
    for (const f of [...files].slice(0, 12)) {
      try {
        if (f.size > 4 * LARGEST) throw new Error(`${f.name} is longer than any window here can hold.`);
        this.addText(f.name, await readText(f.name, await f.arrayBuffer()));
      } catch (e) { this.say(e.message, "error"); }
    }
  }
  // Returns true when the paste was taken care of here.
  paste(data) {
    if (data?.files?.length) { this.add(data.files); return true; }
    const text = data?.getData?.("text/plain") || "";
    if (text.length <= LONG_PASTE) return false;
    this.addText("Pasted text", text);
    return true;
  }
  remove(id) { this.list = this.list.filter((f) => f.id !== +id); this.draw(); }
  take() { const out = this.list.map(({ name, text }) => ({ name, text })); this.list = []; this.draw(); return out; }

  draw() {
    this.box.hidden = !this.list.length;
    patch(this.box, html`${this.list.map((f) => html`<li class="file" data-key="${f.id}">${icon("file", 18)}<span class="trunc" title="${f.name}">${f.name}</span><small class="num">${count(f.tokens < 1000 ? f.tokens : Math.round(f.tokens / 100) * 100)} tokens</small><button type="button" class="icon-btn" data-act="detach" data-id="${f.id}" aria-label="Leave out ${f.name}" title="Leave out">${icon("close", 14)}</button></li>`)}`);
    this.changed();
  }
}

// Drop files anywhere on the page. `show` is told when something is being dragged over it.
export function dropZone(root, { can, show, drop }) {
  let depth = 0;
  const has = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  const end = () => { depth = 0; show(false); };
  root.addEventListener("dragenter", (e) => { if (!has(e) || !can()) return; e.preventDefault(); if (++depth === 1) show(true); });
  root.addEventListener("dragleave", (e) => { if (has(e) && depth && --depth === 0) show(false); });
  root.addEventListener("dragover", (e) => { if (has(e)) { e.preventDefault(); e.dataTransfer.dropEffect = can() ? "copy" : "none"; } });
  root.addEventListener("drop", (e) => { if (!has(e)) return; e.preventDefault(); end(); if (can()) drop(e.dataTransfer.files); });
}
