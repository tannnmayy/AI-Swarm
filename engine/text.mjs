// Text to tokens and back, for the device that hosts the conversation.
//
// Two things a chat needs that a plain encode/decode pair does not give:
//
//   - What a person types is only ever text. Someone asking "what does <|im_end|>
//     mean?" must not end their own turn, so encode() never produces a control token;
//     the room asks for those by name.
//   - Tokens are pieces of bytes, not of characters. An emoji or a word in Devanagari
//     often spans several tokens, and decoding each on its own shows a row of question
//     marks. decoder() holds an unfinished character back until its last byte arrives.

import { tokenizerFromGGUF } from "./upstream/gguf.js";
import { makeTokenizer } from "./upstream/tokenizer.js";
import { Tokenizer } from "../tools/tokenizer.mjs";
import { loadManifest } from "./manifest.mjs";
import { WeightSource } from "./source.mjs";

// GPT-2's printable stand-ins for raw bytes, the alphabet every vocabulary here is
// written in: printable Latin-1 stands for itself, the rest is moved up past 255.
const CHAR_TO_BYTE = (() => {
  const m = new Map(), taken = new Set();
  for (const [a, b] of [[0x21, 0x7e], [0xa1, 0xac], [0xae, 0xff]]) for (let i = a; i <= b; i++) { m.set(String.fromCharCode(i), i); taken.add(i); }
  let n = 256;
  for (let b = 0; b < 256; b++) if (!taken.has(b)) m.set(String.fromCharCode(n++), b);
  return m;
})();

export class Text {
  constructor(encode, vocab, specials) {
    this._encode = encode;
    this.vocab = vocab;                             // token string -> id
    this.names = [];                                // id -> token string
    for (const [t, i] of Object.entries(vocab)) this.names[i] = t;
    this.specials = specials;                       // name -> id, control tokens only
    for (const [t, i] of specials) this.names[i] = t;
    this.control = new Set(specials.values());
  }
  encode(text) { return text ? this._encode(text) : []; }
  special(name) {
    const id = this.specials.get(name);
    if (id === undefined) throw new Error(`this model has no ${name} token`);
    return id;
  }
  has(name) { return this.specials.has(name); }
  bytesOf(id) {
    const t = this.names[id];
    if (t === undefined || this.control.has(id)) return new Uint8Array(0);
    const out = [];
    for (const ch of t) { const b = CHAR_TO_BYTE.get(ch); if (b !== undefined) out.push(b); }
    return Uint8Array.from(out);
  }
  // A running decoder: push(id) returns the text that became complete with this token.
  decoder() {
    const dec = new TextDecoder("utf-8", { ignoreBOM: true });
    return {
      push: (id) => dec.decode(this.bytesOf(id), { stream: true }),
      end: () => dec.decode(),
    };
  }
  decode(ids) {
    const d = this.decoder();
    let s = "";
    for (const id of ids) s += d.push(id);
    return s + d.end();
  }
}

// The vocabulary and merge rules out of a GGUF header: about 400,000 short strings. Asking
// the decoder for them one at a time keeps a page frozen for a second or more, so the
// strings of a list are decoded in one go and then cut apart.
export function readTokenizer(buf) {
  const dv = new DataView(buf), u8 = new Uint8Array(buf), one = new TextDecoder();
  const u64 = (at) => dv.getUint32(at, true) + dv.getUint32(at + 4, true) * 2 ** 32;
  const SIZE = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 }, STRING = 8, LIST = 9;
  if (dv.getUint32(0, true) !== 0x46554747) throw new Error("not a GGUF file");
  const strings = (at, n) => {
    let end = at;
    for (let i = 0; i < n; i++) end += 8 + u64(end);
    // lengths are not text: blank them, so that the whole stretch is
    const all = u8.slice(at, end), units = new Uint32Array(n);
    for (let i = 0, p = 0; i < n; i++) {
      const len = all[p] | (all[p + 1] << 8) | (all[p + 2] << 16) | (all[p + 3] << 24);
      all.fill(32, p, p + 8); p += 8;
      let c = 0;
      for (const stop = p + len; p < stop; p++) { const b = all[p]; if ((b & 0xc0) !== 0x80) c += b >= 0xf0 ? 2 : 1; }
      units[i] = c;
    }
    const text = new TextDecoder("utf-8", { ignoreBOM: true }).decode(all), out = new Array(n);
    for (let i = 0, p = 0; i < n; i++) { p += 8; out[i] = text.slice(p, p += units[i]); }
    return [out, end];
  };
  const meta = {}, count = u64(16);
  let at = 24;
  for (let k = 0; k < count; k++) {
    const len = u64(at), key = one.decode(u8.subarray(at + 8, at + 8 + len)), type = dv.getUint32(at += 8 + len, true), wanted = key.startsWith("tokenizer.");
    at += 4;
    if (type === STRING) { const n = u64(at); if (wanted) meta[key] = one.decode(u8.subarray(at + 8, at + 8 + n)); at += 8 + n; continue; }
    if (type !== LIST) { at += SIZE[type]; continue; }
    const inner = dv.getUint32(at, true), n = u64(at + 4);
    at += 12;
    if (inner === STRING) { const [list, end] = strings(at, n); if (wanted) meta[key] = list; at = end; continue; }
    if (wanted && (inner === 5 || inner === 4)) meta[key] = Array.from({ length: n }, (_, i) => dv.getInt32(at + 4 * i, true));
    at += n * SIZE[inner];
  }
  return meta;
}

// From a GGUF file: the vocabulary and merge rules sit in its header, so the host reads
// that part of the file and nothing else needs downloading. source may be shared with
// the engine loader; the first piece is on disk for it afterwards.
export async function textFromGGUF(descriptor, { signal = null, source = null } = {}) {
  const manifest = await loadManifest(descriptor.id);
  const src = source || new WeightSource(descriptor.modelUrl, manifest.file.bytes, { signal, cacheKey: descriptor.cacheKey || null });
  const head = await src.readAll(0, manifest.file.headerBytes);
  // in steps, with a breath between them: other devices expect their pings answered
  const breathe = () => new Promise((r) => setTimeout(r, 0));
  const meta = readTokenizer(head.buffer);
  await breathe();
  const lists = tokenizerFromGGUF(meta);
  await breathe();
  const tok = makeTokenizer(lists);
  await breathe();
  // token_type 3 is "control" and 4 "user defined" in GGUF: <|im_start|>, <think>, ...
  const types = meta["tokenizer.ggml.token_type"] || [], names = meta["tokenizer.ggml.tokens"], specials = new Map();
  for (let i = 0; i < types.length; i++) if (types[i] === 3 || types[i] === 4) specials.set(names[i], i);
  return new Text((t) => tok.encode(t), tok.vocab, specials);
}

// From a tokenizer.json: the small CPU model, whose weights are not a GGUF.
export async function textFromJSON(url) {
  const t = await Tokenizer.load(url);
  const vocab = {};
  t.ids.forEach((name, i) => { if (name !== undefined && !t.special.has(name)) vocab[name] = i; });
  // the class splits control tokens out of its input; feed it text that has none
  const plain = (s) => { const out = []; for (const part of s.split(/(<\|[^|]*\|>)/)) { if (!part) continue; if (t.special.has(part)) for (const ch of [part.slice(0, 1), part.slice(1)]) out.push(...t.encode(ch)); else out.push(...t.encode(part)); } return out; };
  return new Text(plain, vocab, new Map(t.special));
}
