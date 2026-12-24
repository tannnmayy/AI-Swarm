// Wire format for activations moving between peers.
//
// Two jobs: choose a precision for the hidden state, and cut every send into slices
// small enough to clear Chrome's SCTP stack in one go.
//
// Precision is chosen, not fixed at f16 -- see chooseEncoding below. f16 is lossy, and
// lossy activations make the answer depend on where the model was split, which quietly
// destroys the property this project most wants to guarantee.
//
// The slice size is not arbitrary. Chrome's dcSCTP releases at most ~4 packets per
// send opportunity and opens with a ~12 KB congestion window, so a single message
// larger than roughly 4-5 KB costs an *extra round trip* on every hop -- on a 100 ms
// link that is ~200 ms per lap, which dwarfs anything the kernels can win back.
// Slicing under that threshold keeps a hop at one one-way trip.
//
// Exact by construction: only the packaging changes, never the values.

const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);

export function f32ToF16(v) {
  f32buf[0] = v;
  const x = u32buf[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let man = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (man ? 0x200 : 0);   // Inf / NaN
  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;                          // overflow -> Inf
  if (e <= 0) {
    if (e < -10) return sign;                                   // underflow -> signed zero
    man |= 0x800000;
    const shift = 14 - e;
    let h = man >>> shift;
    if ((man >>> (shift - 1)) & 1) h += 1;                      // round to nearest
    return sign | h;
  }
  let h = (e << 10) | (man >>> 13);
  if (man & 0x1000) h += 1;                                     // guard bit; carry into exp is correct
  return sign | h;
}

export function f16ToF32(h) {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const man = h & 0x3ff;
  if (exp === 0) {
    if (man === 0) { u32buf[0] = sign; return f32buf[0]; }
    let e = -1, m = man;
    do { e++; m <<= 1; } while (!(m & 0x400));                  // normalize the subnormal
    u32buf[0] = sign | ((127 - 15 - e) << 23) | ((m & 0x3ff) << 13);
    return f32buf[0];
  }
  if (exp === 0x1f) { u32buf[0] = sign | 0x7f800000 | (man << 13); return f32buf[0]; }
  u32buf[0] = sign | ((exp - 15 + 127) << 23) | (man << 13);
  return f32buf[0];
}

export function packF16(f) {
  const out = new Uint16Array(f.length);
  for (let i = 0; i < f.length; i++) out[i] = f32ToF16(f[i]);
  return out;
}

export function unpackF16(u) {
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) out[i] = f16ToF32(u[i]);
  return out;
}

// A NaN loose in a hidden state poisons every downstream layer and shows up as
// garbage text three hops later, by which point it is very hard to attribute.
//
// Scan every element. A strided spot-check is the traditional trick here, but at
// 576-5120 floats a full scan costs single-digit microseconds against a network hop
// measured in milliseconds -- and a stride silently misses exactly the single-element
// corruption that is hardest to debug. Not a trade worth making.
export function looksBad(a) {
  if (!a.length) return true;
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return true;
  return false;
}

// ---------------------------------------------------------------- framing

export const SLICE_BYTES = 4600;          // ~4 SCTP packets of 1150 B payload
export const HDR = 32;
const MAGIC = 0x4153;                     // "AS"

// What a frame asks the next device to do with the positions it carries.
//   step     one token, the single-token kernels
//   prompt   a run of prompt tokens, the fast kernels
//   verify   a few guessed tokens, single-token bits, with a way back
//   ret      the last device's answer to the host
export const KINDS = ["step", "prompt", "verify", "ret"];
const F_F32 = 1;                          // the payload is f32, not f16
const F_RESET = 2;                        // forget the conversation before running this
const F_ALL = 4;                          // return every position, not only the last
const F_LAST = 8;                         // f16, except the last position, which is f32

// Pick the wire precision for a given hidden size and link.
//
// f16 halves the bytes and rounds. The rounding happens wherever the model is cut, so a
// room that has to cut it somewhere else -- because a device left -- would compute a
// slightly different conversation from the same words. Our measurements put a number on
// it: moving the cut changes about one token in 3,600; sending f32 changes none.
//
// So f32 wherever it is affordable: always when it costs no extra slice, and on any link
// over which a prompt still travels faster than most rooms can read it. f16 is for a slow
// link, where the bytes genuinely buy time back.
//
//   dim 1024 (0.8B)    4096 B f32 -> 1 slice, same as f16. Free everywhere.
//   dim 2560 (4B)     10240 B f32 -> 3 slices vs 2, from 20 Mbit/s up.
//   dim 4096 (9B)     16384 B f32 -> 4 slices vs 2, from 33 Mbit/s up.
export const PROMPT_TPS = 250;
export const fastEnough = (dim) => (dim * 32 * PROMPT_TPS) / 1e6;          // Mbit/s
export function chooseEncoding(dim, mbps = null) {
  const per = SLICE_BYTES - HDR;
  if (Math.ceil((dim * 4) / per) === Math.ceil((dim * 2) / per)) return "f32";
  return mbps != null && mbps >= fastEnough(dim) ? "f32" : "f16";
}

// Pack a hidden state for the wire at the chosen precision.
export function packWire(f, enc) {
  return enc === "f32" ? f : packF16(f);
}

// What a prompt run sends back. The next word is decided by the last position alone, so
// that one travels exactly; the others only teach the draft block, whose guesses are
// checked anyway, and go at half the size.
export function packReturn(h, n, enc) {
  if (enc !== "f32" || n < 2) return { data: packWire(h, enc) };
  const D = h.length / n, out = new Uint16Array((n + 1) * D), k = (n - 1) * D;
  for (let i = 0; i < k; i++) out[i] = f32ToF16(h[i]);
  new Uint8Array(out.buffer, k * 2).set(new Uint8Array(h.buffer, h.byteOffset + k * 4, D * 4));
  return { data: out, exactLast: true };
}

export function unpackWire(data, enc, n = 1) {
  if (enc === "last") {
    const D = data.length / (n + 1), k = (n - 1) * D, out = new Float32Array(n * D);
    for (let i = 0; i < k; i++) out[i] = f16ToF32(data[i]);
    new Uint8Array(out.buffer, k * 4).set(new Uint8Array(data.buffer, data.byteOffset + k * 2, D * 4));
    return out;
  }
  return enc === "f32" ? (data instanceof Float32Array ? data : new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4)) : unpackF16(data);
}

// Header, 32 bytes, big-endian, the same on every slice of a frame:
//
//    0 u16 magic     2 u8 kind      3 u8 flags     4 u32 frame number on this link
//    8 u32 position 12 u16 count   14 u16 slice   16 u16 slices   18 u16 deal
//   20 u32 bytes    24 u16 lap     26 u8 undo     27 u8 (0)
//   28 u16 rewind   30 u16 mark
//
// `deal` numbers the arrangement of layers the frame belongs to. A device that was
// re-dealt while a frame was under way must not run it on its new layers.
//
// The last fields are orders about the conversation's memory: take back guesses that
// were wrong (undo: how many positions of the last verify to keep, plus one), return to
// a saved point (rewind), save one (mark, after the frame has run). They ride on frames
// because their order relative to the frames is their whole meaning, and nothing sent on
// another channel can promise that.
//
// msg: { t, pos, n?, deal?, lap?, reset?, all?, undo?, rewind?, mark?, data }
// The payload type decides the encoding; the receiver is told via a header flag, so
// mixed-precision peers interoperate without negotiation.
// Returns an array of ArrayBuffers, each small enough to leave in one send.
export function encodeFrame(msg, msgId) {
  const kind = KINDS.indexOf(msg.t);
  if (kind < 0) throw new Error("not a wire kind: " + msg.t);
  if (msg.undo != null && !(msg.undo >= 0 && msg.undo < 255)) throw new Error("undo out of range: " + msg.undo);
  const src = msg.data;
  const flags = (src instanceof Float32Array ? F_F32 : 0) | (msg.reset ? F_RESET : 0) | (msg.all ? F_ALL : 0) | (msg.exactLast ? F_LAST : 0);
  const bytes = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
  const per = SLICE_BYTES - HDR;
  const nSlices = Math.max(1, Math.ceil(bytes.length / per));
  if (nSlices > 0xffff) throw new Error("frame too large: " + bytes.length + " bytes");
  const out = [];
  for (let k = 0, off = 0; k < nSlices; k++) {
    const len = Math.min(per, bytes.length - off);
    const buf = new ArrayBuffer(HDR + len);
    const dv = new DataView(buf);
    dv.setUint16(0, MAGIC); dv.setUint8(2, kind); dv.setUint8(3, flags);
    dv.setUint32(4, msgId >>> 0);
    dv.setUint32(8, msg.pos >>> 0); dv.setUint16(12, msg.n || 1);
    dv.setUint16(14, k); dv.setUint16(16, nSlices); dv.setUint16(18, (msg.deal || 0) & 0xffff);
    dv.setUint32(20, bytes.length);
    dv.setUint16(24, (msg.lap || 0) & 0xffff); dv.setUint8(26, msg.undo == null ? 0 : msg.undo + 1);
    dv.setUint16(28, msg.rewind || 0); dv.setUint16(30, msg.mark || 0);
    new Uint8Array(buf, HDR).set(bytes.subarray(off, off + len));
    off += len;
    out.push(buf);
  }
  return out;
}

// Puts slices back together and hands frames over in the order they were sent.
//
// Slices of one frame may arrive over different connections and small frames arrive
// twice (room/lanes.js), so frames can complete out of order and more than once. A
// device's running summaries depend on order, so a frame is held until everything
// before it has been delivered, and a second copy is dropped.
export function makeReassembler() {
  return { rx: new Map(), ready: new Map(), next: 1 };
}

// Feed every received ArrayBuffer here; returns the frames that became deliverable.
export function takeSlice(rs, buf) {
  if (!(buf instanceof ArrayBuffer) || buf.byteLength < HDR) return [];
  const dv = new DataView(buf);
  if (dv.getUint16(0) !== MAGIC) return [];
  const kind = dv.getUint8(2), flags = dv.getUint8(3), id = dv.getUint32(4), n = dv.getUint16(12);
  const k = dv.getUint16(14), nSlices = dv.getUint16(16), total = dv.getUint32(20), per = SLICE_BYTES - HDR;
  if (id < rs.next || rs.ready.has(id)) return [];         // a copy of something already here

  // Every slice describes the same frame. One that does not is damage or malice, and
  // writing it anywhere would deliver a frame with a hole in it.
  const len = buf.byteLength - HDR;
  if (kind >= KINDS.length || !nSlices || k >= nSlices || nSlices !== Math.max(1, Math.ceil(total / per))) return [];
  if (len !== (k + 1 < nSlices ? per : total - k * per)) return [];
  let r = rs.rx.get(id);
  if (!r) { r = { seen: new Uint8Array(nSlices), left: nSlices, total, buf: new Uint8Array(total) }; rs.rx.set(id, r); }
  if (r.total !== total || r.seen[k]) return [];
  r.seen[k] = 1; r.left--;
  r.buf.set(new Uint8Array(buf, HDR), k * per);
  if (r.left) return [];

  rs.rx.delete(id);
  const f32 = !!(flags & F_F32), undo = dv.getUint8(26);
  rs.ready.set(id, {
    t: KINDS[kind], pos: dv.getUint32(8), n, deal: dv.getUint16(18), lap: dv.getUint16(24),
    reset: !!(flags & F_RESET), all: !!(flags & F_ALL), undo: undo ? undo - 1 : null,
    rewind: dv.getUint16(28) || null, mark: dv.getUint16(30) || null, enc: f32 ? "f32" : flags & F_LAST ? "last" : "f16",
    data: f32 ? new Float32Array(r.buf.buffer, 0, total >> 2) : new Uint16Array(r.buf.buffer, 0, total >> 1),
  });
  return drainReady(rs);
}

function drainReady(rs) {
  const out = [];
  for (let f; (f = rs.ready.get(rs.next)); rs.next++) { rs.ready.delete(rs.next); out.push(f); }
  return out;
}

// The frame everything is waiting for went down with a connection that closed. Give up
// on it so the ones behind it can go on; the host notices the missing lap by itself.
export function skipMissing(rs) {
  const ids = [...rs.ready.keys(), ...rs.rx.keys()];
  if (!ids.length || !rs.ready.size) return [];
  const first = Math.min(...rs.ready.keys());
  for (const id of [...rs.rx.keys()]) if (id < first) rs.rx.delete(id);
  rs.next = first;
  return drainReady(rs);
}
export const isWaiting = (rs) => rs.ready.size > 0 || rs.rx.size > 0;
