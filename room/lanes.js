// How frames travel between two devices: over two parallel connections, small frames on
// both.
//
// A single data channel delivers in order, so one lost packet holds up everything behind
// it. For a prompt that hardly matters: the packets that follow reveal the loss within a
// round trip. A decode step is the bad case. It is one small message with nothing behind
// it, so nothing reveals that it went missing except a retransmission timer, and that
// timer is hundreds of milliseconds long. On a Wi-Fi network that is the difference
// between a word appearing and a visible stall.
//
// So a small frame is sent twice, on two independent connections, and the first copy to
// arrive wins. Large frames are spread across both by whichever has less queued, which
// also lets a prompt start with two congestion windows instead of one. The reassembler
// (room/wire.js) puts everything back in order.

import { encodeFrame, takeSlice, makeReassembler, skipMissing, isWaiting } from "./wire.js";

export const WIRE_ID = 77;           // negotiated channel id, the same on both ends
const TWICE_UP_TO = 4;               // slices: a token at any hidden size here, not a prompt
// How much may wait inside a channel; the rest waits here. Chrome's data channel does not
// take a deep queue well: with 256 KB waiting, 40 Mbit/s flowed between two browsers on one
// computer without a pause, and with 1 MB the same link stood still for half a second at a
// time and carried less than 5.
export const HIGH_WATER = 192 << 10;
// A frame still missing this long after one of the connections closed went down with it.
const GAP_MS = 4000;

export class Lanes {
  constructor({ onFrame, now = () => performance.now() }) {
    this.onFrame = onFrame;
    this.now = now;
    this.open = [];                  // RTCDataChannels that are ready
    this.rs = makeReassembler();
    this.nextId = 1;
    this.turn = 0;
    this.queue = [];
    this.lastIn = 0; this.lastOut = 0;
    this.burst = null; this.mbps = 0;     // see _pace
    this.gap = null;
    this.stats = { framesOut: 0, framesIn: 0, bytesOut: 0, bytesIn: 0, twice: 0, waited: 0 };
    this.timer = null;
  }

  add(channel) {
    channel.binaryType = "arraybuffer";
    try { channel.bufferedAmountLowThreshold = HIGH_WATER >> 1; } catch { /* optional */ }
    channel.onmessage = (ev) => this._in(ev.data);
    channel.onbufferedamountlow = () => this._drain();
    const up = () => { if (!this.open.includes(channel)) this.open.push(channel); this._drain(); };
    channel.addEventListener?.("open", up);
    if (channel.readyState === "open") up();
    channel.addEventListener?.("close", () => {
      this.open = this.open.filter((c) => c !== channel);
      if (isWaiting(this.rs)) this._watchGap();
    });
  }

  get ready() { return this.open.some((c) => c.readyState === "open"); }

  // How fast this link has really been: bytes over time while they were pouring in. What
  // arrived while the page was busy is handed over all at once afterwards, so a burst is
  // timed from the last thing heard before it, not from its own first piece. That can only
  // make a link look slower than it is, and the best recent burst is the honest number.
  _pace(bytes, now) {
    const b = this.burst;
    if (!b || now - b.last > 250) { this.burst = { from: now, last: now, bytes: 0 }; return; }
    if (now - b.last > 25) { b.from = b.last; b.bytes = 0; }
    b.bytes += bytes; b.last = now;
    if (b.bytes < 150e3 || now - b.from < 5) return;
    const rate = b.bytes * 8 / ((now - b.from) * 1000);
    if (rate > this.mbps) this.mbps = Math.round(rate * 10) / 10;
    if (b.bytes > 4e6) { this.burst = null; this.mbps *= 0.95; }       // let an old best fade
  }

  _in(data) {
    this.lastIn = this.now();
    if (data?.byteLength > 1000) this._pace(data.byteLength, this.lastIn);
    if (!(data instanceof ArrayBuffer) || data.byteLength < 8) return;     // a keep-alive
    this.stats.bytesIn += data.byteLength;
    for (const f of takeSlice(this.rs, data)) { this.stats.framesIn++; this.onFrame(f); }
    if (this.gap && !isWaiting(this.rs)) { clearTimeout(this.gap); this.gap = null; }
  }
  _watchGap() {
    this.gap ||= setTimeout(() => {
      this.gap = null;
      for (const f of skipMissing(this.rs)) { this.stats.framesIn++; this.onFrame(f); }
    }, GAP_MS);
  }

  _pick(not = null) {
    let best = null;
    for (let i = 0; i < this.open.length; i++) {
      const c = this.open[(this.turn + i) % this.open.length];
      if (c === not || c.readyState !== "open") continue;
      if (!best || c.bufferedAmount < best.bufferedAmount) best = c;
    }
    this.turn++;
    return best;
  }
  _put(channel, buf) {
    if (!channel || channel.bufferedAmount + buf.byteLength > HIGH_WATER) return false;
    try { channel.send(buf); this.stats.bytesOut += buf.byteLength; return true; } catch { return false; }
  }

  // Returns false when there is no connection to send on at all.
  send(msg) {
    if (!this.ready) return false;
    const slices = encodeFrame(msg, this.nextId++);
    this.stats.framesOut++; this.lastOut = this.now();
    const twice = slices.length <= TWICE_UP_TO && this.open.length > 1;
    for (const buf of slices) {
      // once anything is waiting everything behind it waits too, or order would depend on luck
      const c = this.queue.length ? null : this._pick();
      if (!c || !this._put(c, buf)) { this.queue.push(buf); this.stats.waited++; continue; }
      if (twice && this._put(this._pick(c), buf)) this.stats.twice++;
    }
    if (this.queue.length) this._later();
    return true;
  }
  _later() { this.timer ||= setTimeout(() => { this.timer = null; this._drain(); }, 20); }
  _drain() {
    while (this.queue.length) {
      const c = this._pick();
      if (!c) break;
      if (!this._put(c, this.queue[0])) break;
      this.queue.shift();
    }
    if (this.queue.length && this.ready) this._later();
  }
  get queued() { return this.queue.length * 4600 + this.open.reduce((s, c) => s + c.bufferedAmount, 0); }

  // A byte that means nothing. Phones let their Wi-Fi radio doze between packets, and
  // waking it adds tens of milliseconds to every hop; a trickle while an answer is being
  // written keeps it awake.
  nudge() { const c = this.open[0]; if (c?.readyState === "open" && c.bufferedAmount === 0) try { c.send(new ArrayBuffer(1)); } catch { /* closing */ } }

  close() { clearTimeout(this.timer); clearTimeout(this.gap); this.open = []; this.queue = []; }
}
