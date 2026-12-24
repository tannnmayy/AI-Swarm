// A network of devices in one process: the shape of room/mesh.js without WebRTC. Messages
// go through JSON and frames through the real wire format, each link keeps its order, and
// different links do not wait for each other.

import { encodeFrame, takeSlice, makeReassembler } from "../../room/wire.js";

export class FakeNet {
  constructor() { this.members = new Map(); this.owner = null; this.wild = null; }
  _tell() { for (const m of this.members.values()) m._emit("roster", m.roster()); }
  // give every message in flight time to land and every handler time to run
  async quiet(turns = 40) { for (let i = 0; i < turns; i++) await new Promise((r) => setImmediate(r)); }
}

export class FakeMesh {
  constructor(net, { id, name, meta = {} }) {
    this.net = net; this.id = id; this.name = name; this.meta = meta; this.peers = new Map(); this.knocking = new Map();
    this.ownerId = null; this.room = "TEST22"; this._h = new Map(); this.sent = {}; this.closed = false;
  }
  on(e, f) { if (!this._h.has(e)) this._h.set(e, new Set()); this._h.get(e).add(f); return this; }
  _emit(e, ...a) { for (const f of this._h.get(e) || []) f(...a); }
  async connect() {
    this.net.owner ||= this.id; this.ownerId = this.net.owner;
    for (const o of this.net.members.values()) { this._link(o); o._link(this); }
    this.net.members.set(this.id, this);
    for (const o of this.net.members.values()) if (o.ownerId !== this.net.owner) { o.ownerId = this.net.owner; o._emit("owner", o.ownerId); }
    setImmediate(() => { for (const o of this.net.members.values()) if (o !== this) { this._emit("peer", this.peers.get(o.id)); o._emit("peer", o.peers.get(this.id)); this._emit("link", o.id); o._emit("link", this.id); } this.net._tell(); });
    return { id: this.id, room: this.room, owner: this.ownerId };
  }
  _link(o) { this.peers.set(o.id, { id: o.id, name: o.name, meta: o.meta, ready: true, rtt: 2, mbps: 300, path: "lan", rs: makeReassembler(), n: 1 }); }
  roster() { return [...this.peers.values()].map(({ id, name, meta, rtt, mbps, path, ready }) => ({ id, name, meta, rtt, mbps, path, ready, quiet: false, known: true })); }
  setMeta(m) { this.meta = JSON.parse(JSON.stringify(m)); for (const o of this.net.members.values()) if (o !== this && o.peers.has(this.id)) o.peers.get(this.id).meta = this.meta; }
  _to(id) { const o = this.net.members.get(id); return this.closed || !this.peers.has(id) || !o ? null : o; }
  send(id, msg) {
    const o = this._to(id), raw = JSON.stringify(msg);
    if (!o) return false;
    this.sent[msg.t] = (this.sent[msg.t] || 0) + 1;
    setImmediate(() => { if (!o.closed && o.peers.has(this.id)) o._emit("msg", this.id, JSON.parse(raw)); });
    return true;
  }
  broadcast(msg) { let n = 0; for (const id of [...this.peers.keys()]) if (this.send(id, msg)) n++; return n; }
  sendFrame(id, f) {
    const o = this._to(id), p = this.peers.get(id);
    if (!o) return false;
    this.sent["frame:" + f.t] = (this.sent["frame:" + f.t] || 0) + 1;
    this.onFrameOut?.(id, f);
    if (this.closed) return true;                       // onFrameOut may have been the end of us
    const slices = encodeFrame(f, p.n++), q = o.peers.get(this.id);
    setImmediate(() => { if (!o.closed && o.peers.get(this.id) === q) for (const s of slices) for (const g of takeSlice(q.rs, s)) o._emit("frame", this.id, g); });
    return true;
  }
  nudge() {} admit() {} deny() {} remove() {} setDoor() {}
  close(why = "left the room") {
    if (this.closed) return;
    this.closed = true; this.net.members.delete(this.id);
    for (const o of this.net.members.values()) if (o.peers.delete(this.id)) setImmediate(() => { o._emit("left", this.id, why); o._emit("roster", o.roster()); });
    if (this.net.owner === this.id) { this.net.owner = this.net.members.keys().next().value ?? null; for (const o of this.net.members.values()) { o.ownerId = this.net.owner; o._emit("owner", o.ownerId); } }
    this.peers.clear();
  }
}
