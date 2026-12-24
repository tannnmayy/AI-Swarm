// WebRTC mesh: every device holds a direct connection to every other device.
//
// The signaling server introduces peers and then stops mattering -- activations,
// prompts and answers only ever travel over these data channels.
//
// Each link is two peer connections, "lanes":
//   lane 0   ctrl (id 1)  JSON messages, pings
//            wire (id 77) activation frames
//   lane 1   wire (id 77) activation frames, on an association of its own
//            bulk (id 2)  the bandwidth probe, away from the pings it would hold up
// Why two is explained in room/lanes.js. Channels are negotiated, created identically on
// both ends, so neither side waits for an ondatachannel event and a link is usable the
// moment ICE completes.
//
// Glare is avoided by rule rather than by rollback: the *newcomer* offers to
// everyone already in the room, and existing members only ever answer. Two peers
// can therefore never offer each other simultaneously.
//
// Networks blink. A laptop changes access points, a phone's screen locks, a page is
// reloaded. None of those is a device leaving, so a link that goes quiet is first
// mended (a new ICE path over the same connection), then given up on, and a device
// keeps its identity across a reload so the room can recognise it.

import { Lanes, WIRE_ID, HIGH_WATER } from "./lanes.js";
import { keyProof, deviceId, fingerprintOf, linkProof } from "./protocol.js";

// STUN only, by default. STUN tells a device its own public address so two peers
// can try to reach each other directly; it cannot carry traffic. That is enough
// whenever a direct path exists -- which on one Wi-Fi network is essentially
// always, and across two home networks is usually.
//
// It is NOT enough behind a symmetric NAT (most mobile carriers, many corporate
// and campus networks), where the port a peer learns from STUN is not the port
// its peer will actually see. Those cases need TURN, which relays. TURN is a
// server that carries traffic, so it is never free by default and cannot be
// hardcoded here; a deployment supplies its own in swarm-config.json and
// room.js passes it in. See docs/DEPLOY.md.
const DEFAULT_ICE = [
  { urls: "stun:stun.l.google.com:19302" },
  { urls: "stun:stun1.l.google.com:19302" },
];

const CTRL_ID = 1, BULK_ID = 2;
const LANES = 2;
// Characters of a message in one piece. A browser refuses a message over 256 KB, and a
// character can take three bytes.
const PIECE = 40000, MOST_PIECES = 2000;
const PING_MS = 1000;
// How long a link may be silent before it is mended, and before the device counts as
// gone. Phones pause their tabs far more eagerly than computers do.
const QUIET = { computer: { mend: 3500, drop: 9000 }, phone: { mend: 8000, drop: 22000 } };
// The bandwidth probe: a small burst first, and only if that went quickly a large one. A
// connection starts slowly whatever the link, so the small burst says "slow" or "not
// slow" and nothing finer, and a phone on mobile data is not made to swallow megabytes.
const PROBE_SMALL = 192 * 1024, PROBE_LARGE = 3 * 2 ** 19, PROBE_WORTH_MBPS = 6;

export class Mesh {
  constructor({ room, name = "device", meta = {}, url = null, iceServers = null, id = null, key = null, open = false } = {}) {
    this.room = String(room || "").toUpperCase();
    this.name = name;
    // Tells "the same page, its signalling blinked" from "the page was reloaded": both
    // come back under the same id, but only the first still has its links.
    this.session = Math.random().toString(36).slice(2, 10);
    this.meta = { ...meta, session: this.session };
    this.key = key;                  // the room's secret, from the link; null = knock
    this.openDoor = open;            // as the first in: let anyone with the code in
    // Assignable after construction, like `url` below: room.js resolves the
    // deployment config asynchronously and sets both before connect().
    this.iceServers = iceServers || DEFAULT_ICE;
    this.id = id;
    this.ownerId = null;
    this.peers = new Map();          // id -> link, see _peer()
    this.knocking = new Map();       // id -> { id, name, meta }, for the owner
    // Same-origin by default, which is what the dev server serves (signalling rides
    // the same listener as the pages, so https pages get wss on the same host and
    // there is no mixed-content case to get wrong). A static deployment has its
    // signalling service on a different host entirely and names it in
    // swarm-config.json; room.js reads that and assigns `url` before connect(),
    // which is the only place this field is read.
    this.url = url || (typeof location === "undefined" ? null : (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/signal");
    this.ws = null;
    this._h = new Map();
    this._beat = null;
    this._closed = false;
    this._tick = 0;
  }

  on(evt, fn) {
    if (!this._h.has(evt)) this._h.set(evt, new Set());
    this._h.get(evt).add(fn);
    return this;
  }
  _emit(evt, ...args) {
    for (const fn of this._h.get(evt) || []) {
      try { fn(...args); } catch (e) { console.error("[mesh] handler for " + evt, e); }
    }
  }

  // The room code rides the query string as well as the join message. The Node
  // server (tools/signal.mjs) reads it from the message and ignores this; the
  // Cloudflare Worker cannot, because the code decides WHICH Durable Object handles
  // the socket, and that has to be known before the upgrade is accepted. `ws`
  // strips the query before matching its `path` option, so adding it is invisible
  // to the Node path.
  _signalUrl() {
    try {
      const u = new URL(this.url);
      u.searchParams.set("room", this.room);
      return u.toString();
    } catch {
      return this.url;                      // a malformed URL should fail at connect, with its own message
    }
  }

  // ---------------------------------------------------------------- signalling
  //
  // Resolves once this device is inside. From the lobby that can take as long as a
  // person takes to look at their screen; "lobby" is emitted so the page can say so.
  async connect() {
    this.id ||= deviceId();
    this.proof = await keyProof(this.room, this.key);
    // The first connection a page makes sets up the browser's whole call machinery and
    // freezes the page for up to a second. Better now, behind "Connecting", than in the
    // middle of the first conversation with another device.
    try { new RTCPeerConnection().close(); } catch { /* no WebRTC: the real one will say so */ }
    return new Promise((resolve, reject) => {
      this._entry = { resolve, reject };
      this._dial();
    });
  }

  _dial() {
    const ws = new WebSocket(this._signalUrl());
    this.ws = ws;
    let opened = false;
    ws.onopen = () => {
      opened = true;
      ws.send(JSON.stringify({ t: "join", room: this.room, id: this.id, name: this.name, meta: this.meta, proof: this.proof, open: this.openDoor }));
    };
    ws.onmessage = (ev) => {
      let m;
      try { m = JSON.parse(ev.data); } catch { return; }
      this._onServer(m).catch((e) => console.error("[mesh] signalling", e));
    };
    ws.onclose = (ev) => {
      if (this.ws !== ws || this._closed) return;
      if (this._entry && !opened) {
        this._entry.reject(new Error("signaling unreachable: " + this.url));
        this._entry = null;
        return;
      }
      if (ev?.code === 4001) return;           // replaced by our own newer socket
      // Links between devices do not need the server, so an answer in progress carries
      // on. Only newcomers cannot be introduced until it is back.
      this._emit("signal-lost");
      this._redial();
    };
  }
  _redial() {
    clearTimeout(this._again);
    this._wait = Math.min(15000, (this._wait || 500) * 2);
    this._again = setTimeout(() => { if (!this._closed) this._dial(); }, this._wait);
  }

  async _onServer(m) {
    switch (m.t) {
      case "welcome": {
        const back = this._inside;
        this._inside = true; this._wait = 0;
        this.id = m.id; this.room = m.room;
        if (m.name) this.name = m.name;          // two "Windows PC"s in one room get told apart
        this.ownerId = m.owner ?? null;
        this._startBeat();
        // I am the newcomer: I offer to everyone already here. After a signalling
        // outage most of them are still connected to me and need nothing.
        for (const p of m.peers) if (!this.peers.get(p.id)?.ready) { this._drop(p.id, null); this._link(p, true); }
        if (this._entry) { this._entry.resolve({ id: m.id, room: m.room, owner: this.ownerId, peers: m.peers }); this._entry = null; }
        this._emit(back ? "signal-back" : "open", { id: m.id, room: m.room, peers: m.peers });
        this._emit("roster", this.roster());
        break;
      }
      case "lobby":
        this.id = m.id;
        this._emit("lobby", m.owner);
        break;
      case "denied":
      case "removed":
        this._closed = true;
        this._entry?.reject(new Error(m.t === "denied" ? "the room's owner did not let this device in" : "removed from the room"));
        this._entry = null;
        this._emit(m.t);
        this.close();
        break;
      case "knock":
        this.knocking.set(m.id, { id: m.id, name: m.name, meta: m.meta || {} });
        this._emit("knock", m);
        break;
      case "knock-gone":
        this.knocking.delete(m.id);
        this._emit("knock", null);
        break;
      case "owner":
        this.ownerId = m.id;
        this._emit("owner", m.id);
        break;
      case "peer-join": {
        this.knocking.delete(m.id);
        // They are the newcomer: they will offer, I only answer. A device we already have
        // a link to either lost its signalling for a moment (same page: keep the link) or
        // was reloaded (a new page: the old link is a leftover).
        const had = this.peers.get(m.id);
        if (had && had.ready && had.meta.session === m.meta?.session) { had.unlisted = null; break; }
        if (had) this._drop(m.id, "reloaded");
        this._link({ id: m.id, name: m.name, meta: m.meta }, false);
        this._emit("roster", this.roster());
        break;
      }
      case "signal":
        await this._onSignal(m.from, m.data || {});
        break;
      case "peer-meta": {
        const p = this.peers.get(m.id);
        if (p) { p.meta = m.meta || {}; this._emit("roster", this.roster()); }
        break;
      }
      case "peer-left": {
        // The server lost sight of it. If our own link still answers, only its
        // signalling blinked and it will be back; the heartbeat decides.
        const p = this.peers.get(m.id);
        if (p?.ready) p.unlisted = performance.now();
        else if (p) this._drop(m.id, "left the room");
        break;
      }
      case "error":
        this._entry?.reject(new Error(m.why));
        this._entry = null;
        break;
    }
  }

  _server(msg) { if (this.ws?.readyState === 1) this.ws.send(JSON.stringify(msg)); }
  admit(id) { this.knocking.delete(id); this._server({ t: "admit", id }); this._emit("knock", null); }
  deny(id) { this.knocking.delete(id); this._server({ t: "deny", id }); this._emit("knock", null); }
  remove(id) { this._server({ t: "remove", id }); }
  setDoor(open) { this.openDoor = !!open; this._server({ t: "door", open: !!open }); }

  roster() {
    return [...this.peers.values()].map((p) => ({
      id: p.id, name: p.name, meta: p.meta, rtt: p.rtt, mbps: Math.max(p.mbps || 0, p.lanes.mbps) || null, path: p.path, ready: p.ready, quiet: p.quiet || false,
      verified: p.verified, known: !!p.known && p.rtt !== null,          // both numbers have really been measured
    }));
  }

  // ---------------------------------------------------------------- links
  _peer(info) {
    let p = this.peers.get(info.id);
    if (!p) {
      p = {
        id: info.id, name: info.name, meta: info.meta || {},
        pcs: [], ctrl: null, out: [], piece: null, proved: new Set(), verified: null, rtt: null, rtts: [], mbps: null, path: null, ready: false, quiet: false,
        heard: performance.now(), waiting: [[], []],          // remote ICE before setRemoteDescription
        lanes: new Lanes({ onFrame: (f) => { p.heard = performance.now(); this._emit("frame", p.id, f); } }),
      };
      this.peers.set(info.id, p);
    }
    return p;
  }

  _link(info, initiator) {
    const p = this._peer(info);
    if (p.pcs.length) return p;
    p.initiator = initiator;
    if (initiator) p.link = Math.random().toString(36).slice(2, 10);
    for (let lane = 0; lane < LANES; lane++) this._lane(p, lane, initiator);
    return p;
  }

  _lane(p, lane, initiator) {
    const pc = new RTCPeerConnection({ iceServers: this.iceServers });
    p.pcs[lane] = pc;
    pc.onicecandidate = (e) => { if (e.candidate) this._sig(p.id, { lane, ice: e.candidate }); };
    pc.onconnectionstatechange = () => {
      if (this.peers.get(p.id) !== p) return;
      if (pc.connectionState === "failed") this._mend(p, lane);
      if (pc.connectionState === "closed" && lane === 0) this._drop(p.id, "connection closed");
      if (pc.connectionState === "connected" && lane === 0) this._path(p);
    };
    if (lane === 0) {
      p.ctrl = pc.createDataChannel("ctrl", { negotiated: true, id: CTRL_ID, ordered: true });
      p.ctrl.binaryType = "arraybuffer"; p.ctrl.bufferedAmountLowThreshold = HIGH_WATER >> 1;
      p.ctrl.onbufferedamountlow = () => this._post(p);
      p.ctrl.onmessage = (ev) => this._onCtrl(p, ev.data);
      // closed on purpose at the other end: the page was left, or the link replaced
      p.ctrl.onclose = () => { if (this.peers.get(p.id) === p) this._drop(p.id, "left the room"); };
      p.ctrl.onopen = () => {
        if (p.ready) return;
        p.ready = true; p.heard = performance.now();
        this._emit("peer", p);
        this._emit("roster", this.roster());
        this._prove(p, 0);
        // The planner wants to know how far away this device is before the next heartbeat.
        for (const ms of [0, 80, 180, 320, 500, 900]) setTimeout(() => this._ping(p), ms);
      };
    }
    if (lane === LANES - 1) {
      p.bulk = pc.createDataChannel("bulk", { negotiated: true, id: BULK_ID, ordered: true });
      p.bulk.binaryType = "arraybuffer"; p.bulk.bufferedAmountLowThreshold = HIGH_WATER >> 1;
      p.bulk.onmessage = (ev) => this._onProbe(p, ev.data);
      p.bulk.onopen = () => { this._prove(p, lane); if (p.initiator) setTimeout(() => this.probe(p.id), 200); };
    }
    // Both sides create the same negotiated channels, so this is symmetric.
    p.lanes.add(pc.createDataChannel("wire", { negotiated: true, id: WIRE_ID, ordered: true }));
    if (initiator) this._offer(p, lane).catch((e) => console.error("[mesh] offer to " + p.id, e));
  }

  async _offer(p, lane, options) {
    const pc = p.pcs[lane];
    await pc.setLocalDescription(await pc.createOffer(options));
    this._sig(p.id, { lane, sdp: pc.localDescription });
  }

  // Prove to the other end that we hold the room's key and see the same encryption (see
  // linkProof). Lane 0 is proved first; what it carries can then vouch for the other.
  _seen(p, lane) { const pc = p.pcs[lane]; return { mine: fingerprintOf(pc?.localDescription?.sdp), theirs: fingerprintOf(pc?.remoteDescription?.sdp) }; }
  async _prove(p, lane) {
    const mac = await linkProof(this.key, { code: this.room, from: this.id, to: p.id, lane, ...this._seen(p, lane) }).catch(() => null);
    this.send(p.id, { t: "__proof", lane, mac });
  }
  async _verify(p, { lane, mac }) {
    const { mine, theirs } = this._seen(p, lane | 0);
    const want = await linkProof(this.key, { code: this.room, from: p.id, to: this.id, lane: lane | 0, mine: theirs, theirs: mine }).catch(() => null);
    if (this.peers.get(p.id) !== p) return;
    // One of us came in with the code alone and has no key to prove anything with. The
    // owner let that device in by hand; it is shown as not verified.
    if (!want || !mac) p.verified = false;
    else if (mac === want) { p.proved.add(lane | 0); p.verified = p.proved.size === LANES; }
    else { this._emit("impostor", p.id, p.name); this._drop(p.id, "its connection could not be verified"); return; }
    this._emit("roster", this.roster());
  }

  // The path between two devices stopped working. The connection and everything queued on
  // it survive; only the route has to be found again. The side that offered first offers
  // again, so the glare rule keeps holding.
  _mend(p, lane = null) {
    const now = performance.now();
    if (now - (p.mended || 0) < 3000 || this.ws?.readyState !== 1) return;
    p.mended = now;
    if (!p.initiator) { this._sig(p.id, { mend: true }); return; }
    for (let i = 0; i < p.pcs.length; i++) if (lane === null || lane === i) this._offer(p, i, { iceRestart: true }).catch(() => {});
  }

  _sig(to, data) { this._server({ t: "signal", to, data: { ...data, link: this.peers.get(to)?.link } }); }

  async _onSignal(from, data) {
    let p = this.peers.get(from);
    // An offer for a link we do not know replaces the one we have: the other end started
    // over. Anything else about a different link is a leftover from before.
    if (p && data.link && p.link && p.link !== data.link) {
      if (data.sdp?.type !== "offer" || data.lane) return;
      const { name, meta } = p;
      this._drop(from, "reconnected");
      p = this._link({ id: from, name, meta }, false);
    }
    if (!p) p = this._link({ id: from, name: "device" }, false);
    p.link ||= data.link;
    if (data.mend) { if (p.initiator) this._mend(p); return; }
    const lane = data.lane | 0, pc = p.pcs[lane];
    if (!pc) return;
    if (data.sdp) {
      await pc.setRemoteDescription(data.sdp);
      if (data.sdp.type === "offer") {
        await pc.setLocalDescription(await pc.createAnswer());
        this._sig(from, { lane, sdp: pc.localDescription });
      }
      // candidates that arrived before we had a remote description
      for (const c of p.waiting[lane].splice(0)) await pc.addIceCandidate(c).catch(() => {});
    } else if (data.ice) {
      if (pc.remoteDescription) await pc.addIceCandidate(data.ice).catch(() => {});
      else p.waiting[lane].push(data.ice);
    }
  }

  // Whether this link stays on the local network, crosses the internet directly, or is
  // carried by a relay. Shown to people; also what makes a slow link explicable.
  async _path(p) {
    try {
      const stats = await p.pcs[0].getStats(), by = new Map();
      stats.forEach((s) => by.set(s.id, s));
      const pair = [...by.values()].find((s) => s.type === "candidate-pair" && s.state === "succeeded" && (s.nominated || s.selected));
      const a = by.get(pair?.localCandidateId)?.candidateType, b = by.get(pair?.remoteCandidateId)?.candidateType;
      if (a || b) p.path = a === "relay" || b === "relay" ? "relay" : a === "host" && b === "host" ? "lan" : "direct";
      this._emit("roster", this.roster());
    } catch { /* not every runtime reports this */ }
  }

  // ---------------------------------------------------------------- control
  _onCtrl(p, data) {
    p.heard = performance.now();
    if (p.quiet) { p.quiet = false; this._emit("roster", this.roster()); }
    if (typeof data !== "string") return;
    let m;
    try { m = JSON.parse(data); } catch { return; }
    if (m.t === "__piece") {
      if (m.i === 0) p.piece = [];
      if (!p.piece || p.piece.length !== m.i || !(m.n <= MOST_PIECES)) { p.piece = null; return; }
      p.piece.push(m.s);
      if (p.piece.length < m.n) return;
      const whole = p.piece.join("");
      p.piece = null;
      try { m = JSON.parse(whole); } catch { return; }
    }
    if (m.t === "__ping") return void this._now(p, { t: "__pong", ts: m.ts });
    if (m.t === "__pong") {
      // The lower quartile of the last few. A page that is loading a model or drawing a
      // frame only ever makes a round trip look longer than the network makes it.
      p.rtts.push(performance.now() - m.ts);
      if (p.rtts.length > 9) p.rtts.shift();
      const was = p.rtt;
      p.rtt = Math.round(p.rtts.slice().sort((a, b) => a - b)[(p.rtts.length - 1) >> 2] * 10) / 10;
      if (was === null || Math.abs(p.rtt - was) > Math.max(3, 0.3 * was)) this._emit("link", p.id);
      return;
    }
    if (m.t === "__proof") { this._verify(p, m).catch(() => {}); return; }
    if (m.t === "__carries") { this._carries(p, m.mbps, m.known); return; }
    if (m.t === "__probed") {
      // Timed here, from the first byte sent to the word that the last one arrived. A page
      // at the far end that was busy meanwhile makes that longer, never shorter, so the
      // best of a few looks is close to the truth and never above it.
      const sent = p.sent;
      if (!sent || sent.bytes !== m.bytes) return;
      p.sent = null;
      const all = Math.max(0.5, performance.now() - sent.at), ms = Math.max(all * 0.6, all - (p.rtt || 0)), mbps = Math.round((m.bytes * 8) / (ms * 1000) * 10) / 10;
      // Worth a proper look, or a second one: a page that was busy when the burst came in
      // reads as a slow link.
      const again = m.bytes <= PROBE_SMALL && mbps > PROBE_WORTH_MBPS;
      this._carries(p, mbps, !again);
      this.send(p.id, { t: "__carries", mbps, known: !again });
      if (again) this.probe(p.id, PROBE_LARGE);
      else if ((p.looks = (p.looks || 0) + 1) < 4 && p.mbps < 60) setTimeout(() => this.probe(p.id), 1200);
      return;
    }
    this._emit("msg", p.id, m);
  }

  _carries(p, mbps, known) {
    if (!(mbps > 0)) return;
    p.mbps = Math.max(p.mbps || 0, mbps); p.known ||= !!known;
    this._emit("link", p.id);
    this._emit("roster", this.roster());
  }

  // How much a link carries, measured by sending a small burst. Latency alone cannot
  // tell a good Wi-Fi link from a phone tethered over 4G, and the two want different
  // prompt sizes and precision.
  probe(id, bytes = PROBE_SMALL) {
    const p = this.peers.get(id);
    if (p?.bulk?.readyState !== "open") return;
    p.sent = { at: performance.now(), bytes };
    const chunk = new Uint8Array(16 * 1024);
    let left = bytes;
    // A little at a time, as frames travel, or it would measure its own queue.
    const pump = () => {
      if (p.bulk.readyState !== "open") return;
      try { while (left > 0 && p.bulk.bufferedAmount < HIGH_WATER) { p.bulk.send(chunk); left -= chunk.length; } } catch { left = 0; }
      if (left > 0) setTimeout(pump, 10);
    };
    try { p.bulk.send(String(bytes)); } catch { return; }
    p.bulk.onbufferedamountlow = pump;
    pump();
  }
  _onProbe(p, data) {
    p.heard = performance.now();
    if (typeof data === "string") { p.probe = { want: +data, got: 0 }; return; }
    const q = p.probe;
    if (!q) return;
    q.got += data.byteLength;
    if (q.got < q.want) return;
    p.probe = null;
    this.send(p.id, { t: "__probed", bytes: q.want });
  }

  _drop(id, why) {
    const p = this.peers.get(id);
    if (!p) return;
    this.peers.delete(id);
    p.lanes.close();
    for (const pc of p.pcs) { try { pc.onconnectionstatechange = null; pc.close(); } catch { /* already */ } }
    if (why === null) return;
    this._emit("left", id, why, p);
    this._emit("roster", this.roster());
  }

  // Once a second: ask everyone for a sign of life, and act on who has not given one. The
  // round trips double as the latency matrix the planner orders the chain by.
  _startBeat() {
    clearInterval(this._beat);
    this._tick = performance.now();
    this._beat = setInterval(() => {
      const now = performance.now(), slept = now - this._tick - PING_MS;
      this._tick = now;
      // This tab was frozen or the machine slept. Nobody was silent; nobody was listening.
      if (slept > 2000) for (const p of this.peers.values()) p.heard = Math.max(p.heard, now - 1500);
      for (const p of [...this.peers.values()]) {
        this._ping(p);
        if (!p.ready) { if (now - p.heard > 30000) this._drop(p.id, "could not connect"); continue; }
        const lim = QUIET[p.meta?.kind === "phone" ? "phone" : "computer"], silent = now - p.heard;
        if (p.unlisted && silent > 1800) { this._drop(p.id, "left the room"); continue; }
        if (silent > lim.drop) { this._drop(p.id, "stopped answering"); continue; }
        if (silent > lim.mend && !p.quiet) { p.quiet = true; this._emit("roster", this.roster()); this._mend(p); }
      }
    }, PING_MS);
  }

  _ping(p) { this._now(p, { t: "__ping", ts: performance.now() }); }
  // Pings overtake whatever is waiting: they are there to measure the road, not the queue.
  _now(p, obj) { if (p.ctrl?.readyState === "open") try { p.ctrl.send(JSON.stringify(obj)); } catch { /* closing */ } }

  send(id, obj) {
    const p = this.peers.get(id);
    if (p?.ctrl?.readyState !== "open") return false;
    const s = JSON.stringify(obj), n = Math.ceil(s.length / PIECE);
    if (n > MOST_PIECES) return false;
    if (n < 2) p.out.push(s);
    else for (let i = 0; i < n; i++) p.out.push(JSON.stringify({ t: "__piece", i, n, s: s.slice(i * PIECE, (i + 1) * PIECE) }));
    return this._post(p);
  }
  // In order, and only as much at a time as a channel carries well (see lanes.js).
  _post(p) {
    clearTimeout(p.posting);
    while (p.out.length) {
      if (p.ctrl.readyState !== "open") return false;
      if (p.ctrl.bufferedAmount > HIGH_WATER) { p.posting = setTimeout(() => this._post(p), 30); break; }
      try { p.ctrl.send(p.out[0]); } catch { return false; }
      p.out.shift();
    }
    return true;
  }

  broadcast(obj) {
    let n = 0;
    for (const id of this.peers.keys()) if (this.send(id, obj)) n++;
    return n;
  }

  // msg: see encodeFrame in room/wire.js
  sendFrame(id, msg) { return this.peers.get(id)?.lanes.send(msg) ?? false; }
  // Keep a phone's radio awake while an answer is being written.
  nudge(id) { this.peers.get(id)?.lanes.nudge(); }

  // Tell the room what this device is now worth (memory freed, speed measured, battery).
  setMeta(meta) {
    this.meta = { ...meta, session: this.session };
    this._server({ t: "meta", meta: this.meta });
  }

  close() {
    this._server({ t: "leave" });
    this._closed = true;
    clearInterval(this._beat); clearTimeout(this._again);
    for (const p of this.peers.values()) { p.lanes.close(); for (const pc of p.pcs) try { pc.close(); } catch { /* already */ } }
    this.peers.clear();
    try { this.ws?.close(); } catch { /* already */ }
  }
}
