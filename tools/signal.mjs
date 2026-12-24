// Signaling: brokers introductions between browsers, nothing else.
//
// This server sees room codes, device names and WebRTC SDP/ICE. It never sees a
// prompt, an activation, a weight or an answer -- those go peer-to-peer over the
// data channels the SDP sets up. That property is the whole privacy claim, so it
// is enforced here by simply having no message type that could carry them.
//
// The rules themselves -- who is let in, who owns a room, what is passed on -- are in
// tools/signal-core.mjs, shared with the Cloudflare Worker. This file is only sockets.
//
// Attached to the same HTTPS listener as the static files (see tools/serve.mjs) so
// a page on https:// talks to wss:// on its own origin: one port, no mixed content.

import { WebSocketServer } from "ws";
import * as core from "./signal-core.mjs";

const rooms = new Map(); // code -> Map<id, { ws, rec }>

let seq = 0;
const newId = () => `p${(++seq).toString(36)}${Math.random().toString(36).slice(2, 9).padEnd(7, "0")}`;

export function newRoomCode() {
  const c = core.randomCode();
  return rooms.has(c) ? newRoomCode() : c;
}

function send(ws, msg) {
  if (ws?.readyState === 1) ws.send(JSON.stringify(msg));
}

// What the standalone service reports on /healthz. Counts only -- no room codes, no
// peer names. A health endpoint that listed live rooms would hand out join codes to
// anyone who curled it, which is the one thing this server must never do.
export function signalStats() {
  let peers = 0;
  for (const room of rooms.values()) peers += room.size;
  return { rooms: rooms.size, peers };
}

// `allowOrigins`: if non-empty, only pages from these origins may open a socket.
// It has to be enforced here, in ws's own verifyClient hook, rather than in a
// server.on("upgrade") listener added afterwards -- ws registers its upgrade
// listener when the WebSocketServer is constructed, so a later listener runs
// second, by which point the handshake has already completed and writing a 403
// into the socket does nothing. Not authentication (the room's own rules decide who
// gets in); it just stops another site using this as free infrastructure.
export function attachSignaling(server, { log = true, allowOrigins = [] } = {}) {
  const wss = new WebSocketServer({
    server,
    path: "/signal",
    maxPayload: 256 * 1024,
    verifyClient: allowOrigins.length
      ? ({ origin }) => {
          const ok = allowOrigins.includes(origin || "");
          if (!ok && log) console.log(`  ! refused a socket from origin ${origin || "(none)"}`);
          return ok;
        }
      : undefined,
  });

  const records = (room, except = null) => [...room.values()].filter((p) => p !== except).map((p) => p.rec);
  function apply(room, self, { out = [], patch = {}, drop = [] }) {
    for (const [id, p] of Object.entries(patch)) { const m = room.get(id); if (m) Object.assign(m.rec, p); }
    for (const { to, msg } of out) send(to === "me" ? self?.ws : room.get(to)?.ws, msg);
    for (const id of drop) { const m = room.get(id); if (m) leave(m, "dropped"); }
  }
  function leave(member, how) {
    const { code, rec } = member, room = rooms.get(code);
    if (!room || room.get(rec.id) !== member) return;     // already replaced by its own reload
    room.delete(rec.id);
    apply(room, null, core.left(records(room), rec));
    if (log) console.log(`  - ${rec.name} left ${code} (${room.size} left)`);
    if (!room.size) rooms.delete(code);
    if (how === "dropped") member.ws.close(4000, "left");
  }

  wss.on("connection", (ws) => {
    let member = null;
    ws.isAlive = true;
    ws.on("pong", () => { ws.isAlive = true; });
    ws.on("message", (raw) => {
      let m;
      try { m = JSON.parse(raw); } catch { return; }
      if (!m || typeof m !== "object") return;
      if (m.t === "join") {
        if (member) return;                              // one join per socket
        const code = String(m.room || "").toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 8);
        if (!code) return send(ws, { t: "error", why: "no room code" });
        if (!rooms.has(code)) rooms.set(code, new Map());
        const room = rooms.get(code);
        const r = core.join(records(room), { ...m, room: code }, { makeId: newId });
        if (!r.me) { for (const { msg } of r.out) send(ws, msg); return; }
        // a reload replaces its own old socket without the room seeing it leave
        for (const id of r.drop) { const old = room.get(id); room.delete(id); old?.ws.close(4001, "replaced"); }
        member = { ws, code, rec: r.me };
        room.set(r.me.id, member);
        apply(room, member, { out: r.out, patch: r.patch });
        if (log) console.log(`  + ${r.me.name} -> ${code}${r.me.admitted ? "" : " (waiting to be let in)"} (${room.size} in room)`);
        return;
      }
      const room = member && rooms.get(member.code);
      if (!room || room.get(member.rec.id) !== member) return;
      apply(room, member, core.message(records(room), member.rec.id, m, member.code));
    });
    ws.on("close", () => { if (member) leave(member, "closed"); });
    ws.on("error", () => {});
  });

  // drop sockets that stopped answering: a closed laptop lid does not send a FIN
  const beat = setInterval(() => {
    for (const ws of wss.clients) {
      if (!ws.isAlive) { ws.terminate(); continue; }
      ws.isAlive = false;
      ws.ping();
    }
  }, 15000);
  wss.on("close", () => clearInterval(beat));

  return wss;
}
