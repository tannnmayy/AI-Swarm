// The signalling service's rules, without a server around them.
//
// Two servers run these: tools/signal.mjs on a laptop or a small VPS, and
// deploy/cloudflare-signal as a Durable Object. They differ in how sockets are kept, and
// a Durable Object may be put to sleep and lose everything but the sockets themselves
// between two messages. So nothing here remembers anything. Each member's facts live in
// a small record attached to its socket, and every function works from the list of
// records it is handed.
//
//   record: { id, name, meta, admitted, owner, proof, since, open, heirOf, heirUntil }
//
// What the service can see is unchanged and is the whole privacy claim: room codes,
// device names and WebRTC introductions. Never a prompt, an activation, a weight or an
// answer. The room's key is not among them either; it only sees a digest of it.

export const MAX_ROOM = 16;
// How long a room is kept for an owner whose page is reloading or whose network blinked.
const HEIR_MS = 10 * 60 * 1000;
const ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";     // no O/0/I/1: codes get read aloud
export const CODE_LENGTH = 6;

export function randomCode(random = Math.random) {
  let c = "";
  for (let i = 0; i < CODE_LENGTH; i++) c += ALPHABET[Math.floor(random() * ALPHABET.length)];
  return c;
}

const text = (v, n) => String(v ?? "").replace(/[\u0000-\u001f\u007f]/g, "").slice(0, n);
const view = (m) => ({ id: m.id, name: m.name, meta: m.meta });
const metaOf = (m) => { const v = m && typeof m === "object" && !Array.isArray(m) ? m : {}; return JSON.stringify(v).length <= 8192 ? v : {}; };

// Two laptops called "Windows PC" cannot be told apart in a list or in "Waiting for
// Windows PC", so the second becomes "Windows PC 2".
function distinct(name, members) {
  const taken = new Set(members.map((m) => m.name.toLowerCase()));
  if (!taken.has(name.toLowerCase())) return name;
  const base = name.replace(/ \d{1,2}$/, "").slice(0, 37);
  for (let n = 2; ; n++) if (!taken.has(`${base} ${n}`.toLowerCase())) return `${base} ${n}`;
}

export const ownerOf = (members) => members.find((m) => m.owner && m.admitted) || null;

// Someone opens a socket and says { t: "join", id?, name, meta, proof?, open? }.
// members: everyone else's records. Returns { me, out: [{ to, msg }], patch, drop: [ids] }.
// `to` is a member id, or "me" for the newcomer's own socket.
export function join(members, m, { now = Date.now(), makeId } = {}) {
  const out = [], drop = [], patch = {};
  let id = /^[a-z][a-z0-9]{6,23}$/i.test(m.id || "") ? m.id : makeId();
  const before = members.find((x) => x.id === id);
  if (before) {
    // The same tab coming back before its old socket was noticed gone. Only its own
    // proof can replace it; anyone else asking for a taken name gets a fresh one.
    if (before.admitted && before.proof && before.proof === m.proof) drop.push(id);
    else id = makeId();
  }
  const others = members.filter((x) => x.id !== id);
  const inside = others.filter((x) => x.admitted);
  if (inside.length >= MAX_ROOM) return { me: null, out: [{ to: "me", msg: { t: "error", why: "room full" } }], patch, drop: [] };

  const owner = ownerOf(others), first = !inside.length;
  const me = {
    id, name: distinct(text(m.name || "device", 40), others), meta: metaOf(m.meta), since: now,
    proof: m.proof ? text(m.proof, 80) : null,
    owner: first, open: first ? m.open === true : false,
    // In with the first, with the link, or when the owner left the door open.
    admitted: first || !!(owner && (owner.open || (owner.proof && owner.proof === m.proof))) || (!!before && drop.length > 0),
  };
  if (drop.length && before.owner) me.owner = true;
  // The owner's page reloaded and the room was lent to someone meanwhile: hand it back.
  if (owner && owner.heirOf === id && owner.proof === me.proof && now < owner.heirUntil) {
    me.owner = me.admitted = true; me.open = owner.open;
    patch[owner.id] = { owner: false, open: false, heirOf: null };
    owner.owner = false;
    for (const p of inside) out.push({ to: p.id, msg: { t: "owner", id } });
  }
  if (!me.admitted) {
    out.push({ to: "me", msg: { t: "lobby", id, room: m.room, owner: owner ? { id: owner.id, name: owner.name } : null } });
    if (owner) out.push({ to: owner.id, msg: { t: "knock", id, name: me.name, meta: me.meta } });
    return { me, out, patch, drop };
  }
  welcome(me, inside, out, m.room);
  // whoever owns the room learns who is still waiting outside
  if (me.owner) for (const w of others) if (!w.admitted) out.push({ to: "me", msg: { t: "knock", ...view(w) } });
  return { me, out, patch, drop };
}

// The newcomer hears who is here before anyone hears about the newcomer: it offers to
// everyone present and everyone present only ever answers, so two devices can never
// offer to each other at once.
function welcome(me, inside, out, room, self = "me") {
  const owner = me.owner ? me.id : ownerOf(inside)?.id ?? null;
  out.push({ to: self, msg: { t: "welcome", id: me.id, name: me.name, room, owner, peers: inside.map(view) } });
  for (const p of inside) out.push({ to: p.id, msg: { t: "peer-join", ...view(me) } });
}

// Any later message from member `id`. Returns { out, patch: { id: fields }, drop }.
export function message(members, id, m, room) {
  const me = members.find((x) => x.id === id), out = [], patch = {}, drop = [];
  const result = { out, patch, drop };
  if (!me) return result;
  if (m.t === "ping") { out.push({ to: "me", msg: { t: "pong", ts: m.ts } }); return result; }
  if (!me.admitted) {
    if (m.t === "leave") drop.push(id);
    return result;                                       // nothing else works from the lobby
  }
  const inside = members.filter((x) => x.admitted);
  switch (m.t) {
    // SDP and ICE, verbatim, to one named member
    case "signal":
      if (inside.some((x) => x.id === m.to && x.id !== id)) out.push({ to: m.to, msg: { t: "signal", from: id, data: m.data } });
      break;
    // what a device can contribute, revised
    case "meta": {
      const meta = metaOf(m.meta);
      patch[id] = { meta };
      for (const p of inside) if (p.id !== id) out.push({ to: p.id, msg: { t: "peer-meta", id, meta } });
      break;
    }
    // the owner answers a knock
    case "admit":
    case "deny": {
      const w = members.find((x) => x.id === m.id && !x.admitted);
      if (!me.owner || !w) break;
      if (m.t === "deny") { out.push({ to: w.id, msg: { t: "denied" } }); drop.push(w.id); break; }
      patch[w.id] = { admitted: true };
      welcome({ ...w, admitted: true }, inside, out, room, w.id);
      break;
    }
    case "door":                                         // let anyone with the code in, or stop
      if (me.owner) patch[id] = { open: m.open === true };
      break;
    case "remove":
      if (me.owner && m.id !== id && inside.some((x) => x.id === m.id)) { out.push({ to: m.id, msg: { t: "removed" } }); drop.push(m.id); }
      break;
    case "leave":
      drop.push(id);
      break;
  }
  return result;
}

// A socket closed. `members` no longer includes it.
export function left(members, gone, { now = Date.now() } = {}) {
  const out = [], patch = {};
  const inside = members.filter((x) => x.admitted);
  if (gone.admitted) for (const p of inside) out.push({ to: p.id, msg: { t: "peer-left", id: gone.id } });
  if (gone.owner && inside.length) {
    // The room goes to whoever has been in it longest, with the same key and door.
    const heir = inside.reduce((a, b) => (b.since < a.since ? b : a));
    patch[heir.id] = { owner: true, open: gone.open, proof: gone.proof || heir.proof, heirOf: gone.id, heirUntil: now + HEIR_MS };
    for (const p of inside) out.push({ to: p.id, msg: { t: "owner", id: heir.id } });
    for (const w of members) if (!w.admitted) out.push({ to: heir.id, msg: { t: "knock", ...view(w) } });
  }
  if (!gone.admitted && !gone.owner) { const o = ownerOf(members); if (o) out.push({ to: o.id, msg: { t: "knock-gone", id: gone.id } }); }
  return { out, patch };
}
