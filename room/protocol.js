// What devices in a room say to each other, and who is allowed to say it.
//
// Every device in a room has a direct line to every other one, so any of them could send
// any message. Most of those messages are requests. A few are orders: load these layers,
// forget the conversation, leave. Before this table existed an order was obeyed whoever
// it came from, which made the room code the only thing between a stranger and every
// laptop in the room.

// Two builds that disagree about the wire produce noise, not an error, so they must not
// share a chain. Raised whenever a frame or an order changes meaning.
export const PROTOCOL = 3;

// Who may send what:
//   anyone   any admitted member
//   owner    whoever opened the room
//   host     the device that runs the conversation
//   lead     the host, or the room's owner while there is no host yet
//   chain    a device that currently holds layers for this host
const RULES = {
  // requests
  ask: "anyone", stop: "anyone", regenerate: "anyone", edit: "anyone", "go-on": "anyone",
  clear: "owner",
  // orders
  deal: "lead", "become-host": "lead", "host-is": "lead", "stand-by": "lead", "please-leave": "lead",
  // answers from devices holding layers
  progress: "chain", ready: "chain", "cannot-load": "chain", "stage-failed": "chain",
  // the conversation as everyone sees it
  status: "lead", chat: "lead", turn: "host", token: "host", toast: "lead",
};

// me: { hostId, ownerId, isHost, chain: [ids] }. Unknown messages are refused as well: a
// newer build may send them, and ignoring what we do not understand is always safe.
export function mayReceive(type, from, me) {
  const rule = RULES[type];
  if (!rule) return false;
  if (rule === "anyone") return true;
  if (rule === "owner") return from === me.ownerId;
  if (rule === "host") return from === me.hostId;
  if (rule === "lead") return from === me.hostId || from === me.ownerId;
  if (rule === "chain") return me.isHost && me.chain.includes(from);
  return false;
}

// A device's identity in the room is chosen by the device and kept for the life of the
// tab, so one that reloads comes back as itself and can take its layers up again.
export function deviceId() {
  const make = () => "d" + Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => (b % 36).toString(36)).join("") + (Date.now() % 1296).toString(36);
  try {
    const key = "aiswarm-device";
    // A duplicated tab copies sessionStorage and would share the identity. The original
    // still holds the lock; the copy finds it taken and picks a new name.
    let id = sessionStorage.getItem(key);
    if (!id || sessionStorage.getItem(key + "-live") === "1") id = make();
    sessionStorage.setItem(key, id);
    sessionStorage.setItem(key + "-live", "1");
    addEventListener("pagehide", () => sessionStorage.setItem(key + "-live", "0"));
    return id;
  } catch { return make(); }                          // no storage: Node, private windows
}

// The room's key travels in the link, after the #, which browsers do not send to any
// server. Whoever has the link is let in; whoever only has the short code has to be let
// in by a person.
export const newKey = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");

// What the signalling server is told, so that it can compare without ever learning the key.
export async function keyProof(code, key) {
  if (!key) return null;
  const data = new TextEncoder().encode(`aiswarm-room:${code}:${key}`);
  if (!globalThis.crypto?.subtle) return "plain:" + key;        // plain http on a LAN has no subtle crypto
  const d = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}

// Everything between two devices is encrypted, but the encryption keys were introduced by
// the signalling server. A dishonest one could introduce itself to both sides and read
// along. So each side proves, over the finished connection, that it knows the room's key
// and which encryption keys it sees at both ends. Someone in the middle has different ones
// on each side and does not know the room's key, so the proofs do not match.
export const fingerprintOf = (sdp) => /^a=fingerprint:\s*(\S+)\s+(\S+)/im.exec(sdp || "")?.slice(1).join(" ").toLowerCase() || null;
export async function linkProof(key, { code, from, to, lane, mine, theirs }) {
  if (!key || !mine || !theirs || !globalThis.crypto?.subtle) return null;
  const bytes = (s) => new TextEncoder().encode(s);
  const k = await crypto.subtle.importKey("raw", bytes("aiswarm-link:" + key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const d = await crypto.subtle.sign("HMAC", k, bytes([code, from, to, lane, mine, theirs].join("|")));
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}
