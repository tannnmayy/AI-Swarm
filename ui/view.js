// From what the room reports to what the page shows.
//
// room.state() speaks in the room's terms: a phase, a choice that may still be "auto",
// a door with people at it, loads and laps. The page needs a few things said another
// way (which model row is picked, what the banner should say, how far a recovery is),
// and it should keep working when a field is missing because another build is on the
// other end. All of that is decided here, once, and nowhere else.

import { count } from "./dom.js";

export function tidy(raw, { trouble = null } = {}) {
  const rows = raw.models || [], best = rows.find((m) => m.recommended);
  const auto = raw.modelChoice === "auto";
  const pick = auto ? best?.id : raw.modelChoice || raw.model?.id;
  const row = rows.find((m) => m.id === pick);
  // before the first start there is only a choice, and it may be the room's
  const model = raw.model || (row ? { id: row.id, label: row.label, params: row.params, layers: null, hidden: null, contextMax: row.contextMax, thinking: row.thinking } : null);

  const c = raw.context || {};
  const context = { used: 0, dropped: 0, choice: "auto", ...c, limit: c.limit || c.window || row?.ctx || 0, window: c.window || c.limit || row?.ctx || 0, options: (row?.options?.length ? row.options : c.options) || [] };

  const atDoor = (raw.knocking || []).map((k) => ({ id: k.id, name: k.name || "A device", kind: k.meta?.kind || "computer", gpu: k.meta?.gpu || null, canRun: true, role: "pending", range: null, load: null, away: null, pledgeBytes: k.meta?.pledge || 0 }));
  const devices = [...(raw.devices || []), ...atDoor.filter((k) => !raw.devices.some((d) => d.id === k.id))];
  const s = { ...raw, models: rows, model, pick, auto, context, devices, chat: raw.chat || [], settings: raw.settings || {}, stats: raw.stats || {}, strategy: raw.strategy || raw.plan?.strategy || "auto", weights: raw.weights || raw.delivery || null };
  s.owner = raw.owner || raw.host || null;
  s.recovery = raw.recovery || recovery(s);
  if (s.phase === "failed") s.problem = raw.problem || { title: "The room stopped", text: trouble || "It could not put itself back together with the devices that are left." };
  // The host went and took the conversation with it; what was said is still on screen.
  s.stranded = s.phase === "idle" && s.chat.length > 0 && !s.resume && !s.plan;
  return s;
}

function recovery(s) {
  if (s.phase !== "waiting" && s.phase !== "recovering") return null;
  const gone = s.devices.filter((d) => d.away), first = gone[0];
  const name = gone.length > 1 ? `${gone.slice(0, -1).map((d) => d.name).join(", ")} and ${gone.at(-1).name}` : first?.name || "A device";
  const until = Math.max(0, ...gone.map((d) => d.away.until || 0)) || null, base = { deviceId: gone.length === 1 ? first.id : null, name, until };
  if (s.phase === "waiting") return { ...base, stage: "waiting", pct: 0 };
  if (/catching/.test(s.reading?.kind || "")) return { ...base, stage: "replaying", pct: s.reading.total ? (100 * s.reading.done) / s.reading.total : 0, detail: `${count(s.reading.done)} of ${count(s.reading.total)} tokens` };
  const pct = overall(s);
  return { ...base, stage: s.devices.some((d) => d.range && d.load && d.load.stage !== "ready") ? "loading" : "planning", pct };
}

// How much of the model has arrived, weighted by size: a phone at 90% of 200 MB is
// further from done than a desktop at 10% of 4 GB makes the average look.
export function overall(s) {
  const parts = s.devices.filter((d) => d.range && d.load);
  const total = parts.reduce((a, d) => a + (d.load.totalBytes || 1), 0);
  return total ? parts.reduce((a, d) => a + ((d.load.stage === "ready" ? 100 : d.load.pct || 0) * (d.load.totalBytes || 1)) / total, 0) : 0;
}

// Which part of the page has the floor. `view` is what the reader asked for, if
// anything: "setup" to change the model, "chat" to go back to it, else null.
export function mainView(s, view) {
  if (s.phase === "lobby") return "lobby";
  if (s.phase === "loading") return "loading";
  if (view === "setup") return "setup";
  if (view === "chat") return "chat";
  return s.phase === "idle" && !s.stranded ? "setup" : "chat";
}
