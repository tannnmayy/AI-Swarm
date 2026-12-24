#!/usr/bin/env node
// Lend this computer's graphics card to a room, from a terminal instead of a browser tab.
//
//   node native/join.mjs <room link or code> [options]
//
// It joins as one more device: the room deals it layers, it computes them, and the
// people in the room see it in their list. Everything about the room itself is
// room/room.js, the same code a page runs; this file reads the command line, picks the
// chip and draws the status.

import os from "node:os";
import path from "node:path";
import { expertFileReader } from "./experts.mjs";
import { installNative, keepComputerAwake, localModelFile, own, REPO } from "./env.mjs";

const HELP = `
  Lend this computer's graphics card to an AI Swarm room.

    node native/join.mjs <room link or code> [options]

  --name <text>      this device's name in the room (default: ${os.hostname()})
  --gpu <which>      nvidia, amd, intel, part of a chip's name, or its number from --list-gpus
  --memory <GB>      graphics memory to lend (default: what is free, less a margin)
  --ram <GB>         computer memory the largest model may use too (default: half of what is free)
  --host-url <url>   the site the room is on, needed when only a code is given
  --insecure         accept that site's own certificate (a room served from a computer on your network)
  --models <folder>  look here for model files before downloading; can be given more than once
  --chat             type questions here too; answers appear in this window
  --plain            print a line per change instead of a live status
  --list-gpus        show the graphics chips and how much memory each could lend
`;

// ---------------------------------------------------------------- command line

function parseArgs(argv) {
  const o = { models: [], _: [] }, flags = new Set(["insecure", "chat", "plain", "list-gpus", "help", "new"]);
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith("--")) { o._.push(a); continue; }
    const [k, inline] = a.slice(2).split(/=(.*)/s);
    if (flags.has(k)) { o[k] = true; continue; }
    const v = inline ?? argv[++i];
    if (v == null) throw new Error(`--${k} needs a value`);
    if (k === "models") o.models.push(path.resolve(v)); else o[k] = v;
  }
  return o;
}

// A link carries everything: the site, the room and the key that lets a device in
// without asking. A bare code needs --host-url to say where the room is.
export function parseRoom(text, hostUrl = null) {
  const t = String(text || "").trim();
  if (/^https?:\/\//i.test(t)) {
    const u = new URL(t), h = new URLSearchParams(u.hash.slice(1));
    const code = h.get("room") || h.get("code") || u.searchParams.get("room") || (/^#?[A-Z0-9]{4,8}$/i.test(u.hash.slice(1)) ? u.hash.slice(1) : "");
    if (!code) throw new Error("that link has no room code in it");
    const signalUrl = h.get("signal") || null, key = h.get("k") || h.get("key") || null;
    u.hash = "";
    return { page: u.href, code: code.toUpperCase(), key, signalUrl };
  }
  const [, code, key = null] = /^([A-Za-z0-9]{4,8})(?:[.#:](\S+))?$/.exec(t.replace(/[\s-]/g, "")) || [];
  if (!code) throw new Error(`"${t}" is not a room link or a room code`);
  if (!hostUrl) throw new Error("only a code was given: add --host-url https://<the site the room is on>, or paste the whole link");
  return { page: new URL(hostUrl).href, code: code.toUpperCase(), key, signalUrl: null };
}

// ---------------------------------------------------------------- status

const GB = 2 ** 30, num = (x, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : "–");
const gb = (b) => `${num(b / GB, b < 10 * GB ? 1 : 0)} GB`;
const tty = process.stdout.isTTY;
const dim = (s) => (tty ? `\x1b[2m${s}\x1b[22m` : s), bold = (s) => (tty ? `\x1b[1m${s}\x1b[22m` : s);

const PHASES = {
  joining: "connecting", lobby: "waiting to be let in", idle: "in the room, waiting for a start",
  loading: "loading", ready: "ready", answering: "answering", recovering: "a device left: moving its layers",
  waiting: "waiting for a device to come back", failed: "stopped", offline: "not connected",
};

function lines(room, env, pledge) {
  const s = room.state?.() || {}, me = (s.devices || []).find((d) => d.self) || {}, others = (s.devices || []).filter((d) => !d.self);
  const out = [];
  out.push(`${bold("AI Swarm")}  room ${bold(s.code || room.code || "")}  ${dim("·")} ${PHASES[s.phase] || s.phase || "connected"} ${dim("·")} ${others.length + 1} device${others.length ? "s" : ""}`);
  if (s.phase === "lobby") out.push(`               ${s.lobbyOwner?.name || "The person who opened this room"} has to let this device in. A room link lets it in by itself.`);
  out.push(`  this device  ${env.gpu.name} ${dim("·")} lending ${gb(me.pledgeBytes ?? pledge)}`);
  if (me.canRun === false && me.why) out.push(`               ${me.why}`);
  if (s.model) {
    const r = me.range, load = me.load && me.load.stage !== "ready" ? me.load : null;
    const role = me.role === "host" ? "runs the conversation" : me.role === "standby" ? "ready to help, not needed for this model" : "";
    out.push(`  model        ${s.model.label || s.model.id}${r ? ` ${dim("·")} layers ${r[0] + 1} to ${r[1]} of ${s.model.layers}` : ""}${role ? ` ${dim("·")} ${role}` : ""}`);
    if (load) {
      const where = load.stage === "gpu" ? "onto the graphics card" : load.cached ? "from this disk" : "downloading";
      out.push(`  loading      ${String(Math.round(load.pct || 0)).padStart(3)}%  ${load.totalBytes ? `${gb(load.bytes || 0)} of ${gb(load.totalBytes)}, ` : ""}${where}`);
    }
    if (s.context?.limit) out.push(`  conversation ${Math.round(s.context.used || 0).toLocaleString("en")} of ${s.context.limit.toLocaleString("en")} tokens`);
  }
  if (others.length) out.push(`  links        ${others.map((d) => `${d.name}${d.link?.rttMs != null ? ` ${Math.round(d.link.rttMs)} ms` : " connecting"}`).join(dim("  ·  "))}`);
  const t = s.stats || {};
  if (t.tps) out.push(`  speed        ${num(t.tps)} tokens a second${t.lapMs ? ` ${dim("·")} one trip round the room ${num(t.lapMs, 0)} ms` : ""}`);
  return out;
}

// Redraws its own block and nothing else, so what was printed before stays in the
// scrollback and a question being typed below is not eaten.
function makeScreen({ plain }) {
  let drawn = 0, last = "";
  const strip = (s) => s.replace(/\x1b\[\d+m/g, "");
  return {
    draw(ls) {
      const text = ls.join("\n");
      if (text === last) return;
      if (plain || !tty) {
        // One line per real change; a moving percentage is not one.
        const key = strip(ls.filter((l) => !/ {2}loading|conversation|speed|links/.test(l)).join(" | "));
        if (key !== this._key) { this._key = key; console.log(`${new Date().toTimeString().slice(0, 8)}  ${key.replace(/\s{2,}/g, " ")}`); }
      } else {
        const w = process.stdout.columns || 100;
        const fit = ls.map((l) => (strip(l).length > w - 1 ? strip(l).slice(0, w - 2) + "…" : l));
        process.stdout.write((drawn ? `\x1b[${drawn}A` : "") + fit.map((l) => `\x1b[2K${l}\n`).join("") + (drawn > fit.length ? "\x1b[J" : ""));
        drawn = fit.length;
      }
      last = text;
    },
    // Text that should stay: printed above the block, which is then drawn again under it.
    note(text) {
      if (!plain && tty && drawn) { process.stdout.write(`\x1b[${drawn}A\x1b[J`); drawn = 0; last = ""; }
      console.log(text);
    },
    forget() { drawn = 0; last = ""; },
  };
}

// ---------------------------------------------------------------- main

async function main() {
  const o = parseArgs(process.argv.slice(2));
  if (o.help || (!o._.length && !o["list-gpus"])) { console.log(HELP); return o.help ? 0 : 2; }

  if (o["list-gpus"]) {
    const env = await installNative({});
    const { gpuMemory, defaultPledge } = await import("./hardware.mjs");
    for (const g of env.gpu.all) {
      const m = await gpuMemory(g.name);
      console.log(`  ${g.index}  ${g.name}  ${dim("·")} could lend ${gb(defaultPledge(m))} of ${gb(m.totalBytes)}${m.integrated ? ", shared with the computer" : ""}${g.name === env.gpu.name ? `  ${dim("(used by default)")}` : ""}`);
    }
    return 0;
  }

  const where = parseRoom(o._[0], o["host-url"]);
  const local = /^(localhost|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(new URL(where.page).hostname);
  const env = await installNative({
    gpu: o.gpu, page: where.page, signalUrl: o.signal || where.signalUrl, insecure: !!o.insecure,
    models: [path.join(REPO, "models"), ...o.models],
  });
  const pledge = o.memory ? Math.round(+o.memory * GB) : env.gpu.pledgeBytes;
  if (!(pledge > 0)) throw new Error("--memory takes a number of gigabytes, for example --memory 5");

  const { Room } = await import(own("room/room.js"));
  const { detectCaps } = await import(own("engine/device.mjs"));
  // The one model too large for most cards keeps its experts elsewhere: in this computer's
  // memory next to a card with memory of its own, and on disk when the file is here.
  const folders = [path.join(REPO, "models"), ...o.models], bigFile = (d) => (d?.sources?.mirror?.model && d.provenance ? localModelFile(folders, d.sources.mirror.model, new Map([[path.basename(d.sources.mirror.model), d.provenance.bytes]])) : null);
  const { MODELS } = await import(own("models/registry.mjs")), big = Object.values(MODELS).find((m) => m.id === "qwen3.6-35b");
  const spare = env.gpu.caps.memoryBytes ? { ram: o.ram ? +o.ram * GB : Math.max(0, os.freemem() * 0.5), disk: !!bigFile(big) } : null;
  const name = String(o.name || os.hostname()).slice(0, 40);
  const room = new Room({
    code: where.code, name, key: where.key, kind: "terminal",
    io: { detectCaps: async () => ({ ...await detectCaps(), ...env.gpu.caps }), spare: () => spare, expertReader: (d) => { const f = bigFile(d); return f ? expertFileReader(f) : null; } },
  });
  const screen = makeScreen({ plain: !!o.plain });
  let timer = null, letSleep = null;
  const draw = () => screen.draw(lines(room, env, pledge));
  room.on("change", (s) => {
    timer ||= setTimeout(() => { timer = null; draw(); }, 250);
    // Only while it holds layers: a computer waiting in a room may go to sleep as usual.
    const holds = !!s?.devices?.find((d) => d.self)?.range;
    if (holds && !letSleep) letSleep = keepComputerAwake();
    else if (!holds && letSleep) { letSleep(); letSleep = null; }
  });
  room.on("toast", (t) => screen.note(`  ${t.text}`));
  room.on("error", (e) => screen.note(`  ${typeof e === "string" ? e : e?.message || e}`));

  let leaving = false;
  const leave = async (code = 0) => {
    if (leaving) process.exit(code);
    leaving = true;
    clearInterval(every);
    screen.note("  Leaving the room.");
    // The others hear about it from us, now, rather than from a connection timing out.
    try { room.leave(); } catch { /* going anyway */ }
    letSleep?.();
    setTimeout(() => process.exit(code), 150);
  };
  const every = setInterval(draw, 1000);
  for (const s of ["SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"]) { try { process.on(s, () => leave(0)); } catch { /* not on this platform */ } }

  try {
    await room.join({ pledgeBytes: pledge });
  } catch (e) {
    const why = String(e?.message || e);
    if (/self.signed|certificate|unreachable/i.test(why) && local && !o.insecure) {
      throw new Error(`${why}\n  This site uses its own certificate, which is normal for a room served from a computer on your network.\n  If that is your computer, run this again with --insecure.`);
    }
    throw e;
  }
  draw();

  if (o.chat) {
    const readline = await import("node:readline");
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout, prompt: "› " });
    let open = false;
    room.on("token", (t) => { if (t.kind === "thinking") return; if (!open) { screen.forget(); process.stdout.write("\n"); open = true; } process.stdout.write(t.text); });
    room.on("change", (s) => { if (open && s?.phase !== "answering") { open = false; process.stdout.write("\n\n"); rl.prompt(); } });
    rl.on("line", (l) => { if (l.trim()) room.ask(l.trim()); });
    rl.on("SIGINT", () => leave(0));
    clearInterval(every);
    screen.forget();
    rl.prompt();
  } else if (tty) console.log(dim("  Ctrl+C to leave"));
  return null;                                       // stay until told to leave
}

// Only when run, not when a test imports parseRoom.
if (process.argv[1] && import.meta.url === (await import("node:url")).pathToFileURL(process.argv[1]).href) {
  main().then((code) => { if (code != null) process.exit(code); }, (e) => {
    console.error(`\n  ${e?.message || e}\n`);
    process.exit(1);
  });
}
