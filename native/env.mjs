// The parts of a browser the room needs, supplied in Node.
//
// room/room.js, the engines and the loader are written for a page and are used here
// unchanged. What they take from the page is short: a graphics device, peer
// connections, a socket, fetch, a cache for weights, worker threads and a few small
// objects. installNative() provides those and nothing else, once, before any of our
// modules is imported:
//
//   graphics   Dawn, the WebGPU implementation inside Chrome, from the npm `webgpu`
//              package. Unlike a browser it lets us name the chip.
//   peers      libdatachannel, from `node-datachannel`. The same protocol as a
//              browser's, so a terminal and a phone's page connect to each other.
//   weights    a folder of files behind the Cache API's calls, and model files that
//              are already on this disk read in place, never copied.
//
// The graphics work and the connections share one event loop, like a page.

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { setFlagsFromString } from "node:v8";
import { Worker as NodeWorker } from "node:worker_threads";
import { listGpus, matchGpu, gpuMemory, defaultPledge } from "./hardware.mjs";

export const REPO = fileURLToPath(new URL("..", import.meta.url));
export const stateHome = () => process.env.AI_SWARM_HOME || path.join(os.homedir(), ".ai-swarm");

const define = (name, value) => Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });

// ---------------------------------------------------------------- weights on disk

// What a cache answers: enough of a Response for the loader, and the bytes only when
// they are asked for, because half the questions are just "do you have it?".
const stored = (read, bytes, status = 200, headers = {}) => ({
  ok: true, status, headers: new Headers({ "content-length": String(bytes), ...headers }),
  arrayBuffer: async () => { const b = await read(); return b.byteOffset === 0 && b.byteLength === b.buffer.byteLength ? b.buffer : b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); },
});

// The Cache API, as much of it as we use, over plain files: one file per entry plus a
// small sidecar with its address and headers. An entry is written under a temporary
// name and renamed, so a process that is killed mid-write leaves nothing that a later
// run could mistake for a complete piece.
class DiskCache {
  // whole(url): where an entry already exists inside a complete file on this disk, as
  // { file, from, to }. Such an entry is read from there and never written again.
  constructor(dir, whole) { this.dir = dir; this.whole = whole; }
  _paths(req) {
    const url = typeof req === "string" ? req : req.url;
    const h = createHash("sha256").update(url).digest("hex").slice(0, 40);
    return { url, body: path.join(this.dir, h + ".bin"), head: path.join(this.dir, h + ".json") };
  }
  async match(req) {
    const p = this._paths(req), w = this.whole(p.url);
    if (w) return stored(async () => { const b = Buffer.allocUnsafeSlow(w.to - w.from), h = await fsp.open(w.file, "r"); try { for (let at = 0; at < b.length;) { const { bytesRead: n } = await h.read(b, at, b.length - at, w.from + at); if (!n) break; at += n; } } finally { await h.close(); } return b; }, w.to - w.from);
    let head, size;
    try { head = JSON.parse(await fsp.readFile(p.head, "utf8")); size = (await fsp.stat(p.body)).size; } catch { return undefined; }
    if (head.url !== p.url || head.bytes !== size) return undefined;
    return stored(() => fsp.readFile(p.body), size, head.status, head.headers);
  }
  async put(req, res) {
    const p = this._paths(req);
    if (this.whole(p.url)) return;
    const body = Buffer.from(await res.arrayBuffer());
    await fsp.mkdir(this.dir, { recursive: true });
    const tmp = `${p.body}.${process.pid}.${Math.random().toString(36).slice(2, 8)}.tmp`;
    try {
      await fsp.writeFile(tmp, body);
      await fsp.rename(tmp, p.body);
      await fsp.writeFile(p.head, JSON.stringify({ url: p.url, bytes: body.length, status: res.status || 200, headers: Object.fromEntries(res.headers) }));
    } catch (e) { await fsp.rm(tmp, { force: true }); throw e; }
  }
  async delete(req) {
    const p = this._paths(req), had = fs.existsSync(p.head);
    await Promise.all([fsp.rm(p.head, { force: true }), fsp.rm(p.body, { force: true })]);
    return had;
  }
  async keys() {
    const out = [];
    for (const f of await fsp.readdir(this.dir).catch(() => [])) {
      if (!f.endsWith(".json")) continue;
      try { out.push({ url: JSON.parse(await fsp.readFile(path.join(this.dir, f), "utf8")).url }); } catch { /* half-written */ }
    }
    return out;
  }
}
function diskCaches(root, whole) {
  const dirOf = (name) => path.join(root, String(name).replace(/[^\w.-]+/g, "_"));
  return {
    open: async (name) => new DiskCache(dirOf(name), whole),
    has: async (name) => fs.existsSync(dirOf(name)),
    keys: async () => (await fsp.readdir(root).catch(() => [])),
    delete: async (name) => { const d = dirOf(name), had = fs.existsSync(d); await fsp.rm(d, { recursive: true, force: true }); return had; },
  };
}

// ---------------------------------------------------------------- fetch

const TYPES = { ".json": "application/json", ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript" };

// A file on this disk, answered the way a server would, byte ranges included.
async function fileResponse(file, headers) {
  const size = (await fsp.stat(file)).size;
  const type = { "content-type": TYPES[path.extname(file)] || "application/octet-stream", "accept-ranges": "bytes" };
  const m = /^bytes=(\d+)-(\d*)$/.exec(headers.get("range") || "");
  if (m && +m[1] >= size) return new Response(null, { status: 416, headers: { "content-range": `bytes */${size}` } });
  const from = m ? +m[1] : 0, to = m ? Math.min(m[2] ? +m[2] : size - 1, size - 1) : size - 1;
  const init = m ? { status: 206, headers: { ...type, "content-range": `bytes ${from}-${to}/${size}`, "content-length": String(to - from + 1) } }
    : { status: 200, headers: { ...type, "content-length": String(size) } };
  if (!size) return new Response(null, init);
  const { Readable } = await import("node:stream");
  return new Response(Readable.toWeb(fs.createReadStream(file, { start: from, end: to, highWaterMark: 4 << 20 })), init);
}

// Finds a requested model file on this disk: in the folder a page would ask for, or by
// name anywhere one level down in the folders given (a project's models/ folder, or
// wherever someone keeps their GGUF files). A GGUF is only taken when its size is the one
// the registry records for that file: another quantisation under the same name would
// load without an error and speak nonsense.
export function localModelFile(roots, urlPath, sizes = new Map()) {
  const parts = decodeURIComponent(urlPath).split("/").filter(Boolean), name = parts.at(-1) || "", id = parts.at(-2) || "";
  const isFile = (f) => { try { const st = fs.statSync(f); return st.isFile() ? st.size : -1; } catch { return -1; } };
  for (const root of roots) {
    const asked = path.join(root, id, name), rel = path.relative(root, asked);
    const inside = !rel.startsWith("..") && !path.isAbsolute(rel);         // never outside the folder that was named
    if (!/\.gguf$/i.test(name)) { if (inside && isFile(asked) >= 0) return asked; continue; }
    const names = [name, name.replace(/^[A-Za-z0-9]+_(?=[A-Z])/, "")];      // some publishers put the maker's name in front
    const want = names.map((n) => sizes.get(n)).find((n) => n > 0) || 0;
    const dirs = [root, ...(inside ? [path.join(root, id)] : []), ...(() => { try { return fs.readdirSync(root, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => path.join(root, d.name)); } catch { return []; } })()];
    for (const d of dirs) for (const n of names) {
      const size = isFile(path.join(d, n));
      if (size > 0 && (!want || size === want)) return path.join(d, n);
    }
  }
  return null;
}

// file name -> exact size, for every published file the project knows.
async function knownSizes() {
  const out = new Map();
  try {
    const { MODELS } = await import(pathToFileURL(path.join(REPO, "models", "registry.mjs")).href);
    for (const m of Object.values(MODELS)) {
      const p = m.provenance; if (!p?.file || !p.bytes) continue;
      out.set(path.posix.basename(p.file), p.bytes);
      for (const src of Object.values(m.sources || {})) if (src?.model) out.set(path.posix.basename(src.model), p.bytes);
    }
  } catch { /* a registry this build cannot read: names alone decide */ }
  return out;
}

function makeFetch({ origin, models, sizes }) {
  const real = globalThis.fetch;
  return async (input, init = {}) => {
    const req = typeof input === "string" || input instanceof URL ? null : input;
    const headers = new Headers(init.headers || req?.headers || {});
    let url;
    try { url = new URL(req ? req.url : String(input), origin || undefined); }
    catch { return new Response(null, { status: 404, statusText: "no site to ask" }); }
    if (url.protocol === "file:") {
      try { return await fileResponse(fileURLToPath(url), headers); } catch { return new Response(null, { status: 404 }); }
    }
    // Weights already on this disk are read where they are, whichever address was asked.
    if (/\.(gguf|json|bin|safetensors)$/i.test(url.pathname) && (url.origin === origin ? /\/models\//.test(url.pathname) : /huggingface\.co$/.test(url.hostname))) {
      const f = localModelFile(models, url.pathname, sizes);
      if (f) return fileResponse(f, headers);
    }
    return real(req || url, { ...init, headers });
  };
}

// ---------------------------------------------------------------- workers

// A page's Worker over a Node thread. The bootstrap gives the thread the names a
// worker script expects, then loads the script itself.
const BOOT = `
import { parentPort, workerData } from "node:worker_threads";
const listeners = new Set();
globalThis.self = globalThis;
globalThis.WorkerGlobalScope = class { static [Symbol.hasInstance](x) { return x === globalThis; } };
globalThis.postMessage = (m, t) => parentPort.postMessage(m, Array.isArray(t) ? t : t?.transfer);
globalThis.addEventListener = (type, fn) => { if (type === "message") listeners.add(fn); };
globalThis.close = () => process.exit(0);
const queue = [];
let ready = false;
const deliver = (data) => { const ev = { data }; globalThis.onmessage?.(ev); for (const fn of listeners) fn(ev); };
parentPort.on("message", (d) => (ready ? deliver(d) : queue.push(d)));
await import(workerData.url);
ready = true;
for (const d of queue.splice(0)) deliver(d);
`;
class PageWorker {
  constructor(url) {
    this.onmessage = null; this.onerror = null; this._on = { message: new Set(), error: new Set() };
    this._w = new NodeWorker(new URL("data:text/javascript," + encodeURIComponent(BOOT)), { workerData: { url: String(url) } });
    this._w.unref();
    const emit = (type, ev) => { this["on" + type]?.(ev); for (const fn of this._on[type]) fn(ev); };
    this._w.on("message", (data) => emit("message", { data }));
    this._w.on("error", (error) => emit("error", { error, message: String(error?.message || error) }));
  }
  postMessage(m, t) { this._w.postMessage(m, Array.isArray(t) ? t : t?.transfer); }
  addEventListener(type, fn) { this._on[type]?.add(fn); }
  removeEventListener(type, fn) { this._on[type]?.delete(fn); }
  terminate() { this._w.terminate(); }
}

// ---------------------------------------------------------------- small page objects

function fileStorage(file) {
  let data = {};
  try { data = JSON.parse(fs.readFileSync(file, "utf8")); } catch { /* first run */ }
  const save = () => { try { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, JSON.stringify(data)); } catch { /* read-only home */ } };
  return {
    getItem: (k) => (k in data ? data[k] : null),
    setItem: (k, v) => { data[k] = String(v); save(); },
    removeItem: (k) => { delete data[k]; save(); },
    clear: () => { data = {}; save(); },
    key: (i) => Object.keys(data)[i] ?? null,
    get length() { return Object.keys(data).length; },
  };
}
const memoryStorage = () => { const m = new Map(); return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k), clear: () => m.clear(), key: (i) => [...m.keys()][i] ?? null, get length() { return m.size; } }; };

// ---------------------------------------------------------------- graphics

// Dawn's flags. On Windows its shader compiler spends most of a kernel's build time on
// an optimisation pass that the driver repeats anyway; skipping it halved the time to
// load a model on this project's test laptop and gave the same numbers.
function dawnFlags(adapterName, extra) {
  const flags = [...(adapterName ? [`adapter=${adapterName}`] : [])];
  const features = [...(process.platform === "win32" ? ["d3d_skip_shader_optimizations"] : []), ...extra];
  if (features.length) flags.push(`enable-dawn-features=${features.join(",")}`);
  return flags;
}

// A laptop that lends its card has to stay up while it does. Nothing is changed in its
// settings: the request belongs to a small helper process and ends with it.
export function keepComputerAwake() {
  const cmd = { win32: ["powershell", ["-NoProfile", "-NonInteractive", "-Command",
    "$k = Add-Type -PassThru -Name P -Namespace AiSwarm -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void]$k::SetThreadExecutionState(2147483649); [void][Console]::In.ReadLine()"]],
    darwin: ["caffeinate", ["-i", "-w", String(process.pid)]],
    linux: ["systemd-inhibit", ["--what=idle:sleep", "--who=AI Swarm", "--why=holding part of a model", "cat"]] }[process.platform];
  if (!cmd) return () => {};
  try {
    // It waits for a line that never comes, so it ends when this process does, however
    // that happens.
    const p = spawn(cmd[0], cmd[1], { stdio: ["pipe", "ignore", "ignore"], windowsHide: true });
    p.on("error", () => {});
    p.unref(); p.stdin.unref?.();
    return () => { try { p.stdin.end(); p.kill(); } catch { /* already gone */ } };
  } catch { return () => {}; }
}

let installed = null;

// opts:
//   gpu        "nvidia", "amd", "intel", part of a chip's name, or its number; default the strongest
//   page       the page the room was opened from (https://192.168.1.5:8443/room.html), for signalling and files
//   signalUrl  the signalling address, when it is not the one that site uses
//   models     folders that may already hold model files
//   insecure   accept the self-signed certificate of `origin`, and only of it
//   cacheDir   where downloaded weights are kept
// -> { gpu: { name, memory, pledgeBytes, all, caps }, cacheDir }
export function installNative(opts = {}) {
  return installed ||= install(opts);
}

async function install({ gpu: want = null, page = null, signalUrl = null, models = [], insecure = false, cacheDir = null, dawnFeatures = [] } = {}) {
  // On Windows this process dies with an access violation when V8's mid-tier compiler
  // optimises a busy function while a graphics device exists. Without that tier, hot
  // functions go straight to the top one. Must be set before the device is made.
  if (process.platform === "win32") setFlagsFromString("--no-maglev");

  const { create, globals } = await import("webgpu");
  Object.assign(globalThis, globals);
  const all = await listGpus(create);
  let chosen = matchGpu(all, want);
  if (want && want !== "auto" && !chosen) {
    throw new Error(`no graphics chip matches "${want}". This computer has: ${all.map((g) => `${g.index} ${g.name}`).join(", ") || "none that WebGPU can use"}`);
  }
  const dawn = create(dawnFlags(chosen?.name, dawnFeatures));
  // Without a preference Dawn may hand out the chip built into the processor.
  const ask = dawn.requestAdapter.bind(dawn);
  Object.defineProperty(dawn, "requestAdapter", { value: (o = {}) => ask({ powerPreference: "high-performance", ...o }), configurable: true });
  if (globalThis.navigator) Object.defineProperty(globalThis.navigator, "gpu", { value: dawn, configurable: true });
  else define("navigator", { gpu: dawn, userAgent: "ai-swarm-native", hardwareConcurrency: os.availableParallelism?.() || os.cpus().length });

  const adapter = await dawn.requestAdapter();
  if (!adapter) throw new Error("this computer has no graphics chip that WebGPU can use");
  // The runtime reports a masked model name; the list has the real one.
  if (!chosen) {
    const v = String(adapter.info?.vendor || "").toLowerCase(), dev = String(adapter.info?.device || "").replace(/-/g, " ").toLowerCase();
    chosen = all.find((g) => dev && g.name.toLowerCase().replace(/[()]/g, "").split(/\s+/).every((w) => dev.includes(w.replace(/[^a-z0-9]/g, "")))) || matchGpu(all, v) || all[0] || { name: adapter.info?.description || "graphics chip" };
  }
  const memory = await gpuMemory(chosen.name);
  // Everything that shows or logs this chip reads adapter.info, where Dawn puts the driver
  // version in the description. Its real name goes there instead.
  Object.defineProperty(dawn, "requestAdapter", { configurable: true, value: async (o = {}) => {
    const a = await ask({ powerPreference: "high-performance", ...o });
    if (a) {
      const i = a.info || {}, info = { description: chosen.name };
      for (const k of ["vendor", "architecture", "device", "subgroupMinSize", "subgroupMaxSize", "isFallbackAdapter"]) info[k] = i[k];
      try { Object.defineProperty(a, "info", { value: info, configurable: true }); } catch { /* a sealed adapter keeps its own */ }
    }
    return a;
  } });

  const site = page ? new URL(page) : null, sizes = await knownSizes();
  define("fetch", makeFetch({ origin: site?.origin || null, models, sizes }));
  if (insecure && site?.protocol === "https:") {
    // Node's fetch has no switch for one site's certificate, only for every site's. The
    // room's own address goes through the https module, which has; the rest is untouched.
    const https = await import("node:https"), strict = globalThis.fetch;
    define("fetch", async (input, init = {}) => {
      let url; try { url = new URL(typeof input === "string" || input instanceof URL ? String(input) : input.url, site); } catch { return strict(input, init); }
      if (url.origin !== site.origin || localModelFile(models, url.pathname, sizes)) return strict(input, init);
      return insecureGet(https, url, init);
    });
  }

  const rtc = await import("node-datachannel/polyfill");
  for (const k of ["RTCPeerConnection", "RTCSessionDescription", "RTCIceCandidate", "RTCDataChannel"]) if (rtc[k]) define(k, rtc[k]);

  const { WebSocket: WS } = await import("ws");
  define("WebSocket", class extends WS {
    constructor(url, protocols) {
      const mine = insecure && site && new URL(url).host === site.host;
      super(url, protocols, { ...(mine ? { rejectUnauthorized: false } : {}), origin: site?.origin });
    }
  });

  // The loader keeps weights as numbered pieces of one published file. When that file is
  // on this disk already, a piece is a stretch of it.
  const { PIECE } = await import(own("engine/source.mjs"));
  const whole = (url) => {
    const m = /^https:\/\/weights\.aiswarm\.invalid\/([^/]+)\/(\d+)\/(\d+)$/.exec(url);
    if (!m) return null;
    const name = decodeURIComponent(m[1]).split("/").pop(), bytes = +m[2], from = +m[3] * PIECE;
    const file = localModelFile(models, "/" + name, new Map([[name, bytes], [name.replace(/^[A-Za-z0-9]+_(?=[A-Z])/, ""), bytes]]));
    return file && from < bytes ? { file, from, to: Math.min(bytes, from + PIECE) } : null;
  };
  define("caches", diskCaches(cacheDir || path.join(stateHome(), "weights"), whole));
  define("Worker", PageWorker);
  // No `document`: there is no page, and the room's code asks for exactly that to tell.
  const loc = new URL(site ? site.href : "http://localhost/");
  loc.hash = "";
  define("location", { href: loc.href, origin: loc.origin, protocol: loc.protocol, host: loc.host, hostname: loc.hostname, port: loc.port, pathname: loc.pathname, search: loc.search, hash: "" });
  define("window", globalThis);
  define("localStorage", fileStorage(path.join(stateHome(), "settings.json")));
  define("sessionStorage", memoryStorage());

  // A published site can have its signalling and relay servers elsewhere, and says so in a
  // file next to its pages. room/config.js reads the same settings from here.
  let config = {};
  if (site) {
    try {
      const res = await fetch(new URL("swarm-config.json", site).href, { signal: AbortSignal.timeout(6000) });
      if (res.ok) config = await res.json();
    } catch { /* the usual case: a site with nothing to say */ }
  }
  const wss = signalUrl || config.signalUrl || (site ? `${site.protocol === "https:" ? "wss:" : "ws:"}//${site.host}/signal` : null);
  globalThis.SWARM_CONFIG = { ...config, ...(wss ? { signalUrl: wss } : {}) };
  // The computer's memory in GB, which Chrome reports as navigator.deviceMemory.
  try { Object.defineProperty(globalThis.navigator, "deviceMemory", { value: Math.round(os.totalmem() / 2 ** 30), configurable: true }); } catch { /* fixed */ }

  return {
    gpu: {
      name: chosen.name, backend: chosen.backend || null, memory, pledgeBytes: defaultPledge(memory), all,
      // What room/room.js is told about this chip on top of what WebGPU says: its real
      // memory, when it has its own.
      caps: { integrated: memory.integrated, ...(memory.integrated ? {} : { memoryBytes: memory.totalBytes }) },
    },
    cacheDir: cacheDir || path.join(stateHome(), "weights"),
  };
}

// GET (with ranges) from the one site whose certificate we were told to accept.
function insecureGet(https, url, init) {
  return new Promise((resolve, reject) => {
    const headers = Object.fromEntries(new Headers(init.headers || {}));
    const req = https.request(url, { method: init.method || "GET", headers, rejectUnauthorized: false }, async (res) => {
      const { Readable } = await import("node:stream");
      const h = new Headers();
      for (const [k, v] of Object.entries(res.headers)) if (v != null) h.set(k, Array.isArray(v) ? v.join(", ") : v);
      const empty = [204, 304].includes(res.statusCode);
      if (empty) res.resume();
      resolve(new Response(empty ? null : Readable.toWeb(res), { status: res.statusCode, headers: h }));
    });
    init.signal?.addEventListener("abort", () => req.destroy(init.signal.reason), { once: true });
    req.on("error", reject);
    req.end(init.body);
  });
}

// Module URL of one of our own files, for scripts that load the project after installing this.
export const own = (rel) => pathToFileURL(path.join(REPO, rel)).href;
