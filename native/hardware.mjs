// What this computer has: its graphics chips by name, and how much memory each can lend.
//
// A browser hides both on purpose. Outside one we can simply ask, so a terminal device
// joins with a pledge that fits its card instead of a guess from a slider.
//
// Everything here reads and nothing changes a setting. Every command has a short
// timeout and a missing tool is an ordinary answer ("unknown"), never an error.

import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import os from "node:os";

const GB = 2 ** 30;

const run = (cmd, args, timeout = 6000) => new Promise((resolve) => {
  execFile(cmd, args, { timeout, windowsHide: true, maxBuffer: 4 << 20 }, (err, out) => resolve(err ? null : String(out)));
});

// ---------------------------------------------------------------- memory, by platform

async function nvidia() {
  const out = await run("nvidia-smi", ["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"]);
  if (!out) return [];
  return out.trim().split(/\r?\n/).map((l) => l.split(",").map((x) => x.trim()))
    .filter((r) => r[0] && Number.isFinite(+r[1]) && +r[1] > 0)
    .map(([name, total, free]) => ({ name, vendor: "nvidia", integrated: false, totalBytes: +total * 2 ** 20, freeBytes: +free * 2 ** 20 }));
}

// Windows keeps each display driver's memory size in the registry. The usual WMI field
// is 32 bits wide and reports 4 GB for every larger card; this one is 64.
async function windowsAdapters() {
  const KEY = "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
  const [mem, names] = await Promise.all([
    run("reg", ["query", KEY, "/s", "/v", "HardwareInformation.qwMemorySize"]),
    run("reg", ["query", KEY, "/s", "/v", "DriverDesc"]),
  ]);
  const parse = (text, re, conv) => {
    const by = new Map();
    let key = null;
    for (const line of (text || "").split(/\r?\n/)) {
      if (/^HKEY/.test(line)) key = line.trim();
      const m = re.exec(line);
      if (m && key) by.set(key, conv(m[1].trim()));
    }
    return by;
  };
  const size = parse(mem, /qwMemorySize\s+REG_\w+\s+(\S+)/, (v) => {
    if (/^0x/i.test(v)) return Number(BigInt(v));
    const bytes = Buffer.from(v, "hex");                       // REG_BINARY: little-endian
    return bytes.length >= 8 ? Number(bytes.readBigUInt64LE(0)) : 0;
  });
  const desc = parse(names, /DriverDesc\s+REG_SZ\s+(.+)$/, (v) => v);
  return [...size].map(([key, totalBytes]) => ({ name: desc.get(key) || "graphics chip", totalBytes }));
}

async function linuxAmd() {
  const out = [];
  for (let i = 0; i < 8; i++) {
    try {
      const dir = `/sys/class/drm/card${i}/device/`;
      const [total, used] = await Promise.all(["mem_info_vram_total", "mem_info_vram_used"].map((f) => readFile(dir + f, "utf8").then(Number)));
      out.push({ name: `AMD graphics (card${i})`, vendor: "amd", integrated: total < 2.5 * GB, totalBytes: total, freeBytes: total - used });
    } catch { /* no such card */ }
  }
  return out;
}

// What a chip that shares the computer's memory may take. Its own reserved slice is
// small; the rest comes out of RAM that the computer is also using, so a good part of
// what is free is always left alone.
export function sharedMemoryBytes({ total = os.totalmem(), free = os.freemem() } = {}) {
  return Math.max(0, Math.min(total * 0.45, free - 2 * GB));
}

// The memory behind one graphics chip, as { totalBytes, freeBytes, integrated, source }.
// `name` is what the graphics runtime calls it; matching is by the words they share.
export async function gpuMemory(name = "", { platform = process.platform } = {}) {
  const words = (s) => new Set(String(s).toLowerCase().replace(/\((r|tm)\)/g, " ").split(/[^a-z0-9]+/).filter((w) => w.length > 1));
  const same = (a, b) => { const x = words(a), y = words(b); return [...x].filter((w) => y.has(w)).length / Math.max(1, Math.min(x.size, y.size)); };
  const pick = (list) => list.map((g) => ({ g, s: same(g.name, name) })).filter((x) => x.s >= 0.5).sort((a, b) => b.s - a.s)[0]?.g || null;

  if (platform === "darwin") {
    const total = os.totalmem();
    return { totalBytes: total, freeBytes: Math.max(0, total * 0.7), integrated: true, source: "unified memory" };
  }
  const nv = pick(await nvidia());
  if (nv) return { ...nv, source: "nvidia-smi" };
  if (platform === "win32") {
    const w = pick(await windowsAdapters());
    // Drivers of built-in chips report the slice of RAM the firmware set aside, usually
    // 0.5 to 2 GB; a card with its own memory has more than that.
    if (w && w.totalBytes > 3 * GB && !/intel|radeon\(tm\) graphics|vega/i.test(w.name)) {
      return { totalBytes: w.totalBytes, freeBytes: w.totalBytes * 0.9, integrated: false, source: "driver" };
    }
    return { totalBytes: sharedMemoryBytes(), freeBytes: sharedMemoryBytes(), integrated: true, source: "shared with the computer" };
  }
  const amd = (await linuxAmd()).sort((a, b) => b.totalBytes - a.totalBytes)[0];
  if (amd && !amd.integrated) return { ...amd, source: "amdgpu" };
  return { totalBytes: sharedMemoryBytes(), freeBytes: sharedMemoryBytes(), integrated: true, source: "shared with the computer" };
}

// How much to lend by default: what is free now, less room for the desktop and for the
// engine's own working buffers.
export function defaultPledge(mem) {
  const keep = mem.integrated ? 0.5 * GB : Math.max(0.6 * GB, mem.totalBytes * 0.1);
  return Math.max(0.5 * GB, Math.floor((mem.freeBytes - keep) / (0.1 * GB)) * 0.1 * GB);
}

// ---------------------------------------------------------------- the chips themselves

// Dawn has no call that lists adapters, but asked for one that does not exist it says
// which do. -> [{ index, name, backend }], without the software renderer.
export function listGpus(create) {
  let text = "";
  try {
    const p = create(["adapter=\u0001none"]).requestAdapter();
    return p.then(() => [], (e) => parse(String(e?.message || e)));
  } catch (e) { text = String(e?.message || e); }
  return Promise.resolve(parse(text));

  function parse(t) {
    const seen = new Set(), out = [];
    for (const m of t.matchAll(/backend:\s*'([^']+)',\s*name:\s*'([^']+)'/g)) {
      const [, backend, name] = m;
      if (/basic render|swiftshader|llvmpipe/i.test(name) || seen.has(name)) continue;
      seen.add(name);
      out.push({ index: out.length, name, backend });
    }
    return out;
  }
}

// "nvidia", "amd", "intel", part of a name, or its number in the list.
export function matchGpu(list, want) {
  if (want == null || want === "" || want === "auto") return null;
  const w = String(want).trim().toLowerCase();
  if (/^\d+$/.test(w) && list[+w]) return list[+w];             // "3060" is a name, not the 3,061st chip
  const alias = { amd: /amd|radeon/, nvidia: /nvidia|geforce|rtx|gtx|quadro/, intel: /intel|arc|iris/, apple: /apple/ }[w];
  return list.find((g) => (alias ? alias.test(g.name.toLowerCase()) : g.name.toLowerCase().includes(w))) || null;
}
