#!/usr/bin/env node
// Open the room in Chrome or Edge on the strong graphics chip.
//
//   npm run gpu                       http://localhost:8442/room.html
//   npm run gpu -- <url>              any other address, a room link included
//   npm run gpu -- --check            say which chip WebGPU gets, and open nothing
//
// Many laptops have two graphics chips, and Windows gives browsers the weaker one to
// save the battery. WebGPU has a way to ask for the strong one, but Chrome on Windows
// does not act on it yet; this start-up switch does. Nothing on the computer is changed:
// the window has its own profile folder, so the everyday browser keeps running as it was,
// and closing this window ends it.
//
// Needs nothing installed beyond Node.

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const DEFAULT_URL = "http://localhost:8442/room.html";

// ---------------------------------------------------------------- finding the browser

const onPath = (name) => (process.env.PATH || "").split(path.delimiter).map((d) => path.join(d, name)).find((f) => { try { return fs.statSync(f).isFile(); } catch { return false; } });

export function findBrowsers(platform = process.platform, env = process.env) {
  const home = os.homedir(), out = [];
  const add = (name, ...files) => { const f = files.find((x) => x && fs.existsSync(x)); if (f && !out.some((b) => b.name === name)) out.push({ name, file: f }); };
  if (platform === "win32") {
    const roots = [env.ProgramFiles, env["ProgramFiles(x86)"], env.LOCALAPPDATA].filter(Boolean);
    add("Chrome", ...roots.map((r) => path.join(r, "Google", "Chrome", "Application", "chrome.exe")));
    add("Edge", ...roots.map((r) => path.join(r, "Microsoft", "Edge", "Application", "msedge.exe")));
    add("Brave", ...roots.map((r) => path.join(r, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")));
  } else if (platform === "darwin") {
    for (const [name, app] of [["Chrome", "Google Chrome"], ["Edge", "Microsoft Edge"], ["Brave", "Brave Browser"], ["Chromium", "Chromium"]]) {
      add(name, ...["/Applications", path.join(home, "Applications")].map((r) => path.join(r, `${app}.app`, "Contents", "MacOS", app)));
    }
  } else {
    add("Chrome", onPath("google-chrome-stable"), onPath("google-chrome"), "/opt/google/chrome/chrome");
    add("Chromium", onPath("chromium"), onPath("chromium-browser"), "/snap/bin/chromium");
    add("Edge", onPath("microsoft-edge-stable"), onPath("microsoft-edge"), "/opt/microsoft/msedge/msedge");
    add("Brave", onPath("brave-browser"), onPath("brave"));
  }
  return out;
}

// ---------------------------------------------------------------- how it is started

export function browserArgs({ profile, platform = process.platform, headless = false, weak = false }) {
  return [
    ...(weak ? [] : ["--force_high_performance_gpu"]),
    `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check",
    // A device holding layers has to keep computing while its window is covered. These
    // apply to this window only.
    "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
    // On Linux WebGPU is still behind a switch and runs on Vulkan.
    ...(platform === "linux" ? ["--enable-unsafe-webgpu", "--enable-features=Vulkan"] : []),
    ...(headless ? ["--headless=new"] : ["--new-window"]),
  ];
}
// Laptops with two chips on Linux choose per program, through the environment.
const browserEnv = (platform = process.platform) => (platform === "linux"
  ? { ...process.env, __NV_PRIME_RENDER_OFFLOAD: "1", __VK_LAYER_NV_optimus: "NVIDIA_only", __GLX_VENDOR_LIBRARY_NAME: process.env.__GLX_VENDOR_LIBRARY_NAME, DRI_PRIME: process.env.DRI_PRIME || "1" }
  : process.env);

export const profileFolder = (name) => path.join(process.env.AI_SWARM_HOME || path.join(os.homedir(), ".ai-swarm"), "browser", name.toLowerCase());

// ---------------------------------------------------------------- checking the result

// Starts the browser out of sight on a page of our own that asks WebGPU which chip it
// got and tells us. -> { vendor, architecture, description, software } or null
export async function whichChip(browser, { weak = false, timeoutMs = 25000 } = {}) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "ai-swarm-check-"));
  const page = `<!doctype html><title>check</title><script type="module">
    let r = { webgpu: !!navigator.gpu };
    try { const a = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }); r.adapter = a ? { vendor: a.info?.vendor, architecture: a.info?.architecture, description: a.info?.description, software: !!(a.isFallbackAdapter || a.info?.isFallbackAdapter), f16: a.features.has("shader-f16") } : null; }
    catch (e) { r.error = String(e); }
    await fetch("/answer", { method: "POST", body: JSON.stringify(r) });
  </script>`;
  let answered;
  const answer = new Promise((resolve) => { answered = resolve; });
  const srv = http.createServer((q, r) => {
    if (q.url === "/answer") { let s = ""; q.on("data", (d) => (s += d)).on("end", () => { r.end(); try { answered(JSON.parse(s)); } catch { answered(null); } }); return; }
    r.setHeader("content-type", "text/html"); r.end(page);
  });
  await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const child = spawn(browser.file, [...browserArgs({ profile, headless: true, weak }), `http://localhost:${srv.address().port}/`], { stdio: "ignore", env: weak ? process.env : browserEnv() });
  const gone = new Promise((resolve) => child.on("exit", resolve).on("error", resolve));
  const timer = setTimeout(() => answered(null), timeoutMs);
  const r = await answer;
  clearTimeout(timer);
  child.kill();
  await Promise.race([gone, new Promise((x) => setTimeout(x, 3000))]);
  srv.close(); srv.closeAllConnections?.();
  // The browser lets go of its files a moment after it is told to stop.
  for (let i = 0; i < 10; i++) { try { fs.rmSync(profile, { recursive: true, force: true }); break; } catch { await new Promise((x) => setTimeout(x, 300)); } }
  return r?.adapter || null;
}

const chipName = (a) => (!a ? "no graphics chip that WebGPU can use" : [{ nvidia: "NVIDIA", amd: "AMD", intel: "Intel", apple: "Apple" }[a.vendor] || a.vendor, a.architecture].filter(Boolean).join(" ") + (a.software ? " (software, no graphics chip)" : ""));

async function answers(url) {
  try { await fetch(url, { signal: AbortSignal.timeout(2500) }); return true; }
  catch (e) { return /certificate|self.signed|CERT/i.test(String(e?.cause?.code || e?.cause || e)); }    // it answered; the browser will ask about its certificate
}

async function main() {
  const argv = process.argv.slice(2), flag = (k) => argv.includes(k);
  if (flag("--help")) {
    console.log("\n  npm run gpu -- [url] [--browser chrome|edge|brave] [--check]\n\n  Opens the room in its own browser window on this computer's strong graphics chip.\n");
    return 0;
  }
  const bi = argv.indexOf("--browser"), want = (bi >= 0 ? argv[bi + 1] : "").toLowerCase();
  const url = argv.find((a, i) => !a.startsWith("--") && !(bi >= 0 && i === bi + 1)) || DEFAULT_URL;
  const found = findBrowsers();
  const browser = want ? found.find((b) => b.name.toLowerCase() === want) : found[0];
  if (!browser) {
    console.error(want ? `\n  ${want} was not found on this computer.${found.length ? ` Found: ${found.map((b) => b.name).join(", ")}.` : ""}\n`
      : "\n  Chrome, Edge or another Chromium browser is needed and was not found on this computer.\n");
    return 1;
  }

  if (flag("--check")) {
    const [strong, plain] = [await whichChip(browser), await whichChip(browser, { weak: true })];
    console.log(`\n  ${browser.name}, opened normally:       ${chipName(plain)}`);
    console.log(`  ${browser.name}, opened by npm run gpu:  ${chipName(strong)}\n`);
    return strong ? 0 : 1;
  }

  if (/^https?:\/\/(localhost|127\.0\.0\.1)/.test(url) && !(await answers(url))) {
    console.error(`\n  Nothing answers at ${new URL(url).origin} yet. Start it in another terminal with:\n\n    npm run serve\n`);
    return 1;
  }
  const profile = profileFolder(browser.name);
  fs.mkdirSync(profile, { recursive: true });
  const child = spawn(browser.file, [...browserArgs({ profile }), url], { detached: true, stdio: "ignore", env: browserEnv() });
  const failed = await Promise.race([new Promise((r) => child.on("error", r)), new Promise((r) => setTimeout(() => r(null), 800))]);
  if (failed) { console.error(`\n  ${browser.name} could not be started: ${failed.message}\n`); return 1; }
  child.unref();
  console.log(`\n  Opened ${url}\n  in ${browser.name}, in its own window, asking for this computer's strong graphics chip.\n  The room shows which chip it got. Your everyday browser is not affected.\n`);
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().then((c) => process.exit(c), (e) => { console.error(`\n  ${e?.message || e}\n`); process.exit(1); });
}
