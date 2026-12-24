// Shared by the measuring scripts: a file server, and Chrome on a chosen graphics chip.
//
// Playwright drives an installed Chrome. It is not a dependency of the project; install it
// once where these scripts can find it:  npm install --no-save playwright
// (or point PLAYWRIGHT_FROM at a folder that has it).

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { createStaticHandler } from "../tools/static.mjs";

export const OURS = fileURLToPath(new URL("..", import.meta.url));
export const DATA = path.join(OURS, "research", "data");

let playwright;
try { playwright = createRequire(path.join(process.env.PLAYWRIGHT_FROM || OURS, "package.json"))("playwright"); }
catch { console.error("These scripts drive Chrome through Playwright: npm install --no-save playwright"); process.exit(1); }
export const { chromium } = playwright;

export async function serve(root = OURS, { port = 0 } = {}) {
  const files = createStaticHandler(root);
  const srv = http.createServer((q, r) => {
    if (q.url.startsWith("/__blank")) { r.setHeader("content-type", "text/html"); return r.end("<!doctype html><title>bench</title>"); }
    files(q, r);
  });
  await new Promise((r) => srv.listen(port, "127.0.0.1", r));
  return { srv, port: srv.address().port, url: `http://127.0.0.1:${srv.address().port}` };
}

// gpu: "nvidia" asks Windows for the fast chip by launch flag; anything else gets Chrome's own choice.
const BASE = ["--headless=new", "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", "--allow-loopback-in-peer-connection", "--disable-features=WebRtcHideLocalIpsWithMdns"];
export const launch = (gpu, more = []) => chromium.launch({ channel: "chrome", headless: false, args: [...BASE, ...(gpu === "nvidia" ? ["--force_high_performance_gpu"] : []), ...more] });

export const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, "").split("="); return [k, v.length ? v.join("=") : "1"]; }));
export const save = (file, row) => { fs.mkdirSync(DATA, { recursive: true }); fs.appendFileSync(path.join(DATA, file), JSON.stringify(row) + "\n"); };
