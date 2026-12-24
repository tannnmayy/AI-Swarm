// AI Swarm dev server: the static half and the signalling half on one listener.
//
// WebGPU and WebRTC both require a secure context, so plain http://192.168.x.x makes every
// phone report "no WebGPU" even when the hardware is fine. Other devices get HTTPS, with a
// certificate this computer signs itself (tools/cert.mjs).
//
//   node tools/serve.mjs [port]
//
// This is development and LAN demos only. In a deployment the two halves it
// combines live apart and neither of them is this file:
//
//   static  ->  tools/build-static.mjs writes dist/, which goes on a CDN
//   signal  ->  tools/signal-server.mjs, one small always-on process
//
// Keeping them together here is deliberate, not a leftover: on a LAN there is no
// CDN, the weights should come off this machine rather than the internet, and a
// page on https:// can only open wss:// on its own origin — sharing one listener
// removes the whole mixed-content class of failure from the demo path.

import { createServer } from "node:https";
import { createServer as createHttp } from "node:http";
import { fileURLToPath } from "node:url";
import { attachSignaling } from "./signal.mjs";
import { createStaticHandler } from "./static.mjs";
import { addresses, ensureCertificate } from "./cert.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const PORT = Number(process.argv[2]) || 8443;

const { key, cert, made } = await ensureCertificate(fileURLToPath(new URL("../certs", import.meta.url)), addresses());

// The page asks for this file on every deployment. Here it says how other devices can
// reach this computer, so that the invitation works from a page opened as localhost.
const files = createStaticHandler(ROOT);
const handler = (req, res) => {
  if (req.url.split("?")[0] !== "/swarm-config.json") return files(req, res);
  const ip = addresses()[0];
  res.writeHead(200, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" });
  res.end(JSON.stringify({ deployment: "dev", shareOrigin: ip ? `https://${ip}:${PORT}` : null }));
};

// Two listeners on the same files:
//   HTTP  on localhost  - http://localhost is already a secure context, so WebGPU and
//                         WebRTC work here with no cert warning. Use this for dev.
//   HTTPS on the LAN    - phones need a real secure context, which over the LAN means TLS.
const HTTP_PORT = PORT - 1;
const plain = createHttp(handler);
const secure = createServer({ key, cert }, handler);

// Signalling rides on both listeners and shares one room table, which is what lets
// a laptop on http://localhost and a phone on https://<lan-ip> join the same room.
attachSignaling(plain, { log: false });
attachSignaling(secure);

plain.listen(HTTP_PORT, "127.0.0.1", () => {});
secure.listen(PORT, "0.0.0.0", () => {
  console.log("\n  AI Swarm dev server\n");
  console.log(`  this machine   http://localhost:${HTTP_PORT}/   (no warning)`);
  for (const ip of addresses()) console.log(`  other devices  https://${ip}:${PORT}/`);
  if (made) console.log("\n  Made a new certificate: the old one was missing, out of date or for another network.");
  console.log("\n  This computer signs its own certificate, so every other device shows a warning once:");
  console.log("    Chrome/Android : Advanced -> Proceed to ...");
  console.log("    iOS Safari     : Show Details -> visit this website -> Visit");
  console.log("  Accept it, and WebGPU + WebRTC become available.\n");
  console.log("  Weights: whichever origin answers first — the mirror under models/ if");
  console.log("  it is present, else huggingface.co. Force one with #src=mirror / #src=upstream.\n");
});
