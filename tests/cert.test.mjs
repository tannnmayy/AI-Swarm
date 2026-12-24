// The certificate this computer signs for itself (tools/cert.mjs), against Node's own reader
// and in a real TLS handshake.
//
// Run: node tests/cert.test.mjs

import { X509Certificate, createPrivateKey } from "node:crypto";
import { createServer, get } from "node:https";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { addresses, ensureCertificate, fits, makeCertificate } from "../tools/cert.mjs";

let pass = 0, fail = 0;
const ok = (name, cond, extra = "") => { if (cond) { pass++; console.log("  ok   " + name); } else { fail++; console.log("  FAIL " + name + (extra ? "  " + extra : "")); } };
const DAY = 24 * 3600e3;

console.log("\nthe certificate");
{
  const { key, cert } = makeCertificate(["192.168.0.5", "10.0.0.7"]), c = new X509Certificate(cert);
  ok("names localhost and every address", ["DNS:localhost", "IP Address:127.0.0.1", "IP Address:192.168.0.5", "IP Address:10.0.0.7"].every((n) => c.subjectAltName.split(", ").includes(n)), c.subjectAltName);
  ok("is signed by the key that goes with it", c.verify(c.publicKey) && c.checkPrivateKey(createPrivateKey(key)));
  ok("is good from yesterday for a year", Date.parse(c.validFrom) < Date.now() && Math.abs(Date.parse(c.validTo) - Date.now() - 365 * DAY) < DAY);
  ok("is for a web server and no authority", !c.ca && c.keyUsage?.includes("1.3.6.1.5.5.7.3.1"), String(c.keyUsage));
  ok("two are never the same", new X509Certificate(makeCertificate([]).cert).serialNumber !== c.serialNumber);
  const srv = createServer({ key, cert }, (_, r) => r.end("hello"));
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const said = await new Promise((r) => get({ host: "127.0.0.1", port: srv.address().port, ca: cert, servername: "localhost" }, (res) => res.on("data", (d) => r(String(d)))).on("error", (e) => r(e.message)));
  ok("a browser that trusts it gets a secure page", said === "hello", said);
  srv.close();
}

console.log("\nwhen a new one is made");
{
  const dir = await mkdtemp(join(tmpdir(), "aiswarm-cert-"));
  const a = await ensureCertificate(dir, ["192.168.0.5"]), b = await ensureCertificate(dir, ["192.168.0.5"]);
  ok("the first time, and then kept", a.made && !b.made && String(b.cert) === a.cert);
  ok("on another network", (await ensureCertificate(dir, ["192.168.7.9"])).made);
  const old = makeCertificate(["192.168.7.9"], { days: 90, now: Date.now() - 100 * DAY });
  await writeFile(join(dir, "cert.pem"), old.cert); await writeFile(join(dir, "key.pem"), old.key);
  ok("when the old one has run out", !fits(old.cert, ["192.168.7.9"]) && (await ensureCertificate(dir, ["192.168.7.9"])).made && fits(await readFile(join(dir, "cert.pem")), ["192.168.7.9"]));
  await writeFile(join(dir, "cert.pem"), "not a certificate");
  ok("when it is damaged", (await ensureCertificate(dir, ["192.168.7.9"])).made);
  await rm(dir, { recursive: true, force: true });
}

console.log("\naddresses");
{
  const ni = (address, more = {}) => [{ family: "IPv4", internal: false, address, ...more }];
  const got = addresses({ "vEthernet (WSL)": ni("172.22.80.1"), Loopback: ni("127.0.0.1", { internal: true }), "Wi-Fi": ni("192.168.0.5"), Bluetooth: ni("169.254.1.1"), Ethernet: [{ family: "IPv6", internal: false, address: "fe80::1" }] });
  ok("the one a phone can reach comes first", got.join() === "192.168.0.5,172.22.80.1", got.join());
}

console.log(`\n${pass} passed, ${fail} failed\n`);
process.exit(fail ? 1 : 0);
