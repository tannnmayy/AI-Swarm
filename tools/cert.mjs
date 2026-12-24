// The certificate other devices see when they open this computer's address.
//
// Browsers only allow graphics chips and direct connections on a secure page. On a home
// network nobody hands out certificates, so this computer signs its own: every device
// shows a warning once, and after that the page is as good as any other. The certificate
// has to name the address it is reached at (iPhones insist), and addresses change from one
// network to the next, so tools/serve.mjs asks for one that fits every time it starts.
//
//   node tools/cert.mjs        make a new one now
//
// Node can sign but has no way to write a certificate, so the few structures it consists
// of are put together here (RFC 5280, in DER).

import { createHash, generateKeyPairSync, randomBytes, sign, X509Certificate } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { networkInterfaces } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const DAYS = 365, DAY = 24 * 3600e3;

// ---------------------------------------------------------------- DER
const tlv = (tag, ...parts) => {
  const body = Buffer.concat(parts), n = body.length;
  const len = n < 128 ? [n] : n < 256 ? [0x81, n] : [0x82, n >> 8, n & 255];
  return Buffer.concat([Buffer.from([tag, ...len]), body]);
};
const seq = (...p) => tlv(0x30, ...p), set = (...p) => tlv(0x31, ...p), octets = (b) => tlv(0x04, b), bits = (b, unused = 0) => tlv(0x03, Buffer.from([unused]), b);
const text = (s) => tlv(0x0c, Buffer.from(s, "utf8")), yes = tlv(0x01, Buffer.from([0xff])), int = (b) => tlv(0x02, b[0] & 0x80 ? Buffer.concat([Buffer.from([0]), b]) : b);
const oid = (s) => {
  const [a, b, ...rest] = s.split(".").map(Number), out = [40 * a + b];
  for (const v of rest) { const g = [v & 127]; for (let x = v >> 7; x; x >>= 7) g.unshift((x & 127) | 128); out.push(...g); }
  return tlv(0x06, Buffer.from(out));
};
const time = (d) => { const s = d.toISOString().replace(/[-:T]/g, "").slice(0, 14) + "Z"; return +s.slice(0, 4) < 2050 ? tlv(0x17, Buffer.from(s.slice(2))) : tlv(0x18, Buffer.from(s)); };
const pem = (der, what) => `-----BEGIN ${what}-----\n${der.toString("base64").match(/.{1,64}/g).join("\n")}\n-----END ${what}-----\n`;

// A key and a certificate for localhost and the given addresses.
export function makeCertificate(ips, { days = DAYS, now = Date.now() } = {}) {
  const { privateKey, publicKey } = generateKeyPairSync("rsa", { modulusLength: 2048 });
  const spki = publicKey.export({ type: "spki", format: "der" });
  const sha256RSA = seq(oid("1.2.840.113549.1.1.11"), tlv(0x05)), name = seq(set(seq(oid("2.5.4.3"), text("AI Swarm on this computer"))));
  const ext = (id, value, critical = false) => seq(oid(id), ...(critical ? [yes] : []), octets(value));
  const names = seq(tlv(0x82, Buffer.from("localhost")), ...["127.0.0.1", ...ips].map((ip) => tlv(0x87, Buffer.from(ip.split(".").map(Number)))));
  const serial = randomBytes(16); serial[0] = (serial[0] & 0x7f) | 0x40;
  const keyId = createHash("sha1").update(spki).digest();
  const tbs = seq(
    tlv(0xa0, int(Buffer.from([2]))), int(serial), sha256RSA, name,
    seq(time(new Date(now - DAY)), time(new Date(now + days * DAY))), name, spki,
    tlv(0xa3, seq(
      ext("2.5.29.19", seq(), true),                                        // not an authority
      ext("2.5.29.15", bits(Buffer.from([0xa0]), 5), true),                 // sign, exchange keys
      ext("2.5.29.37", seq(oid("1.3.6.1.5.5.7.3.1"))),                      // a web server
      ext("2.5.29.17", names), ext("2.5.29.14", octets(keyId)),
    )),
  );
  const cert = seq(tbs, sha256RSA, bits(sign("sha256", tbs, privateKey)));
  return { key: privateKey.export({ type: "pkcs8", format: "pem" }), cert: pem(cert, "CERTIFICATE") };
}

// Whether a certificate can still be shown at these addresses.
export function fits(cert, ips, now = Date.now()) {
  try {
    const c = new X509Certificate(cert), names = c.subjectAltName || "";
    return now > Date.parse(c.validFrom) && now < Date.parse(c.validTo) - 2 * DAY && ips.every((ip) => names.split(", ").includes("IP Address:" + ip));
  } catch { return false; }
}

// The certificate in `dir`, or a new one if it is missing, out of date or for other
// addresses. `must` are the addresses that matter; all of `ips` go into a new one.
export async function ensureCertificate(dir, ips, { must = ips.slice(0, 1), force = false } = {}) {
  const file = { key: join(dir, "key.pem"), cert: join(dir, "cert.pem") };
  if (!force) {
    try {
      const [key, cert] = await Promise.all([readFile(file.key), readFile(file.cert)]);
      if (fits(cert, must)) return { key, cert, made: false };
    } catch { /* none yet */ }
  }
  const made = makeCertificate(ips);
  await mkdir(dir, { recursive: true });
  await Promise.all([writeFile(file.key, made.key, { mode: 0o600 }), writeFile(file.cert, made.cert)]);
  return { ...made, made: true };
}

// The addresses other devices could reach this computer at, the likeliest first. Virtual
// machines, containers and VPNs add adapters nobody else can see.
export function addresses(interfaces = networkInterfaces()) {
  const out = [];
  for (const [name, list] of Object.entries(interfaces)) {
    for (const ni of list || []) {
      if (ni.family !== "IPv4" || ni.internal || ni.address.startsWith("169.254.")) continue;
      const virtual = /virtual|vethernet|wsl|hyper-v|docker|vmware|vbox|vmnet|tailscale|zerotier|\btun|\btap|vpn/i.test(name);
      const home = /^(192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.)/.test(ni.address);
      out.push({ ip: ni.address, rank: (virtual ? 2 : 0) + (home ? 0 : 1) });
    }
  }
  return out.sort((a, b) => a.rank - b.rank).map((x) => x.ip);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const ips = addresses();
  await ensureCertificate(fileURLToPath(new URL("../certs", import.meta.url)), ips, { force: true });
  console.log(`A new certificate for localhost${ips.length ? " and " + ips.join(", ") : ""}. Restart the server to use it.`);
}
