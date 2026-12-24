// Weight bytes, read by position from one pinned file and kept on this device's disk.
//
// The file is cut into fixed pieces and each piece is stored whole. A device's share
// of the model is then just the set of pieces its layers touch, which buys three
// things a per-tensor cache does not have:
//   - after a re-plan, a device that keeps most of its layers finds their bytes on
//     disk whatever the new range is, because pieces do not move when ranges do;
//   - a dropped connection costs the rest of one piece, not the rest of a layer;
//   - one request carries many small tensors, so the round trip to the file's host
//     is paid a few hundred times for gigabytes, not once per bias vector.
//
// Pieces are read ahead in parallel and handed out strictly in file order.

export const PIECE = 16 * 2 ** 20;
const CACHE = "aiswarm-weights-v2";
const KEY = "https://weights.aiswarm.invalid/";   // cache keys must be URLs; .invalid can never be fetched

const sleep = (ms, signal) => new Promise((resolve, reject) => {
  const t = setTimeout(resolve, ms);
  signal?.addEventListener("abort", () => { clearTimeout(t); reject(signal.reason ?? new Error("stopped")); }, { once: true });
});

const onThisMachine = (url) => {
  try { return /^(localhost|127\.0\.0\.1|\[::1\])$/.test(new URL(url, globalThis.location?.href).hostname); }
  catch { return false; }
};

export class WeightSource {
  // bytes: the file's exact size (from the manifest). keep: store pieces on disk;
  // by default yes, unless the file already comes from this same machine, where a
  // second copy would only cost disk space.
  constructor(url, bytes, { keep = null, parallel = 4, signal = null, fetchImpl = null, cacheKey = null } = {}) {
    this.url = url;
    this.bytes = bytes;
    this.keep = keep ?? !onThisMachine(url);
    this.parallel = Math.max(1, parallel);
    this.signal = signal;
    this.fetch = fetchImpl || ((...a) => fetch(...a));
    this.key = cacheKey || url;                    // the identity of the bytes, whichever origin serves them
    this.direct = null;                            // where a redirecting host sent us last time
    this.store = null;
    this._opened = null;
    this._writes = new Set();
    this.stats = { network: 0, disk: 0 };
  }

  async _open() {
    this._opened ||= (async () => {
      if (!this.keep || typeof caches === "undefined") return null;
      try { return await caches.open(CACHE); } catch { return null; }      // private windows refuse
    })();
    this.store = await this._opened;
    return this.store;
  }

  _name(i) { return `${KEY}${encodeURIComponent(this.key)}/${this.bytes}/${i}`; }
  _size(i) { return Math.min(PIECE, this.bytes - i * PIECE); }

  // How much of [start, end) this device already has on disk, in bytes.
  async stored(start, end) {
    const store = await this._open();
    if (!store) return 0;
    let n = 0;
    for (let i = Math.floor(start / PIECE); i * PIECE < end; i++) {
      if (await store.match(this._name(i)).catch(() => null)) n += Math.min(end, (i + 1) * PIECE) - Math.max(start, i * PIECE);
    }
    return n;
  }

  async _piece(i, onBytes) {
    const size = this._size(i), store = await this._open(), name = this._name(i);
    if (store) {
      try {
        const hit = await store.match(name);
        if (hit) {
          const buf = await hit.arrayBuffer();
          if (buf.byteLength === size) { this.stats.disk += size; onBytes?.(size, true); return new Uint8Array(buf); }
          await store.delete(name);                // cut short by a full disk or a crash: fetch it again
        }
      } catch { /* an unreadable cache is an empty one */ }
    }
    const out = await this._download(i * PIECE, size, onBytes);
    this.stats.network += size;
    if (store && this.keep) {
      // Written behind the load, never in front of it. A full disk turns storing off
      // for the rest of this load and changes nothing else.
      const w = store.put(name, new Response(out.slice(0), { headers: { "content-type": "application/octet-stream", "content-length": String(size) } }))
        .catch(() => { this.keep = false; }).finally(() => this._writes.delete(w));
      this._writes.add(w);
      if (this._writes.size > 6) await Promise.race(this._writes);
    }
    return out;
  }

  // One range over the network, resuming from the byte it stopped at.
  async _download(at, size, onBytes) {
    const out = new Uint8Array(size);
    let got = 0, tries = 0;
    for (;;) {
      try {
        const res = await this.fetch(this.direct || this.url, {
          headers: { Range: `bytes=${at + got}-${at + size - 1}` }, signal: this.signal || undefined,
        });
        if (this.direct && (res.status === 401 || res.status === 403 || res.status === 410)) {
          this.direct = null;                       // a signed address that ran out: ask the original again
          continue;
        }
        if (res.status !== 206) {
          throw Object.assign(new Error(res.ok
            ? `the server sent the whole file instead of the part that was asked for (${res.status})`
            : `HTTP ${res.status}`), { fatal: res.ok || res.status === 404 || res.status === 416 });
        }
        // Hugging Face answers every request with a redirect to its CDN. Going
        // straight to that address saves a round trip on each of the next pieces.
        if (res.redirected && res.url) this.direct = res.url;
        const reader = res.body.getReader();
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          const take = Math.min(value.length, size - got);
          out.set(take === value.length ? value : value.subarray(0, take), got);
          got += take; tries = 0;
          onBytes?.(take, false);
        }
        if (got === size) return out;
        throw new Error(`connection closed after ${got} of ${size} bytes`);
      } catch (e) {
        if (this.signal?.aborted) throw this.signal.reason ?? e;
        if (e.fatal || ++tries > 6) throw new Error(`could not download the model: ${e.message}`);
        this.direct = null;
        await sleep(Math.min(8000, 400 * 2 ** (tries - 1)), this.signal);
      }
    }
  }

  // The bytes of [start, end), in order, as a run of Uint8Arrays. onBytes(n, fromDisk)
  // reports arrivals, which run ahead of what has been handed out.
  async *read(start, end, onBytes = null) {
    const first = Math.floor(start / PIECE), last = Math.floor((end - 1) / PIECE);
    const ahead = new Map();
    const want = (i) => {
      if (i > last || ahead.has(i)) return;
      const p = this._piece(i, onBytes);
      p.catch(() => {});                           // reported where it is awaited
      ahead.set(i, p);
    };
    for (let i = first; i <= last; i++) {
      for (let k = 0; k < this.parallel; k++) want(i + k);
      const piece = await ahead.get(i);
      ahead.delete(i);
      const a = Math.max(0, start - i * PIECE), b = Math.min(piece.length, end - i * PIECE);
      yield a === 0 && b === piece.length ? piece : piece.subarray(a, b);
    }
  }

  async readAll(start, end, onBytes = null) {
    const out = new Uint8Array(end - start);
    let at = 0;
    for await (const c of this.read(start, end, onBytes)) { out.set(c, at); at += c.length; }
    return out;
  }

  // Everything that was still being written to disk.
  async settle() { await Promise.allSettled([...this._writes]); }
}

// What this browser keeps, per file, and removing it: a person should be able to get
// their disk space back without clearing the whole site.
export async function storedFiles() {
  if (typeof caches === "undefined") return [];
  const store = await caches.open(CACHE).catch(() => null);
  if (!store) return [];
  const by = new Map();
  for (const req of await store.keys()) {
    const [file, size, i] = req.url.slice(KEY.length).split("/");
    const url = decodeURIComponent(file), f = by.get(url) || { url, bytes: 0, of: +size, pieces: 0 };
    f.bytes += Math.min(PIECE, +size - +i * PIECE); f.pieces++;
    by.set(url, f);
  }
  return [...by.values()].sort((a, b) => b.bytes - a.bytes);
}

export async function removeStored(url = null) {
  if (typeof caches === "undefined") return 0;
  if (!url) { const files = await storedFiles(); await caches.delete(CACHE); return files.reduce((s, f) => s + f.bytes, 0); }
  const store = await caches.open(CACHE), prefix = `${KEY}${encodeURIComponent(url)}/`;
  let n = 0;
  for (const req of await store.keys()) if (req.url.startsWith(prefix) && await store.delete(req)) n++;
  return n * PIECE;
}
