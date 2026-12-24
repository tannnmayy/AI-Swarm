// Single experts of a mixture-of-experts model, read from the model file when needed.
//
// The 35B model keeps 256 small networks ("experts") in every layer and each token uses
// eight of them. That is 18 of its 21 GB, so on a small graphics card most of them stay
// in the file and are read as they are chosen: about 1.7 MB each, in three parts.
//
// An NVMe drive gives its full rate only with several reads in flight, and one part also
// has to be split into numbers and scales for the GPU. Both happen in a few threads, each
// with its own handle on the file; the thread that drives the graphics card touches no
// bytes. That thread is also the one that hears about finished reads, so everything a
// layer asks for in one go travels in one message per thread, not one per part.
//
// The same file serves as the worker's script. (Reading experts off a drive this way
// follows Pooled's packages/room-node/expert_disk.js; see THIRD_PARTY_NOTICES.md. This is
// a smaller reader for one local file.)

import fs from "node:fs";
import os from "node:os";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { convertEntry, ggmlTypeBytes } from "../engine/upstream/gguf.js";

const own = (v) => (v.byteOffset === 0 && v.byteLength === v.buffer.byteLength ? v.buffer : v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength));

if (!isMainThread && workerData?.expertFile) {
  const fd = fs.openSync(workerData.expertFile, "r");
  let raw = new Uint8Array(0);
  parentPort.on("message", ({ id, jobs }) => {
    const out = [], move = [];
    let readMs = 0, convertMs = 0;
    try {
      for (const [off, len, type, rows, cols] of jobs) {
        if (raw.length < len) raw = new Uint8Array(len);
        const t0 = performance.now();
        for (let got = 0; got < len;) {
          const n = fs.readSync(fd, raw, got, len - got, off + got);
          if (n <= 0) throw new Error(`the model file ends early (at ${off + got})`);
          got += n;
        }
        const t1 = performance.now();
        const e = convertEntry({ ggmlType: type, shape: [rows, cols], nElems: rows * cols }, raw.subarray(0, len));
        const qs = own(e.qs), sc = own(e.scales);
        out.push(qs, sc); move.push(qs, sc);
        readMs += t1 - t0; convertMs += performance.now() - t1;
      }
      parentPort.postMessage({ id, out, readMs, convertMs }, move);
    } catch (err) { parentPort.postMessage({ id, error: String(err?.message || err) }); }
  });
}

// -> { readPart(info, e) -> { qs, sc }, stats, close() }, the reader the expert store asks for.
export function expertFileReader(file, { threads = Math.max(2, Math.min(8, (os.availableParallelism?.() ?? 8) - 2)) } = {}) {
  const workers = [], running = new Map(), sharing = new Map();
  const stats = { reads: 0, bytes: 0, readMs: 0, convertMs: 0, shared: 0, messages: 0 };
  let asked = [], seq = 0, closed = null;

  const start = () => {
    const w = new Worker(new URL(import.meta.url), { workerData: { expertFile: file } });
    w.load = 0;                                              // bytes it still has to read
    w.unref();
    w.on("message", (m) => {
      const batch = running.get(m.id);
      running.delete(m.id);
      if (!batch) return;
      w.load -= batch.bytes;
      if (m.error) { for (const r of batch.parts) r.reject(new Error(m.error)); return; }
      stats.reads += batch.parts.length; stats.bytes += batch.bytes; stats.readMs += m.readMs; stats.convertMs += m.convertMs;
      batch.parts.forEach((r, i) => r.resolve({ qs: new Uint8Array(m.out[2 * i]), sc: new Uint8Array(m.out[2 * i + 1]) }));
    });
    // A thread that dies fails what it was doing. The room treats a failed step like a
    // device that left, so there is nothing to hide here.
    w.on("error", (e) => {
      const at = workers.indexOf(w);
      if (at >= 0) workers.splice(at, 1);
      for (const [id, b] of running) if (b.w === w) { running.delete(id); for (const r of b.parts) r.reject(new Error(`reading the model file failed: ${e.message}`)); }
    });
    workers.push(w);
    return w;
  };

  // Everything asked for since the last turn of the event loop: one layer's missing
  // experts. The largest parts go first, each to the thread with the least left to do.
  const flush = () => {
    const parts = asked;
    asked = [];
    if (closed) { for (const r of parts) r.reject(new Error("the expert reader is closed")); return; }
    while (workers.length < Math.min(threads, workers.length + parts.length)) start();
    const mine = new Map();
    for (const r of parts.sort((a, b) => b.job[1] - a.job[1])) {
      const w = workers.reduce((a, b) => (b.load < a.load ? b : a));
      w.load += r.job[1];
      if (!mine.has(w)) mine.set(w, []);
      mine.get(w).push(r);
    }
    for (const [w, list] of mine) {
      const id = ++seq;
      running.set(id, { w, parts: list, bytes: list.reduce((s, r) => s + r.job[1], 0) });
      stats.messages++;
      w.postMessage({ id, jobs: list.map((r) => r.job) });
    }
  };

  return {
    stats,
    // Expert e of one stacked tensor ([experts][rows][cols]), split for the GPU.
    readPart(info, e) {
      if (closed) return Promise.reject(new Error("the expert reader is closed"));
      const [nExp, rows, cols] = info.shape, rowBytes = ggmlTypeBytes(info.ggmlType, cols), len = rows * rowBytes;
      if (!(e >= 0 && e < nExp) || !(rowBytes > 0)) return Promise.reject(new Error(`expert ${e} of ${info.name}: not readable`));
      const off = info.byteOffset + e * len, same = sharing.get(off);
      if (same) { stats.shared++; return same.then((r) => ({ qs: r.qs.slice(), sc: r.sc.slice() })); }
      const p = new Promise((resolve, reject) => {
        if (!asked.length) queueMicrotask(flush);
        asked.push({ job: [off, len, info.ggmlType, rows, cols], resolve, reject });
      });
      sharing.set(off, p);
      const done = () => sharing.delete(off);
      p.then(done, done);
      return p;
    },
    close() {
      return closed ||= (async () => {
        const err = new Error("the expert reader is closed");
        for (const r of asked.splice(0)) r.reject(err);
        for (const [, b] of running) for (const r of b.parts) r.reject(err);
        running.clear();
        await Promise.all(workers.splice(0).map((w) => w.terminate()));
      })();
    },
  };
}
