// Turning the quantised formats the GPU kernels do not read into the one they do.
//
// Q4_0 and Q8_0 tensors go to the GPU almost as they are. A few tensors in every file
// are in other formats (Q4_1, Q6_K, the K-quants), including the largest of all: the
// word table, 635 million numbers for the 4B model. They are converted to Q8 with the
// same arithmetic the vendored loader uses, in worker threads, so the page stays
// responsive and a host with several cores finishes several times sooner.
//
// This file is both sides: imported, it is the pool; run as a worker, it converts.

import { dequantF32, quantizeQ8 } from "./upstream/gguf.js";

export function requantRows({ type, rows, cols, bytes }) {
  const q = quantizeQ8(dequantF32({ ggmlType: type, nElems: rows * cols, shape: [rows, cols] }, bytes));
  return { qs: q.qs, scales: new Uint8Array(q.scales.buffer, 0, Math.ceil((rows * cols / 32) * 2 / 4) * 4) };
}

const inWorker = typeof WorkerGlobalScope !== "undefined" && globalThis instanceof WorkerGlobalScope;
if (inWorker) {
  globalThis.onmessage = (ev) => {
    const { id, job } = ev.data;
    try {
      const r = requantRows(job);
      globalThis.postMessage({ id, ...r }, [r.qs.buffer, r.scales.buffer]);
    } catch (e) { globalThis.postMessage({ id, error: String(e?.message || e) }); }
  };
}

export class RequantPool {
  constructor(size = null) {
    const cores = globalThis.navigator?.hardwareConcurrency || 4;
    this.size = typeof Worker === "undefined" ? 0 : size ?? Math.max(1, Math.min(6, cores - 2));
    this.workers = []; this.idle = []; this.queue = []; this.jobs = new Map(); this.n = 0;
  }
  _spawn() {
    const w = new Worker(new URL("./requant.mjs", import.meta.url), { type: "module" });
    w.onmessage = (ev) => {
      const j = this.jobs.get(ev.data.id);
      this.jobs.delete(ev.data.id);
      this.idle.push(w); this._next();
      if (ev.data.error) j.reject(new Error(ev.data.error)); else j.resolve({ qs: ev.data.qs, scales: ev.data.scales });
    };
    // A worker that cannot start (an old browser without module workers, a strict
    // content policy) must not end the load: its jobs run on the page instead.
    w.onerror = () => { this.size = 0; for (const [id, j] of this.jobs) { this.jobs.delete(id); j.fallback(); } this._next(); };
    this.workers.push(w);
    return w;
  }
  _next() {
    while (this.queue.length) {
      if (!this.size) { const j = this.queue.shift(); j.fallback(); continue; }
      const w = this.idle.pop() || (this.workers.length < this.size ? this._spawn() : null);
      if (!w) return;
      const j = this.queue.shift(), id = ++this.n;
      this.jobs.set(id, j);
      // Handed over, not copied. A view into something larger is cut out first: posting
      // it as it is would clone everything it looks into.
      const v = j.job.bytes, bytes = v.byteLength === v.buffer.byteLength ? v : v.slice();
      w.postMessage({ id, job: { ...j.job, bytes } }, [bytes.buffer]);
    }
  }
  run(job) {
    return new Promise((resolve, reject) => {
      const fallback = () => { try { resolve(requantRows(job)); } catch (e) { reject(e); } };
      if (!this.size) return fallback();
      this.queue.push({ job, resolve, reject, fallback });
      this._next();
    });
  }
  close() { for (const w of this.workers) w.terminate(); this.workers = []; this.idle = []; this.size = 0; }
}
