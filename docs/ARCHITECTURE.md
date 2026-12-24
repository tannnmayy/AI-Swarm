# AI Swarm — Architecture Brief

> A complete technical reference for the project. Written to be read start to finish,
> or searched for one answer. Every number quoted here is produced by a test in this
> repository or by a recorded run; the provenance table near the end says which.
>
> **Team SE7EN** · Hack Summit 7.0 · AI & Automation track

---

## Contents

1. [What it is, in one page](#1-what-it-is-in-one-page)
2. [The core insight — why this is possible at all](#2-the-core-insight--why-this-is-possible-at-all)
3. [System map](#3-system-map)
4. [End-to-end walkthrough](#4-end-to-end-walkthrough)
5. [How the model is split](#5-how-the-model-is-split)
6. [How inference travels between devices](#6-how-inference-travels-between-devices)
7. [The scheduler](#7-the-scheduler)
8. [The engine](#8-the-engine)
9. [Fault recovery](#9-fault-recovery)
10. [Weight delivery](#10-weight-delivery)
11. [Deployment topology](#11-deployment-topology)
12. [Model ladder](#12-model-ladder)
13. [Tech stack, and why JavaScript](#13-tech-stack-and-why-javascript)
14. [Measured results and provenance](#14-measured-results-and-provenance)
15. [Honest limits](#15-honest-limits)
16. [Likely questions, with answers](#16-likely-questions-with-answers)
17. [File index](#17-file-index)

---

## 1. What it is, in one page

**Nobody's laptop can run a big language model. A room full of laptops can.**

AI Swarm turns the devices around you into one machine. You open a link in a browser
tab, share a 4-character room code, and your laptop, your friend's PC and a phone
become a single pipeline running one language model. No server, no install, no
Python, no CUDA, no API key. The model's weights are never fully present on any one
device, and the answer that comes out is identical to what a single big machine would
have said.

The one-line technical description:

> **Layer-pipeline parallelism over WebRTC data channels, with layer placement solved
> exactly from measured device speed and measured link latency, running as plain ES
> modules in a browser tab.**

### What is actually new here

Distributed LLM inference across consumer devices is not new — `exo` and `prima.cpp`
both do it, and `SwarmLLM` does it in the browser. The contribution is the
**scheduler**.

| | exo | prima.cpp | SwarmLLM | **AI Swarm** |
|---|---|---|---|---|
| Install | Python per node | Native binary | None | **None** |
| Layers placed by | pledged memory | measured, ILP solver | pledged memory | **measured cost, solved exactly** |
| Chain order | memory ring | fixed ring | join order | **solved over measured RTT** |
| Drops a device that hurts | no | yes | no | **yes** |
| Refuses to split when it should | no | yes | no | **yes** |
| Node leaves mid-answer | repartition | not claimed | not claimed | **heals in 13 s, measured** |

The problem with placing layers by *pledged memory in join order* is that neither
number tells you anything you need. Memory says what a device can **hold**, not how
fast it **computes**. Join order says nothing about how far a device sits from its
neighbours. So one throttled phone, or one peer on a distant network, sets the pace
for every token the room will ever produce.

AI Swarm measures both, and then solves the placement exactly: which devices
participate, in what order, with whom as host, holding which layers.

---

## 2. The core insight — why this is possible at all

A transformer is not a monolithic blob. It is a **stack of identical layers, applied
in sequence**:

```
token ──► [L0] ──► [L1] ──► [L2] ──► ... ──► [L27] ──► next token
```

Layer 5 cannot begin until layer 4 has finished. Normally that sequential dependency
is a limitation. Here it is the entire mechanism, because of **what passes between
two adjacent layers**:

> **One vector.** For Qwen3 0.6B: 1024 floating-point numbers — about **4 KB**.

That vector is the *hidden state*: the model's internal representation of the
sequence at that depth. It is not the weights, not the attention matrices, not the
KV cache. Just one skinny vector.

This produces a very favourable ratio:

| | Crosses the network |
|---|---|
| **Weights** | ~610 MB — but **once**, at load time, and each device fetches only its own slice |
| **Per token, for the rest of the session** | **~4 KB** |

4 KB per token over ordinary Wi-Fi is nothing. That is the whole reason this runs on
a venue network instead of an InfiniBand fabric.

### Why layer-split and not tensor-split

This is the single most important design decision in the project, and the most likely
interview question.

```
LAYER PARALLELISM  (what we do)
  device A: layers 0-13      device B: layers 14-27
  per token: 1 vector crosses, twice  ──►  2 one-way trips

TENSOR PARALLELISM  (what we do NOT do)
  both devices hold half of EVERY layer
  per token: 2 synchronisations PER LAYER × 28 layers  ──►  56 round trips
```

Tensor parallelism splits the matrices *inside* each layer, which means every layer
needs an all-reduce across devices before it can proceed. At 28 layers that is 56
round trips per token. On a 20 ms link that is 1.1 seconds per word before any
arithmetic happens. Tensor parallelism is correct inside one machine, over a PCIe or
NVLink bus; it is not viable over Wi-Fi.

Layer parallelism pays one one-way trip per boundary. That is the difference between
a working demo and an idea.

### The constraint is memory, not compute

A Q8_0-quantised 4 GB model needs 4 GB of RAM **held** for the whole time it runs.
Your laptop has 8 GB and Chrome is already using 6. The model does not fit — not
because the laptop is slow, but because it cannot *hold* the thing.

Split the holding across five devices and it fits. Each device is doing roughly 1/5
of the arithmetic too, but that was never the bottleneck.

---

## 3. System map

```
┌─────────────────────────────────────────────────────────────────────────┐
│  BROWSER TAB (one per device — this is the whole application)            │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │  room/room.js        the orchestrator — 1054 lines                  │ │
│  │  join · announce · plan · deal · generate · recover                 │ │
│  └───┬──────────┬──────────────┬──────────────┬──────────────┬────────┘ │
│      │          │              │              │              │          │
│  ┌───▼────┐ ┌───▼────────┐ ┌───▼────────┐ ┌───▼────────┐ ┌───▼───────┐ │
│  │ config │ │  mesh.js   │ │ scheduler/ │ │  engine/   │ │  models/  │ │
│  │        │ │  wire.js   │ │  probe.js  │ │ factory    │ │ registry  │ │
│  │ where  │ │            │ │  cost.js   │ │ gpu-adapter│ │ delivery  │ │
│  │ things │ │ WebRTC +   │ │  plan.js   │ │ cpu.mjs    │ │           │ │
│  │ live   │ │ framing    │ │            │ │ upstream/  │ │ where the │ │
│  │        │ │            │ │ who holds  │ │            │ │ weights   │ │
│  │        │ │ how bytes  │ │ what       │ │ the maths  │ │ come from │ │
│  │        │ │ move       │ │            │ │            │ │           │ │
│  └────────┘ └─────┬──────┘ └────────────┘ └────────────┘ └─────┬─────┘ │
│                   │                                            │       │
│  ┌────────────────────────────────────────────────────────────────────┐ │
│  │  qr.js (join codes) · awake.js (anti-throttle) · markdown.js (UI)  │ │
│  └────────────────────────────────────────────────────────────────────┘ │
└───────────────────┼────────────────────────────────────────────┼─────────┘
                    │                                            │
           ┌────────▼─────────┐                      ┌───────────▼──────────┐
           │  SIGNALLING      │                      │  WEIGHTS             │
           │  Cloudflare      │                      │  huggingface.co CDN  │
           │  Worker +        │                      │  (HTTP Range)        │
           │  Durable Object  │                      │       or             │
           │                  │                      │  local /models/      │
           │  introduces      │                      │  mirror (LAN/offline)│
           │  peers, then      │                      │                      │
           │  stops mattering │                      │                      │
           └──────────────────┘                      └──────────────────────┘
                    │
           ┌────────▼─────────┐
           │  STUN / TURN     │
           │  NAT traversal   │
           └──────────────────┘

  ═══ direct WebRTC peer links carry ALL activations, prompts and answers ═══
```

The five subsystems and their single responsibilities:

| Subsystem | Question it answers | Files |
|---|---|---|
| **Delivery** | Where do the weights come from, and can I trust this origin? | `models/delivery.mjs`, `models/registry.mjs` |
| **Mesh** | How do devices find each other and move bytes? | `room/mesh.js`, `room/wire.js` |
| **Scheduler** | Who participates, in what order, holding which layers? | `scheduler/probe.js`, `cost.js`, `plan.js` |
| **Engine** | Actually perform the arithmetic | `engine/factory.mjs`, `gpu-adapter.mjs`, `cpu.mjs` |
| **Room** | Orchestrate all of the above, and heal when it breaks | `room/room.js` |

---

## 4. End-to-end walkthrough

A timeline of one device, from opening the link to a word appearing.

```
 t=0    PAGE LOAD
        room/config.js
          resolution order: URL hash (#signal=, #src=)
                          → window.SWARM_CONFIG
                          → ./swarm-config.json
                          → built-in defaults
          learns: signalling URL, delivery preference, ICE servers

 t+     DELIVERY RESOLUTION                        models/delivery.mjs
        probe each candidate origin with  Range: bytes=0-3
        require 206 AND the four bytes spell "GGUF"
          ↳ catches the SPA-fallback failure: a static host that
            answers 200 with an HTML page, which looks fine until
            the GGUF parser chokes 600 MB later

 t+     MODEL SPEC                                 engine/gpu-adapter.mjs
        fetch Range: bytes=0-16MiB   (header only, never the payload)
        parse metadata + tensor table
          ↳ now we know every tensor's name, shape and byte offset
        build the scheduler's cost model from REAL per-layer byte sizes
        load the tokenizer

 t+     CAPABILITY GATE                            room/room.js detectCaps()
        request a WebGPU adapter → { webgpu, shaderF16 }
        no WebGPU ⇒ this device announces canRun: false and is never
        dealt layers (rather than joining and then hanging the room)

 t+     MESH CONNECT                               room/mesh.js
        websocket → signalling → "welcome" + current roster
        newcomer OFFERS to everyone present; members only ANSWER
          ↳ glare avoided by rule, not by rollback
        per link: two negotiated channels
            ctrl (id 1)  JSON control + RTT probe
            wire (id 77) binary activation frames

 t+     PROFILE                                    scheduler/probe.js
        run a real matvec (1536 × 576, sized to leave L2 cache)
        → median of 5 windows → MACs/second → ms-per-layer
          ↳ measured, not inferred from a device name or core count

 t+     ANNOUNCE (every 4 s, forever)
        { name, msPerLayer, pledgeBytes, rtt: {...}, canRun }

 ───────────────────  someone presses START  ───────────────────

 t+     PLAN                                       scheduler/plan.js
        search EVERY subset × chain order × host choice × layer cut
        score each with predict(); pick the minimum ms/token
        if the planner elects a different host → hand off

 t+     DEAL                                       room/room.js _deal()
        → each worker:  { t:"deal", model, maxSeq, range:[16,28],
                          next:"p2x9", host:"p1a4" }
        → each dropped device: { t:"stand-by", why: "..." }

 t+     LOAD                                       engine/factory.mjs
        range-fetch ONLY the assigned tensors
        cache by (url, byteOffset, byteLength)
        measured: worker 191.4 MB, host 413 MB — not 610 MB each

 t+     CALIBRATE
        re-time on REAL layers, re-announce
          ↳ the synthetic estimate said ~22 ms/layer; reality said 2.6.
            That correction is gossiped so the planner is not working
            from a lie on the next re-plan.

 ───────────────────  you type a prompt  ───────────────────

        if not host → send { t:"ask", prompt } to the host
        host: apply ChatML template → tokenize → one lap per token
        every token is broadcast { t:"token" } to every screen
```

---

## 5. How the model is split

Three stages. Each is more literal than people expect.

### Stage 1 — read the file's index, not the file

The model ships as a single **GGUF** file (~610 MB for Qwen3 0.6B at Q8_0). GGUF is
laid out like a book with its index at the front: metadata and a **tensor table**
first, then the weight payload.

`engine/gpu-adapter.mjs` fetches only the index:

```js
const HEADER_PROBE_BYTES = 16 * 2 ** 20;                       // 16 MiB
fetch(url, { headers: { Range: `bytes=0-${HEADER_PROBE_BYTES - 1}` } });
```

16 MB out of 610 MB, and the result gives **every tensor's name, shape and exact byte
offset within the file**. From that, `modelSpecFromGGUF()` computes real per-layer
byte sizes — summed from the file's own tensor lengths, not estimated from a
"bytes per weight" constant. That matters: Q8_0 and Q4_0 store weights in blocks with
a scale factor attached, and a naive `params × bpw` guess is wrong by a few percent,
which is exactly enough to make a device run out of memory mid-load.

There is a deliberate loud failure here:

```js
if (res.status !== 206) {
  throw new Error(`server ignored the Range request for ${url} (got a full ${res.status}) — ` +
    "range-fetch is required so a device only downloads its own assigned layers");
}
```

If the server will not honour ranges, the whole architecture is void — so it fails at
16 MB rather than silently at 610 MB × N devices.

One subtlety worth knowing: a `416` response is treated as **proof the server
supports Range**, not as a failure. A real multi-GB GGUF is never smaller than the
probe window, but a test fixture is, and a spec-compliant server answers 416 rather
than clamping. In that case "the whole file is the header" is the correct reading.

### Stage 2 — decide who holds what

`scheduler/plan.js:75 allocate()` is a dynamic program over cut points. The whole
idea is one line:

> **`dp[i][l]` = the cheapest way to cover the first `l` layers using the first `i`
> devices of the chain.**

Fill the table smallest-first, each cell reusing answers already computed, then walk
backwards through `take[][]` to read off the cuts.

```js
for (let i = 0; i < n; i++) {
  const ms = chain[i].msPerLayer;
  const cap = caps[i];
  for (let l = 0; l <= L; l++) {
    const base = dp[i][l];
    if (base === INF) continue;
    const most = Math.min(cap, L - l);
    for (let c = 1; c <= most; c++) {
      if (L - (l + c) < n - i - 1) break;        // leave ≥1 layer for everyone after me
      const cost = base + ms * (W[l + c] - W[l]) + BALANCE_EPS * c * c;
      if (cost < dp[i + 1][l + c]) { dp[i + 1][l + c] = cost; take[i + 1][l + c] = c; }
    }
  }
}
```

Complexity **O(n · L²)**. For a room of six and 28 layers that is a few thousand
operations — microseconds.

**Worked example.** 28 layers; laptop measured at 2.6 ms/layer, PC at 3.4 ms/layer:

| Split | Predicted compute |
|---|---|
| **20 / 8** | 20×2.6 + 8×3.4 = **79.2 ms** ← chosen |
| 16 / 12 | 16×2.6 + 12×3.4 = 82.4 ms |
| 14 / 14 (even) | 14×2.6 + 14×3.4 = 84.0 ms |

Note what this is **not**: not even, and not proportional to memory. Proportional to
*measured speed*.

Three guards in this function:

- **`layerCap()`** — no device is given more layers than it can physically hold. If
  total capacity across the chain is under `L`, `allocate` returns `null` and that
  arrangement is never considered. This is how the system *refuses to split when it
  should*.
- **every device takes ≥ 1 layer** — a device holding zero layers pays its network
  hops for no work, which is strictly worse than not being in the chain. Removing it
  is the subset search's job, not the allocator's.
- **`BALANCE_EPS * c * c`** — the tie-break. With a purely linear objective, two
  equally fast devices make `[1, 1, 28]` and `[10, 10, 10]` cost *exactly* the same,
  and a plain DP returns whichever it happened to try first. They are not equally
  good: the lopsided one puts 28 layers of memory on one device and collapses if that
  device turns out slightly slower than measured. A small penalty on the sum of
  squared loads prefers balance among ties. At `1e-6` with a worst-case penalty
  spread of ~L² = 900, the largest possible influence is 9e-4 ms — far below any
  difference worth acting on, so it can never outvote a real speed difference.

The function reports the **true** predicted cost, not the tie-broken one it minimised:

```js
let costMs = 0;
for (let i = 0, l = 0; i < n; i++) { costMs += chain[i].msPerLayer * (W[l + counts[i]] - W[l]); l += counts[i]; }
```

### Stage 3 — each device downloads only its own bytes

The host sends each worker exactly this (`room/room.js:739 _deal()`):

```js
this.mesh.send(p.chain[i], {
  t: "deal",
  model: this.model,
  maxSeq: this.spec.maxSeq,
  range: p.ranges[i],                                    // [16, 28) — "you own these"
  next: i + 1 < p.chain.length ? p.chain[i + 1] : null,  // "forward to this peer"
  host: this.id,                                         // "...or back to me if last"
});
```

The worker looks up layers 16–27 in the tensor table and range-fetches only those
bytes (`engine/gpu-adapter.mjs:231 openRange()`):

```js
const key = `${url}?range=${info.byteOffset}-${info.byteOffset + info.byteLength - 1}`;
// cache hit? verify the length, else delete and refetch
const res = await fetch(url, { headers: { Range: `bytes=${info.byteOffset}-${info.byteOffset + info.byteLength - 1}` } });
if (buf.byteLength !== info.byteLength) throw new Error(`${info.name}: expected ${info.byteLength} bytes, got ${buf.byteLength}`);
```

Two details that matter:

- **The cache key is `(url, byteOffset, byteLength)`** — not a friendly model name. A
  truncated or stale entry therefore cannot be silently reused as though it were a
  different range or a different build of the model.
- **The length is verified on both paths** — cache hit and network fetch. A short
  read throws rather than loading garbage into the GPU.

Measured on the real deployed two-device run: **worker pulled 191.4 MB, host pulled
413 MB** of a 610 MB model. The host pays more because it additionally carries the
embedding table and the LM head.

Devices the planner excluded are told so with a reason, rather than left wondering:

```js
for (const id of p.dropped) this.mesh.send(id, { t: "stand-by", why: "..." });
```

---

## 6. How inference travels between devices

### The shape of one token

```
    YOU TYPE: "Why is the sky blue?"
         │
         │  (if you are not the host: { t:"ask", prompt } → host)
         ▼
    ┌──────────────────── HOST ────────────────────┐
    │  apply ChatML template, tokenize             │
    │  embed(tokenId, pos)                         │
    │  run MY layers 0-15                          │
    └────┬─────────────────────────────────────────┘
         │   4096 bytes  (1024 × f32)
         ▼
    ┌─────────────────── WORKER ───────────────────┐
    │  looksBad(x)?  → reject                      │
    │  run MY layers 16-27                         │
    └────┬─────────────────────────────────────────┘
         │   4096 bytes back  ({ t:"hidden-ret" })
         ▼
    ┌──────────────────── HOST ────────────────────┐
    │  final norm → LM head matvec → sample        │
    │  → "Because"                                 │
    │  broadcast { t:"token" } to every screen     │
    └──────────────────────────────────────────────┘

    repeat: one lap per token.
    measured: median lap 49.5 ms · 5.44 tok/s · 144 tokens
```

### The host's loop

`room/room.js:862 _step()` — the entire token lap:

```js
async _step(tokenId, pos) {
  let x = await this.engine.embedRun(tokenId, pos);        // embed + my layers
  if (this.next) {
    if (this._deadPeers.has(this.next)) throw new Error(`${this.next} already left the chain`);
    const t0 = performance.now();
    x = await new Promise((resolve) => {
      this.waiting.set(pos, resolve);                      // park the lap, keyed by position
      this.mesh.sendFrame(this.next, { t: "hidden", pos, data: packWire(x, this.wireEnc) });
      setTimeout(() => { if (this.waiting.has(pos)) { this.waiting.delete(pos); resolve(null); } }, 20000);
    });
    if (!x) throw new Error("the chain did not answer in time");
    this.stats.hops.push(performance.now() - t0);
  }
  return await this.engine.headFromHidden(x);              // → logits
}
```

The host **parks a promise keyed by token position**, fires the vector into the mesh,
and yields. When `hidden-ret` arrives for that position, the promise resolves and the
lap continues. Keying by `pos` is what prevents two laps being confused.

### The worker's loop

`room/room.js:551 _onFrame()`:

```js
// t === "hidden"
const x = unpackWire(f.data, f.enc);
if (looksBad(x)) { /* reject loudly */ }
const out = await this.engine.runHidden(x, f.pos);
if (this.next) this.mesh.sendFrame(this.next,   { t: "hidden",     pos: f.pos, data: packWire(out, this.wireEnc) });
else           this.mesh.sendFrame(this.hostId, { t: "hidden-ret", pos: f.pos, data: packWire(out, this.wireEnc) });

// t === "hidden-ret"  (host only)
const resolve = this.waiting.get(f.pos);
if (resolve) { this.waiting.delete(f.pos); resolve(unpackWire(f.data, f.enc)); }
```

A worker has no idea whether it is second or fifth in the chain. It knows only
`range`, `next` and `host`. That is deliberate — it makes the chain a linked list the
host can re-wire during recovery without any worker needing a global view.

### The wire format — `room/wire.js`

You cannot simply `channel.send(vector)`. Three problems get solved here.

#### Problem 1 — precision, and a property worth protecting

The obvious move is to send f16 and halve the bytes. We deliberately do **not**, when
f32 is free:

```js
export const SLICE_BYTES = 4600;
const HDR = 24;

export function chooseEncoding(dim) {
  const per = SLICE_BYTES - HDR;                              // 4576
  return Math.ceil((dim * 4) / per) === Math.ceil((dim * 2) / per) ? "f32" : "f16";
}
```

The reasoning: **latency on a hop is determined by how many SCTP send opportunities
the frame needs, not by its size.** If f32 and f16 both fit in one slice, f16 buys
nothing — and f16 is *lossy*. Lossy activations mean a room that splits at layer 14
produces a **different sentence** from a room that splits at layer 16, from the same
prompt. That silently destroys the one property most worth guaranteeing: *a split
answer equals the single-device answer.*

| Model | hidden dim | f32 | f16 | chosen |
|---|---|---|---|---|
| SmolLM2 135M | 576 | 2304 B → 1 slice | 1 slice | **f32** — costs nothing |
| Qwen3 0.6B | 1024 | 4096 B → 1 slice | 1 slice | **f32** — costs nothing |
| Qwen3 1.7B | 2048 | 8192 B → 2 slices | 1 slice | **f16** — earns its loss |

So for the demo model the output is **bit-identical** to running solo. Not "close" —
identical, and asserted by `tests/split.test.mjs` (11/11).

#### Problem 2 — slicing, and the number 4600

WebRTC data channels run over **SCTP**. Chrome's `dcSCTP` implementation releases at
most **~4 packets per send opportunity** and opens with a **~12 KB congestion
window**. A single message larger than roughly 4–5 KB therefore costs an **extra
round trip on every hop** — on a 100 ms link that is ~200 ms per token, which dwarfs
anything the GPU kernels could win back.

Cutting every frame to under four packets keeps a hop at **one one-way trip**:

```js
export const SLICE_BYTES = 4600;          // ~4 SCTP packets of 1150 B payload
```

That one constant is worth more to end-to-end latency than most of the kernel code.
It is also why `scheduler/cost.js` can model a hop as `rtt / 2 + serialize` rather
than a full round trip.

#### Problem 3 — framing

Every slice carries a 24-byte header:

```
 byte  0    2     3      4          8       12    14      16       18    20
      ┌────┬─────┬──────┬──────────┬───────┬─────┬───────┬────────┬─────┬──────────┐
      │"AS"│kind │flags │  msgId   │  pos  │  n  │slice k│nSlices │ rsv │ byteLen  │
      │ u16│ u8  │ u8   │   u32    │  u32  │ u16 │  u16  │  u16   │ u16 │   u32    │
      └────┴─────┴──────┴──────────┴───────┴─────┴───────┴────────┴─────┴──────────┘
      └──────────────────────── 24 bytes ─────────────────────────────────┘
                                                      then up to 4576 B of payload
```

| Field | Purpose |
|---|---|
| `"AS"` (0x4153) | magic — reject anything that is not ours |
| `kind` | `hidden`, `hidden-b`, `hidden-ret`, `hidden-ret-b` |
| `flags` bit 1 | **payload is f32, not f16.** The receiver is *told* the encoding rather than negotiating it, so peers running different precisions interoperate with zero handshake |
| `msgId` | reassembly identity |
| `pos` | which token this is — prevents laps being confused |
| `k` / `nSlices` / `byteLen` | reassembly bookkeeping |

#### Reassembly, and why it is paranoid

```js
if (rs.done.has(id)) return null;        // late slice of a message already delivered
if (r.seen[k])       return null;        // duplicate slice
```

The reassembler remembers the **last 256 completed message ids**. Ordered-reliable
channels do not duplicate — but the striping path deliberately is **not**
ordered-reliable, and a double-delivered activation would advance the model's
recurrent state twice, producing wrong output that is extremely hard to attribute.

And if a slice is lost permanently, half-built messages older than 30 s are evicted
once more than 64 are outstanding, so a dropped packet cannot pin memory forever.

#### The NaN guard

```js
export function looksBad(a) {
  if (!a.length) return true;
  for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return true;
  return false;
}
```

A single NaN loose in a hidden state poisons every downstream layer and surfaces as
garbage text **three hops later**, by which point attributing it is miserable. So
every arriving vector gets a **full** scan.

The traditional optimisation is a strided spot-check. It is rejected here on purpose:
at 576–5120 floats a full scan costs single-digit **microseconds** against a network
hop measured in **milliseconds**, and a stride silently misses exactly the
single-element corruption that is hardest to debug. Not a trade worth making.

---

## 7. The scheduler

This is the part that constitutes the contribution, so it is worth being precise
about.

### Inputs

| Input | Where it comes from | Why not something else |
|---|---|---|
| `msPerLayer` | **measured** — `scheduler/probe.js` runs a 1536×576 matvec, takes the **median of 5 windows**, converts to MACs/s, scales by the model's known MACs per layer | A device name, core count or memory size cannot distinguish a throttled laptop from a fast phone — and thermal state changes the answer minute to minute on exactly the devices that matter |
| `rtt(a, b)` | **measured** — RTT probe on the `ctrl` channel, gossiped every 4 s | Join order says nothing about distance |
| `pledgeBytes` | **the user's slider** | Browsers deliberately hide real memory to resist fingerprinting, so there is no honest way to ask. Pledging is also the socially correct answer — nobody should hand a web page their whole laptop. `navigator.deviceMemory` (Chrome only, coarse) seeds a sane default |
| `canRun` | WebGPU adapter request | A device with no WebGPU must be excluded *before* it is dealt layers, not after it hangs the room |

Taking the **median** rather than the mean is deliberate: one GC pause or scheduler
hiccup should not define a device's speed for the rest of the room's life.

### The cost model — `scheduler/cost.js`

```js
totalMs = computeMs + hopMsTotal + hostMs

// one hop, one way: half the round trip plus the time to push the bytes.
// Slicing keeps a hop to a single one-way trip, so this does NOT carry the
// extra round trip an unsliced 10 KB send would pay.
hopMs(spec, rttMs, linkMbps) = rttMs / 2 + (spec.wireBytes * 8) / (linkMbps * 1e6) * 1000

// what the host does that nobody else can: embed, final norm, LM head matvec, sampling
hostOverheadMs(spec, hostMsPerLayer) = spec.headRatio * hostMsPerLayer
```

And critically, in `predict()`:

```js
const to = chain[(i + 1) % chain.length];   // the last worker hops back to the host
```

The chain is a **cycle**. `k` workers therefore pay **k+1 hops**, not k. Forgetting
the return hop is the most common way to build a scheduler that over-recruits.

### The search — `scheduler/plan.js:277 planOptimal()`

```js
for (let mask = 1; mask < 1 << n; mask++)   // EVERY subset of devices
```

For each subset:

1. **Order the chain** — `bestTour()`, exact Held-Karp minimum-cost Hamiltonian
   cycle, **O(2ⁿ n²)**.
2. **Try each device as host** — hosts need the embedding table and the LM head, so
   `canHost()` excludes devices that cannot hold them.
3. **Cut the layers** — `allocate()`, the DP above, **O(n L²)**.
4. **Score it** — `predict()`.

Keep the minimum. Two decompositions make this tractable and exact:

> **The chain is a cycle, and a cycle's cost does not depend on where you start.**
> So the tour is solved **once per subset** and reused for every host choice within
> it.

> **With uniform per-layer cost — true for every dense model, including this one —
> the layer allocation depends only on *which* devices are present, not their
> order.** So ordering and allocation separate cleanly, and each is solved exactly.

No solver dependency. `prima.cpp`'s Halda needs an ILP solver and reports 10–12 ms;
this runs in single-digit milliseconds for a room of six.

Rooms larger than `EXACT_LIMIT = 12` fall back to nearest-neighbour + 2-opt for the
tour, because 2¹² subsets × Held-Karp is still milliseconds but the growth is
exponential, and a hung planner during a demo is worse than a slightly suboptimal
chain.

### Why it sometimes drops your phone

Because the subset search considers the room *without* that phone. If the extra
hop (`rtt/2` each way, plus the return hop) costs more than the compute the phone
contributes, the smaller subset wins on predicted ms/token.

`explain()` (`scheduler/plan.js:323`) writes that reasoning out in English — because
*"why did it drop my phone"* is the first question asked on a stage. It is the `why`
list rendered in the UI, and it covers the solo case too:

```js
why.push(`Running solo. Splitting would add hops without reducing total compute,
          because decode is a sum of stages, not a max.`);
```

That sentence is the key intuition about pipeline parallelism at batch size 1: with
one token in flight there is nothing to overlap, so splitting cannot reduce total
compute — it can only move it. Splitting is worth it when the model does not
otherwise **fit**, or when a slow host can shed layers onto a faster peer.

### Five strategies, switchable live

```js
export const STRATEGIES = ["solo", "even", "memory", "compute", "optimal"];
```

| Strategy | What it is |
|---|---|
| `solo` | everything on the fastest capable device — the honest ceiling |
| `even` | equal split, join order — the naive baseline |
| `memory` | proportional to memory, sorted by memory descending — **what exo does** |
| `compute` | proportional to measured speed, join order — network-blind |
| `optimal` | subset + chain order + layer cut + host, solved exactly |

`memory` is a faithful reproduction of exo's documented ring memory-weighted
partitioning — implemented properly and given the same feasibility repair as
everything else, specifically **not** a strawman. That matters: it means showing
`optimal` beating it is a **measurement, not an argument**. `compareAll()` runs all
five on the same room and the UI exposes the dropdown, so the comparison can be run
live.

---

## 8. The engine

### The four-call contract

`engine/factory.mjs` is the only place the room asks for an engine. It never imports
a concrete engine directly.

```
  Room runtime
      │  one simple, stable async contract
      ▼
  createEngine ── "cpu-smollm"  ──► CpuEngine           (engine/cpu.mjs)
      │
      ├────────── "dense-gguf"  ──► GpuEngineAdapter    (engine/gpu-adapter.mjs)
      │                                 └─► upstream DenseEngine + WGSL kernels
      │
      └────────── "qwen35-gguf" ──► not vendored — throws a typed error
```

Every engine satisfies the same four calls:

| Call | Who uses it | What it does |
|---|---|---|
| `embedRun(tokenId, pos)` | **host only** | token → embedding → run my layers |
| `runHidden(x, pos)` | **workers** | run my layers on an incoming hidden state |
| `headFromHidden(x)` | **host only** | final norm → LM head → logits |
| `reset()` | all | clear the KV cache for a new conversation |

Plus `layerCount`, `bytesLoaded`, `maxSeq` and `cache`, which the room reads for
progress and UI.

This contract is why the room does not care whether a given device is running the
CPU engine or the WebGPU one, and why a worker needs no global view of the chain.

### What is imported vs. authored

Be precise about this in an interview. `engine/upstream/` contains a vendored
`DenseEngine` and its **WGSL compute shaders**, attributed in `UPSTREAM.md` and
`THIRD_PARTY_NOTICES.md`. The work in this repository around them is:

- `engine/gpu-adapter.mjs` (424 lines) — GGUF header parsing, descriptor and
  quantisation validation, layer-range validation, range-fetch with a byte-exact
  cache, and adapting the upstream engine to the four-call contract **including
  partial layer ranges**, which the upstream engine does not natively express.
- WebGPU device management — `requiredLimits`, `maxStorageBufferBindingSize`,
  device-loss handling, `pushErrorScope("out-of-memory")`.
- Validation that the result is correct: whole-model and split-across-two-instances
  both match an independent CPU reference to **1.1e-7 relative error**, bit-exact at
  f32/Q8/Q4 on real hardware. Reports in `docs/gpu-reports/`.

`qwen35-gguf` deliberately throws a *typed, specific* error rather than a generic
"unsupported model" — because the reason is architectural (hybrid Gated-DeltaNet
blocks, which the scheduler's uniform-layer cost model does not express), not a
missing URL, and it must not look like something a config change would fix.

### Partial layer ranges and the KV cache

The thing that makes a split engine instance different from a whole one: it holds
layers `[lo, hi)` and keeps a KV cache **only for those layers**. The cache is sized
from `maxSeq`, which arrives in the `deal` message, so every device agrees on the
context window.

This is also the reason a device cannot simply hand its layers to a peer when it
leaves — see [Fault recovery](#9-fault-recovery).

---

## 9. Fault recovery

### Why it is hard — the KV cache

Every attention layer keeps a running memory of every token seen so far: the K and V
projections. That memory lives **on whichever device holds that layer**.

So when a device leaves:

```
    before                              after a worker leaves
  ┌──────┐   ┌────────┐               ┌──────┐
  │ host │──►│ worker │               │ host │──► ??? layers 16-27 orphaned
  │ 0-15 │◄──│ 16-27  │               │ 0-15 │    and their KV cache is GONE
  └──────┘   └────────┘               └──────┘
   KV for      KV for                  KV for
   0-15        16-27                   0-15  ← still valid!
```

You cannot just reassign layers 16–27 to someone else, because their cache would be
**empty** while the conversation is 58 tokens in. The model would be mid-sentence
with amnesia, and the output would quietly diverge.

### The sequence — `room/room.js:822 _recover()`

```
1.  "left" event → _deadPeers.add(id)
    any in-flight lap waiting on that peer fails immediately
    (rather than waiting out the 20 s timeout)

2.  RE-PLAN over the survivors
    it is a different room now: different subset, possibly a
    different chain order, possibly a different layer cut.
    It may recruit a device it had earlier stood down.

3.  RE-DEAL with { replay: true }
    every worker clears its cache when it handles `deal`

4.  REPLAY the conversation so far           room/room.js:792 _replay()
    re-run the real tokens through the real chain. This is the
    ONLY way to rebuild a KV cache — there is no shortcut, because
    the cache IS the result of having run those tokens.

5.  RESUME from the same position
```

### Two subtleties worth quoting

**Replay is idempotent.** Re-running position 7 with the same token writes the same K
and V that a device already had, so devices which kept their range are unharmed by
the replay. That is what makes a partial re-deal safe.

**Replay deliberately does not broadcast a reset first.** From the code comment:

> Every worker already cleared its cache when it handled `deal`, and control messages
> travel on a *different data channel* from activations — so a reset sent here could
> arrive **after** the first replayed frame and wipe the very state it was meant to
> prepare.

That is a genuine ordering hazard of using two channels, and the fix is to rely on
the `deal` handler's clear rather than to add a second one.

### The measured result

A worker was dropped **58 tokens into an answer**. The room re-planned, recruited a
device it had earlier stood down, replayed 58 tokens, and **recovered in 13.1 s** —
finishing the sentence it was in the middle of.

That last clause is the property that matters. A room that "survives" a failure by
quietly producing *different* text has not recovered — it has started a different
conversation and hidden that from the user. `tests/recovery.test.mjs` (13/13) asserts
the continuation, not just the absence of a crash.

### What cannot be recovered

Losing the **host** is explicitly unrecoverable (`host-lost`). The host holds the
conversation history, the tokenizer, the embedding table and the LM head. There is no
peer with the state to take over.

---

## 10. Weight delivery

`models/delivery.mjs` + `models/registry.mjs`.

### Two origins per model

```
  ┌─────────────────────────────────────────────────────────┐
  │  resolveDelivery(descriptor, { prefer, carries })        │
  │                                                          │
  │  candidates, in preference order:                        │
  │    "upstream" → huggingface.co/<repo>/resolve/<rev>/...  │
  │    "mirror"   → ./models/<id>/...  (LAN / offline)       │
  │                                                          │
  │  probe each:  Range: bytes=0-3                           │
  │    require 206  AND  bytes === "GGUF"                    │
  │                                                          │
  │  last candidate is taken unprobed (nothing to fall back  │
  │  to, so a failure should surface as a real load error)   │
  │  failed resolutions are NOT cached                       │
  └─────────────────────────────────────────────────────────┘
```

The `prefer` value comes from the build: a CDN build sets `delivery: "upstream"`
because it has no `/models/` directory and probing for a mirror is a request that can
only ever 404. A LAN bundle sets `"mirror"` because the weights are right there and
the internet may not be.

### Why the magic-byte check exists

Requiring `206` alone is not enough. A static host with an SPA fallback happily
answers `200` with an HTML page for any path, including a missing `.gguf`. That looks
like a successful fetch right up to the point where the GGUF parser chokes — several
hundred megabytes later, on a device that is not the one you are debugging on.
Checking that the first four bytes spell `GGUF` catches it in four bytes.

### Provenance

`models/registry.mjs` carries a `PROVENANCE` table: for each model, the HF repo,
pinned revision, filename, byte length, SHA-256, base repo/revision, and mirror
directory. `tools/verify-delivery.mjs` re-checks the live URLs against those recorded
values.

One trap discovered here and worth knowing: Hugging Face serves **two different
hashes**. `X-Linked-ETag` is the SHA-256 of the file and is present on the
**pre-redirect** response; `X-Xet-Hash` appears **post-redirect** and is a different
thing entirely. Comparing the Xet hash to the recorded SHA-256 makes every model look
corrupted. The fix is `redirect: "manual"`:

```js
fetch(url, { redirect: "manual" })   // so X-Linked-ETag is readable
```

Last recorded run: **39 passed / 0 failed** across the ladder
(`docs/delivery/2026-09-10-upstream-verification.json`).

### Caching

Range fetches are cached through the **Cache API**, keyed by
`(url, byteOffset, byteLength)`. A second join downloads nothing. Cache writes are
wrapped in try/catch because private browsing mode and quota exhaustion both throw,
and neither should fail a load.

---

## 11. Deployment topology

The application splits cleanly into two halves that scale completely differently.

```
┌───────────────────────────────┐     ┌──────────────────────────────────┐
│  STATIC SITE                  │     │  SIGNALLING SERVICE              │
│  Cloudflare Pages             │     │  Cloudflare Worker +             │
│                               │     │  Durable Object (one per room)   │
│  HTML + ES modules + 1 JSON   │     │                                  │
│  no bundler, no transpile,    │     │  WebSocket Hibernation API:      │
│  no SSR — because there is    │     │  state.acceptWebSocket()         │
│  nothing to bundle. The room  │     │  ws.serializeAttachment()        │
│  runs as native modules.      │     │                                  │
│                               │     │  room chosen via ?room=CODE      │
│  built by                     │     │  (the DO must be selected        │
│  tools/build-static.mjs       │     │   BEFORE the upgrade)            │
└───────────────────────────────┘     └──────────────────────────────────┘
          │                                        │
          └────────── swarm-config.json ───────────┘
                      names the signalling URL and
                      the ICE endpoint; editing it
                      re-points a built site with
                      no rebuild
```

### The build is a module-graph walk, not a file list

`tools/build-static.mjs` walks the ES module graph from the HTML entry points. A
hand-maintained file list produces a deployment that 404s on a device that is not the
one it was built on. Anything the graph reaches is copied; anything it does not is
left behind — which is how `tests/`, `tools/` and the multi-GB `models/` directory
stay out of a CDN build without a deny list to keep in sync.

It also **fails the build** on two things a browser cannot resolve:

```js
if (spec.startsWith("node:") && !dynamic) problems.push(`${rel} statically imports "${spec}" — a Node builtin cannot load in the browser`);
else if (bare) problems.push(`${rel} imports the bare specifier "${spec}" — a static build has no resolver for it`);
```

*Dynamic* `node:` imports are allowed, because `await import("node:fs/promises")`
behind a `typeof window === "undefined"` guard is the established dual-target idiom
here (`engine/cpu.mjs`, `tools/tokenizer.mjs` both read a file in Node and fetch a
URL in the browser). A browser never evaluates that branch. The same specifier as a
*static* import would load at parse time and break the page.

### Two build modes

```bash
npm run build        # CDN: weights from Hugging Face, delivery: "upstream"
npm run build:lan    # LAN/offline bundle: carries models/, delivery: "mirror"
```

A LAN bundle writes the list of models it actually carries into
`swarm-config.json`, because the registry declares a mirror path for *every* model in
the ladder — without that list, a bundle carrying one model would still offer the
other four and 404 on whichever one somebody picked.

### Cache policy

`tools/static.mjs` serves `models/*` (non-`.js`) as **immutable** — content-addressed
weight shards never change — and everything else as `no-store`. The `.mjs` exclusion
is load-bearing: an earlier version marked `models/*.mjs` immutable too, and browsers
then ran stale module code against a freshly deployed site.

### Known deployment traps

| Trap | Why |
|---|---|
| **Both WebGPU and WebRTC require a secure context** | Plain `http://192.168.x.x` gives you neither, and the failure looks exactly like *"this phone has no WebGPU"*. The dev server therefore serves TLS with the LAN IP in the certificate's **SAN** — iOS checks the SAN, not the common name, so `npm run cert` is the first command at a new venue |
| **Origin allowlist ordering** | `ws` completes the handshake before a later `upgrade` listener can reject it. The check has to live in `verifyClient` |
| **`SIGNAL_ALLOW_ORIGIN` must name the origin you actually serve from** | Pointing it at a per-deployment hash URL while serving from the alias produces a 403 that looks like a signalling outage |

---

## 12. Model ladder

`models/registry.mjs`. Every descriptor carries an **honest status tag**, both origins
it can be served from, and a capability gap note where one exists.

| id | label | layers | status | notes |
|---|---|---|---|---|
| `smollm2-135m` | SmolLM2 135M · CPU | 30 | **verified** | mirror-only — shards are built locally by `npm run model`; carries a `mirrorOnlyReason` |
| `qwen3-0.6b` | Qwen3 0.6B · Q8_0 | 28 | **verified** | the demo model. hidden 1024 ⇒ f32 wire ⇒ bit-exact split |
| `qwen3-1.7b` | Qwen3 1.7B · Q8_0 | — | **verified** | hidden 2048 ⇒ f16 wire |
| `qwen3-4b` | Qwen3 4B · Q8_0 | — | **experimental** | blocked on a second GPU |
| `qwen3.8-27b` | Qwen 3.8 27B · Q4_0 (hybrid) | — | **planned** | roadmap entry, **no engine vendored**. Hybrid Gated-DeltaNet blocks; `createEngine` throws a typed architectural error |

The status tags are not decoration. `capabilityGap()` and the `planned` tag exist
specifically so the UI cannot present a roadmap entry as something a config change
would enable.

---

## 13. Tech stack, and why JavaScript

### The stack

| Layer | Technology |
|---|---|
| Runtime | the browser — plain ES modules, **no bundler, no transpile step, no framework** |
| Compute | **WebGPU** + WGSL compute shaders (vendored `DenseEngine`), CPU fallback in `engine/cpu.mjs` |
| Transport | **WebRTC** data channels over SCTP; STUN/TURN for NAT traversal |
| Signalling | **Cloudflare Worker + Durable Object** (WebSocket Hibernation API), or `ws` in Node for local dev |
| Weights | **GGUF**, Q8_0/Q4_0, delivered by **HTTP Range** requests from the Hugging Face CDN, cached via the **Cache API** |
| Static hosting | Cloudflare Pages |
| Dev/test | Node 20+, `node:test`-style assertions, **295 tests**, zero runtime dependencies beyond `ws` and `pptxgenjs` (the latter only for building the deck) |

### Why not Python

This is a design decision, not a limitation, and it is worth answering crisply.

**1. The install is the product.** The pitch is *"open a link and your device joins
the swarm."* exo requires Python plus dependencies on every node; prima.cpp requires
a native binary per platform. Both are reasonable for a lab and fatal for a room of
strangers at a hackathon. The browser is the only runtime already present on every
device in that room — phones included.

**2. The APIs this needs are browser APIs.**

- **WebGPU** is how you get at a phone's GPU without an install. There is no Python
  path to an iPhone's GPU from a stranger's device.
- **WebRTC** is how two devices behind different NATs reach each other directly. A
  Python node would need an open port, a firewall exception, or a relay you operate.
  WebRTC's ICE/STUN/TURN machinery solves hole-punching as a platform feature.
- **Cache API + HTTP Range** give per-tensor caching keyed by byte range, for free.

**3. The compute is not in JavaScript anyway.** The arithmetic runs in WGSL compute
shaders on the GPU. JavaScript orchestrates — scheduling, framing, transport — which
is control-plane work measured in microseconds against network hops measured in
milliseconds. The language of the orchestrator was never on the critical path.

**4. Zero-dependency, zero-build is a reliability property.** A venue's Wi-Fi may
have no route to the internet at all. A join code that needs a CDN download to render
is a join code that fails exactly when it matters — which is why `room/qr.js` is a QR
encoder written out in ~200 lines rather than an imported library.

**The honest counterpoint**, if asked: for raw single-device throughput, llama.cpp
with CUDA will beat a browser. That is a real trade. This project optimises for
*devices that will actually join*, not for peak tokens/second on one machine.

---

## 14. Measured results and provenance

Everything here is produced by a test in this repository or a recorded run.

### End-to-end

| Measurement | Value | Source |
|---|---|---|
| Two browsers, local | 60 tokens at **4.99 tok/s**, median network lap **63.6 ms**, answer **byte-identical** to the single-device reference | recorded run |
| Two devices, deployed topology (separate origins for site and signalling, weights from HF) | **144 tokens at 5.44 tok/s**, median lap **49.5 ms**, worker pulled **191.4 MB** of 610 MB | recorded run |
| Fault recovery | worker dropped **58 tokens** into an answer; re-planned, recruited a stood-down device, replayed, **recovered in 13.1 s**, finished the sentence | recorded run + `tests/recovery.test.mjs` |
| GPU adapter correctness | whole-model and split-across-two-instances both match an independent CPU reference to **1.1e-7 relative error**; bit-exact at f32/Q8/Q4 | `docs/gpu-reports/2026-09-09-phase2-gpu-adapter-selftest.json` |
| Upstream URL verification | **39 passed / 0 failed** | `docs/delivery/2026-09-10-upstream-verification.json` |
| Hidden-tab throttling | roughly **3× slower** on identical code | measured here; motivates `room/awake.js` |

### Test suite — 295 passing

```bash
npm test
```

| Suite | Count | Covers |
|---|---|---|
| `tests/wire.test.mjs` | 30 | f32/f16 round-trip, encoding choice, slicing, reassembly, duplicate and late slices |
| `tests/split.test.mjs` | 11 | **split output identical to single-device** |
| `tests/plan.test.mjs` | 29 | allocation DP, order-independence, tour, host election, subset drops, feasibility refusal |
| `tests/recovery.test.mjs` | 13 | device leaves mid-answer, replay idempotence, continuation |
| `tests/gpu-adapter.test.mjs` | 34 | GGUF parsing, descriptor/quantisation validation, layer-range validation, range cache |
| `tests/delivery.test.mjs` | 58 | origin resolution, probing, magic bytes, mirror fallback, provenance |
| `tests/static.test.mjs` | 26 | path safety, range parsing, cache policy |
| `tests/room-protocol.test.mjs` | 23 | protocol regressions found during the deployed two-device run |
| `tests/qr.test.mjs`, `markdown.test.mjs` | remainder | QR codes verified by decoding with OpenCV; Markdown escaping |

---

## 15. Honest limits

State these plainly if asked. They are design boundaries, not bugs.

| Limit | Detail |
|---|---|
| **Every device runs layers** | There is no relay-only or storage-only role. No WebGPU ⇒ no participation. The capability gate makes that explicit at join rather than letting the device hang the room. |
| **The host is a single point of failure** | It holds the conversation, tokenizer, embedding table and LM head. `host-lost` is explicitly unrecoverable. |
| **STUN only unless TURN is configured** | Same Wi-Fi always connects. Different networks is a coin flip until TURN credentials are set (two `wrangler secret put` commands). |
| **The room code is the only access control** | Four characters. Anyone with the code joins. |
| **f32 equality holds for hidden ≤ 1024** | Above that the wire falls to f16 and "split equals solo" becomes a *measured* result rather than a guarantee. The registry says so rather than hiding it. |
| **Batch size 1** | Pipeline parallelism cannot overlap stages with one token in flight, so splitting never *reduces* total compute — it moves it. Splitting pays off when the model does not otherwise fit, or when a slow host can shed layers to a faster peer. |
| **First join is slow** | ~27 MB of GGUF header plus tokenizer before anything renders; observed at up to 250 s on a slow link, currently showing only "connecting…". |
| **No hybrid-architecture support** | The scheduler models uniform dense layers. The `weights` parameter in `allocate()` is groundwork only — nothing computes per-layer costs, and `layerCap()` still divides by one uniform `layerBytes`. Qwen 3.8 needs four changes, not one. |

---

## 16. Likely questions, with answers

**Q. Why split by layer and not by tensor?**
Layer-split sends one ~4 KB vector per boundary, so a 2-device chain pays 2 one-way
trips per token. Tensor-split needs an all-reduce *inside every layer* — 56 round
trips per token for a 28-layer model, which on a 20 ms link is over a second per word
before any arithmetic. Tensor parallelism is correct over PCIe/NVLink inside one box;
it is not viable over Wi-Fi.

**Q. What actually crosses the network?**
Weights once at load (each device only its own byte ranges — measured 191 MB and
413 MB for a 610 MB model). Then, per token, one hidden state: 1024 floats, 4096
bytes, in a single 4600-byte SCTP slice.

**Q. How do you decide the split?**
Measure every device's ms-per-layer with a real matvec (median of 5 windows) and
every pair's RTT. Then search every subset of devices × every chain order (exact
Held-Karp) × every host choice × every layer cut (an O(n·L²) DP), score each with a
cost model that charges compute, hops and host overhead, and take the minimum. Exact,
no solver dependency, single-digit milliseconds for six devices.

**Q. So it is just proportional to speed?**
No — proportional to speed is one of the five strategies (`compute`), and it is
network-blind. `optimal` additionally chooses *which* devices participate, in what
*order*, and *who hosts*. It will drop a device entirely when its hop costs more than
its compute contributes.

**Q. Is the output the same as running on one machine?**
For hidden size ≤ 1024, yes — bit-identical, asserted by `tests/split.test.mjs`
(11/11). That is why the wire sends f32 whenever f32 costs no extra slice: f16 would
halve the bytes without removing a slice, and lossy activations would make the answer
depend on *where* the model was split. Above 1024 the wire uses f16 and equality
becomes a measured result, which the registry states.

**Q. What happens if a device leaves mid-answer?**
Its layers' KV caches die with it, so they cannot simply be reassigned. The room
re-plans over the survivors (possibly recruiting a stood-down device), re-deals, and
**replays the conversation** through the new chain to rebuild the caches — replay is
idempotent, so devices that kept their range are unharmed. Measured: a worker dropped
58 tokens in, recovered in 13.1 s, finished the same sentence.

**Q. Why 4600 bytes per slice?**
Chrome's `dcSCTP` releases ~4 packets per send opportunity and opens with a ~12 KB
congestion window. Any message over ~4–5 KB costs an extra round trip on *every* hop
— ~200 ms per token on a 100 ms link. 4600 bytes keeps a hop to one one-way trip, so
the cost model can legitimately charge `rtt/2` instead of `rtt`.

**Q. Why not Python?**
The install is the product. The browser is the only runtime already on every device
in the room, and the three APIs this needs — WebGPU for a phone's GPU, WebRTC for
NAT traversal without an open port, Cache API + Range for per-tensor caching — are
browser APIs. The arithmetic runs in WGSL on the GPU anyway; JavaScript only
orchestrates, which is microseconds against millisecond network hops.

**Q. How is this different from exo?**
exo deals layers in proportion to **pledged memory**, in a **ring ordered by
memory**, and never drops a device. Memory says what a device can hold, not how fast
it computes; join/memory order says nothing about distance. We measure both and solve
exactly. exo's strategy is implemented here faithfully as the `memory` strategy, so
the comparison is a live measurement rather than a claim.

**Q. Did you write the GPU kernels?**
The WGSL `DenseEngine` is vendored and attributed in `UPSTREAM.md`. The work here is
the adapter: GGUF parsing, descriptor and quantisation validation, **partial layer
ranges** (which upstream does not express), byte-range loading with an exact cache,
WebGPU device-limit and device-loss handling, and the correctness validation —
whole-model and split both matching an independent CPU reference to 1.1e-7.

**Q. What is the single biggest weakness?**
The host. It holds the conversation, tokenizer, embedding table and LM head, and
`host-lost` is unrecoverable. Worker loss heals in 13 s; host loss ends the room.

**Q. Does it scale to 50 devices?**
Not usefully, for two reasons. The exact tour solve is capped at 12 devices
(`EXACT_LIMIT`) and falls back to a heuristic above that. More fundamentally, each
added device adds a hop, and at batch size 1 there is nothing to overlap — so past
the point where the model fits, more devices make it *slower*. The planner knows
this and will drop them.

**Q. Why does it sometimes refuse to split?**
Because `explain()` found that splitting would add hops without reducing total
compute — decode at batch size 1 is a *sum* of stages, not a *max*. If the model fits
on the fastest capable device, solo is genuinely faster, and the planner says so in
words.

---

## 17. File index

| File | Lines | Role |
|---|---|---|
| `room/room.js` | 1054 | Orchestrator: join, announce, plan, deal, generate, recover. `join()` :183 · `_onFrame()` :551 · `_deal()` :739 · `_replay()` :792 · `_recover()` :822 · `_step()` :862 |
| `scheduler/plan.js` | 443 | `allocate()` :75 (DP) · `bestTour()` :120 (Held-Karp) · `explain()` :323 · `plan()` :372 · `compareAll()` :422 |
| `scheduler/cost.js` | 175 | `layerCap`, `canHost`, `hopMs` :105, `hostOverheadMs` :112, `predict` :122 |
| `scheduler/probe.js` | 157 | Device profiling — `measureMacsPerSec()`, median of windows |
| `engine/gpu-adapter.mjs` | 424 | GGUF parsing, validation, `openRange()` :231, `probeHeader()`, four-call adapter over upstream |
| `engine/cpu.mjs` | 320 | CPU engine (SmolLM2), dual-target Node/browser |
| `engine/factory.mjs` | 49 | `createEngine()` — the only place the room asks for an engine |
| `models/registry.mjs` | 374 | Model ladder, `PROVENANCE`, `ggufSources()`, `capabilityGap()` |
| `models/delivery.mjs` | 245 | `probeGGUF()`, `resolveDelivery()`, origin selection |
| `room/mesh.js` | 283 | WebRTC mesh, two negotiated channels, glare-by-rule |
| `room/wire.js` | 202 | `chooseEncoding()`, `encodeFrame()`, `decodeSlice()`, `looksBad()` |
| `room/config.js` | 143 | Deployment config resolution |
| `room/qr.js` | 308 | Dependency-free QR encoder (byte mode, EC level M, versions 1–10) |
| `room/markdown.js` | 108 | Safe Markdown rendering — model output is untrusted input |
| `room/awake.js` | 64 | Screen Wake Lock + muted-video fallback against tab throttling |
| `tools/build-static.mjs` | — | Module-graph walk → `dist/`; rejects bare and static `node:` imports |
| `tools/static.mjs` | — | `safePath()`, `parseRange()`, cache policy |
| `tools/signal-server.mjs` | — | Standalone Node signalling |
| `deploy/cloudflare-signal/` | — | Worker + `Room` Durable Object, WebSocket Hibernation |
| `tools/verify-delivery.mjs` | — | Live check of pinned upstream URLs against recorded SHA-256 |

### Pages

| Page | Purpose |
|---|---|
| `room.html` | The room — join, pledge, plan, generate, watch it heal |
| `probe.html` | What can this device do? WebGPU adapter, usable memory, effective bandwidth, thermal/battery APIs, NAT type |
| `mesh-test.html` | Do two devices connect directly, and does a tensor survive the trip bit-exactly? |
| `gpu-test.html`, `gpu-adapter-test.html` | Kernel and adapter self-tests on real hardware |

---

## The one sentence to remember

> A transformer is a line of layers, and only a 4 KB vector passes between any two of
> them — so a room of browser tabs can hold one model between them, and the only real
> question is **who holds which layers**, which this project answers by measuring
> every device and every link and then solving the placement exactly.
