# AI Swarm — Gap Analysis and Research Roadmap

*Prepared 2026-12-17 at the maintainer's request: a critical read of the whole
repository against the project's goal, and a plan for reaching it.*

**Method.** Every tracked file was read: runtime, vendored engine and kernels,
scheduler, tests, tools, pages, docs and the recorded GPU reports. `npm test` was run
(295/295 passing: wire 30, split 11, plan 29, recovery 13, qr 25, markdown 26,
gpu-adapter 54, delivery 58, static 26, room-protocol 23). The real engine was then
benchmarked in a browser on this machine, and the planner was compared against a
simple greedy baseline over 5,000 random rooms. Both scripts are in the appendices.

Provenance tags used below:
**[measured]** this session, on this laptop (Ryzen 9 5900HX, WebGPU adapter "amd
gcn-5", Chromium 156) · **[repo]** an existing report in `docs/gpu-reports/` or a doc
in this repository · **[spec]** a published hardware or model-card figure ·
**[derived]** arithmetic from published model configs · **[estimate]** a projection
that still needs measuring.

---

## 0. Summary

1. **The distributed-systems layer is solid.** Room, signalling, glare-free WebRTC
   mesh, framed wire format, exact split-equivalence tests, an explainable planner,
   capability gating, worker-loss recovery that continues token-identically, weight
   delivery with provenance, and a deployable static build. This is the hard,
   unglamorous half of the project and it is done well.
2. **The swarm has not yet run a model that needed a swarm.** The largest verified
   model is Qwen3 1.7B Q8_0 (1.7 GiB), which fits on every device in the room. The
   goal — a model no single normal machine can hold — starts around a 14B dense model
   at 4-bit (≈ 8.3 GiB) or a 30B-class MoE.
3. **This laptop has a second, much faster GPU that the evidence never used.** It
   carries an NVIDIA RTX 3060 Laptop GPU (6 GB GDDR6, ~336 GB/s [spec]) next to the
   integrated Radeon. Every report in `docs/gpu-reports/` names the integrated
   "gcn-5" adapter, and in the browser pane they came from, even
   `powerPreference: "high-performance"` returns it [measured]. "Qwen3 4B is blocked
   on a second physical GPU" is therefore not true of this machine.
4. **Context is limited by three separate walls:** memory (the KV cache is f32),
   speed (the attention kernels make decode at position 2,000 about **5.7× slower**
   than at the start of a conversation [measured]), and policy (past `<think>` blocks
   stay in the cache, a full window refuses, prefill and recovery replay are
   token-by-token).
5. **There is no parallelism in decode today.** One token is in flight and walks the
   whole chain. Speed has to come from three places the project has not built yet:
   speculative decoding (the biggest lever for single-user chat, and one that suits
   high-latency pipelines especially well), pipelined batched prefill
   (time-to-first-token), and multi-stream interleaving (room throughput).
6. **Prefill sends every prompt token around the full chain and computes the
   152K-vocabulary LM head for each one.** The vendored engine already has a batched
   prefill path that is **3.2× faster** than the room's path on one device, before
   counting the network laps it removes [measured]. *(Done 2026-12-17: 2.5–2.8× in a
   live two-tab room, token-identical — see Phase 1.)*
7. **The planner is exact for its objective; its inputs and objective are the weak
   points.** GPU rooms are planned with a CPU JavaScript probe, calibration never
   triggers a re-plan, per-stage overhead and attention cost are not modelled, and
   the objective is single-stream latency only. A ~30-line greedy matches the exact
   solver's predicted latency in **93.5%** of 5,000 random rooms (within 5% in 97.1%)
   [measured]. The research contribution is in a richer objective, not in solving
   this one exactly.
8. **Chat quality:** decoding is greedy only (Qwen3's model card advises against
   greedy decoding in thinking mode), and the tokenizer splits text with GPT-2's
   regex rather than Qwen's.
9. **Recommended path:** unlock the dGPU and build measurement harnesses → cheap
   prefill/sampling/tokenizer wins → context engineering → speculative decoding and
   pipelining → K-quant kernels and a streaming loader → the first model no single
   device can hold → recovery that does not grow with the conversation, and host
   failover → phones.

---

## 1. The goal, made measurable

| # | Goal (from the project brief) | Measurable target | Today |
|---|---|---|---|
| G1 | Run a model one normal machine cannot | ≥ 14B dense at 4-bit (Q4_K_M ≈ 8.3 GiB) or a 30B-class MoE across 2–4 consumer devices, none of which can hold it alone | Largest verified: Qwen3 1.7B Q8_0, 1.7 GiB [repo] |
| G2 | Usable chat speed | ≥ 5–10 tok/s decode; time-to-first-token ≤ 5 s for a normal turn | 2.96 tok/s for 1.7B and 9.25 tok/s for 0.6B, each with all tabs on one iGPU [repo]; prefill is token-by-token |
| G3 | Proper conversations | 16K–32K tokens of history, graceful behaviour beyond that | 2,048 default (UI offers up to 4,096); f32 KV; refuses when full |
| G4 | Heterogeneous devices including phones, split by capability | Measured GPU speed and usable memory per device; phones admitted when they help | Planner exists; GPU devices are profiled with a CPU probe; no phone run recorded |
| G5 | Survives devices leaving | Any device, including the host; recovery time independent of conversation length | Worker loss recovers in 3.2–52 s, growing with history [repo]; host loss ends the room |
| G6 | Best output | Proper sampling and chat template; quality measured (perplexity / KL against a reference) | Greedy only; GPT-2 pre-tokenizer; no quality harness |

---

## 2. Where the project stands

### 2.1 Strengths worth building on

- **A clean stage contract.** Four async calls (`embedRun`, `runHidden`,
  `headFromHidden`, `reset`) behind `engine/factory.mjs`. New engines (K-quants,
  MoE, hybrid) slot in without touching the room.
- **The right correctness bar.** "Split equals solo" and "recovered equals
  uninterrupted" are asserted as token identity, not as "looked fine".
- **Transport that already anticipates the next steps.** `room/wire.js` defines
  batched frame kinds (`hidden-b`, `hidden-ret-b`) and an `n` field that the room
  does not use yet — batched prefill and speculative verification need exactly these.
- **A KV layout that makes rollback free.** The engine writes K/V at slot `pos` and
  attention reads only positions `< pos + 1`. Truncating or rewinding a conversation
  is just resetting `pos`: no eviction, no copying. This is what makes speculative
  decoding, history editing and think-stripping cheap (sections 4 and 5).
- **Evidence culture.** Dated JSON reports, status tags tied to gates, provenance with
  SHA-256, 295 tests.

### 2.2 Scorecard

| Dimension | State | Gap to the goal |
|---|---|---|
| Transport and room | Strong | TURN by default; chain-only data links for larger rooms |
| Correctness discipline | Strong | Quality metrics (perplexity / KL), tokenizer goldens |
| Decode speed | ≈ 50% of the iGPU's practical bandwidth at short context; ≈ 10% inside attention at 2K [measured] | Flash-decoding attention, f16/q8 KV, kernel tuning |
| Prefill | Token-by-token across the chain, LM head per token | Batched, pipelined chunks |
| Parallelism | None (one token in flight) | Speculative decoding, pipelined prefill, multi-stream |
| Model scale | 1.7B verified, 4B experimental | ≥ 14B; native K-quants; streaming loader |
| Context | 2K default, f32 KV | 32K with quantised KV and conversation policies |
| Scheduler | Exact for batch-1 latency over uniform layers | GPU probe, overhead and attention terms, context / throughput / reliability objectives, re-plan on drift |
| Resilience | Worker loss, O(history) replay | Boundary-activation logs, host failover, warm standbys |
| Devices | One physical GPU recorded (the iGPU) | The dGPU, a second machine, phones |

### 2.3 What the engine does on this laptop [measured]

Qwen3 0.6B Q8_0, one device, `maxSeq` 2048, medians of 8–15 runs (Appendix A):

| Measurement | Time |
|---|---|
| 28 layers, GPU only, position 8 | 34.2 ms |
| 28 layers, GPU only, position 512 | 62.4 ms |
| 28 layers, GPU only, position 1,024 | 102.9 ms |
| 28 layers, GPU only, position 2,000 | 214.7 ms |
| LM head (final norm + 151,936 × 1,024 matvec), GPU only | 10.6 ms |
| LM head including the 608 KB logits readback | 13.7 ms |
| Whole token in one submit (embed + 28 layers + head + readback), position 8 | 39.8 ms (≈ 25 tok/s ceiling) |
| 4 KB readback round trip (`mapAsync`) | 3.1 ms median, 0.5 ms best |
| CPU argmax over the vocabulary | 0.2 ms |
| Prefill 64 tokens, the room's path (`embedRun` + `headFromHidden` per token) | 3,005 ms |
| Prefill 64 tokens, same without the head | 2,114 ms |
| Prefill 64 tokens, the engine's batched path (`prefillTokens`, 4 wide) | 938 ms |
| GPU buffer copy bandwidth (read + write) | 28.6 GB/s |

What these numbers say:

- **Weights stream at ≈ 13.7 GB/s during decode** (467 MB of layers in 34.2 ms), about
  half of what the copy test shows this iGPU can move. Kernel tuning is worth up to
  ~2× at short context — less than the items below.
- **Attention is the context wall.** At position 2,000 the cache holds ~459 MB of f32
  K/V across the 28 layers — as much as the weights — and reading it takes an extra
  180 ms (≈ 2.5 GB/s). The softmax kernel runs one thread per head over the whole
  sequence (`engine/upstream/wgsl/base.js:187`) and the score kernel reads K with a
  4 KB stride between neighbouring threads. Decode at a full 2K window costs ≈ 228 ms
  per token against 39.8 ms at the start: **≈ 5.7× slower**.
- **The LM head costs as much as ~9 layers** (10.6 ms against 34.2 ms for all 28). The
  room ran it for every prompt token (`_step` → `headFromHidden` in `room/room.js`),
  although only the last prompt token's logits are used (fixed 2026-12-17, Phase 1.1).
  Skipping it saves 30% of prefill time on one device.
- **Batched prefill is already in the vendored engine** and is 3.2× faster than the
  room's path on one device. In a room it also removes three of every four network
  laps.

### 2.4 Five findings that change the plan

1. **The dGPU.** Windows reports an NVIDIA GeForce RTX 3060 Laptop GPU (6 GB) and the
   Ryzen's integrated Radeon, which shares dual-channel DDR4-3200 (51.2 GB/s [spec],
   28.6 GB/s copy [measured]). In the browser pane used for every report, WebGPU
   returns the Radeon for both `high-performance` and `low-power` [measured].
   Consequences:
   - Qwen3 4B Q8_0 (3.98 GiB of weights + 0.56 GiB of f32 KV at 2K) fits in 6 GB.
     The "needs a second physical GPU" blocker is lifted on this machine.
   - Chrome on the RTX 3060 and Edge on the Radeon (Windows assigns a GPU per
     executable) form a genuinely heterogeneous two-GPU testbed on one laptop — the
     situation the scheduler was built for and has never met. (The Radeon's memory is
     system RAM, shared with both browsers out of 16 GB.)
   - Every recorded GPU throughput number reflects the slowest GPU on the machine.
2. **The context wall is a kernel problem before it is a memory problem** (2.3).
3. **Long prompts are dominated by prefill.** Each prompt token costs one full lap
   with network hops plus an LM head. At the recorded 49.5 ms median lap [repo], a
   2,000-token pasted document takes on the order of 100 s before the first answer
   token, and longer as attention grows [derived].
4. **GPU rooms are planned with CPU numbers.** `scheduler/probe.js` times a JavaScript
   matvec. For GPU models that overstates ms/layer roughly 8× ("the synthetic
   estimate said ~22 ms/layer; reality said 2.6", `docs/ARCHITECTURE.md` §4 [repo]).
   Host election and subset choice are made on those numbers. `_calibrate()` corrects
   them after loading but only logs (`room.html:686`); nothing re-plans until a
   failure forces one.
5. **Loading stages the whole shard in JavaScript before upload**
   (`engine/gpu-adapter.mjs:383`), one tensor request at a time. The Phase G report
   records 4B needing 4.2 GB of tab RAM on top of GPU memory, and the tab freezing
   [repo]. The vendored `streamEntryToGPU()` (network → GPU in small chunks) is not
   used. Phones, with their tab memory limits, cannot load real models without it.

---

## 3. A performance model for swarm inference

### 3.1 Decode latency for one stream

```
T_token =  Σ_stages ( W_s / B_s  +  A_s(p)  +  O_s )  +  Σ_hops ( RTT/2 + bytes/BW )  +  T_head
             weights     attention    fixed               network                         host
             streamed    over KV      per stage
```

- `W_s / B_s` — the stage's weight bytes over its effective bandwidth. Summed over
  stages this is ≈ total weight bytes / (share-weighted bandwidth), independent of how
  many devices hold the model.
- `A_s(p)` — attention reads `layers_s × p × kv_bytes` per token and grows linearly
  with the conversation position `p`.
- `O_s` — submit, readback, JavaScript and (de)serialisation. The readback alone
  measured 0.5–3 ms.
- Network — one hop per stage boundary, plus the return to the host.

Three consequences:

1. **Splitting moves compute, it does not reduce it**, and every device adds an `O_s`
   and a hop. A swarm buys capacity; the repo already says so. Speed has to come from
   more tokens per lap (3.3).
2. **Single-stream speed is a function of memory bandwidth**, so the planner's speed
   unit should be GB/s, not MAC/s. MAC/s matters for prefill, which is compute-bound.
3. **Long context turns decode from weight-bound into KV-bound.** For Qwen3 0.6B the
   f32 KV read per token at position 2,000 equals the weights.

### 3.2 Memory per device

```
M_s = W_s  +  layers_s × maxSeq × kv_bytes_per_token_per_layer  +  [host: embedding + head + logits]  +  scratch
```

KV lives with the layer that produced it, so **the context window is a distributed
resource: a room's total KV capacity grows with the room.** Single-machine runtimes do
not have this property. It is the cleanest swarm-native argument for long context,
and the planner should expose it ("add a device to get more context").

### 3.3 Where parallelism actually comes from

| Source | What runs in parallel | Who benefits | Bound |
|---|---|---|---|
| Speculative decoding | k drafted positions verified in one lap | One user | E[tokens/lap] = (1 − α^(k+1)) / (1 − α); α = 0.7, k = 4 → 2.77 |
| Batched prefill inside a stage | 4–64 tokens per weight read | TTFT, recovery | Compute-bound GEMM; 3.2× measured at width 4 |
| Pipelined chunked prefill | Chunk i on stage s while chunk i+1 is on stage s−1 | TTFT | → S× for long prompts (S = stages) |
| Multi-stream interleaving | Different users' tokens on different stages | Room throughput | Up to S× |
| Tensor parallelism | Halves of every layer | Latency | Two all-reduces per layer — 56 round trips per token for 28 layers; not viable over Wi-Fi |

**Speculative decoding suits swarms especially well.** Verifying k+1 positions costs
roughly one lap, because a lap is dominated by weight streaming and network latency,
and both are amortised across the k+1 positions. Worked example [estimate]:
`T_lap = 150 ms`, `T_draft = 8 ms/token`, α = 0.7, k = 4 →
`2.77 × 150 / (150 × 1.1 + 4 × 8) ≈ 2.1×`. The higher the per-lap network cost, the
larger the win. The draft model must be fast relative to the lap, so it belongs on the
fastest device — normally the host.

### 3.4 Device rooflines

| Device | Memory bandwidth | Notes |
|---|---|---|
| Radeon iGPU (this laptop) | 51.2 GB/s theoretical [spec]; 28.6 GB/s copy [measured]; 13.7 GB/s in decode [measured] | Shares system RAM with the browser |
| RTX 3060 Laptop (this laptop) | ~336 GB/s [spec] | 6 GB VRAM |
| Recent flagship phones | ~50–77 GB/s LPDDR5/5X [spec] | Same class as this iGPU; thermal throttling and tab memory limits dominate |

Bandwidth-bound lower bounds per token are `weights / bandwidth`. Example
[estimate]: Qwen3-14B Q4_K_M (≈ 9 GB) on this laptop with ~5.3 GB on the RTX 3060 and
~3.2 GB on the Radeon costs ≈ 27 ms on the dGPU plus 115–230 ms on the iGPU per token —
**≈ 4–7 tok/s, ≈ 8–14 tok/s with speculative decoding.** The slow device dominates,
which is the sum-of-stages model at work: put as many layers as memory allows on the
fastest device.

---

## 4. The context window: from 2K to 32K+

### 4.1 The three walls

1. **Memory.** KV is f32 (`engine/upstream/dense.js:122`): 224 KB per token for Qwen3
   0.6B/1.7B and 288 KB for 4B. At 32K tokens that is 7.0 and 9.0 GiB — more than
   the weights.
2. **Speed.** The attention kernels make decode ≈ 5.7× slower at 2K [measured]. At
   32K, decode would be unusable even with the memory.
3. **Policy.** Every past answer's `<think>` block stays in the cache (Qwen3's own
   chat template drops past reasoning from history); a full window refuses the next
   question; prefill and replay are token-by-token, so long histories make both the
   first token and recovery slow (161 tokens replayed in 20.5 s at 1.7B [repo]).

### 4.2 The levers

| Lever | Gain | Cost | Quality risk |
|---|---|---|---|
| f16 KV | 2× memory, 2× attention bandwidth | Small kernel change (`shader-f16` is already required) | Negligible |
| q8_0 KV (32-element blocks, f16 scale) | 3.8× smaller than f32 | Dequantise inside the attention kernel | Very small — measure |
| 4-bit KV (KIVI-style: K per channel, V per token) | ~7× smaller than f32 | More complex kernel | Small to moderate — measure |
| Flash-decoding attention (split the sequence across workgroups, online softmax, merge pass) | An order of magnitude faster attention at 2K on this iGPU [estimate] | One new kernel plus a merge pass | None (exact up to rounding) |
| Strip past `<think>` blocks by longest-common-prefix reuse | Hundreds of tokens per turn | Re-prefill the last answer (batched) | None — matches the official template |
| Non-thinking mode toggle (`/no_think`, or an empty think block in the template) | 2–5× fewer tokens per answer | UI + template | Answers are less deliberate |
| Context shift with attention sinks (keep the first k + last W tokens) | Unbounded conversation length | Re-rotate cached K once per shift; broadcast one control message, each device shifts its own layers locally — zero network bytes | Forgets the middle |
| Summarise-and-restart compaction | Keeps the meaning of old turns | One batched prefill | The summary loses detail |
| Plan for context (KV as a planner variable) | Room context grows with the room | Planner objective change | None |
| YaRN for > 32K (Qwen3 4B and up) | To 128K [spec] | RoPE scaling in the kernel | Slight short-text degradation if always on |

### 4.3 What 32K costs [derived]

| Model | KV per token f32 / f16 / q8_0 | KV at 32K f32 / f16 / q8_0 |
|---|---|---|
| Qwen3 0.6B, 1.7B | 224 / 112 / 60 KB | 7.00 / 3.50 / 1.86 GiB |
| Qwen3 4B, 8B | 288 / 144 / 77 KB | 9.00 / 4.50 / 2.39 GiB |
| Qwen3 14B | 320 / 160 / 85 KB | 10.0 / 5.0 / 2.66 GiB |
| Qwen3 32B | 512 / 256 / 136 KB | 16.0 / 8.0 / 4.25 GiB |

With q8_0 KV on two devices, 32K tokens of Qwen3 1.7B is ≈ 0.93 GiB of KV per
device. Qwen3 0.6B and 1.7B are trained for 32,768 positions; 4B and larger for 32,768
natively and 131,072 with YaRN [spec].

### 4.4 A conversation policy for a swarm

- Track the logical position separately from the cache slot, so that shifts and
  truncations keep RoPE positions consistent.
- At the start of every turn, build the canonical token sequence the official template
  would produce (system prompt, turns, past answers without reasoning), take the
  longest common prefix with what the cache holds, set `pos` to the divergence point
  and batch-prefill the rest. This one mechanism gives think-stripping, edit,
  regenerate and "continue" for free, because the cache layout makes truncation free.
- When the window is ~85% full, either compact (summarise older turns into the system
  block) or shift (keep the sinks and a recent window). Offer both as a room setting.

---

## 5. Roadmap

Each phase lists its objective, the concrete work with file pointers, and an exit
metric. Phases 1 and 2 can overlap; Phase 4 depends on the streaming loader from
Phase 1.

### Phase 0 — Unlock the hardware you already have, and measure everything (≈ 1 week)

- **0.1 Put a browser on the RTX 3060.** Windows Settings → System → Display →
  Graphics → add Google Chrome → *High performance* → restart Chrome. Confirm that
  `probe.html` (or `chrome://gpu`) reports the NVIDIA adapter. Set Edge to *Power
  saving* so it stays on the Radeon: two browsers, two GPUs, one laptop.
- **0.2 Show each device's adapter in the roster** (vendor, architecture, limits), so
  every report names the GPU it ran on.
- **0.3 Qwen3 4B on the dGPU:** solo golden, then split across the RTX 3060 (Chrome)
  and the Radeon (Edge) — the first heterogeneous split. Promote 4B through the
  existing gate.
- **0.4 A benchmark harness** (`bench.html` plus a report writer): per-stage compute,
  readback, hop, head, time-to-first-token and tok/s as a function of position, saved
  as JSON in `docs/gpu-reports/`. Appendix A is a starting point; WebGPU
  `timestamp-query` is available on this iGPU in Chromium [measured] for per-kernel
  timing.
- **0.5 A quality harness:** perplexity over a fixed public-domain text in the
  browser, for solo, split and every lossy option, plus token-level KL against a
  reference. For a Q8_0-aware reference, llama.cpp publishes prebuilt Windows
  binaries (no compiler needed), including a perplexity tool — this closes the caveat
  the Phase B and F reports carry.

*Exit:* the dGPU is visible to WebGPU; 4B is verified; one heterogeneous run is
recorded; benchmark and quality JSON reports exist.

### Phase 1 — Cheap wins that change the experience (1–2 weeks)

> **Progress, 2026-12-17: 1.1 and 1.2 are done.** Prompts and turn-closing tokens
> cross the chain as batched laps (64 positions per `hidden-b` frame), and the LM
> head runs once per prompt. Recovery replays each recorded batch as a batch,
> because batched and single-token kernels differ by 7.6e-7 relative on the prompt's
> logits [measured]. Live two-tab Qwen3 0.6B on the iGPU, token-identical to the
> golden: 36-token prompt 1.60 s → 0.57 s (2.8×); 198-token prompt 9.9 s → 4.0 s
> (2.5×) [measured]. The exit metric below (≥ 3× at 300 tokens) is **not met yet**:
> the gain shrinks with length because the naive attention kernels (Phase 2.2) and the
> fixed four-column kernel width now dominate. Evidence:
> `docs/gpu-reports/2026-12-17-phase1-batched-prefill-qwen3-0.6b.json`; tests:
> `tests/room-chain.test.mjs`.
>
> **Progress, 2026-12-18: 1.3 and 1.6 are done, and 1.4's switch.** Seeded sampling
> with the model card's settings per mode; temperature 0 remains the old argmax, so
> every golden still holds. A draw is a hash of (seed, position), and a recovery
> mid-answer reproduces the same sampled answer (asserted on 1 and 3 devices). With
> thinking off, a one-sentence answer took 21 tokens against a 182-token
> think-then-answer; the same seed reproduced it exactly [measured]. Stop works from any
> screen and still closes the turn. Sampling costs 0.64 ms per token over 151,936 real
> logits [measured]. Evidence: `docs/gpu-reports/2026-12-18-phase1-sampling-stop-qwen3-0.6b.json`;
> tests: `tests/sampling.test.mjs`, `tests/room-chain.test.mjs`. Still open in 1.4:
> stripping past `<think>` blocks from the cache.

- **1.1 Skip the LM head for prompt tokens.** *(done)* `wantLogits` on `_step`,
  `_feed` and the new `_prefill` in `room/room.js`. −30% prefill time on one device
  [measured].
- **1.2 Batched prefill through the chain.** *(done)* `embedRunBatch` /
  `runHiddenBatch` on both engines, `hidden-b` / `hidden-ret-b` frames, a `batch`
  capability flag with a one-lap-per-token fallback. 3.2× on one device [measured],
  and a quarter of the laps (a 64th for long prompts).
- **1.3 Sampling.** *(done)* Temperature, top-k, top-p, min-p and a presence penalty
  (`room/sampling.js`), with a counter-based random number keyed by (seed, position)
  so recovery stays deterministic. Defaults from the Qwen3 model card: thinking
  0.6 / 0.95 / 20, non-thinking 0.7 / 0.8 / 20 [spec].
- **1.4 Thinking toggle and think-stripping** through the longest-common-prefix
  mechanism in 4.4. *(toggle done; stripping open)*
- **1.5 Qwen's pre-tokenizer regex** in `tools/tokenizer.mjs:34`, with a golden
  fixture of ~500 awkward strings (code, numbers, CJK, emoji, whitespace runs, mixed
  newlines) encoded once by Hugging Face `tokenizers`.
- **1.6 A stop button.** *(done)* A flag checked once per token; any device can send
  `stop` to the host, which still closes the turn.
- **1.7 Plan GPU rooms with GPU numbers.** Time a Q8 GEMV of the layer's shape on the
  device at join (the timing loop already exists in `engine/upstream/autotune.js`)
  and convert to ms/layer through bytes per layer. Re-plan between turns when the
  calibrated speed drifts by more than 1.5×.
- **1.8 Streaming loader.** Wire `G.streamEntry` to `streamEntryToGPU()` (tee the
  response body into the Cache API) and fetch with a pool of 4–6 concurrent range
  requests.
- **1.9 Cost-model fixes** from section 7.

*Exit:* time-to-first-token for a 300-token prompt ≥ 3× lower in a two-device room;
tokenizer goldens pass; peak tab RAM during load ≈ the largest tensor; Qwen3 default
sampling.

### Phase 2 — Context: 2K → 32K (2–4 weeks)

- **2.1 f16 KV, then q8_0 KV**, chosen per room; the planner's memory model takes the
  dtype (`engine/gpu-adapter.mjs:345`).
- **2.2 Flash-decoding attention.** Partition positions into chunks of 128–256 per
  workgroup, compute a partial (max, sum, accumulator) per head per chunk, then merge.
  Use `subgroups` where present (available on this iGPU in Chromium [measured]); keep
  the current kernel as the oracle in `gpu-test.html`.
- **2.3 Context as a planner variable.** Memory per device includes KV at the target
  context and dtype; the room reports its maximum context and what another device
  would add.
- **2.4 Conversation policy** (4.4): compaction and/or context shift via a `shift`
  control message; each device re-rotates its own K cache.
- **2.5 RoPE at large positions.** The angle is `f32(pos) × freq`
  (`engine/upstream/wgsl/base.js:158–159`); split the position into high and low parts
  or precompute per-position cos/sin past ~16K. Optional YaRN.

*Exit:* a 32K-token conversation on two devices; decode at position 16K within 2× of
decode at position 0; a perplexity delta recorded for every KV dtype.

### Phase 3 — Real parallelism (3–6 weeks)

- **3.1 Speculative decoding.** Draft on the host — Qwen3 0.6B shares the
  151,936-token vocabulary with every Qwen3 model. Verification is one batched lap of
  k+1 positions. Rollback after a rejection is just resetting `pos` (2.1). Choose k
  online from the measured acceptance rate and lap time.
- **3.2 Free drafts.** Prompt-lookup / n-gram drafting costs nothing and helps on
  repetitive content (code, quotes, structured answers).
- **3.3 Pipelined chunked prefill.** Stream chunks down the chain without waiting
  for each to return.
- **3.4 Multi-stream interleaving.** When two people ask at once, fill the pipeline
  with both conversations (per-stream KV, accounted for by the planner).

*Exit:* ≥ 2× tok/s from speculation in a two-device LAN room with token-identical
greedy output; time-to-first-token for a 2K prompt within ~1.3× of batched solo
prefill on the fastest device.

### Phase 4 — Models no single device can hold (4–8 weeks)

- **4.1 Native K-quant kernels** (Q4_K, Q5_K, Q6_K GEMV). Today these are
  re-quantised to Q8 on load (`engine/upstream/gguf.js:207–209`), which gives up the
  memory saving. Q4_K_M is ≈ 4.85 bits per weight against Q8_0's 8.5.
- **4.2 Split oversized tensors across bindings.** The embedding and LM head of 8B+
  models exceed the `maxStorageBufferBindingSize` of smaller devices. A vocab-sliced
  head can even be spread across devices with a single round trip per token
  (each returns its top-k candidates).
- **4.3 The ladder:** Qwen3-8B Q4_K_M (4.6 GiB — fits the RTX 3060 alone with a modest
  context) → Qwen3-14B Q4_K_M (8.3 GiB — the dGPU plus the iGPU of this laptop; no
  single GPU can hold it) → two physical machines → Qwen3-32B Q4_K_M (18.5 GiB, 3–4
  machines) [derived].
- **4.4 MoE (Qwen3-30B-A3B, 3.3B of 30.5B parameters active [spec]).** Pipeline by
  layer with all of a layer's experts on one device: decode reads like a ~3B model
  while memory is that of a 30B one — the ideal "big memory, small compute" swarm
  workload. Needs a router and a gathered-expert GEMV kernel.
- **4.5 Hybrid linear-attention models** (the registry's 27B target). Only the
  attention layers carry KV, so long context is far cheaper; the scheduler needs the
  per-layer costs already specified in `IMPLEMENTATION_PLAN.md` §11.4.

*Exit:* a 14B-class model generating in a room where no participant can hold it,
within the quality harness's tolerance of the reference.

### Phase 5 — Recovery that does not grow with the conversation (2–3 weeks)

- **5.1 Boundary-activation log.** Petals handles server failures this way: the
  client keeps the inputs it sent to each server and replays them into a replacement
  (Borzunov et al., 2023). Here the host, or the upstream stage, keeps the f16 hidden
  state it sent across each stage boundary for every position (32K × 1,024 × 2 bytes
  = 64 MiB for 0.6B). After a loss, the new owner receives the logged inputs in bulk
  and rebuilds its KV with batched prefill over only the moved layers — no full-chain
  replay.
- **5.2 Host failover.** Replicate token IDs, turns, the sampler seed and the plan to
  every peer each token (bytes per token; `generate()` in `room/room.js` broadcasts text only).
  Elect a successor deterministically. The first stage's inputs are embeddings, so
  the new host can rebuild them from token IDs alone.
- **5.3 Warm standbys for fragile devices.** Stream each new KV row to a standby: f16
  is 4 KB per layer per token for Qwen3 up to 4B, so a 7-layer phone stage at
  10 tok/s needs ~0.3 MB/s.
- **5.4 Planned handoff.** When a device announces it is leaving (battery, thermal),
  migrate its KV over the LAN while it is still alive instead of recomputing.

*Exit:* recovery at 8K tokens in ≲ 10 s; a host loss recovers.

### Phase 6 — Phones and the wider mesh (ongoing)

- **6.1** Record Android Chrome and iOS Safari runs (`gpu-test.html`, `probe.html`, a
  worker role) once the streaming loader lands.
- **6.2** Re-profile online from real stage timings (the host already sees lap times;
  workers emit `stage` events): keep an EWMA of speed and re-plan between turns on
  drift, which is how thermal throttling shows up.
- **6.3** Chain-only data links for larger rooms (control links to the host, activation
  links only along the chain); measure link bandwidth, which batched frames need.
- **6.4** TURN by default in deployed builds; longer room codes (4 characters from a
  32-letter alphabet is 1,048,576 codes and the only access control).
- **6.5** Compress boundary activations for wide models (int8 with per-32 block
  scales); judge by the quality harness.

### Phase 7 — Scheduler v2: the research contribution

- **Inputs:** per-device GB/s (decode), FLOP/s (prefill), per-stage overhead, link RTT
  and bandwidth, usable memory (allocation probe), stability (battery, charging,
  visibility history).
- **Decisions:** subset, order, layers, host, KV dtype per device, maximum context,
  draft-model placement, replicas.
- **Objective:** `w · E[TTFT] + (1 − w) · E[T_token at the expected context] +
  P(failure) · T_recovery`, with a throughput mode for multiple streams.
- **Method:** keep exact search for small rooms, and report it against the greedy
  baseline from Appendix B. On today's objective the greedy matches it in 93.5% of
  rooms; showing where the exact solver earns its keep on the richer objective is
  the honest motivation for it.

---

## 6. Research agenda

| # | Question | Experiment | Metric |
|---|---|---|---|
| RQ1 | Does planning context length and KV dtype jointly with layer placement give a heterogeneous room more usable context than memory-proportional placement, at equal decode latency? | 2–4 real devices; vary target context | Maximum context; tok/s at 8K / 16K / 32K |
| RQ2 | What is the optimal draft length in a high-latency pipeline, and does online adaptation beat a fixed k? | Speculation with 0.6B drafting for 4B/8B/14B; vary lap latency | Accepted tokens per lap; end-to-end tok/s |
| RQ3 | Which recovery strategy wins where: replay, boundary-activation rebuild, KV migration, or a warm standby? | Kill devices at varying conversation lengths and model sizes | Recovery time; bytes moved; output identity |
| RQ4 | How lossy can pipeline boundaries and KV be? | f16 / int8 activations; f16 / q8 / q4 KV; cut at different depths | Token agreement and KL against an fp32 reference; perplexity |
| RQ5 | How large is the browser's per-stage overhead, and how does it change the optimal number of devices? | `O_s` across browsers and devices (readback, tab throttling, SCTP framing) | Per-stage overhead; optimal device count |
| RQ6 | Does reliability-aware planning (replicas, standbys) raise expected throughput under realistic departure rates? | Simulated and real departures from battery and visibility traces | Expected tok/s including failures |

**Prior art to read and cite:** Petals (Borzunov et al., 2023 — collaborative
inference over the internet, activation caching for fault tolerance); exo; prima.cpp
(arXiv 2504.08791 — home-cluster inference, pipelined ring, ILP placement); the
llama.cpp RPC backend; Flash-Decoding (Dao et al., 2023); PagedAttention / vLLM (Kwon
et al., 2023); KIVI (Liu et al., 2024); StreamingLLM (Xiao et al., 2023); H2O (Zhang
et al., 2023); SnapKV (Li et al., 2024); YaRN (Peng et al., 2023); speculative
decoding (Leviathan et al., 2023; Chen et al., 2023); EAGLE (Li et al., 2024); Medusa
(Cai et al., 2024); Lookahead decoding (Fu et al., 2024); PipeInfer (2024, pipelined
speculation).

---

## 7. Defects and inaccuracies found during the read

| Where | What | Effect | Fix |
|---|---|---|---|
| `engine/gpu-adapter.mjs:325` (and `scheduler/cost.js:36`) | Layer MACs use D × D for the q and o projections; Qwen3 0.6B, 4B and 32B have heads × head_dim ≠ D | 0.6B layer MACs 13.6M against 15.7M real; head ratio 11.4 against 9.9 [derived] | `D·qDim + 2·D·kvDim + qDim·D + 3·D·I` |
| `engine/gpu-adapter.mjs:345–346` | KV bytes hard-coded to f32; wire bytes are D × 2 even when the wire is f32 | Wrong once KV dtype or wire encoding changes | Derive both from the room's chosen dtypes |
| `room/room.js` `_step` | LM head for every prompt token | 30% of prefill time [measured] | **Fixed 2026-12-17** (`wantLogits`, Phase 1.1) |
| `room/room.js` `generate()` | Greedy argmax only | Repetition in thinking mode, per the Qwen3 model card | **Fixed 2026-12-18** (seeded sampling, Phase 1.3) |
| `room/room.js` `_calibrate()`, `room.html` `recalibrated` handler | Calibration never re-plans | Plans stay built on probe numbers | Re-plan between turns on drift |
| `scheduler/probe.js:24–34` | A CPU JavaScript matvec profiles GPU devices | ~8× wrong ms/layer at plan time [repo] | GPU GEMV probe |
| `scheduler/cost.js:105` | No per-stage overhead term; no attention / context term | Under-costs multi-device plans and long conversations | Add `O_s` and `A_s(p)` |
| `scheduler/plan.js:350–353` | "Dropped X: … more than the N ms/layer of work it could take off the chain" compares a hop with a per-layer time | Misleading: at batch 1 a slower device only adds cost unless memory forces it in | Say why in those terms |
| `engine/upstream/wgsl/base.js:166–221` | Serial softmax (one thread per head), strided K reads, f32 KV | ≈ 5.7× slower decode at 2K [measured] | Flash-decoding kernel (Phase 2) |
| `engine/gpu-adapter.mjs:383` | Whole-shard staging in JavaScript; sequential range fetches | Tab RAM ≈ shard size; slow loads | Streaming loader + fetch pool |
| `tools/tokenizer.mjs:34` | GPT-2 pre-split regex for Qwen | Wrong tokens on code, numbers and some punctuation and whitespace | Qwen regex + goldens |
| `room/room.js` `_replay()` | Recovery replays history through the full chain | Recovery time grows with the conversation | Since 2026-12-17 batches replay as batches with no LM head; still O(history). Boundary-log rebuild (Phase 5) |
| `room/room.js` `generate()` | Token stream broadcast as text only | Host loss cannot recover | Replicate token IDs and state |
| `room/room.js` `generate()` | Past `<think>` content stays in the cache | Context spent on old reasoning | Longest-common-prefix re-prefill |
| `room.html:455` | KV estimate hard-codes 8,192 B per token per layer and 28/36 layers | Wrong for any other model | Read from the spec |
| `room/room.js` | No way to stop a generation | Long answers cannot be interrupted | **Fixed 2026-12-18** (stop from any screen, Phase 1.6) |
| `engine/upstream/wgsl/base.js:158–159` | RoPE angle `f32(pos) × freq` | Angle precision degrades at large positions | Split position or a cos/sin table |

---

## 8. The next ten working sessions

1. dGPU in Chrome; adapter shown in the roster; Qwen3 4B solo golden on the RTX 3060.
2. 4B split across the RTX 3060 (Chrome) and the Radeon (Edge); report.
3. Benchmark harness and its first JSON reports for 0.6B, 1.7B and 4B.
4. Quality harness; llama.cpp reference perplexity.
5. Skip the head for prompt tokens; batched prefill through the chain. *(done 2026-12-17)*
6. Sampling; thinking toggle; think-stripping by longest common prefix. *(sampling and the toggle done 2026-12-18; stripping open)*
7. Qwen pre-tokenizer regex with goldens.
8. GPU speed probe; re-plan on drift; cost-model fixes.
9. f16 KV and the flash-decoding kernel.
10. Speculative decoding prototype (0.6B drafting for 4B, then 8B).

---

## Appendix A — Engine micro-benchmark

Run `npm run serve`, open `http://localhost:8442/` in the browser under test, and paste
into the console. Step 1 loads Qwen3 0.6B from the local mirror; step 2 times it.

```js
// step 1 — load
const { GpuEngineAdapter } = await import('/engine/gpu-adapter.mjs');
const { getModel } = await import('/models/registry.mjs');
const { resolveDelivery } = await import('/models/delivery.mjs');
const d = await resolveDelivery(getModel('qwen3-0.6b'), { prefer: 'mirror' });
window.__e = await GpuEngineAdapter.load(d, { layerRange: [0, 28], hasEmbed: true, hasHead: true, maxSeq: 2048 });

// step 2 — time
const e = window.__e, D = e.dense, dev = D.device;
const time = async (fn, n) => { const ts = []; for (let i = 0; i < n; i++) { const t = performance.now(); await fn(i); ts.push(performance.now() - t); } ts.sort((a, b) => a - b); return ts[ts.length >> 1]; };
const layersOnly = async (pos) => { D.pos = pos; D._setFrame(pos, pos + 1); const enc = dev.createCommandEncoder(); for (let i = 0; i < D.layers.length; i++) D._encodeLayer(enc, i); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone(); };
for (let i = 0; i < 6; i++) await e.embedRun(1000, i);
const r = {};
for (const p of [8, 512, 1024, 2000]) r[`layers_gpu_pos${p}`] = await time(() => layersOnly(p), 10);
const x = await e.embedRun(1000, 8);
r.head_with_readback = await time(() => e.headFromHidden(x), 15);
r.forwardToken_pos8 = await time(async () => { D.pos = 8; await D.forwardToken(1000); }, 15);
r.readback4KB = await time(() => D._readback(D.x, D.stageX, 1024), 15);
const ids = Array.from({ length: 64 }, (_, i) => 1000 + i);
let t = performance.now(); D.pos = 0; await D.prefillTokens(ids); r.prefill64_batched = performance.now() - t;
t = performance.now(); for (let i = 0; i < 64; i++) await e.headFromHidden(await e.embedRun(ids[i], i)); r.prefill64_roomStyle = performance.now() - t;
console.table(r);
e.dispose();
```

## Appendix B — Greedy baseline against the exact planner

5,000 random rooms of 2–8 devices (1–31 ms/layer, 0.15–1.35 GiB pledges), half with
LAN-like RTTs (2–12 ms) and half WAN-like (1–151 ms), SmolLM2 spec, comparing the
predicted latency of `plan(…, { strategy: "optimal" })` with this greedy: for each
possible host, add the fastest remaining devices until the memory caps cover every
layer, fill layers fastest-first (at least one each), and order the chain by nearest
RTT.

| Result [measured] | Rooms |
|---|---|
| Identical predicted latency | 4,674 of 5,000 (93.5%) |
| Within 1% | 4,744 (94.9%) |
| Within 5% | 4,856 (97.1%) |
| Same number of devices chosen | 4,756 (95.1%) |
| Worst case | Greedy 18% slower |

```js
// greedy(spec, devices, rtt): the baseline above, in the planner's own terms
import { layerCap, canHost, predict } from "../scheduler/plan.js";
export function greedy(spec, devices, rtt) {
  let best = null;
  for (const h of devices) {
    if (!canHost(spec, h)) continue;
    const others = devices.filter((d) => d !== h).sort((a, b) => a.msPerLayer - b.msPerLayer);
    const chosen = [h];
    let cap = layerCap(spec, h, true);
    for (const d of others) { if (cap >= spec.layers) break; chosen.push(d); cap += layerCap(spec, d, false); }
    if (cap < spec.layers || chosen.length > spec.layers) continue;
    const caps = chosen.map((d, i) => Math.min(layerCap(spec, d, i === 0), spec.layers));
    const counts = chosen.map(() => 1);
    let left = spec.layers - chosen.length;
    for (const i of chosen.map((_, i) => i).sort((a, b) => chosen[a].msPerLayer - chosen[b].msPerLayer)) {
      const add = Math.min(left, caps[i] - counts[i]); counts[i] += add; left -= add;
    }
    if (left > 0) continue;
    const order = [0], rest = chosen.map((_, i) => i).slice(1);
    while (rest.length) {
      const last = chosen[order[order.length - 1]].id;
      let bi = 0;
      for (let k = 1; k < rest.length; k++) if (rtt(last, chosen[rest[k]].id) < rtt(last, chosen[rest[bi]].id)) bi = k;
      order.push(rest.splice(bi, 1)[0]);
    }
    const byId = new Map(devices.map((d) => [d.id, d]));
    const p = predict(spec, { chain: order.map((i) => chosen[i].id), counts: order.map((i) => counts[i]) }, byId, rtt);
    if (!best || p.totalMs < best.totalMs) best = p;
  }
  return best;
}
```

## Appendix C — Weights per model [derived]

From the published Qwen3 configs; Q4_K_M taken as ≈ 4.85 bits per weight.

| Model | Layers × hidden | Weights Q8_0 | Weights Q4_K_M | Fits one RTX 3060 (6 GB)? |
|---|---|---|---|---|
| Qwen3 0.6B | 28 × 1024 | 0.59 GiB | 0.34 GiB | Yes |
| Qwen3 1.7B | 28 × 2048 | 1.70 GiB | 0.97 GiB | Yes |
| Qwen3 4B | 36 × 2560 | 3.98 GiB | 2.27 GiB | Yes |
| Qwen3 8B | 36 × 4096 | 8.10 GiB | 4.62 GiB | Q4 only, modest context |
| Qwen3 14B | 40 × 5120 | 14.61 GiB | 8.34 GiB | No — needs a swarm |
| Qwen3 32B | 64 × 5120 | 32.42 GiB | 18.50 GiB | No — needs 3–4 machines |
