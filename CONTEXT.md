# AI Swarm and Pooled: the full context

Read this first in a new session, or when joining the project. It says what both projects are, where they stand, how
the engineering works and why, what was measured, and what to do next. It is an internal working document: it is candid
about weaknesses and about another person's project, so decide deliberately before publishing it (the GitHub repository
is public). The companion file is [RESEARCH.md](RESEARCH.md), which holds only what a paper needs.

Last updated: 25 December 2026, IST. Version 2 works end to end in real browser windows and is on GitHub.

## Contents

1. [Right now](#1-right-now)
2. [People, goal, history](#2-people-goal-history)
3. [How a swarm runs a model](#3-how-a-swarm-runs-a-model)
4. [AI Swarm v2, part by part](#4-ai-swarm-v2-part-by-part)
5. [Reference: frames, messages, room state](#5-reference-frames-messages-room-state)
6. [Memory and the context window](#6-memory-and-the-context-window)
7. [Measurements](#7-measurements)
8. [Pooled in depth](#8-pooled-in-depth)
9. [Side by side](#9-side-by-side)
10. [Decisions and their reasons](#10-decisions-and-their-reasons)
11. [Known limits and open problems](#11-known-limits-and-open-problems)
12. [Running, testing, debugging](#12-running-testing-debugging)
13. [Things that cost us time](#13-things-that-cost-us-time)
14. [What to do next, in order](#14-what-to-do-next-in-order)
15. [Where everything is](#15-where-everything-is)

---

## 1. Right now

**Version 2 is committed and pushed** (20 commits, HEAD `18aab94`, 24 December). Only `CONTEXT.md`, `RESEARCH.md` and the
user's own `docs/ARCHITECTURE.md` are untracked, on purpose. The user commits when they decide to.

**The public site still shows version 1.** The address on the GitHub page (`c0071811.ai-swarm-c5k.pages.dev`) and
`ai-swarm-c5k.pages.dev` were built on 10 September 2026 and talk to a version 1 introductions server that is still up.
Publishing version 2 needs the user's Cloudflare login and their yes (docs/DEPLOY.md).

| part | state |
|---|---|
| Engine, loader, manifests | done, bit-exact checks pass on both graphics chips |
| Room, chain, conversation, recovery | done, checked in real Chrome windows through the real page: closing a device, reloading a device, reloading the host |
| Planner, window choice, memory outside the card | done |
| Interface | done: every control, 48 layout and contrast screens, and real rooms with the 0.8B, 4B and 9B |
| Documents (button, drop, paste, Word) | done; a 96,909-token document read and questioned in the page |
| Terminal device | works in a real room with a browser |
| 35B | runs in a room: a browser tab plus a terminal device, experts read from disk, 2.7 tokens/s on this one laptop |
| Introductions | Node and Cloudflare Worker both tested (the Worker in Cloudflare's runtime on this computer) |
| Security | room key bound to each link's encryption |
| README, UPSTREAM, notices, DEPLOY, CHECKLIST | rewritten for version 2 |
| Real phone, several real computers, Intel and Apple chips, the internet | **not tried**: the next thing only the user can do |

---

## 2. People, goal, history

- **Team SE7EN:** Tanmay Singh, Panshul Arora, Aaarati Deshmukh. Repository: `tannnmayy/AI-Swarm` on GitHub.
- **Goal, in the user's words:** "My main goal is to have a research paper published and to have substantial work done on
  these projects." The product goal that serves it: connect 3 to 4 PCs, a laptop and a phone, and hold a full, normal
  conversation on a strong model, in an app that feels finished.
- **Pooled** (<https://github.com/Nehanth/pooled>, formerly SwarmLLM) by Nehanth Narendrula, MIT licence, is where AI
  Swarm started. Our GPU engine is his, imported unmodified under `engine/upstream/`, and our first pages adapted his
  design. He knows about the project, encouraged it and reviews the work. Credit him plainly everywhere.
- **House rules** (`CLAUDE.md`): no AI tool is ever credited in commits, code, comments or docs; commits are authored by
  Tanmay alone; user-facing text presents a product, without apologies or "not as good as" comparisons; every number in
  the README, deck or UI comes from a test in this repository or a cited public source.
- `docs/ARCHITECTURE.md` is the user's own untracked file. Leave it alone.

| date | what happened |
|---|---|
| 1 Sep 2026 | Pooled's repository created |
| 7 to 10 Sep | AI Swarm built for a hackathon on SwarmLLM's engine at commit `1c9763f` |
| 28 Sep | Pooled logs that a split room's answer can depend on where the split falls, marks it "Open" |
| 16 Oct | Pooled 2.0.0 |
| Oct to Dec | little work on AI Swarm |
| 17 to 19 Dec | AI Swarm Phase 1: batched prompts, seeded sampling, thinking toggle, stop (commit `f308137`) |
| 23 to 24 Dec | in-depth comparison of the two projects, both run and measured on one laptop |
| 24 Dec | version 2 rebuild (this document) |

---

## 3. How a swarm runs a model

A language model is a stack of near-identical layers. Text becomes tokens, each token becomes a list of numbers (the
hidden state, 1,024 to 4,096 numbers here), the list goes through every layer in order, and the output head turns the
result into scores for the next token. One token is picked, appended, and the lap starts again.

```
host     word table -> its layers ──► worker ──► worker ──┐
  ▲                                                       │
  └── pick a token ◄── output head ◄── final hidden ◄─────┘
```

- **Host:** tokenizer, word table, output head, sampler, the conversation, usually some layers.
- **Workers:** a contiguous run of layers each.
- **Signalling server:** introduces devices to each other and serves files. It never sees a prompt, a hidden state, a
  weight or an answer. All computing traffic goes directly between devices over WebRTC.

Facts everything else follows from:

- **Writing one token is a sum, not a race.** The token visits every device in turn, so more devices add memory, not
  speed. A room exists to run a model that does not fit on one device.
- **Reading a prompt can overlap.** While one device works on the first run of tokens the previous one is already on the
  next, so a long prompt takes about as long as the slowest device needs alone.
- **Guessing ahead hides the network.** A lap that carries four guessed tokens takes barely longer than a lap with one.
- **The memory of the conversation lives in the layers.** Each device holds the memory of its own layers. Losing a device
  loses that part, and it has to be rebuilt by replaying the conversation.

### The hybrid models, and why long context became affordable

Qwen3.5 and 3.6 repeat a pattern of four layers: three **Gated DeltaNet** layers, then one **full attention** layer.

- A full attention layer keeps two rows (K and V) for every token ever seen. This grows with the conversation.
- A Gated DeltaNet layer keeps one fixed-size summary (1 to 2 MB) that is updated by every token. It never grows.

So only a quarter of the layers grow with the conversation, and those rows are stored as 2-byte numbers. Per token of
conversation: Qwen3 1.7B needs 224 KB, Qwen3.5 4B needs 32 KB. The model is also better.

The price: a summary cannot be cut back to an earlier token the way rows can. Going back needs a saved copy. This shapes
a good part of the room code (section 4.3).

---

## 4. AI Swarm v2, part by part

### 4.1 Models: `models/`

| model | id | file on disk | layers | hidden | native window | role |
|---|---|---|---|---|---|---|
| Qwen3.5 0.8B Q4_0 | `qwen3.5-0.8b` | 0.54 GB | 24 | 1,024 | 262,144 | trying a room out, phones |
| Qwen3.5 2B Q4_0 | `qwen3.5-2b` | 1.30 GB | 24 | 2,048 | 262,144 | light assistant |
| Qwen3.5 4B Q4_0 | `qwen3.5-4b` | 2.78 GB | 32 | 2,560 | 262,144 | the balanced default |
| Qwen3.5 9B Q4_0 | `qwen3.5-9b` | 5.74 GB | 32 | 4,096 | 262,144 | strongest for 3+ computers |
| Qwen3.6 35B-A3B Q4_0 | `qwen3.6-35b` | 20.84 GB | 40 | 2,048 | 262,144 | experts; four computers, or fewer with experts in their memory. Its draft block is not loaded (0.9 GB) |
| Qwen3 0.6B / 1.7B / 4B Q8_0 | `qwen3-…` | 0.64 / 1.83 / 4.28 GB | 28 / 28 / 36 | 1,024 / 2,048 / 2,560 | 40,960 | v1 models, kept for tests and the drift study |
| SmolLM2 135M | `smollm2-135m` | local shards | 30 | 576 | 512 used | runs without a graphics chip |

- `registry.mjs`: one descriptor per model: pinned repository, revision, byte count, sha256, two origins (this server's
  `/models/` folder, or huggingface.co), sampling settings copied from the model cards, `thinking`, `maxSeqDefault` 8,192.
  The Qwen3.5 GGUF files are bartowski's builds of Qwen's Apache-2.0 weights. The hybrid entries are marked
  *experimental* until the final verification is recorded.
- `manifests/<id>.json` (18 to 26 KB each, built by `tools/make-manifest.mjs`): the metadata and tensor table of the GGUF
  file. A Qwen3.5 file begins with 10.5 MB of tokenizer; without a manifest every phone would download that to learn where
  its layers are. Only the host reads the tokenizer bytes.
- `delivery.mjs`: decides per device which origin serves the file (a 4-byte probe of the local folder).

### 4.2 Engine: `engine/`

**`upstream/`** is Pooled's engine at commit `ea43f0d61b529695cce636f6f38bf06e063cb00a`: 32 files, 14,049 lines, unmodified
except for a three-line credit header, copied by `node tools/vendor-engine.mjs <pooled checkout>`. Never edit it by hand.
It contains `DenseEngine` (Qwen3), `Qwen35Engine` (hybrid, dense or mixture of experts, with a draft block), the GGUF
reader and the expert store.

Ours:

| file | what it does and guarantees |
|---|---|
| `manifest.mjs` | loads manifests, `shapeOf()` gives the numbers everyone needs (family, layers, hidden, kvDim, draft block, window) |
| `device.mjs` | gets the WebGPU device with the adapter's real limits, names the chip for people, guesses whether it is integrated, turns a lost device into a readable error |
| `source.mjs` | reads the weight file in 16 MB pieces, four at a time, handed out in order; keeps pieces in the browser's Cache storage; resumes a broken connection at the byte it stopped; follows Hugging Face's redirect once and then uses it directly. Pieces do not move when layer ranges do, so a device that is re-dealt finds most of its bytes on disk. A file served by the same machine is not copied |
| `loader.mjs` | turns a share of the file into engine weights. Q4_0 and Q8_0 blocks go to the GPU exactly as in the file and a small compute program separates scales from numbers there. Bit-identical to Pooled's JavaScript conversion (336 of 336 tensors on the 0.8B) |
| `requant.mjs` | converts the other formats (Q4_1, Q6_K) to Q8 in up to 6 worker threads, same arithmetic as Pooled's |
| `hybrid.mjs` | `HybridEngine`: one device's share of a Qwen3.5/3.6 model behind our contract |
| `gpu-adapter.mjs` | the same contract for the Qwen3 models over `DenseEngine` |
| `cpu.mjs` | our own JavaScript engine for SmolLM2, no graphics chip needed |
| `text.mjs` | text to tokens and back. Typed control tokens stay text. `decoder()` holds back half an emoji until it is complete |
| `factory.mjs` | picks the engine by `engineKind`: `cpu-smollm`, `dense-gguf`, `hybrid-gguf` |
| `offload.mjs` | plans and builds the expert cache for the 35B (GPU cache, RAM, disk). `HybridEngine.load({ offload })` uses it. RAM in a page and disk in a terminal give the same bits as everything on the card |
| `awake.mjs` | keeps a waiting graphics card at full clock with a one-core loop of about 1 ms. Switches itself on only where turns are slower than right after loading, keeps itself only if that helps |

**The engine contract.** Every engine answers:

```
embedRun(id, pos)  runHidden(x, pos)  headFromHidden(x)  topFromHidden(x)  reset()
runPrompt(ids | hiddens, pos)              a run of prompt tokens, fastest kernels, returns a hidden state per position
runVerify(ids | hiddens, pos, part)        up to 16 guessed tokens, same bits single tokens would give
undoTo(keep)                               keep only the first `keep` of the last verified run
mark(slot, pos)  rewind(slot)  forget(slot)    saved points
stepAlone  promptAlone                     faster paths when one device holds the whole model
guess(next, pick, depth, chain)  guessWith(next, pick, drafts, chain)  fillDrafts  noteNext  setHidden   host only
hidden  maxSeq  lo  hi  layerCount  promptWidth  verifyWidth  maxDrafts  canDraft  bytesLoaded  caps  dispose()
```

`topFromHidden` returns the 64 best tokens ranked on the GPU, so 512 bytes come back per token instead of a megabyte.

### 4.3 Room: `room/`

| file | role |
|---|---|
| `room.js` | who is here, what each device is worth, which plan to use, loading, healing, permissions, and `state()` for the page |
| `host.js` | the host's work: questions, answers, stop, regenerate, edit, new chat |
| `chain.js` | `Chain` (host half) and `Stage` (worker half): how hidden states go round |
| `conversation.js` | turns as text and as tokens, thinking, the window, saved points, what to feed to get from here to there |
| `guess.js` | where guesses come from and how deep to guess |
| `sampling.js` | picking a token: position-keyed seeded draws |
| `wire.js` | the 32-byte frame header, slicing, reassembly in order |
| `lanes.js` | two parallel connections per link, small frames sent on both |
| `mesh.js` | WebRTC links, signalling, heartbeats, mending, bandwidth |
| `protocol.js` | protocol number, who may send which message, device identity, the room key |
| `config.js`, `awake.js`, `qr.js`, `markdown.js` | deployment settings, keeping a tab awake, QR code, rendering |

**The conversation is moved, not appended.** Every change (a question, an edit, another try, dropping old turns, removing a
finished thought) is expressed as "this is the run of tokens the memories should hold now". `Conversation.planMove()`
finds the longest part already there and says: go back to saved point X, then feed these tokens. One mechanism, one place
to be wrong.

**Saved points that do not grow.** For attention layers going back is free: earlier rows never change, so it is enough to
count less far. Only the fixed-size summaries need copying. A saved point is therefore the summaries plus a position:
19.3 MB for the whole 0.8B model, the same at 100 tokens or 100,000. Pooled's `saveSlot` also copies all K and V rows, so
its saved points grow with the conversation. Rules: slot 1 holds the system prompt; four more slots rotate, one in front
of every answer; points form a line, so going back drops every later point.

**Thinking costs once.** The models are trained to see earlier answers without the thinking that led to them. When an
answer with thinking ends, the room returns to the point before it and feeds back only the words that were said, while the
person reads.

**Guessing ahead.** Two sources: the model's own draft block, and text that already occurred (`lookAhead`). The check is
exact: the text is the same with guessing on or off. `Guesser` times plain steps against depths 3, 5 and 7 (2 and 3 when
one device holds everything) and uses whichever produces words fastest, re-checking every 24 steps. On a fast single chip
plain writing usually wins and guessing switches itself off.

**Why guessing keeps answers repeatable.** The random number for a token depends only on the conversation seed and the
token's position. Whoever computes that position, by a plain step, a checked guess or a replay, draws the same number.
A stop is signalled as token -1, which can never match a guess, so nothing is accepted past the end of an answer.

**Orders ride on frames.** Reset, "undo to", "rewind to slot", "mark slot" must happen at the same point of the
conversation on every device. They travel in the header of the next frame, never as separate messages.

**Documents.** A question can carry files: `{ name, text }`. They go to the host only, come before the question in the
prompt (`<document name="...">`), and everyone else is told their names and sizes. `ui/attach.js` reads text, code, UTF-16,
Windows-1252 and .docx in the page; a paste over 6,000 characters becomes a document. PDF is refused with advice.

**Long messages** cross the control channel in pieces of 40,000 characters (`__piece`), in order; pings overtake them. The
`chat` message carries only what changed (`from`).

**Resuming.** The host saves the conversation, seed and settings every 4 s while writing. A host page that comes back
within 5 minutes starts the room again by itself.

**Healing.** When a device leaves: fail the laps in flight, wait 4 to 25 seconds for it to return (scaled by how much it
held; no wait if it was asked to leave or the user presses "continue without it"), then plan again, load the moved layers,
and replay. The replay repeats the arithmetic exactly: prompt runs as the same runs, single tokens as verify runs of 16,
which give the same bits sixteen times faster. If everyone is still there and the chain broke twice in a row, the device
that failed is left out. The host keeps the conversation in this browser's storage, so a reloaded host page offers to carry on.

**Speeds.** At join each device runs a GPU probe. After loading, the real layers are timed for about half a second (an
idle chip needs that long to reach full speed). If the plan with real speeds would be 1.25 times faster and nothing has
been said yet, the layers are moved once. Real answers keep updating the numbers, and they are remembered per chip and model.

**Precision on the wire** is chosen once per conversation: lossless 4-byte numbers when every link in the chain could carry
250 prompt tokens a second at that size (16 Mbit/s for the 2B and 35B, 20 for the 4B, 33 for the 9B) or when it costs no
extra slice (0.8B), otherwise 2-byte. Starting waits up to 3.5 s for the links to be measured. What a prompt run sends
back is 2-byte except for its last position, which is exact: the others only feed the draft block.

**Links.** Pings on one connection, the bandwidth probe on the other, timed by the sender from the first byte to the word
that the last arrived. **At most 192 KB is queued inside a data channel** (section 13).

### 4.4 Planner: `scheduler/`

| file | role |
|---|---|
| `spec.js` | the true GPU memory and work of a model at a given window, layer by layer. Matches the engine's own allocations to 0.0% (hybrid) and 0.5% (Qwen3) |
| `cost.js` | predicts milliseconds per token for an arrangement: layers, hops, the host's head |
| `plan.js` | strategies: `auto` (the better of the next two), `fastest` (fill the fastest device first), `optimal` (search), `solo`, `even`, `memory`, `compute` |
| `context.js` | `pickContext`: the longest window worth having |
| `gpu-probe.mjs` | times small versions of the engine's own programs, predicts ms per layer for any model |
| `speed-memory.js` | remembers measured speeds in this browser |
| `pledge.js` | suggests how much memory a device should lend |
| `probe.js` | the old processor probe, only for the CPU model |

- `optimal` equals brute force on 200 random hybrid rooms. Planning 12 devices and 64 layers: median 18 to 29 ms.
- `fastest` tries every device that can host, because the 9B's head alone takes 1.5 GB: sometimes the slow PC should host
  one layer so that the fast card can hold 31.
- `pickContext`: up to 32,768 tokens, longer always wins while the room still writes 7 tokens a second; below that a
  doubling may cost 25%. Beyond 32,768 at most 10% per doubling and no extra device.
- `spill.js`: when the cards cannot hold a mixture of experts, devices with a card of their own are described to the planner
  as having more memory and a slower chip, and every share is then checked with `offloadPlan`. Pages offer 40% of the
  reported memory (at most 12 GB) beside a separate card, terminals half of what is free, plus the disk when the file is there.

### 4.5 Signalling: `tools/signal-core.mjs`, `tools/signal.mjs`, `deploy/cloudflare-signal/`

- One set of rules for both servers, written so that nothing is remembered between messages (a Cloudflare Durable Object
  can be put to sleep at any time; each member's facts live on its socket).
- The first device in owns the room. The link carries a key after `#`, which browsers never send to a server; the server
  gets only a SHA-256 proof. With the key you walk in; with only the six-character code you knock and the owner lets you
  in, or leaves the door open. If the owner leaves, the longest-present member takes over, and gives it back if the owner
  returns within ten minutes.
- Room size limit 16. Names, ids and metadata are cut to size.

### 4.6 Native mode: `native/`

- `join.mjs`: a terminal joins a room as a device: `node native/join.mjs "<room link>" [--gpu nvidia] [--memory 5]`.
  It uses the same `Room` class. Checked in a real room with a Chrome tab: exact numbers, right answers, 0.8B and 35B.
- `env.mjs`: gives Node what a browser has: WebGPU (npm `webgpu`, Dawn on Direct3D 12), WebRTC (`node-datachannel`),
  a file-backed Cache, workers, storage. Local GGUF files are used when name and size match the registry.
- `launch.mjs`: `npm run gpu` opens Chrome or Edge on the strong graphics chip in its own profile. Checked: opened
  normally Chrome used the Radeon, opened by the launcher it used the RTX 3060.
- `hardware.mjs`: real memory of the card; `experts.mjs`: reads experts from the model file with several threads;
  `solo.mjs`: a model alone in the terminal (written, never run).
- `native/package.json` keeps these dependencies out of the main project.

### 4.7 Interface: `index.html`, `room.html`, `ui/`

About 4,060 lines, no build step, no new dependency. Fonts are bundled (Inter, JetBrains Mono, Space Grotesk, OFL 1.1), so
the pages work offline and ask Google for nothing.

- **Landing page** (`index.html`, `ui/site.*`): an interactive ring of devices, then the explanation from the "How AI Swarm
  works" page as sections of the site: one model split across tabs (seven steps, click a tab, close a tab), the line of
  layers with cuts you can drag, inside a layer, guessing ahead as a race, the planner with sliders, what crosses the wire,
  who does what (`ui/figures/*.js`).
- **Room page** (`room.html`, `ui/room-page.js`): join, invite with QR, model rows with one line for the memory the room lends,
  window choice, loading, the live ring (`ui/swarm-map.js`), chat (`ui/chat.js`, `ui/markdown.js`, `ui/math.js`: tables, code,
  formulas, thinking, edit, try again), panels, and a "How it works" tab drawn from the real devices (`ui/explainer.js`).
- `ui/view.js` `tidy(state)` is the only place that translates `room.state()` for the page. Fix mismatches there.
- `ui/mock-room.js` (`room.html?mock=1`): a pretend room with scenes three, one, eight, small, knock, guest, lobby, failed,
  resume, chat, full.
- Every value from another device is escaped by default (`html` in `ui/dom.js`).
- Design rules worth keeping: the ring is the signature (layers clockwise from the top, look-back layers drawn long, one colour
  per device for its whole stay, a lap of the ring is a lap of the room); plain words on screen ("notes" for the fixed
  state, "looks back" for attention, "window", "lend"); room traffic never repaints finished messages.
- Left to do: run `bench/ui-real.mjs --split=1` and fix what it shows; repeat the control, overflow and keyboard checks after
  the last rewrite; look at real model rows and real error texts. The three speeds on the landing page (46, 119, 18.6 tok/s)
  need a report in `docs/gpu-reports/` behind them.

### 4.8 Tools and tests

- `npm test` runs `tools/test.mjs` over `tests/`, `ui/tests/` and `native/test/`: 23 files, 794 checks, about 25 seconds.
  `npm test` in `deploy/cloudflare-signal` runs the Worker locally (13 checks).
- `tests/scheduler-spec.test.mjs` (61) and `tests/scheduler-plan.test.mjs` (31): the memory model and the planner.
- `tests/helpers/toy.mjs`: a toy model with exact integer arithmetic. One frame lost, repeated, reordered or undone too far
  changes every later number, and its prompt kernels "round" differently from its single-token kernels, like the real ones.
- `tests/chain.test.mjs` (57 checks): solo against 2, 3 and 5 devices, guessing, devices leaving at five different moments,
  edits, stops, conversations longer than the window. Compares words **and** the state every device holds.
- `tests/room.test.mjs` (37): whole rooms with the real planner over a pretend network: hand-over to the fastest device,
  reloads, the host coming back, guests without WebGPU, forged orders.
- `tests/room-chain.test.mjs` (6): the same code over real weights on the CPU engine.
- `gpu-adapter-test.html`, `gpu-test.html`, `mesh-test.html`: self-test pages for a real device.

---

## 5. Reference: frames, messages, room state

### Frame header (32 bytes, big-endian, on every slice of at most 4,600 bytes)

| offset | type | meaning |
|---|---|---|
| 0 | u16 | magic `0x4153` |
| 2 | u8 | kind: 0 step, 1 prompt, 2 verify, 3 ret |
| 3 | u8 | flags: 1 payload is f32, 2 reset first, 4 return every position, 8 f16 but the last position f32 |
| 4 | u32 | frame number on this link (order and duplicates) |
| 8 / 12 | u32 / u16 | first position / how many positions |
| 14 / 16 | u16 | slice number / slices in the frame |
| 18 | u16 | deal number: frames of an old arrangement are dropped |
| 20 | u32 | payload bytes |
| 24 | u16 | lap number, returned to the host unchanged |
| 26 | u8 | undo: positions of the last verify run to keep, plus one; 0 = no order |
| 28 / 30 | u16 | rewind to slot (before running) / mark slot (after running) |

Frames up to 4 slices go out on both lanes. A receiver delivers frames in order and drops copies.

### Messages between devices (JSON on the ctrl channel)

| from | messages |
|---|---|
| owner or host | `deal`, `become-host`, `host-is`, `stand-by`, `please-leave`, `status`, `chat`, `toast` |
| host only | `turn`, `token` |
| owner only | `clear` |
| devices holding layers | `progress`, `ready`, `cannot-load`, `stage-failed` |
| anyone | `ask`, `stop`, `regenerate`, `edit`, `go-on` |

Everything else is refused (`mayReceive` in `room/protocol.js`). `PROTOCOL` is 3; devices with another number are not dealt layers.

### `room.state()`

`phase` (offline, joining, lobby, idle, loading, ready, answering, recovering, waiting, failed), `code`, `link`, `me`,
`host`, `owner`, `devices[]` (id, name, self, isHost, isOwner, kind, gpu, canRun, why, pledgeBytes, maxPledgeBytes, hidden,
quiet, speed, link, role, range, usedBytes, load, away), `knocking[]`, `model`, `modelChoice`, `models[]`, `context`
(used, limit, window, choice, options, turns, dropped), `plan` (strategy, chain, ranges, predictedTps, why, compare),
`chat[]`, `settings`, `stats`, `reading`, `wire`, `delivery`, `strategy`, `resume`.
Events: `change`, `token`, `flow`, `toast`, `log`, `knock`, `left`.
Methods: `join leave start ask stop regenerate editTurn newChat setPledge setModel setContext setStrategy setThink
setSampling setSeed setGuessAhead setExact approve deny remove dropWorker continueWithout forgetSaved`.

---

## 6. Memory and the context window

Total graphics memory for the whole room, in GB, computed by `scheduler/spec.js` with five saved points, one device:

| model | 8K | 32K | 64K | 128K | 256K | per token | host alone holds |
|---|---|---|---|---|---|---|---|
| Qwen3.5 0.8B | 1.0 | 1.3 | 1.7 | 2.6 | 4.4 | 12 KB | 0.41 |
| Qwen3.5 2B | 1.8 | 2.2 | 2.6 | 3.5 | 5.2 | 12 KB | 0.78 |
| Qwen3.5 4B | 3.7 | 4.6 | 5.7 | 8.0 | 12.5 | 32 KB | 1.04 |
| Qwen3.5 9B | 6.1 | 7.0 | 8.1 | 10.3 | 14.8 | 32 KB | 1.53 |
| Qwen3.6 35B | 20.7 | 21.2 | | 23.3 | | 20 KB | about 0.8 without the draft block |
| Qwen3 1.7B (v1) | 3.5 | 8.7 | | | | 224 KB | 0.32 |

Each extra device adds only its working buffers (3 to 40 MB). The host also keeps the word table in ordinary memory
(0.25 to 0.63 GB). A 9B model with a 128,000-token window needs about 10 GB across a room: three ordinary laptops.

Formulas: attention layer state = window x 2 x kvDim x 2 bytes (Qwen3: x 4 bytes); recurrent layer state =
heads x 128 x 128 x 4 bytes plus a small convolution window, independent of the window. Q4_0 stays 18 bytes per 32
weights on the GPU, Q8_0 34, every other quantised format becomes Q8.

When a conversation outgrows its window, the oldest exchanges are dropped until 60% is free, the page says so, and the
conversation goes on.

---

## 7. Measurements

Machine for all of these: Ryzen 9 5900HX, RTX 3060 Laptop 6 GB, integrated Radeon (Vega), 15.4 GB RAM, Windows 11,
Chrome. The RTX was reached with a Chrome launch flag. One run each unless stated. Devices in one room were separate
Chrome windows on this one laptop, so network delay was near zero.

### v2, hybrid engine alone, whole model on one chip

| model | chip | writes tok/s | reads tok/s | note |
|---|---|---|---|---|
| 0.8B | RTX 3060 | 119 | 1,867 | 1,024-token prompt |
| 0.8B | Radeon | 18.6 | 351 | same text as on the RTX |
| 4B | RTX 3060 | 46 to 48 | 417 | 16,384 window |
| 0.8B native (no browser) | RTX 3060 | 134 | 1,917 | same text as Chrome |
| 4B native | RTX 3060 | 50 | 334 | first long prompt, includes building programs |
| 4B, later run | RTX 3060 | 43 | 599 | 1,536 tokens in one call, int8 prompt kernels on |

### v2, exactness on the real chip (0.8B, RTX 3060)

- Split 10 + 14 layers against one engine: difference of hidden states **0** for a 256-token run and for a single step.
- Same text solo, split, split with guessing, and after returning to a saved point.
- The self-test pages pass on both chips: a small model matches an independent CPU calculation, split equals whole, and the
  loader is bit-exact for Q4_0, Q8_0, Q4_1 and Q6_K.
- A four-question talk ends in the identical token history (same hash) for one device, two devices with guessing, and
  three devices losing one in mid-answer. The loss took 3.9 s to mend.

### v2, real rooms over WebRTC (Chrome windows)

| room | result |
|---|---|
| 0.8B, 4 GB each lent | planner put all layers on the RTX, window 131,072, 132 tok/s |
| 0.8B forced to split (0.62 GB each) | Radeon hosts 2 layers, RTX holds 22; 22 to 29 tok/s, predicted 21.8 |
| 4B split (2.2 and 2.6 GB) | Radeon 6 layers and head, RTX 26; 9 to 11 tok/s, predicted 9.4 |
| 4B split (2.4 and 2.6 GB) | 4 + 28 layers; 9 to 12 tok/s, predicted 11.6 |
| **9B split** (3.2 and 4.5 GB lent) | Radeon 13 layers and head, RTX 19; window 32,768; 6.7 to 8.8 tok/s, predicted 5.0; guessing 3 ahead beat plain writing, 7.9 against 5.4 |
| 4B on the RTX, 8,530-token document | found the hidden word; document read in 25.8 s (330 tok/s); follow-ups started in 0.3 to 0.6 s; 32 to 34 tok/s after it; window 32,768 |

### v2, the real page in real rooms (evening of 24 December, `research/room.mjs`)

The rows are in `research/data/2026-12-24-rooms.jsonl`, the summary in `docs/gpu-reports/2026-12-24-v2-rooms.md`. What changed
the numbers since the afternoon:

| change | effect, measured |
|---|---|
| `awake.mjs` | RTX 3060, 24 layers of the 4B, 90 ms between turns: 26 ms a turn at 510 to 600 MHz without it, 11.4 ms at 1,930 MHz with it; the card draws 65 W instead of 32 meanwhile. The integrated Radeon gains nothing |
| shallow data channels | two Chrome processes on one computer: 36 to 42 Mbit/s with up to 256 KB queued, 9 to 12 and pauses of 600 ms with 4 MB, under 5 with two connections and 1 MB each |
| prompts handed over several runs at a time | one device reading: 25% faster than 256 tokens per call (the draft block took a slow path after each call) |
| prompt returns at half size | a 3,758-token document over a 4B split: 19.7 to 18.0 s |

- **96,909 tokens** of document on the 0.8B (RTX, window 131,072): read in 243.5 s, the hidden password found, the next
  answers started after 0.28 and 0.23 s and ran at 43 and 54 tokens/s.
- 15,131 tokens on the 4B: 38.6 s, then 28 to 33 tokens/s.
- Reading slows down with distance: on the 0.8B 2,336 tokens/s over the first 4,096 tokens and 569 around the 40,000th.
  Cost per token is about 0.4 ms + 24 ns times its position (0.8B), 1.5 ms + 72 ns (4B). The look-back kernel reaches about
  2 TFLOP/s of the chip's 10; its settings (split target, tile width, prefetch) make no difference.
- 35B in a room: Radeon tab with 5 layers, terminal device on the RTX with 35 layers, 4 GB of card, 1.2 GB of memory and the
  disk: 2.7 tokens/s, 33 tokens of prompt in 9.7 s, started in 24.6 s.
- 35B with experts in a page's memory (6 layers, 2 GB of card): prompt, steps and checked runs bit-identical to all on the card.

### v2, 35B on this laptop alone (native, experts on the SSD)

- All three llama.cpp reference answers match (40 tokens each, greedy). 0 GPU errors.
- **1.9 to 3.1 tok/s** at an 8,192 window with 30 to 38 of 256 experts per layer cached on the card and 1.5 GB cached in
  RAM; 64 to 78% of expert lookups hit the card; 90 to 180 MB read from disk per token; 5.2 to 5.7 GB of card memory;
  2.0 to 4.0 GB of process memory. This SSD gives 0.6 to 1.2 GB/s on random reads.
- A 23-token prompt takes 8 to 13 s. A 1,024-token prompt did not finish in 200 s: every block of 48 or more tokens reads
  nearly all 17.5 GB of experts. Not usable for chat on one such laptop; the point is a room whose memory holds the experts.
- Not run: 32K window, a room with the 35B, experts in a browser tab.

### Planner and probe

- Probe against real ms per layer: RTX 3060 within 25% on 0.8B, 2B, 4B, 9B; Radeon 9B within 6%, Radeon 2B 37 to 46% too
  slow. The order of the two chips was right every time. The first probe in a new browser profile takes 1.5 to 2.1 s, later ones under 1 s.

### v1 against Pooled, same files, same chips (24 December, before the rebuild)

| | Pooled | AI Swarm v1 |
|---|---|---|
| Qwen3 1.7B engine, RTX 3060: reading / writing tok/s | 251 / 64.7 | 96 / 58.7 |
| whole app on the RTX, 1.7B | 47.4 | 47.5 |
| split over RTX + Radeon, 1.7B writing | 10.0 to 12.7 | 14.2 |
| 450-token prompt, split, 1.7B | 6.8 s | 12.5 s |
| device closed mid-answer, pause (0.6B) | 67.7 s (60 s wait for its return) | 4.8 s |

v1's planner timed the processor instead of the graphics chip and picked a chip by chance: 13.8 and then 67.9 tok/s for
the same room. That is what the GPU probe fixed.

The drift measurements are in [RESEARCH.md](RESEARCH.md).

---

## 8. Pooled in depth

State studied: commit `ea43f0d`, 13 December 2026. MIT. 699 commits, releases 0.2.0 (7 Sep), 1.0.0 (28 Sep), 2.0.0
(16 Oct), 695 stars, about 67,000 lines without tests and 66,000 lines of tests. Numbers in this section are Pooled's own,
from its README and `docs/bench-log.md`, unless marked "measured here".

### What it offers

- **Rooms** in the browser, **Code mode** (an agent that writes and runs small apps with live preview), `pooled serve`
  (an OpenAI and Anthropic compatible API for coding tools), a command line (`pooled host / join / chat`), a native room
  node, an OpenClaw plugin, a relay (TURN) on by default on its site.
- **Models:** Qwen3.8 27B Q4_0 (about 17 GB, up to 64K), Qwen3.6 35B MoE (about 22.5 GB, up to 128K), Qwen3.8 Flash 125B
  from the SSD (experimental, 64K), Qwen3 1.7B (16K). Developer only: 0.6B, 4B, 122B. Its roadmap says Qwen3.5 2B and 9B
  "share the layout, so they are entries plus a golden test"; we verified that 0.8B and 4B run unmodified.
- **Speeds on an NVIDIA GB10:** 35B 40 to 46 tok/s plain, 65 to 84 guessing ahead; 27B 10 to 11 plain, 20 to 27 guessing.
  Mac Studio alone runs the 125B at about 8 tok/s.
- **With added network delay** (35B, two devices, plain / guessing): 27.9 / 32.7 tok/s at 0 ms, 12.9 / 20.6 at 20 ms,
  7.2 / 13.5 at 50 ms.

### How it is built

| area | files and lines | what is notable |
|---|---|---|
| `engine/` | 48 files, 19,776 | `qwen35.js` alone 4,232 lines: fused kernels, tiled prompt attention, int8 prompt kernels (NVIDIA only), draft chains in one GPU submission, ranking on the GPU. Rule: a faster kernel ships only if output stays bit-identical or passes a written evaluation |
| `room/` + `room.js` | 47 files, 11,724 + 6,628 | `pipeline.js` (six prompt frames in flight, checkpoints), `transport.js` (protocol 4), `liveness.js`, `plan.js`, `model-loader.js` |
| `cli/`, `packages/` | 6,964 and 6,219 | the terminal client, native node on Dawn, plugin |
| `harness/` | 6,850 | Code mode: tools, sandboxed preview, sessions |
| tests | 373 files, 54,826 | unit, synthetic models, multi-browser rooms with added delay, loss and freezes, goldens from llama.cpp |

- **Transport:** 32-byte header, slices of 4,600 bytes, always 2-byte numbers, four parallel connections, small frames
  twice, back-pressure, a keep-alive every 10 ms for phones' Wi-Fi.
- **Placement:** fastest device first within what each lends, chain in join order, network delay ignored; host = computer
  before phone, most memory, then clearly faster chip. A phone counts as 20 times slower until timed. Much of `plan.js`
  (898 lines) fits experts into card, RAM and disk.
- **Speed probe:** copy speed of two 64 MB buffers (30 lines), then real layer times from answers.
- **Saved points:** two answers plus the system prompt, on the GPU and on disk, including all K and V rows.
- **Leaving:** a device keeps its place for 60 seconds; then layers are dealt again and the answer is continued by reading
  the prompt and the words so far again in batches. It accepts that a near-tie word may then differ.
- **Sampling:** temperature and top-k with ordinary random numbers. Only greedy answers can be repeated.
- **Security:** six-character code, host approval with a six-digit check, a 128-bit invite key in the link, proofs bound to
  the encryption fingerprints of each link, sender checks on orders.
- **Experts from disk in a tab** (35B): resident 58 to 60 tok/s, all experts offloaded about 8.5, from disk 2 to 6, bit-exact.

### Its open issues that touch our strengths

27 (order the chain by delay, choose the host by ability), 58 (hand over when the host leaves), 289 and 8 (audited
computing), 9 (overlapping laps), 10 (splitting experts over devices), 68 (a split MoE output bug).

---

## 9. Side by side

| | Pooled | AI Swarm v2 |
|---|---|---|
| Largest model in a room | 125B (experimental), 27B and 35B | 35B, tried with two devices |
| Small models with long windows | 1.7B at 16K | 0.8B to 9B, up to 262,144 tokens by design, 131,072 opened here |
| Window choice | longest step at full speed | longest window worth its cost, from the exact memory model |
| Planner | fastest first, no delay, join order | fastest first and an exact search with link delay, head cost, host choice; the better one wins |
| Speed input | copy probe, then answers | probe built from the engine's own programs, then real layers, then answers, remembered |
| Wire precision | always 2-byte | lossless from 16 to 33 Mbit/s up, by model; 2-byte below |
| Waiting graphics cards | nothing found | kept at full clock |
| Documents | not in rooms | attached, dropped or pasted |
| Repeatable random answers | no | yes, also with guessing and after a device is lost |
| After a device is lost | re-read in batches, may differ at near ties | recorded runs repeated exactly |
| Wait for a returning device | 60 s | 4 to 25 s by size, or skip |
| Saved points | grow with the conversation, also on disk | constant size, on the GPU only |
| Loading Q4_0 / Q8_0 weights | converted in JavaScript | separated on the GPU |
| Links | 4 connections | 2 connections |
| Security | proofs bound to link encryption | the same, plus a table of who may send which message |
| Relay | on by default on its site | supported by the Cloudflare worker when keys are set |
| Agent, API, plugin | yes | no |
| Terminal device | yes, shipped | works in a room |
| Tests | about 1,900 checks run here | 794 checks |
| Size without tests | about 67,000 lines | about 11,000 lines of our own, 14,049 imported |

**Adopted from Pooled in v2:** the engine; fastest-first planning; the idea of a GPU probe; small frames twice on parallel
connections; back-pressure and keep-alives; orders riding on frames; several prompt runs in flight; draft block and
repeated-text guesses with depth chosen by measured speed; heartbeats; a key in the link and approval; a window ladder;
parking experts in RAM and on disk; the native node approach.

**Ours:** exact search and window choice, constant-size saved points and one-mechanism conversation moves, exact replay by
verify runs, position-keyed draws, lossless wire by measured link, piece store and GPU unpacking, manifests, stateless
signalling rules, the toy-model test bench, the CPU engine.

---

## 10. Decisions and their reasons

- **Import the engine, own the room.** The engine is years of kernel work under a friendly licence. The room, planner and
  recovery are where our research is, so those are ours and small enough to read in an afternoon.
- **Small hybrid models first.** They give the conversation the user wants on machines the team has. The 35B is the
  stretch goal for rooms with 21 GB between them.
- **Prompt runs are recorded.** Prompt kernels and single-token kernels sum in different orders and differ in the last
  bits. Repeating the same runs is what makes a rebuilt memory equal, not close.
- **The int8 prompt kernels are used only where they cannot do harm:** rooms of NVIDIA chips alone with links fast enough for
  unrounded numbers. Measured on 24 December: when a layer read with them is rebuilt on an AMD chip, one word in 300 changes,
  and with rounded numbers one in 240 even on the same chip, against one in 90,000 and one in 2,500 with the ordinary
  kernels. The room decides at the start of a conversation (`_mixed` in `room/room.js`) and keeps to it.
  `setExact(true)` forces ordinary kernels and unrounded numbers.
- **Fixed kernel shapes.** Pooled picks its fastest kernel shape by timing at load, which can change the last bits between
  two loads. We keep one shape.
- **Thinking is off by default.** Thousands of hidden tokens at 10 to 40 a second is minutes of waiting. It is one toggle.
- **The grace period is short** because a small model's layers move in seconds. It grows with what the device held.
- **Only the owner starts a room and clears the conversation;** anyone may ask, stop and edit.

---

## 11. Known limits and open problems

1. **Untested on real hardware other than this laptop:** phones, Intel and Apple chips, several computers over Wi-Fi, a relay,
   the deployed site, macOS and Linux. Everything above ran in several browser windows on one machine.
   **Written last and checked only without a graphics chip** (GPU testing was stopped at the user's request, the laptop ran
   at 75 to 86 °C): another device taking over from a lost host, ordinary kernels in rooms with several makes of chip,
   replanning a 35B room that uses computer memory, and a built site that loads models from huggingface.co. Scripts for the
   first and the last are ready: `bench/hostgone.mjs` and `bench/deployed.mjs` in the scratch folder, under a minute and about
   three minutes. How much the ordinary kernels slow reading on the RTX is not measured (`bench/exactcost.mjs`).
2. **Reading very long prompts is slow at the far end** (section 7). A better look-back kernel could give perhaps 1.5 to 2
   times. Ideas: two query rows per thread for every load from shared memory; wider groups of queries than 16.
3. **Guessing ahead rarely wins** on this laptop: drafts cost the host as much as they save when hops take 1 ms. It should
   matter on real networks. It is off for the 35B when any device fetches experts.
4. **Hidden states are not private.** Published work recovers most of a prompt from them. Say so; do not claim privacy
   between members of a room.
5. **Host loss** ends the answer in progress. The conversation resumes when the host's page is back. If it is not back after
   12 s, the room's owner has another device take over from what everyone sees (`_succeed`, `_talk`): the words are all
   there, the text of documents is not, and thoughts are gone.
6. A slow chip as host reads long prompts slowly, partly because it fills the draft block's memory even when guessing loses.
7. The probe is 37 to 46% off on one model and chip (Radeon, 2B). The first start on a new device can load twice because of
   such misses; the measured speed is remembered afterwards.
8. The first start of a page takes 6 to 30 s here, most of it reading the file and building about 100 programs.

---

## 12. Running, testing, debugging

```
npm install
npm start                       http://localhost:8442 here, https://<this machine>:8443 for other devices
npm test                        everything; npm test -- room wire   only files matching these names
npm --prefix native install     once, for the native mode
npm run gpu                     Chrome on the strong graphics chip
npm run join -- "<room link>"   this machine as a device, without a browser
npm run build                   the static site in dist/
npm run manifest -- <id> <file.gguf>
node tools/vendor-engine.mjs <pooled checkout>
```

- Other devices need HTTPS: `npm start` makes a certificate for this network by itself, and each device accepts the warning once. WebGPU and WebRTC do not work on plain http.
- **Which chip does the browser use?** Chrome on Windows ignores the page's wish and takes the power-saving chip. Either
  Windows Settings > System > Display > Graphics > add Chrome > High performance, or `npm run gpu`.
- In the browser console: `room.state()`, and `room.on("log", console.log)`.
- Local model files go in `models/<id>/` (ignored by git); without them pages download from huggingface.co.

---

## 13. Things that cost us time

- `core.autocrlf` is on: 24 files have CRLF in the working tree. Multi-line search and replace silently misses them.
- Chrome on Windows ignores `powerPreference`; `--force_high_performance_gpu` on a Chrome we launch ourselves works.
- A WebGPU device requested without `requiredLimits` binds at most 128 MB and then computes zeros without an error.
- Waiting for each allocation's error scope serialises a load; collect the answers instead.
- An idle laptop GPU runs far below its speed for the first few hundred milliseconds. Early timings were seven times off.
- Browser timers on Windows tick every 15 ms, and hidden tabs are slowed several-fold.
- A single data channel starts slowly: a 384 KB burst read as 35 Mbit/s inside one computer, 175 with a longer look.
- `postMessage` of a typed-array view copies the whole buffer behind it, and `push(...ids)` fails on a long prompt.
- The GGUF expert tensors are three-dimensional; the engine treats them as one tall matrix.
- npm `webgpu` 0.6.2 cannot use Vulkan on Windows; Direct3D 12 works.
- A graphics card that waits between short jobs lowers its clock and answers two to three times slower. What keeps it awake is
  having *something* running, not how much: one core in a loop is enough.
- **A data channel with more than about 512 KB queued stalls** for half a second at a time (Chrome, one computer). Keep the
  queue outside the channel.
- The first `new RTCPeerConnection` in a page blocks its main thread for about a second. It is made early, during "Connecting".
- Text a page types into a box with `insertText` is very slow for long texts; a real paste is not. Playwright's `fill` types.
- `import(condition ? "a" : "b")` is invisible to the static build: the built site had no `room/room.js`. The build now refuses.
- `.gitignore` excluded `models/manifests/`. Without them no Qwen3.5 model loads from a fresh clone. Fixed.
- The certificate in `certs/` had run out on 9 December and was for another network. `npm start` now makes a new one by
  itself when needed (`tools/cert.mjs`, no OpenSSL).
- Two scripts that measure at once, or a build next to a measurement, change speeds by a third on this laptop.

---

## 14. What to do next, in order

1. **Try it on real devices** (the user): two computers and a phone on one Wi-Fi, then more. The log at the bottom of the
   *Answers* tab can be copied and says what each device did.
2. **Decide** whether CONTEXT.md and RESEARCH.md belong in a public repository. Everything else is committed.
3. **Deploy**: Worker and static site (docs/DEPLOY.md); the public address still serves version 1. Then the same tests over the internet, with a relay.
4. **The paper**: RESEARCH.md. The drift study runs on the new engine (`research/drift.mjs`); next are more models, longer
   answers and the team's other chips.
5. **A faster look-back kernel** for long prompts (section 11, item 2).
6. The 35B's draft block with its experts kept off the card, for guessing ahead on real networks.
7. **Free disk space:** the 35B test file (20 GB) is in the scratch folder; `models/qwen3.6-35b` is a link to it. Remove the
   link with `cmd /c rmdir models\qwen3.6-35b`, never with a recursive delete.

35B file facts: `bartowski/Qwen_Qwen3.6-35B-A3B-GGUF` at `5c2410d71524f4f72b023ce8daf7a80528226d5f`, file
`Qwen_Qwen3.6-35B-A3B-Q4_0.gguf`, 20,836,243,072 bytes, sha256
`52312daa5b2190c1f5723d33c3315c01c55af4206f6c6e6eb63f3d8dd52bb85e`.

---

## 15. Where everything is

- **Repository:** `E:\swarmllm`. Model files: `models/qwen3.5-{0.8b,2b,4b,9b}/`, `models/qwen3-{0.6b,1.7b,4b}/`, `models/smollm2-135m/`.
- **Scratch folder** (temporary, a reboot or cleanup can clear it):
  `C:\Users\Tanmay Singh\AppData\Local\Temp\claude\s\569028122764\scratchpad\`
  - `notes/HANDOVER-native.md`, `HANDOVER-scheduler.md`, `HANDOVER-ui.md`, `HANDOVER-docs.md`: exact state of each part.
  - `notes/V2-PROGRESS.md`, `V2-CONTRACT.md`: running notes and the shared contract; `notes/PROGRESS.md`: the comparison.
  - `notes/*.json`, `drift.jsonl`, `engine-runs.jsonl`, `rooms.jsonl`: raw results.
  - `bench/`: earlier versions of what is now in the repository's `research/` folder, and the page checks `ui-check.mjs`,
    `ui-sweep.mjs`, `ui-attach.mjs`; `v2room.mjs` (real rooms in several Chrome windows), `v2talk.mjs`, `v2split.mjs`, `v2loader.mjs`,
    `v2prefill.mjs`, `v2selftest.mjs`, `drift.mjs`, `lib.mjs`; run anything that uses the GPU through `gpu.sh`.
  - `pooled-src/`: Pooled at `ea43f0d`. `models35/`: the 35B file. `native/`, `sched/`: test scripts of those parts.
- **Private pages:** "Pooled and AI Swarm" <https://claude.ai/artifact/UydLiqVuZa9ib3dxHN5977>,
  "How AI Swarm works" <https://claude.ai/artifact/E5GcGUZv89Szzmw1K7UvmC>.
