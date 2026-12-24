# What comes from Pooled

AI Swarm began on the engine of [Pooled](https://github.com/Nehanth/pooled) (formerly SwarmLLM) by
Nehanth Narendrula, published under the MIT licence. This page says exactly what was taken, at which version, and what was
learned from it. The licence text is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## The engine, copied unmodified

| | |
|---|---|
| Folder | `engine/upstream/` |
| Version | commit `ea43f0d61b529695cce636f6f38bf06e063cb00a`, 13 December 2026 |
| Size | 32 files, 14,177 lines |
| Changes | three comment lines at the top of each file, saying where it came from |

| Files | What they do |
|---|---|
| `qwen35.js`, `preset.js`, `topk.js`, `wgsl/qwen35.js`, `wgsl/attn_dec.js`, `wgsl/attn_tile.js`, `wgsl/layer_fuse.js` | `Qwen35Engine`: Qwen3.5 and 3.6, any range of layers, guessing ahead |
| `wgsl/moe.js`, `wgsl/moe_group.js`, `expert_*.js`, `map_kick.js` | mixture of experts, and experts kept in memory or on disk |
| `dense.js`, `engine.js`, `wgsl/base.js`, `wgsl/dense.js` | `DenseEngine`: Qwen3 |
| `wgsl/coop.js`, `wgsl/gemm*.js`, `wgsl/prune.js`, `compile.js`, `autotune.js`, `coop-tune-options.js` | the matrix kernels and how they are built |
| `gguf.js`, `safetensors.js`, `quant.js`, `tokenizer.js`, `sampling.js` | reading model files, text to tokens |
| `selftest.js` | the engine's own checks, run by `gpu-test.html` |

To bring in a newer version:

```bash
node tools/vendor-engine.mjs <path to a checkout of pooled>
npm test
```

then open `gpu-test.html` and `gpu-adapter-test.html` on a real graphics chip and update the commit here and in the
notices. Files in that folder are never edited by hand; anything of ours goes in `engine/` around it.

## The interface, adapted

The first pages of this project adapted Pooled's landing and room pages: the paper and ink palette, Space Grotesk and
JetBrains Mono, the pill shapes, the split between joining and being in a room. The pages have been rewritten since and
keep that family resemblance. Both say so in their headers.

## Ideas that came from there

Written anew here, after reading how Pooled does it:

- filling the fastest device first when sharing out layers, and timing the graphics chip instead of the processor
- small frames sent twice over parallel connections, slices of 4,600 bytes, several prompt runs under way at once
- orders about the model's memory riding on the frames they belong to
- guesses from the model's draft block and from repeated text, with the depth chosen by measured speed
- a key in the invitation link, approval by the owner, proofs bound to a link's encryption
- experts read from an ordinary model file with several threads, and a device that joins from a terminal

## What is this project's own

- the planner's exact search over subset, order, cuts and host, and the choice of the context window (`scheduler/`)
- the memory and speed model of every layer, and the speed probe built from the engine's programs
- the conversation as one run of tokens that is moved, not appended (`room/conversation.js`), and saved points whose size
  does not depend on the length of the conversation (`engine/hybrid.mjs`)
- recovery that repeats the recorded work, and random draws tied to a word's position (`room/chain.js`, `room/sampling.js`)
- unrounded hidden states wherever a link can carry them (`room/wire.js`)
- loading: pieces kept by the browser, unpacking on the graphics chip, manifests (`engine/source.mjs`, `engine/loader.mjs`)
- keeping a waiting graphics card at full speed (`engine/awake.mjs`)
- learning lap time and hit rate separately to choose how far to guess (`room/guess.js`)
- introduction rules that keep no state between messages (`tools/signal-core.mjs`)
- the processor engine used as an independent reference (`engine/cpu.mjs`), the pages (`ui/`), the tests
