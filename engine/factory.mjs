// EngineFactory: the one place room/room.js asks for an engine. It never imports
// an engine class directly -- see blueprint section 5.4.
//
//   Room runtime
//       | one engine contract, whatever the model
//       v
//   createEngine ── cpu-smollm ───► CpuEngine          (engine/cpu.mjs)
//       |
//       ├────────── dense-gguf ───► GpuEngineAdapter   (engine/gpu-adapter.mjs)
//       |                               └─► upstream DenseEngine       Qwen3
//       |
//       └────────── hybrid-gguf ──► HybridEngine       (engine/hybrid.mjs)
//                                       └─► upstream Qwen35Engine      Qwen3.5, 3.6
//
// Every engine kind answers embedRun(tokenId, pos), runHidden(x, pos),
// headFromHidden(x) and reset(), plus layerCount, bytesLoaded, maxSeq and hidden.
// The GPU kinds add runs of positions, guesses and saved points (runPrompt,
// runVerify / undoTo, mark / rewind); room/chain.js uses them when they are there.

import { CpuEngine } from "./cpu.mjs";
import { GpuEngineAdapter } from "./gpu-adapter.mjs";
import { HybridEngine } from "./hybrid.mjs";

export class EngineNotAvailableError extends Error {
  constructor(descriptor, reason) {
    super(`${descriptor.label} is not available: ${reason}`);
    this.name = "EngineNotAvailableError";
    this.descriptor = descriptor;
  }
}

// opts: { layerRange, hasEmbed, hasHead, maxSeq, onProgress, signal, kv, exact, experts, device?, caps? }
export async function createEngine(descriptor, opts = {}) {
  switch (descriptor.engineKind) {
    case "cpu-smollm":
      return CpuEngine.load(descriptor.dir, opts);
    case "dense-gguf":
      return GpuEngineAdapter.load(descriptor, opts);
    case "hybrid-gguf":
      return HybridEngine.load(descriptor, opts);
    default:
      throw new EngineNotAvailableError(descriptor, `unknown engine kind "${descriptor.engineKind}"`);
  }
}
