# Third-party notices

This project includes work from the projects below. Their licence terms are reproduced as those licences ask.

---

## Pooled (formerly SwarmLLM)

From <https://github.com/Nehanth/pooled>, by Nehanth Narendrula:

- **The engine.** Every file under `engine/upstream/`, from commit `ea43f0d61b529695cce636f6f38bf06e063cb00a`, used
  unmodified apart from a header naming its origin.
- **The interface design.** `index.html` and `room.html` began as adaptations of its landing and room pages.
- **Techniques** described in [UPSTREAM.md](UPSTREAM.md), written anew here. `native/experts.mjs` and parts of
  `native/env.mjs` and `engine/offload.mjs` follow its native room device closely, and say so.

```
MIT License

Copyright (c) 2026 Nehanth Narendrula

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```


## Fonts

`ui/fonts/` holds latin subsets of three fonts, each under the SIL Open Font License 1.1. The licence text and the
copyright lines are in [`ui/fonts/OFL.txt`](ui/fonts/OFL.txt).

| Font | By |
|---|---|
| Inter | The Inter Project Authors |
| JetBrains Mono | The JetBrains Mono Project Authors |
| Space Grotesk | The Space Grotesk Project Authors |

## Packages

Installed from npm, not included in this repository.

| Package | Licence | Used for |
|---|---|---|
| `ws` | MIT | introductions between devices |
| `pptxgenjs` | MIT | building the slide deck |
| `webgpu` (Dawn) | MIT, with Dawn under BSD-3-Clause | the graphics chip without a browser, in `native/` |
| `node-datachannel` | MPL 2.0 | connections without a browser, in `native/` |

## Models

Weights and tokenizers are downloaded from their publishers when a room starts and are not part of this repository. The
Qwen models are published by Alibaba Cloud under the Apache 2.0 licence, SmolLM2 by Hugging Face under the same licence.
The GGUF files of Qwen3.5 and 3.6 are bartowski's conversions.
