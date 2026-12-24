<h1 align="center">AI Swarm</h1>

<p align="center"><b>Many devices, one model. It keeps answering when one of them walks away.</b></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#models">Models</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#measured">Measured</a> ·
  <a href="docs/DEPLOY.md">Deploy it</a> ·
  <a href="#built-on">Built on</a>
</p>

<p align="center">
  <img alt="tests" src="https://img.shields.io/badge/tests-794%20passing-3ddc84">
  <img alt="runtime" src="https://img.shields.io/badge/runs%20on-WebGPU%20%2B%20WebRTC-3b5bff">
  <img alt="install" src="https://img.shields.io/badge/install-none-7c5cff">
  <img alt="licence" src="https://img.shields.io/badge/licence-MIT-16171c">
</p>

---

Open a link on a few laptops and a phone, and they become one language model. Each device holds some of the model's
layers on its graphics chip, the devices pass numbers to each other directly, and everyone in the room reads the same
conversation. Nothing is installed and no server sees a word of it.

- **Long conversations.** Windows of up to 262,144 tokens. The room opens the longest one its devices hold at a
  comfortable speed. Drop a file on the page and ask about it.
- **Models from 0.8 to 35 billion parameters**, from the Qwen3.5 and 3.6 families.
- **The fastest chip does the most.** Every device is timed with the same kind of work the model will ask of it, and the
  planner finds the best arrangement, including who should run the conversation and who should stay free as a spare.
- **Devices may leave.** Their layers move to the others, the memory of the conversation is rebuilt, and the answer
  carries on from the word it had reached. If the device that runs the conversation goes, another one takes it over.
- **Answers can be repeated.** With the same seed, the same questions get the same answer on the same kind of graphics
  chip, however the layers are shared out. A room with several makes of chip uses the same arithmetic on all of them.

**Team SE7EN**: Tanmay Singh, Panshul Arora, Aaarati Deshmukh.

## Quick start

You need [Node.js](https://nodejs.org) 20 or newer, and Chrome or Edge on each device.

```bash
npm install
npm start
```

1. Open <http://localhost:8442> on this computer and press **Open a room**.
2. Scan the code with a phone, or open the link on another computer in the same network. This computer signs its own
   certificate, so each device asks once: *Advanced, then Proceed*.
3. Pick a model and press **Start the room**.

Model files are fetched from Hugging Face the first time, each device only its own layers, and kept in the browser for
the next time. A copy in `models/<id>/` is used instead when there is one.

**Two graphics chips in your laptop?** Windows usually gives the browser the slow one. `npm run gpu` opens a window that
uses the fast one, or set it for good under *Settings, System, Display, Graphics*.

**A computer without a browser** can join too:

```bash
npm --prefix native install
npm run join -- "<the room's link>"
```

## Models

Graphics memory the whole room needs between its devices, by length of conversation:

| Model | Download | 8K tokens | 32K tokens | 128K tokens | Good for |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 0.5 GB | 1.0 GB | 1.3 GB | 2.6 GB | trying a room out; phones |
| Qwen3.5 2B | 1.3 GB | 1.8 GB | 2.2 GB | 3.5 GB | a light assistant |
| Qwen3.5 4B | 2.8 GB | 3.7 GB | 4.6 GB | 8.0 GB | everyday use on two or three devices |
| Qwen3.5 9B | 5.7 GB | 6.1 GB | 7.0 GB | 10.3 GB | the strongest answers for a few laptops |
| Qwen3.6 35B | 20.8 GB | 19.9 GB | 20.3 GB | 22.2 GB | four computers and more |

The 35B is a mixture of experts: a word uses 8 of the 256 experts in each layer. A computer with a graphics card of its
own keeps the rest in its ordinary memory, and the terminal client can also read them from disk, so a room needs less
graphics memory than the table says. Earlier Qwen3 models (0.6B, 1.7B, 4B) are there too, and a 135M model that runs on
the processor alone.

## How it works

```
host      text -> numbers -> its layers ──► device B ──► device C ──┐
  ▲                                                                 │
  └── picks the next word ◄── scores ◄── the last layer's result ◄──┘
```

One device is the **host**: it turns text into tokens, picks every word and keeps the conversation. The others each run a
stretch of layers. For every word one short list of numbers goes round the room, 4 to 16 KB a hop.

The landing page explains each part with something to play with, and the **How it works** tab inside a room draws it with
the real devices. The short version:

**Why long conversations fit.** In these models three layers in four keep a summary of fixed size, and only every fourth
remembers every word. A token of conversation costs 12 to 32 KB for the whole model, instead of a few hundred.

**The planner** (`scheduler/`). A word visits every device in turn, so more devices add memory, not speed. The planner
weighs each chip's measured speed, the memory it lends and the distance between every pair, and searches subsets, order,
cuts and host together. It leaves a device out when including it would slow the room down.

**Guessing ahead** (`room/guess.js`). A trip round the room with four words takes barely longer than one with a single
word. The room guesses the next few, sends them together and keeps the ones the model agrees with. The text is the same
with guessing on or off; the room learns by itself when it is worth it.

**Leaving and coming back** (`room/chain.js`, `room/host.js`). The host records how the conversation was computed. When a
device leaves, its layers move, and the recorded work is repeated the same way, so on the same kind of chip the rebuilt
memory is equal, not similar. Random choices come from a hash of the conversation's seed and the word's position, so they repeat as well.

**Exact numbers between devices.** Hidden states travel unrounded wherever the link can carry them, so the answer does not
depend on where the model was cut.

**Privacy.** The introduction server sees a room code, device names and connection details. Prompts, answers and
everything in between go directly from device to device, encrypted, and the devices prove to each other that nobody sits in
the middle. People in the same room can see the conversation: that is what a room is.

## Measured

One laptop, 24 December 2026: Ryzen 9 5900HX, RTX 3060 Laptop (6 GB) and the Radeon chip inside the processor. Devices in
a room are separate Chrome windows on their own chip, driven through the real page.
Data: [`research/data/2026-12-24-rooms.jsonl`](research/data/2026-12-24-rooms.jsonl), conditions in
[`docs/gpu-reports/2026-12-24-v2-rooms.md`](docs/gpu-reports/2026-12-24-v2-rooms.md).

<!-- measured -->
| Room | Model | Window | Writes, tokens/s | A follow-up starts after |
|---|---|---|---|---|
| RTX 3060 | Qwen3.5 0.8B | 256K | **108** | 0.1 s |
| RTX 3060 | Qwen3.5 4B | 32K | **49** | 0.4 s |
| Radeon | Qwen3.5 0.8B | 64K | **16.1** | 0.4 s |
| Radeon (layers 1 to 8) + RTX 3060 (layers 9 to 32) | Qwen3.5 4B | 32K | **9.6** | 0.9 s |
| Radeon (layers 1 to 5) + RTX 3060 (layers 6 to 32) | Qwen3.5 9B | 32K | **7.6** | 1.3 s |

- **A device closed in the middle of an answer:** the room was back after 8.6 s with 2 devices and finished the answer. That includes four seconds of waiting in case it returns.
- **A device reloaded in the middle of an answer:** it had its layers again and the answer went on after 6.7 s.
- **A document of 15,144 tokens** on Qwen3.5 4B and one RTX 3060: read in 49 s, and the detail hidden in it found. The next question started its answer after 0.7 s.
- **A document of 96,909 tokens** on Qwen3.5 0.8B: read in 4 minutes and 4 seconds, the detail found, and the next answers
  started within 0.3 s.
- **Qwen3.6 35B, a 21 GB model, on this one laptop:** 5 layers in a browser on the Radeon, 35 in the terminal client on the
  RTX 3060 with 4 GB of it, most experts read from disk: 2.7 tokens a second.
<!-- /measured -->

## Layout

```
room/          the room: links, who may do what, the conversation, the chain of devices, recovery
scheduler/     memory and speed of every model, the planner, the window choice, the speed probe
engine/        loading a share of a model onto the graphics chip and running it
  upstream/    the WebGPU engine from Pooled, unmodified
models/        what can be run: files, checksums, settings
ui/            the pages, without a build step or a framework
native/        a device without a browser, and a launcher that picks the fast chip
tools/         the server for your own network, the static build, small utilities
deploy/        the introduction service as a Cloudflare Worker
research/      measuring scripts and raw results
tests/         everything that can be checked without a graphics chip
```

## Commands

```bash
npm start                    # the pages and introductions, on this network
npm test                     # every check that needs no graphics chip
npm test -- room wire        # only some of them
npm run gpu                  # a browser on the fast graphics chip
npm run join -- "<link>"     # this computer as a device, without a browser
npm run build                # the static site, in dist/
```

`gpu-test.html` and `gpu-adapter-test.html` check the engine on the device that opens them, `mesh-test.html` a link between
two devices, and `probe.html` shows what a device can do.

## Built on

The WebGPU engine in `engine/upstream/` is [Pooled](https://github.com/Nehanth/pooled) by Nehanth Narendrula, used
unmodified under the MIT licence, and the first version of these pages followed its design. Which files, which version and
which ideas: [UPSTREAM.md](UPSTREAM.md). Licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The models are Qwen's, under the Apache 2.0 licence, in GGUF files published by Qwen and by
[bartowski](https://huggingface.co/bartowski).

AI Swarm itself is under the [MIT licence](LICENSE).
