# Checklist

What is built, how it was checked, and what comes next. Version 2, 24 December 2026.

**[x]** built and checked · **[~]** built, not checked everywhere it should be · **[ ]** not started

The numbers behind these lines are in [docs/gpu-reports/2026-12-24-v2-rooms.md](docs/gpu-reports/2026-12-24-v2-rooms.md).
The checklist of the first version is in the repository's history, at commit `f308137`.

## Models and windows

- [x] Qwen3.5 0.8B, 2B, 4B, 9B and Qwen3.6 35B, from pinned files with recorded checksums
- [x] Windows of up to 262,144 tokens; the room opens the longest one that keeps writing comfortable
- [x] 96,909 tokens of document read in the page, a detail in the middle found, follow-ups in under a third of a second
- [x] Documents by button, drop or paste (text, code, Word), with their size shown before sending
- [x] When a conversation outgrows its window the oldest exchanges are let go, and the page says so
- [x] 35B: experts in a computer's memory or on its disk, same bits as with everything on the card
- [~] 35B over several computers: run with two devices on one laptop; more machines not tried yet
- [ ] Faster reading of very long prompts: the look-back kernel uses about a fifth of what the RTX 3060 can do

## The room

- [x] Join by link, QR code or six letters; the owner lets in whoever only has the letters
- [x] Every connection proves that it holds the room's key and that nobody sits in the middle
- [x] Start from any device; the best one becomes the host
- [x] Ask, stop, edit and try again from any device; everyone sees the same conversation
- [x] Thinking on or off for each question
- [x] A device closed in the middle of an answer: planned around, the answer goes on
- [x] A device reloaded in the middle of an answer: takes its layers up again
- [x] The host's page reloaded: the room starts again by itself with the conversation it had
- [x] The host's tab dies: the conversation is kept to within a few words
- [~] The host gone for good: after 12 seconds another device takes over from the words everyone has on screen. Checked in
  simulated rooms, not yet with real browsers

## Speed

- [x] Graphics chips timed with the engine's own kind of work, then with the real layers
- [x] Exact search over devices, order, cuts and host, with network distance
- [x] A waiting graphics card is kept at full speed (2.3 times faster turns on the RTX 3060)
- [x] Data channels kept shallow, which doubles to quadruples how much a link carries
- [x] Guessing ahead, with how far to guess learned during the answer
- [ ] Experts and draft block for the 35B's guesses

## Devices

- [x] Chrome on Windows with NVIDIA and AMD chips, also both in one room
- [x] A terminal device without a browser, in one room with a browser
- [x] A launcher that opens a browser on the fast graphics chip
- [~] Phones: the phone layout, limits and identity are checked in Chrome on a computer; no real phone yet
- [ ] Intel and Apple chips
- [ ] macOS and Linux for the terminal device

## Putting it on the internet

- [x] Static build
- [x] Introduction service on Node, and as a Cloudflare Worker run in Cloudflare's runtime on this computer
- [ ] Both deployed, with a relay for networks that allow no direct connection
- [ ] Tests on every push

## The paper

- [x] Drift after a device leaves, measured on two makes of chip, with its main cause and a remedy
- [ ] The same on the version 2 engine and larger models, with the missing control
- [ ] More kinds of chip, longer answers, the cost of each remedy
