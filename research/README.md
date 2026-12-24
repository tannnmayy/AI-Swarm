# Research

The scripts that measured what this project claims, and what they returned. They drive real Chrome windows on real
graphics chips, so they are not part of `npm test`.

```bash
npm install --no-save playwright      # once; Chrome itself has to be installed
node research/room.mjs --devices=nvidia:2.6,amd:2.4 --model=qwen3.5-4b
```

`nvidia` starts Chrome on the fast chip of a Windows laptop with two; any other name gets Chrome's own choice. The number
is the memory the device lends, in GB. Model files are read from `models/<id>/`.

| Script | Question |
|---|---|
| `room.mjs` | How does a whole room behave, through its pages? Speeds, long documents, devices closed or reloaded in the middle |
| `terminal.mjs` | The same with a device that has no browser |
| `drift.mjs` | Does an answer continue as it would have after its layers moved? |
| `split.mjs` | Are the numbers of a split model those of a whole one, and is guessing invisible? |
| `talk.mjs` | Is a whole talk the same on one device, on two, and after a loss? |
| `spill.mjs` | Does a model give the same bits with its experts in the computer's memory? |
| `read.mjs`, `attention.mjs` | How fast does a long prompt go in, and what slows it down? |
| `clock.mjs` | How far does a waiting graphics card slow down, and what keeps it awake? |
| `link.mjs` | How much does a data channel carry, by how deep its queue is kept? |

Each explains its options in its first lines. Results are JSON, one object per line, in [`data/`](data).

| File | From |
|---|---|
| `2026-12-24-rooms.jsonl` | `room.mjs` |
| `2026-12-24-drift-v2.jsonl` | `drift.mjs`, with the value of every single position |
| `2026-12-23-drift-v1.jsonl` | the same question on the first version's engine, Qwen3 0.6B |
| `2026-12-23-engines-v1.jsonl`, `2026-12-23-rooms-v1.jsonl` | speeds of the first version and of Pooled on one laptop, before the rebuild |
