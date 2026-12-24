# Research notes for the paper

Only what a paper needs: the question, the evidence, what is still missing, related work, venues. The engineering is in
[CONTEXT.md](CONTEXT.md). Every number names its source. A claim that has no measurement yet says so.

Last updated: 25 December 2026. Section 4.0a is new and changes what 4.0 may be used for: read it first.

## 1. The paper in one paragraph

**Working title:** *Is it still the same answer? Measuring and preventing output drift when devices leave a peer-to-peer LLM.*

People can pool ordinary laptops and phones to run a language model none of them could hold. Devices in such a room leave
all the time, and systems recover by moving the lost layers and rebuilding their state. We ask a question recovery papers
mostly skip: does the answer continue as it would have? We measure it across GPU vendors, separate the causes, and find
that the change of chip hardly matters. What matters is that the place where numbers are rounded for the network moves
with the split, and that fast 8-bit kernels, used on one maker's chips only, turn last-bit differences into different words. We show remedies that make the continued answer the same, bit for bit on the same kind of chip, and
build them into a working browser-based system.

**Why it could be accepted:** a clear question, a surprising answer with a mechanism, a cheap fix, a real system, and an
artifact anyone can run in a browser tab.

**Why it could be rejected today:** one laptop, two chips, answers of 160 tokens, estimates rather than observed changes.
Section 6 lists what closes that.

## 2. Terms

- **Split / cut:** which layers each device holds; a cut is the boundary between two devices.
- **Drift:** the difference between the answer a room writes after losing a device and the answer it would have written.
- **Position-keyed draw:** the random number for a token is a hash of (conversation seed, token position). Any device that
  computes a position draws the same number (`room/sampling.js`, `uniformAt`). This removes randomness as a cause, so any
  remaining difference comes from arithmetic.
- **Expected changed tokens:** for one position, take the two sampling distributions (original and recovered, after
  temperature, top-k and top-p) and the shared random number u. It is the share of u in [0, 1) for which they pick
  different tokens. Averaged over positions and scaled to a million. It measures rare changes without needing millions of tokens.
- **Teacher-forced comparison:** the recovered chain is fed the original tokens, so every position is an independent test.
- **Exact replay:** rebuilding a device's state with the same arithmetic, grouped the same way, as the first time.
- **Placement-invariant:** the output does not depend on where the cuts are.

## 3. Where differences can come from

| # | cause | status here |
|---|---|---|
| 1 | Random sampling | removed by position-keyed draws |
| 2 | **Rounding to 2-byte numbers at each cut.** When a cut moves, rounding happens after a different layer | **the main cause; measured** |
| 3 | Kernels for many tokens at once and for one token sum in different orders | exists (largest logit difference about 3e-5 on Qwen3 0.6B); removed by replaying recorded runs |
| 4 | Different chips, drivers, compilers | measured on NVIDIA and AMD: about 1 token per million |
| 5 | Faster int8 prompt kernels used only on NVIDIA, for runs of 64 tokens or more | exists in the v2 engine; `setExact(true)` turns them off. **Measured (4.0, 4.0a): by far the largest source.** 3,261 changed tokens per million when layers move from NVIDIA to AMD, and for questions with a text it amplifies rounding 17 times on NVIDIA alone |
| 6 | Kernel shape chosen by a timing test at load (Pooled) | seen: the same code chose different shapes on two models; ours is fixed |
| 7 | Mixture-of-experts routing: a last-bit change can pick another expert | **not measured**; Pooled's notes report larger differences for its MoE |
| 8 | **How a random number becomes a token**: walking down a list sorted by probability magnifies every other cause | measured (4.0a): 2 to 6 times more changes than with one random number per token |

## 4. Evidence so far

### 4.0a What the processor showed (25 December 2026)

**Why.** The spread in 4.0 is wide because 1% of the positions carry half or more of the drift, some of them with 0.99 of a
changed token. A score difference of 0.01 cannot do that by itself. The study was repeated without a graphics chip, where
every cause can be switched on alone.

**Setup.** `research/processor/`: Qwen3 0.6B Q8_0 in numpy, 32 questions (16 with a text of 100 to 250 tokens), up to 160
tokens written at temperature 0.7, top-p 0.8, top-k 20; 31 answers were long enough, 3,171 positions after the 40th word. Cut
after layer 14, moved to 10. Another make of chip is imitated by summing in another order, NVIDIA's 8-bit kernels by rounding
their input to 8 bits per 32 values. All numbers: `tables.txt` there. The formulas were checked by drawing 40,000 random
numbers for each of 24 positions (0.3622 against 0.3629 changed tokens, and 0.0212 against 0.0194).

**It agrees with the graphics chips** within the intervals: cut moved and rounded 529 per million (201 to 932) against 404
(190 to 658) on the 0.8B; the same with 8-bit prompts 5,950 (3,437 to 8,857) against 4,108 (1,679 to 6,985). At version 1's
settings 503 (247 to 840) against 275 to 287. So most of the study does not need a graphics chip, only a confirmation on one.

Changed tokens per million, plain settings. "Best first" is what `room/sampling.js` does: one random number walks down the
candidates from the most likely. "Per token" gives every candidate its own random number, hash of (seed, position, token),
and takes the best sum (Gumbel). "Least possible" is the total variation distance, which no way of drawing can beat.

| what changed | best first (now) | per token | least possible |
|---|---|---|---|
| cut moved, rounded | 529 (201 to 932) | 208 (99 to 354) | 198 |
| cut moved, rounded, also on the way back to the host | 1,060 (356 to 1,994) | 182 (130 to 253) | 158 |
| other sums, exact numbers | 1.1 | 0.9 | 0.8 |
| other sums, same cut, rounded both ways | 8.9 (8 to 10) | 7.3 | 6.6 |
| cut moved, rounded, 8-bit prompts | 5,950 (3,437 to 8,857) | 2,563 | 2,254 |
| 8-bit prompt rebuilt with ordinary kernels, exact numbers | 7,813 (4,395 to 11,834) | 3,315 | 2,916 |
| **everything read again in one go, 8-bit, same cut, exact numbers** | **19,646 (14,915 to 24,486), 1 in 51** | 7,114 | 6,046 |
| everything read again, 8-bit, cut moved, rounded | 21,638 (18,165 to 25,337) | 9,055 | 7,773 |
| rounded after *every* layer, other sums | 953 (474 to 1,546) | 236 | 217 |

**What it says.**

1. **The usual recovery is the worst case.** Reading prompt and words so far again in one go, with 8-bit prompt kernels, changes
   about 1 token in 50, and 24 of 3,171 greedy choices, even with exact numbers and the same split: words that were written
   one at a time with ordinary kernels come back through 8-bit ones. This is what Pooled does today on NVIDIA. Repeating the
   recorded runs gives 0 on one make of chip (4.0). **To confirm on the RTX with one short run**; the real kernels take only
   blocks of 64 tokens, the imitation takes all.
2. **A good part of the rates in 4.0 comes from our own way of drawing.** When two nearly equal tokens swap places, almost every
   random number between them picks the other one. Worst case seen: tokens at 16.702% and 16.683% swapped, and 33% of all
   random numbers changed their word; with a number per token 0.035%. Per-token draws give 2 to 6 times fewer changes and are
   close to the least possible. **Do not publish the rates of 4.0 as they are**: report the least possible as well.
3. At the thinking settings they also shrink the interval from about 60% to 16% of the value (590, 286 to 984, against 144, 124
   to 169), so the same certainty needs far fewer questions.
4. **8-bit prompts matter only from 64 tokens on**, the width of those kernels. In the data of 4.0 every extra change is in the
   questions with a text: 8,321 against 486 per million; short questions 330 with either kernel. "Tenfold" was an average.
5. The amplification needs no NVIDIA chip: rounding the input to 8 bits is enough to reproduce it. An accident shows it best: the
   same script on 5 processor threads instead of 8 changed ordinary scores by at most 0.0004 and 8-bit ones by 0.42. With the
   same number of threads all 20 result files came back bit for bit.
6. **Rounding after every layer is not a remedy across makes of chip.** Each rounding turns last-bit differences into larger ones:
   953 per million against 1 without rounding. It stays exact on one make, but so do cheaper remedies. Dropped.

llama.cpp and Pooled also walk from the best candidate down (llama.cpp's draw runs over the list top-k sorted; Pooled
`room/sampling.js`, with `Math.random()`). Published comparisons of the two ways of drawing use token order, not best first.

### 4.0 The main result, on the version 2 engine

**Setup.** `research/drift.mjs`, Qwen3.5 0.8B Q4_0 (24 layers, three in four recurrent), Pooled's kernels at `ea43f0d`, exact mode on
(the same prompt kernels on both chips), RTX 3060 Laptop and integrated Radeon, Chrome 159. Sixteen prompts, half of them short
questions and half with 180 to 450 words of text, up to 160 tokens written at temperature 0.7, top-p 0.8, top-k 20. The host has layers
1 to 12 and the worker 13 to 24. The worker leaves after 40 tokens; its layers, or all from layer 9 on, are rebuilt from the
recorded tokens the way the room does it (prompts as the same runs, single tokens as checked runs of 16). 1,821 positions per
row. Raw values of every position: `research/data/2026-12-24-drift-v2.jsonl`.

| layers rebuilt on | cut | numbers between devices | bit-identical positions | largest score difference | expected changed tokens per million | the same at thinking settings (temperature 1, top-p 0.95) |
|---|---|---|---|---|---|---|
| same chip | same | exact | 1,821 | 0 | **0** | 0 |
| same chip | same | rounded | 1,821 | 0 | **0** | 0 |
| **same chip** | **moved 12 to 8** | **exact** | **1,821** | **0** | **0** | **0** |
| **same chip** | **moved 12 to 8** | **rounded** | 0 | 7.5e-3 | **404**, 1 in 2,500 | **1,240**, 1 in 800 |
| same chip | moved | rounded where it was | 1,821 | 0 | **0** | 0 |
| other maker's chip | same | exact | 0 | 1.2e-3 | **5.8** | 11 |
| other maker's chip | same | rounded | 0 | 2.0e-3 | **87** | 229 |
| other maker's chip | moved | exact | 0 | 2.5e-3 | **11** | 46 |
| other maker's chip | moved | rounded | 0 | 7.4e-3 | **337** | 1,147 |
| other maker's chip | moved | rounded where it was | 0 | 4.4e-3 | **178** | 640 |

**What it says.**

1. **The control that was missing is there:** moving the cut on the *same* chip drifts as much as moving it to another maker's
   chip (404 against 337 per million). The rounding point is the cause; the chip adds little.
2. Unrounded numbers make the answer independent of the split: every bit the same on one kind of chip, 11 per million across
   makers. That is 30 times less than with rounding.
3. Keeping the old rounding point is exact on one kind of chip. Across makers it looked like half the drift here, but the
   intervals overlap, so that is **not shown yet** (version 1 on Qwen3 0.6B gave 280 against 38). Across makers rounding
   itself amplifies small differences: with the same cut, 87 rounded against 5.8 exact, intervals apart.
4. Warmer sampling makes everything two to four times worse, because more tokens are close to a boundary.
5. No token actually changed in these runs, greedy or sampled. The rates are computed from the distributions.

**With NVIDIA's 8-bit prompt kernels** (exact mode off, everything else the same). These kernels (`dp4a`) read prompts with
activations rounded to 8 bits; AMD keeps the ordinary ones.

| layers rebuilt on | cut | numbers between devices | bit-identical positions | expected changed tokens per million | at thinking settings | sampled tokens that really changed |
|---|---|---|---|---|---|---|
| same chip | moved | exact | 1,821 | **0** | 0 | 0 |
| **same chip** | **moved** | **rounded** | 0 | **4,108**, 1 in 243 | 7,404 | **7 of 1,821** |
| same chip | moved | rounded where it was | 1,821 | **0** | 0 | 0 |
| other maker's chip | same | exact | 0 | **2,258** | 4,120 | 2 |
| other maker's chip | moved | exact | 0 | **3,261**, 1 in 307 | 6,196 | 4 |
| other maker's chip | moved | rounded | 0 | **2,590** | 6,194 | 3 |
| other maker's chip | moved | rounded where it was | 0 | **2,614** | 5,759 | 3 |

6. **Fast kernels for one maker's chips are the largest source of drift**, hundreds of times the effect of the chip itself
   (3,261 against 11). A last-bit difference that ordinary kernels carry along quietly can flip an 8-bit value.
7. **They also amplify rounding tenfold on a single make of chip** (4,108 against 404). A system that combines the two, which
   is what Pooled does today on NVIDIA, should see a different word about every 240 tokens after a cut moves. Remedies 1 and 2
   still bring it to zero on one make of chip.
8. For an answer of 500 tokens that is a chance of 87% to come out different, against 18% with ordinary kernels and rounding,
   0.6% across makers with neither, and 0 on one make of chip with neither. (Independence assumed; a calculation.)

The room now decides by itself: with several makes of chip, or links too slow for unrounded numbers, every device uses the
ordinary kernels (`room/room.js`, `_mixed`).

**How sure these are.** Positions of one answer are not independent, so whole questions were resampled
(`research/confidence.mjs`, middle 95% of 4,000 draws). With 16 questions the spread is wide:

| case, 0.8B | ordinary kernels | 8-bit kernels |
|---|---|---|
| same chip, cut moved, rounded | 404 (190 to 658) | 4,108 (1,679 to 6,985) |
| other chip, same cut, exact | 5.8 (5 to 7) | 2,258 (629 to 4,300) |
| other chip, same cut, rounded | 87 (34 to 186) | 2,647 (770 to 4,903) |
| other chip, cut moved, exact | 11 (9 to 14) | 3,261 (907 to 6,165) |
| other chip, cut moved, rounded | 337 (159 to 579) | 2,590 (1,031 to 4,559) |
| other chip, cut moved, rounded where it was | 178 (75 to 369) | 2,614 (1,015 to 4,536) |

The zeros are not estimates: every bit was the same. The conclusions that need no more data: rounding with a moved cut
drifts and exact numbers do not (points 1 and 2), and 8-bit kernels are worse by a factor of ten or more (points 6 and 7).

**On a larger model,** Qwen3.5 4B, 32 layers, cut moved from 16 to 12, ordinary kernels, 8 questions, 819 positions. This model
really uses rounded numbers on slow links.

| layers rebuilt on | cut | numbers | bit-identical | changed tokens per million | at thinking settings |
|---|---|---|---|---|---|
| same chip | moved | exact | 819 of 819 | **0** | 0 |
| same chip | moved | rounded | 0 | **92** (66 to 124) | 476 (158 to 788) |
| same chip | moved | rounded where it was | 819 of 819 | **0** | 0 |
| other maker's chip | same | exact | 0 | 3.6 (3 to 5) | 5.8 |
| other maker's chip | same | rounded | 0 | 20 (13 to 27) | 32 |
| other maker's chip | moved | exact | 0 | 6.5 (4 to 9) | 12 |
| other maker's chip | moved | rounded | 0 | 340 (68 to 865) | 626 |
| other maker's chip | moved | rounded where it was | 0 | 288 (31 to 797) | 209 |

The pattern is the same: exact numbers bring it to zero on one make of chip and to a handful per million across makers.

**Stopped before it ran:** the opposite direction (from AMD to NVIDIA) on this engine. To run it:
`node research/drift.mjs --exact=1 --q=0,8 --from=amd --to=nvidia --out=2026-12-24-drift-v2.jsonl` (about 5 minutes of both chips).

### 4.1 The first drift experiment (version 1 engine)

**Setup.** AI Swarm v1 engine (Pooled's kernels at `1c9763f`), Qwen3 0.6B Q8_0, Chrome on Windows 11, RTX 3060 Laptop
(NVIDIA Ampere) and integrated Radeon (AMD GCN 5) in one laptop. Eight prompts, 160 generated tokens each, temperature 0.6,
top-p 0.95, top-k 20, seeds 1000 to 1007. The first 40 tokens count as written before the device leaves; the next 120 are
compared. The original run has layers 0 to 13 and 14 to 27 on one chip. Recovery replays the second half, or everything
from layer 10, on the other chip, with the same run grouping, teacher-forced. Both directions: 8 x 120 x 2 = 1,920 positions.
Raw data `notes/drift.jsonl`, script `bench/drift.mjs` (see section 10).

| what changed after the device left | positions | bit-identical | largest logit difference | expected changed tokens per million |
|---|---|---|---|---|
| nothing (same chip, 4-byte numbers) | 1,920 | 1,920 | 0 | **0** |
| the chip (4-byte numbers) | 1,920 | 0 | 3.5e-5 | **0.8 to 0.9** |
| the chip (2-byte numbers, same cut) | 1,920 | 5 | 2.4e-3 | **10.7 to 12.1** |
| the chip and the cut, layer 14 to 10 (2-byte) | 1,920 | 0 | 1.2e-2 | **275 to 287**, about 1 in 3,600 |
| the same, old rounding point kept | 480 | 0 | 6.8e-3 | **37.9** |
| the cut only, same chip, old rounding point kept | 360 | 360 | 0 | **0** |

Ranges are over four runs of 480 positions (two prompt sets, two directions). No greedy or sampled token actually changed
in these runs, so the rates are estimates from the distributions, not counts.

**What it means for a person.** If changes were independent, an answer of 500 tokens would come out different with
probability 1 - exp(-500 x rate): about 13% when the cut moves, 0.5% when only the chip changes with 2-byte numbers,
0.04% with 4-byte numbers. This is a calculation, not a measurement.

The control this run lacked, the cut moved on the *same* chip *without* the remedy, is in 4.0.

### 4.2 Remedies

1. **Keep the old rounding point.** After the split moves, the new holder still rounds where the old cut was, and the new
   cut sends 4-byte numbers. 7.6 times less drift across vendors, exact on one kind of chip. Measured above.
2. **Send 4-byte numbers.** No rounding point at all, so placement-invariant by construction. Costs twice the bytes:
   10 KB instead of 5 KB per token and hop on the 4B. v2 does this when links carry at least 40 Mbit/s. Measured as
   drift (rows 1 and 2); the time cost on real networks is **not measured**.
3. ~~Round after every layer, on every device.~~ **Rejected on 25 December (4.0a, point 6):** exact on one make of chip, but
   across makes it drifts more than a moved cut does.
4. **One random number per token** instead of one per position. Costs nothing on the wire, leaves the distribution as it is, and
   gives 2 to 6 times fewer changes where exactness is out of reach. **Not built yet** (`room/sampling.js`).
5. **Replay recorded runs.** The host logs how prompts were cut into runs and repeats them. Tokens written one at a time are
   replayed as verify runs of 16, which give the same bits. Built in v2 (`Chain.replay`).

### 4.3 The v2 system on real hardware

Source: `notes/*.json` from `bench/v2split.mjs`, `v2talk.mjs`, `v2room.mjs`; conditions in CONTEXT.md, section 7.

- Qwen3.5 0.8B, 10 + 14 layers against one engine on the RTX 3060, 4-byte wire: hidden states differ by **0** for a run of
  256 tokens and for a single step.
- A four-question conversation ends with the identical token history for one device, two devices with guessing ahead, and
  three devices of which one is lost in mid-answer.
- In a toy model with exact arithmetic (`tests/chain.test.mjs`, 57 checks) every device holds exactly the state it should
  after losses during a prompt, during an answer, while guesses are checked, and after repeated losses.
- Both chips and the engine's kernels: the loader and split runs are bit-exact on the self-test pages (NVIDIA and AMD).

### 4.4 Pooled saw it first

Pooled's `docs/bench-log.md` (28 September 2026, lines 747 to 757, 1052 to 1057, 1372 to 1381) records a two-device room
(NVIDIA GB10 and Apple M5 Max, 35B MoE, 2-byte wire) whose answer to one prompt depended on where the split fell: a 16/24
split matched the single-device answer, 24/16 and 12/28 differed from character 359, 20/20 from character 128. It is marked
"Open". Its resume test accepts a different near-tie token after layers move (`tests/e2e/room_resume.mjs`, lines 289 to 294).
We must cite this. What it does not have: a rate, a separation of causes, or a remedy.

## 5. Other parts worth writing up, and how new they really are

| part | what we have | honest novelty check |
|---|---|---|
| Constant-size saved points for hybrid models | 19.3 MB for the whole 0.8B at any length (`bench/v2split.mjs`) | **Probably not new as an idea.** Marconi (MLSys 2025) studies prefix caching for hybrid models; servers such as SGLang and llama.cpp may keep recurrent state separately. Search first. Our angle: points synchronised over devices that can leave |
| Position-keyed draws that make guessing ahead give the same text | same text with guessing on or off, on GPU and in tests | search for earlier work before claiming it |
| Exact and fast recovery: recorded runs plus verify runs | built and tested | nearest relative: LLM-42's fixed-shape verification |
| Planner: subset, order, cut and host solved together with link delay | equals brute force on 200 random rooms; against Pooled's planner on 1,500 random rooms per setting with true speeds: same cost in 52 to 69%, never worse, Pooled's plans on average 2% / 6% / 29% slower (4B; LAN, Wi-Fi, internet), judged by our own cost model | **Not a paper alone.** prima.cpp, Spade, Parallax, Helix, EdgeShard cover placement |
| Longest window that is worth its cost | rule in `scheduler/context.js` | small; a paragraph |
| Browser system without installation | works on two vendors | WebLLM and LlamaWeb run on one device; distributed recovery in the browser is our setting |

## 6. What is still needed

In order of value for the paper.

1. ~~The missing control and Pooled's current kernels~~: done (4.0).
2. **Larger and different models:** Qwen3 1.7B and 4B, Qwen3.5 2B and 9B, more of the 4B (recurrent state may accumulate drift
   differently from attention rows), and the 35B mixture of experts, where a near-tie can switch an expert.
3. **More positions and longer answers:** at least 50 prompts and 1,000 tokens each, over chat, code, maths and long
   documents; drift against distance from the moment of loss.
4. **Real changes, not only estimates:** free-running answers after recovery, counting the first token that differs, and
   whether the text gets worse or only different (task accuracy on a small benchmark).
5. **More chips:** Apple, Intel, a phone. The team's devices are enough.
6. **Several moves in one answer** and cuts that move by 1, 4 and 12 layers.
7. **Cost of each remedy:** time per token and bytes, on LAN, Wi-Fi and an emulated 50 ms / 10 Mbit/s link.
8. **Baselines:** (a) read the prompt and the words so far again in batches, as Pooled does; (b) replay with a different
   grouping; (c) restart the answer; (d) our remedies. Petals' client-side replay belongs in the discussion.
9. **Recovery time** by cause: noticing, planning, loading, replaying; against conversation length.

**Fixed for every run:** exact mode on (`setExact(true)`), guessing off unless it is the variable, versions of Chrome and
drivers recorded, model file hashes from `models/registry.mjs`, at least three repetitions for times.

**Statistics:** positions within one answer are not independent. Report means with confidence intervals from resampling
whole prompts, and the raw per-position data.

## 7. Related work

Titles, authors and identifiers checked against arXiv on 24 December 2026, unless marked.

**Pooling devices**
- Petals: Borzunov et al., arXiv 2209.01188 (system); 2312.08361, NeurIPS 2023 (recovery when any device can disconnect,
  uneven hardware). Closest setting; asks whether generation continues, not whether it is the same.
- prima.cpp: Li et al., arXiv 2504.08791. 30 to 70B on home clusters, joint device selection and load.
- Parallax: Tong et al., 2509.26182. Placement and routing on volunteer GPUs.
- Spade: Le et al., 2611.32881. Optimal layer partition on heterogeneous edge fleets. Closest to our planner.
- EdgeShard, Zhang et al., 2405.14371; Helix, Mei et al., 2406.01566 (ASPLOS 2025); TPI-LLM, Li et al., 2410.00531.
- Pooled (Narendrula, 2026), <https://github.com/Nehanth/pooled>; exo, <https://github.com/exo-explore/exo>.

**Recovery**
- Tarragon: Zhang et al., 2601.01310. Confines failures in MoE serving, checkpoints KV. *Its abstract does not say whether
  outputs stay equal; read the paper before writing that it assumes so.*
- LUMEN: Cao et al., 2606.17787. Coordinated recovery in serving clusters.
- DéjàVu: Strati et al., 2403.01876. KV streaming for fault tolerance.

**Same output every time**
- SamePath: Wang et al., 2612.11575 (7 December 2026). Bit-identical across NVIDIA and AMD by keeping the same operations in
  the same order; costs throughput. One cluster, no moving split.
- LLM-42: Gond et al., 2601.17768 (SOSP 2026). Fast path plus fixed-shape verification and rollback.
- Detent: Xin et al., 2611.10611. Same bits whatever shares the batch.
- Yuan et al., 2506.09501. Numerical sources of nondeterminism; batch size, GPU count and type change outputs.
- He and Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference", September 2025.

**Guessing ahead:** Leviathan et al., 2211.17192; Chen et al., 2302.01318; PipeInfer, Butler et al., 2407.11798 (over slow
links); Gloeckle et al., 2404.19737 (multi-token prediction); prompt lookup decoding, Saxena, 2023 (GitHub).

**Models and state:** Gated Delta Networks, Yang et al., 2412.06464 (ICLR 2025); Marconi, Pan et al., 2411.19379 (MLSys 2025);
Qwen3 report, 2505.09388. No arXiv report found for Qwen3.5 and 3.6: cite their announcements as the model cards ask.

**Browser and memory limits:** WebLLM, Ruan et al., 2412.15803; LlamaWeb, Levine et al., 2605.20706; LLM in a flash,
2312.11514; Eliseev and Mazur, 2312.17238 (experts from disk).

**Privacy:** Qu et al., 2503.09022 (IEEE S&P 2025) recover up to 88.4% of prompt tokens from activations. State plainly that
members of a room can read the conversation.

**Searched on 25 December 2026** (about 20 papers opened; full text unless marked). **None measures whether an answer stays the same
after layers move or a device is lost**, and none tests whether a layer-split model's output depends on where the cut is.

- *Recovery that assumes equality or leaves it open.* Tarragon (2601.01310, section 5.1) states that replaying "produces identical
  results" and measures only stalls and speed. ShuntServe (Jeong et al., 2606.18600, section 5.1) rebuilds a pipeline on spot GPUs and
  calls this output-preserving, meaning the words already written. ReMP (Yuan et al., 2606.18741) moves the pipeline split of a
  running service; equality not measured. Pre-compiled shards on Intel PCs (Berenbaum and Venkatachalam, 2608.19147) split by
  layers, call a 16-bit link "Correct" without a comparison, and have no recovery.
- *Exact moves, another setting.* WorldMove (Li and Chen, 2607.10389): planned moves of a live GPU state, bit-exact on one GPU
  architecture, no layer split, no lost device.
- *Same output on any layout, inside a layer.* Unimatch (Zhu et al., 2611.37869) and TBIK (2511.17826): no pipeline split. **SamePath
  (section 7) names pipeline parallelism as future work: somebody may get there first.**
- *Where rounding happens.* Ke, Cai and Wang, 2610.32951: aligning three rounding places between training and inference. Nearest
  in title; its text has no layer split, failure or token rate. HEAL (Zhu et al., 2606.21023): 16-bit rounding inside one GPU.
- *8-bit kernels.* The Integer Alibi (Chen, 2608.13756, section VIII): in an INT8 model, scoring tokens in one pass instead of writing
  them one by one changes 8.6% of them. Supports 4.0a, point 1. That 8-bit activations amplify last-bit differences is not said.
- *Drawing.* Gumbel Substitution (Fanucci and El Hassani, 2611.27375, table 2): one number per token disagrees 2.1 to 2.6 times less
  than walking in token order; vLLM and DICE (2611.27891) already key it by seed and position. Daliri, Musco and Suresh
  (2408.07978, theorem 3): agreement at least (1 - D)/(1 + D). Verifiable Sampling (2612.32467). So position-keyed draws are
  **not new**; the effect of walking best first, and drawing as a remedy after a lost device, were not found.
- *Few-bit hand-offs in split inference.* RAC (2608.04991), 2602.16760, and an in-browser one with 8-bit hidden states (IEEE 11643409,
  seen only as a search summary). They round harder than we do, so a moved cut should hurt them more: worth a test.

**When the problem exists:** whenever the link carries fewer bits than the devices compute with. A server that keeps every hidden
state in 16 bits anyway rounds everywhere, and its cut can move freely.

**Still to search:** saved recurrent state in SGLang, vLLM and llama.cpp.

## 8. Where to send it

| venue | dates | fit |
|---|---|---|
| **EuroMLSys 2027** (with EuroSys, Rabat) | papers **10 February 2027**, 23:59 AoE; decision 2 March; workshop 19 April. Checked on euromlsys.eu, 24 December 2026 | best: reproducibility, robustness, heterogeneous deployment |
| EMC2 at AAAI 2027 (Montreal) | 8 January 2027, from a search summary only; check the page | too soon |
| EdgeSys 2027 | nothing announced yet; took papers until March in 2026 | fallback |
| MobiSys 2027 demo | call not listed yet | a demo alongside |

EuroMLSys requires one author to present in person and **asks authors to disclose the use of AI tools**. Decide early who
can travel to Rabat.

Checked again on 25 December: EuroSys 2027 has no online or hybrid workshops, so presenting remotely looks impossible. The 2027 page
gives no page limit yet; 2026 had 6 pages without references, authors named. EuroSys itself charges authors outside ACM Open $500
(members) or $750; whether workshops do is not stated: ask the chairs. Second choice on the same day in Rabat: STRIDE (reliability of
AI infrastructure), due **1 February 2027**, 6 pages, anonymous, only five papers chosen. One paper cannot go to both.

**Seven weeks to 10 February:** by 5 January the harness and control runs; by 19 January the new models and the team's other
devices; by 29 January network costs and baselines; first full draft 2 February; a week of review with Nehanth.

## 9. Threats to validity

- One laptop with two chips is not a room: no network delay, shared memory and heat.
- The 0.6B model uses 4-byte numbers in the real product, so the 2-byte rows are forced for it. Repeat with a model that
  really uses them (hidden size above 1,024).
- Quantised weights only (Q8_0, Q4_0). Conclusions may differ for other formats.
- Expected changes assume the shared-draw sampler. With ordinary random numbers the change is hidden, not absent.
- "Different" is not "worse". Until quality is measured, claim only difference.
- Simulated rooms for the planner are scored with our own cost model.

## 10. Data and scripts

The scripts and results that matter are in the repository's `research/` folder (see its README): `drift.mjs`, `room.mjs`,
`split.mjs`, `talk.mjs`, `spill.mjs`, `clock.mjs`, `link.mjs`, `read.mjs`, and `data/`. Two things are still only in the temporary
folder `C:\Users\Tanmay Singh\AppData\Local\Temp\claude\s\569028122764\scratchpad\`: `bench/planners.mjs` (our planner against
Pooled's on random rooms; needs a checkout of Pooled) and `sched/` (calibration of the speed probe).

## 11. Figures and tables to make

1. How a cut moves when a device leaves, and where rounding happens before and after.
2. Expected changed tokens per million for each case (log scale): the main result.
3. The same for each model and chip pair.
4. Drift against distance from the loss.
5. Cost of each remedy in time and bytes on three networks.
6. Recovery time split into noticing, planning, loading, replaying.
7. Table: systems compared (recovers? measures equality? across vendors? no installation?).

## 12. Credit and honesty

- Nehanth Narendrula wrote the kernels both measurements ran on and logged the effect first. He is the natural co-author to
  invite. If he declines, thank him and cite Pooled by commit.
- Say which parts of the system are imported (engine, 14,049 lines) and which are ours.
- Earlier in this project the effect was described as unnoticed. That was wrong; do not repeat it.
- Follow the venue's rule on disclosing AI tools in the paper itself.

## 13. Next actions

- [x] Move the scripts and raw data into `research/`.
- [x] Port `drift.mjs` to v2 and add the missing control.
- [x] Search for earlier work on equality after recovery, and on position-keyed draws (section 7).
- [x] Repeat the study without a graphics chip (4.0a).
- [ ] One random number per token in `room/sampling.js`; record the least possible rate beside it in `drift.mjs`.
- [ ] Confirm "everything read again" on the RTX with one short run of the 0.8B.
- [ ] Processor study: more questions, longer answers, Qwen3 1.7B, several cuts, an 8-bit link.
- [ ] A test page any phone or laptop can open: reads a recorded answer, returns a small result file. Brings Apple, Intel and phone chips.
- [ ] Read Tarragon, LLM-42 and Marconi in full.
- [ ] Ask Nehanth about working on it together, and for a Mac run.
- [ ] Collect the team's devices for one afternoon of runs.
- [ ] Decide who can present in Rabat.
