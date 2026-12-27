# In-between (ToonCrafter): GPU sizing and settings sweep

Run on 2026-12-27 for the proposed `/tools/inbetween` tool
(`../infinipaint/docs/design/AI_INBETWEEN.md`, section 6 items 2 to 4).
One rented RTX 4090 (24 GB), about 45 minutes, about $0.68. Nothing is built or deployed.

**Licence is still open.** The weights descend from Stable Diffusion 2.1
(OpenRAIL++-M) through two research-only models. The founder asked for this sizing
on 2026-12-27 without ruling on that. Do not ship on the strength of this file.

## Setup

- Official code (`Doubiiu/ToonCrafter`, Apache-2.0), checkpoint `model.ckpt` (10.5 GB).
- torch 2.4.1 + cu124, xformers 0.0.28.post1, Python 3.11. The repo's torch 2.0 pins
  are not needed. `kornia` must be pinned (0.7.3); unpinned, pip replaced torch with
  the newest release.
- Frames taken straight from the sampler; no video writing, so no torchvision patch.
- 126 runs, no failures after the fix below. Six pairs: three 1920 line-art pairs
  (horse, cow, legs), two colour frames shipped with the model (anime1, anime2), and
  one colour character on white (alice, two turnaround views from our reangle tool).

## A defect that must be patched

With the default noise setting (`eta 1.0`) the sampler returns **solid black frames**
at some step counts: 15, 20, 25 and 35 failed; 8, 10, 12, 16, 18, 21, 22, 24, 28, 30,
40, 45 and 50 did not. Cause: `lvdm/models/samplers/ddim.py` takes
`(1 - a_prev - sigma_t**2).sqrt()`, which rounding makes slightly negative on the
first step. Fix, one line: `.clamp(min=0).sqrt()`. All 126 kept runs use the fix.

## Speed (RTX 4090, 16 frames at 512x320)

| Steps | Seconds per pair |
|---|---|
| 12 | 6.3 |
| 20 | 9.1 |
| **25** | **10.9** |
| 30 | 12.7 |
| 50 (model default) | 19.8 |

Time is 1.7 s of decoding plus 0.36 s per step, and did not vary by more than 0.05 s
between runs. Half precision is the same speed.

## Memory

| | Weights resident | Peak during a job |
|---|---|---|
| As published (full precision) | 9.9 GB | 21.7 GB |
| Half precision (`model.half()`) | 4.9 GB | 13.9 GB |

The peak is in the frame decoder, not the sampler (sampler peak 13.8 GB full
precision). Full precision fits a 24 GB card with about 2 GB to spare. Half precision
gave visibly equivalent drafts (`sheets/s_half.jpg`), not identical pixels.

It cannot share a 24 GB worker with TRELLIS.2 (about 16 GB resident): it needs its own
endpoint, or a 48 GB+ card for both.

## Load time (local disk, files already downloaded)

| | Seconds to ready |
|---|---|
| As published | 44.5 |
| Without re-reading the CLIP weights (already inside the checkpoint) | 30.0 |
| That, plus half precision | 28.1 |

Skipping the CLIP download gives byte-identical output and removes a 3.7 GB
download from the image. Not measured: a serverless cold start from the network volume.

## What the settings do (judged by eye on the sheets)

| Setting | Finding | Service default |
|---|---|---|
| Steps | 12 is speckled; 20 to 30 look like 50 | 25 |
| Seed | The largest effect by far: same pair goes from clean to scribbled | client sends a new one per run |
| Guidance | 1 breaks the lines, 3 is sketchy, 5 to 7.5 good, 10 adds scribbles | 7.5 |
| Frame stride (motion amount) | No consistent winner; 30 scribbled on one pair, 3 to 5 ghosted on another | 10, not exposed |
| Prompt | A real description gave the best line-art results; "an animation" was the worst; empty kept motion smallest and was the most faithful on the colour character | empty, and expose the field |
| eta 0, rescale 0 | No gain | eta 1.0, rescale 0.7 |

Quality, unchanged from the spike: the figure usually stays whole, the motion is the
model's invention, and large limb swings sometimes produce extra limbs or scribbles.
The model's own colour frames (small motion) were stable at every setting.

## Cost

At the serverless 4090 rate recorded in `docs/BENCHMARK.md` ($0.000306/s, not
re-checked today): about $0.003 per pair at 25 steps, $0.006 at 50.

## Not measured

Other GPU types; a real serverless cold start; the community 12 GB pruned checkpoint;
sketch guidance (weights are published, official code is not); more than one seed per
setting outside the seed test; any art drawn in Inkternity.

## Files

- `results.jsonl`: every run with settings, seconds, peak memory. Includes the 9
  early black-frame runs under the same ids as their re-runs; the later line wins.
- `sheets/`: one comparison sheet per pair and setting (8 of the 16 frames per row).
- `scripts/`: `tc_setup.sh`, `tc_sweep.py`, `tc_sheet.py`, and the profile, debug and
  load-time scripts.
- `inputs/`: the alice pair. The line-art pairs are in `D:\spikes\inbetween`.

## The built tool, verified (2026-12-27)

After the sweep the tool was built (`hvym_img_tools/tools/inbetween/`) and run on
a third RTX 4090 pod through `serverless.handler`, with the environment installed
by the same commands as `docker/Dockerfile.inbetween`. Numbers and what was
checked: [`../../tools/inbetween.md`](../../tools/inbetween.md) §5. Strips returned
by the tool are in `tool_verify/`; the driver is `scripts/tool_verify.py`.

Two things that run found and the build now carries: `open_clip_torch==2.22.0`
cannot be installed beside the RunPod SDK with its dependencies (protobuf), and
upstream's `lvdm/common.py` needs `torch.utils.checkpoint` imported first.
