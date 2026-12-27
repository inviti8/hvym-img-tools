# inbetween — draft frames between two key poses

**Status (2026-12-27): image `ghcr.io/inviti8/hvym-img-inbetween:0.1.0-rc1` built,
serverless endpoint `w0lp4vtz6gta0j` (`hvym-img-inbetween`, EU-RO-1) created and
measured. Not yet routed by the proxy, so not yet reachable by clients.** Tool #4. First client:
Inkternity's flip-book layer groups (`../infinipaint/docs/design/AI_INBETWEEN.md`).

The artist draws two key poses; the tool returns draft in-betweens to draw over.
The model is **ToonCrafter** (CUHK / Tencent AI Lab), a video diffusion model
trained on cartoon footage.

**What the drafts are.** A starting point, never a finished frame. The figure
usually stays whole and the motion is plausible, but the model invents it: line
weight softens, faces and hands wobble, and large limb swings sometimes grow an
extra limb or stray marks. A different seed gives a different draft, and that is
the artist's real control. Unlike `reangle`, this tool **redraws** the artist's
pixels.

---

## 1. Contract

`POST /tools/inbetween`, multipart.

| Field | Type | Default | Notes |
|---|---|---|---|
| `image_a` | file | required | First key frame. **Exactly 512×320.** Any other size is a 422 |
| `image_b` | file | required | Second key frame, same size |
| `frames` | int 1–14 | 3 | How many in-betweens to return |
| `seed` | int ≥ 0 | 0 | Same seed, same strip (and a cache hit). A new seed is a new draft |
| `motion` | int 1–30 | 10 | ToonCrafter's frame stride. Clients should not send it: no value was consistently better |
| `prompt` | text ≤ 200 | empty | A description of the subject and action. See §2 |

**Key frames** should be the drawing on an opaque white background. Transparent
pixels are laid over white by the service (decoded straight to RGB they would be
black). The service does not resize or pad: the client fits the drawing into
512×320 so it knows how to map the drafts back.

**Response:** one opaque RGB PNG, the frames side by side in time order, each
512×320. **Frame count = width / 512.** The key frames themselves are not in it.

The model always generates 14 frames between the keys; `frames` picks that many
evenly spaced ones (1 → the middle; 3 → the 4th, 8th and 11th; 14 → all). So asking
for fewer costs the same time, and asking again with a different `frames` is a new
request, not a cache hit.

Headers through the proxy as for every tool: `X-Tool-Version`, `X-Cache`,
`X-Cache-Key`, `X-Upstream-Elapsed`.

```
curl -X POST https://img.hvym.link/tools/inbetween \
  -F image_a=@key1.png -F image_b=@key2.png -F frames=3 -F seed=41 -o drafts.png
```

## 2. Settings, and why they are fixed

Measured in a 126-run sweep, [`../benchmark/inbetween/README.md`](../benchmark/inbetween/README.md).

| Setting | Value | Why |
|---|---|---|
| Steps | 25 | 20–30 look like the model's default 50; 10.9 s instead of 19.8 s |
| Guidance | 7.5 | 1 breaks the lines, 10 adds scribbles |
| Frame stride | 10 | No value was consistently better |
| Precision | half | Peak GPU memory 13.9 GB instead of 21.7 GB, same speed, equivalent drafts |

These are constants in `tools/inbetween/tool.py`, not request fields. They are
part of what a cached strip means, so changing one bumps the tool version.

**The prompt is a caption, not an instruction.** The text encoder matches words to
pictures; it does not follow orders. "a line drawing of a horse trotting" helps on
line art. "render the intermediate frames between these two images" was the worst
prompt tried. An empty prompt keeps the motion smallest and was the most faithful
on a coloured character, which is why it is the default.

## 3. Licensing — unresolved, read before shipping

This repo's rule is self-hostable weights under a permissive licence (AGENTS.md §9).
ToonCrafter does not cleanly meet it:

| Layer | What it says | Read on |
|---|---|---|
| ToonCrafter code (GitHub) | Apache-2.0 licence file | 2026-12-27 |
| ToonCrafter weights (`Doubiiu/ToonCrafter`) | Model card: "Feel free to use it under the Apache-2.0 license". A research / non-commercial sentence is present but commented out | 2026-12-27 |
| DynamiCrafter-interp, which ToonCrafter was fine-tuned from | Apache licence file, but the model card says personal / research / non-commercial use | 2026-12-27 |
| VideoCrafter1, which DynamiCrafter was fine-tuned from | README says research / non-commercial; no licence on the weights | 2026-12-27 |
| Stable Diffusion 2.1, at the root | CreativeML OpenRAIL++-M: use restrictions that pass down to derivatives. That VideoCrafter1 starts from SD 2.1 is recalled, not confirmed from a page | 2026-12-27 |
| OpenCLIP ViT-H/14 (text and image encoders) | MIT | 2026-12-27 |

So: the thing we ship says Apache-2.0, and its ancestors say otherwise. Whether
the authors could relicense the fine-tune is a legal question this doc cannot
settle. **The founder has chosen to build; the question stays open, and paid use
of this tool rests on the ToonCrafter card's own statement.** The rejected
`hallucinate` design was dropped partly over the same OpenRAIL family
([`hallucinate.md`](hallucinate.md) §6).

The image carries ToonCrafter's `LICENSE` and a note of what we changed
(`/opt/tooncrafter/HVYM_CHANGES.txt`).

## 4. How it is built

```
tools/inbetween/
  tool.py         contract, frame choice, the strip. No torch at import
  tooncrafter.py  loader + the sampling, ported from upstream's inference script
docker/Dockerfile.inbetween     the worker image
docker/fetch_tooncrafter.py     download, convert to half-precision safetensors
```

- **Upstream is pinned** to commit `b0c47ff3` (code) and revision `7c56c5a2`
  (weights), and lives at `/opt/tooncrafter`, outside the package.
- **One patch to upstream**, and the worker refuses to load without it. The sampler
  takes the square root of a value that is zero on the first step; rounding makes it
  slightly negative at some step counts (15, 20, 25, 35 of those tried) and **every
  frame comes out black**. The fix is `.clamp(min=0)` before `.sqrt()` in
  `lvdm/models/samplers/ddim.py`.
- **Weights are converted at build time**: 10.5 GB pickled checkpoint → 5.25 GB
  half-precision safetensors. Smaller image, and the worker never unpickles.
- **No downloads at run time.** The checkpoint already contains the CLIP text and
  image encoders, so they are built empty and filled from it. `HF_HUB_OFFLINE=1`.
- **open_clip is installed without its dependency list**: version 2.22.0 pins
  protobuf below 4, which the RunPod SDK cannot share an environment with.

## 5. Measured (RTX 4090, the real tool through `serverless.handler`, 2026-12-27)

| | |
|---|---|
| Model load (cold worker, weights on local disk) | 37 s |
| GPU memory held between jobs | 4.9 GB |
| GPU memory at peak (allocated / reserved) | 13.9 GB / 20.3 GB |
| One request, any `frames` | 10.9–11.3 s |
| Repeat of the same request | 0.01 s (cache) |
| 3-frame strip / 14-frame strip | 0.2–0.4 MB / 1.9 MB |

Checked on that run: a 1024×640 frame is refused with the size message; the same
seed twice gives byte-identical frames; the 14-frame strip equals the model's 14
middle frames. Against upstream's own script on the same model and seed the frames
differ by a mean of 0.5 out of 255 (1% of pixels by more than 8). The cause was
traced: in half precision, encoding 2 frames instead of 16 rounds differently
(encoder outputs differ by 2 parts in 10,000) and 25 sampling steps amplify it.
Strips from the run are in [`../benchmark/inbetween/tool_verify/`](../benchmark/inbetween/tool_verify/).

Cost at the 4090 serverless rate recorded in `docs/BENCHMARK.md` ($0.000306/s, not
re-checked): about **$0.003 per request** warm.

### The deployed endpoint (2026-12-27, image `0.1.0-rc1`, direct to RunPod)

| Request | Queue delay | Work | End to end |
|---|---|---|---|
| Very first, on a worker that had to pull the image | 208 s | 11.2 s | 225 s |
| Warm | 1.3 s | 10.9 s | about 12 s |
| Repeat of the same request | 0.1 s | 0.6 s | about 1 s |
| Cold, worker asleep (two runs, two different workers) | 46 s, 53 s | 11.3 s | 57–65 s |

So a cold start costs **46–53 s** before the 11 s of work. One request sent 75 s
after the last still found the worker up (1.4 s delay), so "asleep" does not begin
exactly at the 10 s idle timeout. End-to-end figures here exclude the 5 s polling
interval of the test client; the proxy adds its own small overhead, unmeasured.

**Not measured:** through the proxy; any GPU other than the 4090 class RunPod
assigned; behaviour on a 16 GB card (the 13.9 GB peak suggests it would fit,
untested); two requests at once (workers max is 1, so the second queues).

## 6. Deploying

1. Build: `gh workflow run images.yml --ref <branch> -f tag=<tag> -f only=inbetween`
   → `ghcr.io/inviti8/hvym-img-inbetween:<tag>`. Never locally (AGENTS.md §6).
2. Create a RunPod serverless endpoint on that image. **GPU pools: `ADA_24`,
   `AMPERE_24`** (torch 2.4.1+cu124 has no Blackwell kernels). It needs no
   `HF_TOKEN` and no network volume. It cannot share a worker with the mesh image.
3. Point the proxy at it: `RUNPOD_ENDPOINT_ID_INBETWEEN=<id>` in
   `/etc/hvym-img-tools/proxy.env` (`scripts/set_tool_endpoint.sh inbetween <id>`),
   then restart the proxy.

## 7. Not in this tool

- **Motion from one image and a prompt.** A different model (DynamiCrafter is the
  candidate, unmeasured, same licence ancestry) and a different tool.
- **Sketch guidance.** ToonCrafter publishes weights for steering the in-betweens
  with rough sketches but no official code for it.
- **Other sizes.** The model is trained at 512×320.
