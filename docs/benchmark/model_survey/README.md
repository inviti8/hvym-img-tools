# Model survey — candidates to replace or back up TRELLIS (2026-12-20)

One RTX 4090 pod (24 GB, torch 2.6.0+cu124), the three standing test drawings.
Each `<subject>.png` shows the input drawing, then the delivered 20,000-face mesh
at 0 / 40 / 90 / 180 degrees.

| Folder | What it is |
|---|---|
| `inputs/` | the drawings fed to every model: `chair.jpg`, `rock.jpg`, `character.png` |
| `triposg/` | **TripoSG** (VAST-AI, MIT), image to shape, 50 steps. `chair.png`, `rock.png`, `character.png`, `all_subjects.png`, `meshes/`, `bench.json` |
| `triposg_scribble/` | **TripoSG-scribble**, sketch + text prompt, 16 steps. Same files; `meshes/chair_conf0.3.glb` is the lower scribble-confidence run |
| `trellis2/` | **TRELLIS.2-4B** (Microsoft, MIT), image to **textured** mesh. `*_textured.png` sheets, `meshes/*_textured.glb` (30k faces, 1024 px texture), `bench_resident.json` (models kept on the GPU), `bench_low_vram.json` (its default mode) |
| `alice1/` | one fully rendered colour drawing (`inputs/alice1.png`) through everything: TRELLIS.2 textured at 512 and 1024, TripoSG, and today's live TRELLIS v1 endpoint (`mesh` and `reangle`) |
| `scripts/` | `setup_pod.sh` (the whole env, every fix included), the bench scripts, `render.py` / `compare.py` (the grey sheets), `render_textured.py` (the colour ones) |

## Numbers

| | TripoSG, 50 steps | TripoSG, 20 steps | TripoSG-scribble |
|---|---|---|---|
| Time per drawing | 8.5–11.5 s | 5.2–8.1 s | 5.0–5.4 s |
| Peak VRAM (allocated) | 5.8 GB | 5.8 GB | 5.6 GB |
| Model load | 5.2 s | 5.2 s | 6.3 s |
| Weights on disk | 7.5 GB + 0.8 GB RMBG-1.4 | same | 4.4 GB |
| Chair: largest connected piece, raw | 95.8% (265 parts) | 93.7% (302 parts) | 100% (1 part) |
| Chair: after decimation to 20k faces | 80.8% (134 parts) | 72.9% (161 parts) | 100% |
| Rock, raw | 100% (1 part) | 100% | 99.8% (7 parts) |
| Character, raw | 99.5% (26 parts) | 99.6% | 99.8% (5 parts) |

"Parts" counts connected components after merging duplicate vertices
(`scripts/benchlib.py`). It is not guaranteed to match the method behind the
TRELLIS figures in `docs/tools/mesh.md` (chair 98.6%, 4 parts), which were not
re-measured on this pod.

## Reading

- **TripoSG**: good shapes at a third of TRELLIS's VRAM, slower per drawing, and the
  chair's back panel became three thin slats that fragment under decimation.
- **TripoSG-scribble**: clean but generic. It follows the prompt and treats the drawing
  as a hint — the character comes back as a mannequin. Not usable for `reangle`.
- **TRELLIS.2**: see below. The best shapes here, and the only one with texture.

## TRELLIS.2 (measured second, once DINOv3 access was granted)

| | 512 | 1024 cascade |
|---|---|---|
| Generate, models resident on the GPU | 6.8–10.4 s | 10.3 s (character, alice1) |
| Textured export to 30k faces, 1024 px | 5.3–11.0 s | 8.2–9.2 s |
| Peak VRAM, resident | 16.4–19.0 GB | 17.5–18.4 GB; **chair and rock ran out of memory on 24 GB** |
| Generate, default `low_vram` mode | 12.8–18.6 s warm | 25–128 s |
| Peak VRAM, `low_vram` | 2.6–3.9 GB | 2.7–11.8 GB |
| Raw mesh | 0.9–6.1 M faces | 3.3–21.6 M faces |
| Exported file | 1.4–1.6 MB | 1.5–1.6 MB |

First load with download: 186 s (16 GB of weights). Largest connected piece, raw:
chair 99.99%, rock 99.99%, character 100%, alice1 90.8% at 512 and 97.8% at 1024.

- **A fully rendered drawing comes back as a textured character** — `alice1/`. Stick,
  bundle, feather, flower and boots are all there, and the back is invented plausibly.
  The model turns the figure to face forward; it does not keep the drawing's pose angle.
- **Line art gets a poor texture.** The chair comes back solid black (it paints the ink),
  the rock and the pencil character mottled grey. Shape is still good. Texture is for
  coloured input.
- **Our 20k decimation does not work on its raw meshes.** `simplify_quadric_decimation`
  stalled at 140k–990k faces and took 22–121 s. Its own exporter (`o_voxel.postprocess.to_glb`)
  reaches 30k in seconds, so use that.
- On `alice1`, today's live TRELLIS v1 lost the stick and bundle entirely; TripoSG kept
  them (untextured).

### What shipping it would take

- **Two gated models, not one.** DINOv3 (Meta's own licence, click-through) *and*
  `briaai/RMBG-2.0` for background removal, which is CC BY-NC. This run replaced RMBG-2.0
  with `ZhengPeng7/BiRefNet` (MIT), which the code already supports; our isnet matte
  would also do.
- `o_voxel` imports `nvdiffrast` (NVIDIA research-only licence) at module load, and the
  textured export uses it. That needs a licence decision or a replacement rasteriser
  before the textured path can ship.
- Two fixes for `transformers` 5.x are in `scripts/bench_trellis2.py`.

### Our baker fits its output (tested 2026-12-21)

`alice1/our_baker_on_trellis2.png` — TRELLIS.2's mesh and UVs, textured by
`core.gsbake` from TRELLIS.2's voxel colours. Compare `alice1/trellis2_512_textured.png`.

- TRELLIS.2 generated with `nvdiffrast` **not installed**
  (`scripts/setup_pod_trellis2_no_nvdiffrast.sh` drops one import from `o_voxel`).
- Its appearance is a sparse voxel grid of plain RGB (344,060 voxels at 512), which
  `ColorField` takes unchanged. Bake: 7.9 s on a CPU for 1024 px, 2.0 MB file.
- Not proven: the mesh and UVs came from TRELLIS.2's exporter, and from a different
  generation than the voxels. Its clean-up, simplify and unwrap steps are `cumesh`
  (MIT) and precede the `nvdiffrast` calls, but were not run in isolation.
- **Do not decimate the raw mesh directly.** It has heavily overlapping faces;
  `cumesh.simplify` alone left 6,535 vertices and shards (`scripts/bake_t2_local.py`
  reproduces this). Rebuild the surface first, as the exporter does.
- `core.gsbake` samples the nearest voxel; the exporter interpolates. Worth adding.

`*.glb` files are git-ignored repo-wide, so the meshes named here exist only where
the benchmark was run.
- Not measured: reangle silhouette IoU, and a same-pod TRELLIS v1 timing baseline.

RMBG-1.4 (TripoSG's default matting model) carries its own non-commercial licence;
a shipped tool would use our isnet matte instead.

## The backbone, in the repo

`hvym_img_tools/backbones/trellis2.py`, run through the real `mesh` and
`reangle` pipelines on an RTX 4090 with nvdiffrast not installed (and confirmed
not imported at the end of the run). Raw log: [`backbone/verify.json`](backbone/verify.json).

| | alice1 | character | chair |
|---|---|---|---|
| `mesh`, untextured, warm | 8.1-8.4 s | 8.6 s | 9.3 s |
| `mesh`, `texture=color` | 17.2 s (bake 8.7) | 15.8 s (bake 7.9) | 19.2 s (bake 9.9) |
| `reangle` | 11.2 s | 12.0 s | 17.5 s |
| yaw found, IoU before -> after | -38 deg, 0.548 -> 0.712 | -36 deg, 0.641 -> 0.794 | none, 0.188 |
| raw faces -> after rebuild -> delivered | 888k -> 38.7k -> 20k | 914k -> 38.7k -> 20k | 1.92M -> 38.7k -> 20k |
| peak VRAM | 18.4 GB | 18.4 GB | 18.4 GB |

- [`backbone/alice1_reangle.png`](backbone/alice1_reangle.png),
  [`backbone/character_reangle.png`](backbone/character_reangle.png): the
  delivered reangle meshes. Stick, bundle, feather and flower are all there.
- **The mesh tool was flattening transparent drawings.** It decoded to RGB, and
  alice1's hidden pixels are black. Two seeds each way:
  [flattened](backbone/alice1_mesh_color_flattened.png) loses the bundle and
  turns the dress dark green; [alpha kept](backbone/alice1_mesh_color_alpha_kept.png)
  does neither. Fixed in `tools/mesh/pipeline.py` (mesh 0.4.0). The live
  TRELLIS v1 `mesh` result for alice1 above went through the same flattening,
  so that comparison understates v1; the reangle comparison is unaffected,
  because reangle mattes with isnet first.
- **Not explained:** in the first process, the first `mesh` call took 101.8 s
  and the first call on the chair 45.0 s, after a 90 s warm-up. A second process
  on the same pod warmed in 20.1 s and ran every call in 8.1-9.3 s. The likely
  cause, found afterwards in FlexGEMM's source and not measured: its Triton
  kernels autotune on the first call at each new problem size and save the
  result to `~/.flex_gemm/autotune_cache.json`. A serverless worker's home
  directory is thrown away, so the endpoint should point
  `FLEX_GEMM_AUTOTUNE_CACHE_PATH` at the network volume.
- **Load is slow even with weights on disk:** 234.7 s on the second process
  (327.5 s on the first, which also downloaded). That is the number a
  serverless cold start would pay, and it is far above TRELLIS v1's ~57 s.
- The chair's reangle IoU is 0.188 with or without the search. It is line art;
  nothing here suggests the backbone is at fault, and it was not investigated.

## On RunPod Serverless

`hvym-img-mesh:0.5.0-rc2` on a throwaway endpoint (ADA_24, EU-RO-1, FlashBoot,
one worker, idle timeout 10 s), alice1. Raw:
[`backbone/serverless_runs.json`](backbone/serverless_runs.json),
[`backbone/serverless_restart_runs.json`](backbone/serverless_restart_runs.json).
Render of what it returned: [`backbone/alice1_reangle_serverless.png`](backbone/alice1_reangle_serverless.png).

| | queue delay | execution |
|---|---|---|
| first job ever (machine has to pull the ~25 GB image) | 614.9 s | 56.0 s |
| next jobs, worker warm: mesh / mesh colour / reangle | 0.1 s | 12.4 / 7.7 / 6.3 s |
| after 120 s idle | 1.7 s | 5.3 s |
| after 120 s idle | 1.5 s | 6.6 s |
| after 120 s idle | **162.9 s** | 11.6 s |

- rc1 failed every job with "Failed to find C compiler": Triton compiles a
  launcher per FlexGEMM kernel at run time. rc2 ships gcc.
- Three restarts is not a distribution. Two resumed in under 2 s and one took
  163 s; TRELLIS v1 on the same benchmark was 1-2 s or 56-110 s
  (`../warm_start/README.md`). The bad case is worse here, as the 235 s load on
  a pod predicted, and the first pull is 10 minutes against v1's 3-4.
- The 56 s first execution is the kernel autotuning. The endpoint had
  `FLEX_GEMM_AUTOTUNE_CACHE_PATH` on the network volume; whether a later cold
  worker actually reused it was not checked.
- rc1's cold-start figure (472.5 s) is not comparable: its model loaded but its
  jobs all failed.

## How far resolution can be pushed, and what it buys

One RTX 4090 (24 GB), seed 0. Raw:
[`backbone/resolution_sweep_resident.jsonl`](backbone/resolution_sweep_resident.jsonl),
[`backbone/resolution_sweep_lowvram.jsonl`](backbone/resolution_sweep_lowvram.jsonl).
Script: `scripts/sweep_resolution.py`. Renders are untextured and flat-shaded
(`scripts/render_shaded.py`), so what shows is geometry only.

There are two knobs and they are not alike.

**Generation mode is where detail comes from.**
[`backbone/resolution_head.png`](backbone/resolution_head.png),
[`backbone/resolution_full.png`](backbone/resolution_full.png),
[`backbone/resolution_character_modes.png`](backbone/resolution_character_modes.png).
At 512 alice1's face is a smooth mask; at 1024 it has eyes, lips, hair strands
and apron straps; 1536 adds finer hair and cloth folds.

| mode | alice1 | character | chair |
|---|---|---|---|
| 512: generate / peak VRAM | (first call, tuning) / 16.6 GB | 5.9 s / 18.4 GB | 38.0 s (tuning) / 18.4 GB |
| 1024_cascade | 35.9 s (tuning) / 17.5 GB | 10.8 s / 18.4 GB | 18.4 s / 18.9 GB |
| 1536_cascade | 38.1 s (tuning) / 19.8 GB | 17.2 s / 19.7 GB | **out of memory** |
| 1536_cascade, low-VRAM mode | 26.5 s / 4.6 GB | - | 45.5 s / 11.7 GB |
| raw faces 512 / 1024 / 1536 | 1.1M / 3.4M / 9.6M | 0.9M / 4.4M / 8.1M | 2.5M / 5.8M / 23.4M |

Times marked "tuning" include FlexGEMM's one-off kernel autotuning for a
problem size it had not seen; the character column, run after alice1, is the
clean one. 1024 fitted for all three subjects with models resident, including
the chair that ran out of memory at 1024 through upstream's exporter earlier.

**The line-art chair did not improve.** At 1024 its surfaces pick up ridges and
stray slivers ([`backbone/resolution_chair_modes.png`](backbone/resolution_chair_modes.png)).
One subject, one seed.

**Face count only decides how faithfully that detail is kept.** The surface
rebuild costs 0.7 s at 512, 2.7-4.9 s at 1024 and 6-8 s at 1536, whatever the
target, and the .glb grows linearly: 0.34 MB at 20k, 1.7 MB at 100k, 3.4 MB at
200k, 8.5 MB at 500k. Distance from the 500k result, in 512-grid voxels, alice1:

| | 20k | 100k |
|---|---|---|
| 512: p50 / p95 / p99 | 0.48 / 0.87 / 1.05 | 0.40 / 0.82 / 1.02 |
| 1024: p50 / p95 / p99 | 0.55 / 0.95 / 1.14 | 0.45 / 0.92 / 1.09 |

By that number 20k and 100k are close; by eye they are not - 20k is visibly
faceted and 100k is not, and 500k is indistinguishable from 100k at 512. At
1024 and above, 100k is where the model's extra detail first survives.

Against the model's *raw* mesh every rebuild sits about 1.2 voxels away at the
median regardless of face count, and a third of the raw surface is more than 2
voxels from the result. The raw mesh has overlapping and interior faces, so
that is not a clean measure of loss, but the rebuild may also be inflating the
surface by a voxel. Not isolated.

**Texture size** (alice1, `texture=color`): 1024 px on 20k faces 5.6 s;
2048 px 10-15 s; 2048 px on 100k 21-35 s; 4096 px on 100k 58-81 s; 4096 px on
500k 150 s at 512 and **1452 s** at 1536 - the UV unwrap does not scale.
Coverage falls from 0.53 at 1024 px to 0.29 at 2048 and 0.11 at 4096: the baker
takes a fixed number of surface samples, so a larger atlas is mostly filled in
rather than sampled. Above 1024 px it needs its sample count raised with the
atlas before a bigger texture means a sharper one.

## The `detail` option on `mesh`

Built from the sweep above and run through the real pipeline on an RTX 4090
(alice1 unless noted, kernels already tuned):

| detail | mode | faces delivered | time | file | peak VRAM |
|---|---|---|---|---|---|
| standard | 512 | 20,000 | 5.4-6.0 s | 0.35 MB | 16.4 GB |
| high | 1024_cascade | ~97,000 | 10.6 s | 1.7 MB | 17.7 GB |
| ultra | 1536_cascade, low-VRAM mode | ~197,000 | 26.8-30.2 s (chair 53.1 s) | 3.5 MB | under the 16.1 GB the resident models hold |

- Ultra always runs in low-VRAM mode. The first build tried it resident with a
  fallback: alice1 ran out of memory, and the retry then failed too with a bare
  "CUDA error: out of memory" while moving a model. The same fallback did work
  for the chair. After an allocation failure of that kind the retry is not
  dependable, so ultra does not gamble on it; the other levels keep the fallback
  as a safety net that no measured subject has triggered.
- A standard or high job straight after an ultra one ran at its normal speed.
- Texturing an ultra mesh is slow: `texture=color` at 2048 px took 177 s, 150 of
  it the UV unwrap of 198k faces. High with a 2048 px texture took 38 s.
- Texture samples now scale with the atlas: coverage at 2048 px went from 0.29
  to 0.53.

### On RunPod Serverless (`0.5.0-rc3`)

alice1 on the throwaway endpoint. Raw:
[`backbone/serverless_detail_runs.json`](backbone/serverless_detail_runs.json).
What it returned: [`backbone/detail_levels_serverless.png`](backbone/detail_levels_serverless.png),
[`backbone/detail_levels_serverless_head.png`](backbone/detail_levels_serverless_head.png).

| job | execution | file |
|---|---|---|
| standard (first job on a cold worker) | 7.6 s | 0.35 MB |
| standard | 5.5 s | 0.35 MB |
| high, first ever | 50.7 s | 1.8 MB |
| high | 11.3 s | 1.7 MB |
| ultra, first ever | 46.0 s | 3.5 MB |
| ultra | 29.0 s | 3.7 MB |
| standard, straight after ultra | 5.5 s | 0.35 MB |
| high + `texture=color` at 2048 px | 38.5 s | 7.3 MB |
| reangle | 6.7 s | 1.4 MB |

- The cold worker's first standard job took 7.6 s, not the 56 s rc2's did. The
  kernel-tuning cache on the network volume
  (`FLEX_GEMM_AUTOTUNE_CACHE_PATH`) is the only thing that changed between
  them, so it is being reused. High and ultra paid their tuning once here, on
  first use; that too should now be on the volume, which was not re-checked.
- The cold start itself was 598 s: a new image tag means a full pull.

### Other GPU types (`0.5.0-rc3`, 2026-12-22)

The same nine jobs on the throwaway endpoint with its pool changed, alice1, in
EU-RO-1 (where the network volume pins the endpoint). Raw:
[`backbone/serverless_gpu_runs.json`](backbone/serverless_gpu_runs.json).

| job | RTX 4090 | A100 80 GB | L4 |
|---|---|---|---|
| standard | 5.5 s | 7.2 s | 12.3 s |
| high | 11.3 s | 13.2 s | 26.4 s |
| ultra | 29.0 s | 40.0 s | 63.1 s |
| high + `texture=color` 2048 px | 38.5 s | 38.0 s | 56.0 s |
| reangle | 6.7 s | 9.7 s | 19.1 s |
| first job on a cold worker | 7.6 s | 130.4 s | 70.7 s |
| first `high` / first `ultra` | 50.7 / 46.0 s | 80.9 / 87.9 s | 56.6 / 91.3 s |

- All nine jobs completed on all three. Nothing ran out of memory.
- The L4 is about 2.2x slower than the 4090 at every level.
- The A100 is slower than the 4090, not faster, and `ultra` gains nothing from
  its 80 GB because `ultra` always runs in low-VRAM mode.
- Kernel tuning is paid once per GPU type: the first jobs on the A100 and L4
  were slow in the way the 4090's were on rc2. Whether a second cold worker of
  each type reuses the cache was only checked for the 4090.
- **Not tested, no worker available:** A5000/3090 (30 minutes queued), the 48 GB
  Ampere pool (A6000/A40) and the 48 GB Ada pool (L40/L40S/6000 Ada), 10 minutes
  each. That is availability in this data centre at the time, not a failure of
  the image.

### The live switch (2026-12-22)

`hvym-img-mesh` moved to `0.5.0-rc3` on a 4090 + A100 80 GB pool, and the nine
jobs were run straight against it
([`backbone/live_switch_runs.json`](backbone/live_switch_runs.json)). The worker
it got was an A100. All nine completed: standard 6.2-6.4 s, high 12.5 s, ultra
32.0 s, reangle 8.9 s, high + 2048 px colour texture 53.4 s. The first job waited
409 s for the image and ran 59.1 s; the first `high` took 12.9 s, so the A100's
tuning for it came from the cache on the volume.
