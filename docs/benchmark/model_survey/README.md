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
