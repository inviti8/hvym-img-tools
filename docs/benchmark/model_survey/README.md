# Model survey — candidates to replace or back up TRELLIS (2026-12-20)

One RTX 4090 pod (24 GB, torch 2.6.0+cu124), the three standing test drawings.
Each `<subject>.png` shows the input drawing, then the delivered 20,000-face mesh
at 0 / 40 / 90 / 180 degrees.

| Folder | What it is |
|---|---|
| `inputs/` | the drawings fed to every model: `chair.jpg`, `rock.jpg`, `character.png` |
| `triposg/` | **TripoSG** (VAST-AI, MIT), image to shape, 50 steps. `chair.png`, `rock.png`, `character.png`, `all_subjects.png`, `meshes/`, `bench.json` |
| `triposg_scribble/` | **TripoSG-scribble**, sketch + text prompt, 16 steps. Same files; `meshes/chair_conf0.3.glb` is the lower scribble-confidence run |
| `trellis2/` | **TRELLIS.2-4B** — installed and imported, **not measured**: loading needs Meta's gated DINOv3 weights. `bench_blocked_on_dinov3.json` is the failure record |
| `scripts/` | `setup_pod.sh` (the whole env, every fix included), the three bench scripts, `render.py` / `compare.py` (the sheets above) |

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
- **TRELLIS.2**: open. Needs a Hugging Face token for an account that has accepted the
  DINOv3 licence; its `o_voxel` package also imports the research-only `nvdiffrast`
  at module load, which a shipped image would have to patch out.

RMBG-1.4 (TripoSG's default matting model) carries its own non-commercial licence;
a shipped tool would use our isnet matte instead.
