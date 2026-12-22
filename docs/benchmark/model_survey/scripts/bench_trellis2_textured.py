"""TRELLIS.2 with models resident on the GPU, plus a light textured export.

bench_trellis2.py ran in the pipeline's default low_vram mode, which shuttles
models between CPU and GPU and makes timings noisy. This run pins them, times a
warm generation, and writes a textured .glb small enough to keep in the repo.
"""
import sys, os, time, json, traceback
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"; os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/workspace/TRELLIS.2"); os.chdir("/workspace/TRELLIS.2")
import torch
from PIL import Image
from benchlib import T, IMAGES
OUT = "/workspace/out/t2tex"; os.makedirs(OUT, exist_ok=True)
from trellis2.pipelines import rembg as _rembg, Trellis2ImageTo3DPipeline
_i = _rembg.BiRefNet.__init__
_rembg.BiRefNet.__init__ = lambda self, model_name="ZhengPeng7/BiRefNet": _i(self, "ZhengPeng7/BiRefNet")
import o_voxel
R = {"model": "TRELLIS.2-4B", "mode": "low_vram=False", "runs": []}
with T() as t:
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.low_vram = False
    pipeline.cuda()
_dm = pipeline.image_cond_model.model
if not hasattr(_dm, "layer"): _dm.layer = _dm.model.layer
pipeline.rembg_model.model.float()
R["load_cached_s"] = t.s; R["load_vram_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
print("loaded", R, flush=True)
pipeline.run(Image.open(IMAGES[0][1]), pipeline_type="512")   # kernel warm-up, discarded
for ptype in ("512", "1024_cascade"):
    for name, path in IMAGES:
        rec = {"image": name, "pipeline_type": ptype}
        try:
            with T() as tg:
                mesh = pipeline.run(Image.open(path), pipeline_type=ptype)[0]
            rec.update(gen_s=tg.s, peak_alloc_gb=tg.peak_alloc_gb, peak_reserved_gb=tg.peak_reserved_gb, raw_faces=int(mesh.faces.shape[0]))
            with T() as tt:
                glb = o_voxel.postprocess.to_glb(
                    vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
                    attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                    decimation_target=30000, texture_size=1024, remesh=True, remesh_band=1, remesh_project=0, verbose=False)
                p = f"{OUT}/{name}_{ptype}_textured_30k.glb"; glb.export(p, extension_webp=True)
            rec.update(export_s=tt.s, export_peak_gb=tt.peak_alloc_gb, glb_mb=round(os.path.getsize(p) / 1e6, 2))
            del mesh; torch.cuda.empty_cache()
        except Exception as e:
            rec["error"] = repr(e)[:400]; traceback.print_exc(); torch.cuda.empty_cache()
        print(json.dumps(rec), flush=True); R["runs"].append(rec)
        json.dump(R, open(f"{OUT}/bench_t2_resident.json", "w"), indent=1)
print("T2TEX_DONE", flush=True)
