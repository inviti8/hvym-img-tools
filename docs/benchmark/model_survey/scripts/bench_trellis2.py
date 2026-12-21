import sys, os, time, json, traceback, inspect
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"; os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/workspace/TRELLIS.2"); os.chdir("/workspace/TRELLIS.2")
import numpy as np, torch, trimesh
from PIL import Image
from benchlib import stats, save, T, IMAGES
OUT = "/workspace/out/t2"; os.makedirs(OUT, exist_ok=True)
R = {"model": "TRELLIS.2-4B", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "runs": []}
from trellis2.pipelines import Trellis2ImageTo3DPipeline
# pipeline.json names briaai/RMBG-2.0 for background removal: gated, and CC BY-NC,
# so not shippable either. Upstream's own class defaults to the MIT BiRefNet it
# was fine-tuned from; use that. Inputs with an alpha channel skip this step.
from trellis2.pipelines import rembg as _rembg
_rembg_init = _rembg.BiRefNet.__init__
_rembg.BiRefNet.__init__ = lambda self, model_name="ZhengPeng7/BiRefNet": _rembg_init(self, "ZhengPeng7/BiRefNet")
R["rembg"] = "ZhengPeng7/BiRefNet (MIT), substituted for gated briaai/RMBG-2.0"
print("run signature:", inspect.signature(Trellis2ImageTo3DPipeline.run), flush=True)
t0 = time.perf_counter()
try:
    with T() as t:
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B"); pipeline.cuda()
except Exception as e:
    traceback.print_exc(); R["load_error"] = repr(e)[:800]
    json.dump(R, open(f"{OUT}/bench_t2.json", "w"), indent=1); print("T2_LOAD_FAILED", flush=True); sys.exit(1)
# Two fixes for current library versions (transformers 5.x), both found 2026-12-20:
#  - DINOv3ViTModel moved its blocks under an encoder (.model.layer); TRELLIS.2's
#    extractor still iterates .layer.
#  - ZhengPeng7/BiRefNet ships half-precision weights; the wrapper feeds it float32.
_dm = pipeline.image_cond_model.model
if not hasattr(_dm, "layer"):
    _dm.layer = _dm.model.layer
pipeline.rembg_model.model.float()
R["load_incl_download_s"] = t.s; R["load_vram_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2); R["low_vram"] = bool(pipeline.low_vram)
print("loaded", R, flush=True)
for ptype in ("512", "1024_cascade"):
    for rep in (0, 1):
        for name, path in IMAGES:
            rec = {"image": name, "pipeline_type": ptype, "rep": rep}
            try:
                image = Image.open(path)
                with T() as tg:
                    mesh = pipeline.run(image, pipeline_type=ptype)[0]
                rec.update(gen_s=tg.s, peak_alloc_gb=tg.peak_alloc_gb, peak_reserved_gb=tg.peak_reserved_gb)
                v = mesh.vertices.detach().float().cpu().numpy(); f = mesh.faces.detach().cpu().numpy()
                m, s = stats(v, f); rec.update(s)
                if rep == 0:
                    rec.update(save(m, f"{OUT}/{name}_{ptype}_raw.glb", f"{OUT}/{name}_{ptype}_20k.glb"))
                    # The model's own PBR texture, baked by its own exporter. Timed
                    # apart from generation: it is a separate, optional step.
                    try:
                        import o_voxel
                        with T() as tt:
                            glb = o_voxel.postprocess.to_glb(
                                vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                                coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=100000,
                                texture_size=2048, remesh=True, remesh_band=1, remesh_project=0, verbose=False)
                            glb.export(f"{OUT}/{name}_{ptype}_textured.glb", extension_webp=False)
                        rec.update(texture_s=tt.s, texture_peak_gb=tt.peak_alloc_gb,
                                   textured_mb=round(os.path.getsize(f"{OUT}/{name}_{ptype}_textured.glb") / 1e6, 2))
                    except Exception as e:
                        rec["texture_error"] = repr(e)[:300]; traceback.print_exc()
                del mesh; torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = repr(e)[:400]; traceback.print_exc(); torch.cuda.empty_cache()
            print(json.dumps(rec), flush=True); R["runs"].append(rec)
            json.dump(R, open(f"{OUT}/bench_t2.json", "w"), indent=1)
print("T2_BENCH_DONE", flush=True)
