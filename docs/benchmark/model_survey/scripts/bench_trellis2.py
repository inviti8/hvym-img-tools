import sys, os, time, json, traceback, inspect
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"; os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/workspace/TRELLIS.2"); os.chdir("/workspace/TRELLIS.2")
import numpy as np, torch, trimesh
from PIL import Image
from benchlib import stats, save, T, IMAGES
OUT = "/workspace/out/t2"; os.makedirs(OUT, exist_ok=True)
R = {"model": "TRELLIS.2-4B", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "runs": []}
from trellis2.pipelines import Trellis2ImageTo3DPipeline
print("run signature:", inspect.signature(Trellis2ImageTo3DPipeline.run), flush=True)
t0 = time.perf_counter()
try:
    with T() as t:
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B"); pipeline.cuda()
except Exception as e:
    traceback.print_exc(); R["load_error"] = repr(e)[:800]
    json.dump(R, open(f"{OUT}/bench_t2.json", "w"), indent=1); print("T2_LOAD_FAILED", flush=True); sys.exit(1)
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
                del mesh; torch.cuda.empty_cache()
            except Exception as e:
                rec["error"] = repr(e)[:400]; traceback.print_exc(); torch.cuda.empty_cache()
            print(json.dumps(rec), flush=True); R["runs"].append(rec)
            json.dump(R, open(f"{OUT}/bench_t2.json", "w"), indent=1)
print("T2_BENCH_DONE", flush=True)
