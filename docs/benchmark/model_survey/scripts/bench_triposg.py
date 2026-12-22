import sys, os, time, json, traceback
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/workspace/TripoSG"); sys.path.insert(0, "/workspace/TripoSG/scripts")
os.chdir("/workspace/TripoSG")
import numpy as np, torch, trimesh
from benchlib import stats, save, T, IMAGES
from huggingface_hub import snapshot_download
OUT = "/workspace/out/sg"; os.makedirs(OUT, exist_ok=True)
R = {"model": "TripoSG", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "runs": []}
t0 = time.perf_counter()
snapshot_download(repo_id="VAST-AI/TripoSG", local_dir="pretrained_weights/TripoSG")
snapshot_download(repo_id="briaai/RMBG-1.4", local_dir="pretrained_weights/RMBG-1.4")
R["download_s"] = round(time.perf_counter() - t0, 1)
from triposg.pipelines.pipeline_triposg import TripoSGPipeline
from image_process import prepare_image
from briarmbg import BriaRMBG
with T() as t:
    rmbg = BriaRMBG.from_pretrained("pretrained_weights/RMBG-1.4").to("cuda"); rmbg.eval()
    pipe = TripoSGPipeline.from_pretrained("pretrained_weights/TripoSG").to("cuda", torch.float16)
R["load_s"] = t.s; R["load_vram_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
print("loaded", R["load_s"], R["load_vram_gb"], flush=True)
for steps in (50, 20):
    for rep in (0, 1):
        for name, path in IMAGES:
            if steps == 20 and rep == 1: continue
            rec = {"image": name, "steps": steps, "rep": rep}
            try:
                with torch.no_grad():
                    with T() as tp:
                        img = prepare_image(path, bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=rmbg)
                    with T() as tg:
                        o = pipe(image=img, generator=torch.Generator(device=pipe.device).manual_seed(42),
                                 num_inference_steps=steps, guidance_scale=7.0).samples[0]
                rec.update(prep_s=tp.s, gen_s=tg.s, peak_alloc_gb=tg.peak_alloc_gb, peak_reserved_gb=tg.peak_reserved_gb)
                m, s = stats(o[0].astype(np.float32), np.ascontiguousarray(o[1])); rec.update(s)
                if rep == 0:
                    rec.update(save(m, f"{OUT}/{name}_s{steps}_raw.glb", f"{OUT}/{name}_s{steps}_20k.glb"))
                    if steps == 50: img.save(f"{OUT}/{name}_prepared.png")
            except Exception as e:
                rec["error"] = repr(e)[:400]; traceback.print_exc()
            print(json.dumps(rec), flush=True); R["runs"].append(rec)
            json.dump(R, open(f"{OUT}/bench_sg.json", "w"), indent=1)
print("SG_BENCH_DONE", flush=True)
