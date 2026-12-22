import sys, os, time, json, traceback
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/workspace/TripoSG"); sys.path.insert(0, "/workspace/TripoSG/scripts")
os.chdir("/workspace/TripoSG")
import numpy as np, torch, trimesh
from PIL import Image
from benchlib import stats, save, T
from huggingface_hub import snapshot_download
OUT = "/workspace/out/scr"; os.makedirs(OUT, exist_ok=True)
R = {"model": "TripoSG-scribble", "runs": []}
snapshot_download(repo_id="VAST-AI/TripoSG-scribble", local_dir="pretrained_weights/TripoSG-scribble")
from triposg.pipelines.pipeline_triposg_scribble import TripoSGScribblePipeline
with T() as t:
    pipe = TripoSGScribblePipeline.from_pretrained("pretrained_weights/TripoSG-scribble").to("cuda", torch.float16)
R["load_s"] = t.s; R["load_vram_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
IM = [("chair", "/workspace/in/chair.jpg", "a wooden chair"), ("rock", "/workspace/in/rock.jpg", "a rock"), ("char", "/workspace/in/char.png", "a cartoon girl character standing")]
for conf in (0.4, 0.3):
  for rep in (0, 1):
    for name, path, prompt in IM:
        if conf == 0.3 and rep == 1: continue
        rec = {"image": name, "conf": conf, "rep": rep, "prompt": prompt}
        try:
            with torch.no_grad():
                with T() as tg:
                    o = pipe(image=Image.open(path).convert("RGB"), prompt=prompt,
                             generator=torch.Generator(device=pipe.device).manual_seed(42),
                             num_inference_steps=16, guidance_scale=0,
                             attention_kwargs={"cross_attention_scale": 1.0, "cross_attention_2_scale": conf},
                             use_flash_decoder=False, dense_octree_depth=8, hierarchical_octree_depth=8).samples[0]
            rec.update(gen_s=tg.s, peak_alloc_gb=tg.peak_alloc_gb, peak_reserved_gb=tg.peak_reserved_gb)
            m, s = stats(o[0].astype(np.float32), np.ascontiguousarray(o[1])); rec.update(s)
            if rep == 0: rec.update(save(m, f"{OUT}/{name}_c{conf}_raw.glb", f"{OUT}/{name}_c{conf}_20k.glb"))
        except Exception as e:
            rec["error"] = repr(e)[:400]; traceback.print_exc()
        print(json.dumps(rec), flush=True); R["runs"].append(rec)
        json.dump(R, open(f"{OUT}/bench_scr.json", "w"), indent=1)
print("SCR_BENCH_DONE", flush=True)
