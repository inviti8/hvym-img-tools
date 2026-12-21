
import os, sys, json, time, traceback, gc
os.environ["HF_TOKEN"] = open("/root/.hf_token").read().strip()
os.environ.setdefault("TRELLIS2_PATH", "/workspace/TRELLIS.2")
sys.path.insert(0, "/workspace/repo")
import numpy as np, torch, trimesh
from PIL import Image
from scipy.spatial import cKDTree
from hvym_img_tools.backbones import trellis2 as T
from hvym_img_tools.core.gsbake import GaussianCloud
from hvym_img_tools.tools.mesh.pipeline import _texture_from_gaussian
MODES = sys.argv[1].split(","); IMAGES = sys.argv[2].split(","); TAG = sys.argv[3]
TARGETS = [20000, 40000, 100000, 200000, 500000]
OUT = "/workspace/out"; LOG = open(f"{OUT}/sweep_{TAG}.jsonl", "a")
def rec(**k):
    k["tag"] = TAG; LOG.write(json.dumps(k) + "\n"); LOG.flush(); print("REC", json.dumps(k), flush=True)
def sample(v, f, n, seed=0):
    g = torch.Generator(device=v.device).manual_seed(seed)
    tri = v[f]; area = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).norm(dim=1)
    idx = torch.multinomial(area.double() / area.double().sum(), n, replacement=True, generator=g) if len(f) < 2**24 else torch.randint(0, len(f), (n,), device=v.device, generator=g)
    t = tri[idx]; u = torch.rand(n, 1, device=v.device, generator=g); w = torch.rand(n, 1, device=v.device, generator=g)
    o = (u + w) > 1; u = torch.where(o, 1 - u, u); w = torch.where(o, 1 - w, w)
    return (t[:, 0] + u * (t[:, 1] - t[:, 0]) + w * (t[:, 2] - t[:, 0])).float().cpu().numpy()
def pct(d): return [round(float(x), 3) for x in np.percentile(d, [50, 95, 99, 100])]
t0 = time.perf_counter(); pipe = T.load_trellis2("cuda"); rec(kind="load", s=round(time.perf_counter() - t0, 1), low_vram=bool(pipe.low_vram))
for name in IMAGES:
    img = Image.open(f"/workspace/in/{name}"); stem = name.split(".")[0]
    img = T._as_trellis2_input(img.convert("RGBA") if img.mode != "RGB" else img)
    for mode in MODES:
        raw = None; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            t = time.perf_counter(); raw = pipe.run(img, seed=0, pipeline_type=mode)[0]; gen = time.perf_counter() - t
        except Exception as e:
            rec(kind="generate", image=stem, mode=mode, error=repr(e)[:300]); continue
        unit = 1.0 / 512  # report every distance in 512-grid voxels, whatever the mode
        rec(kind="generate", image=stem, mode=mode, s=round(gen, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            raw_faces=int(raw.faces.shape[0]), raw_verts=int(raw.vertices.shape[0]), voxels=int(raw.coords.shape[0]), voxel_size=float(raw.voxel_size))
        rv, rf = raw.vertices.cuda().float(), raw.faces.cuda().long()
        ref = sample(rv, rf, 300000); ref_tree = cKDTree(ref)
        keep = {}
        for target in TARGETS:
            torch.cuda.reset_peak_memory_stats()
            try:
                t = time.perf_counter(); v, f = T._clean(raw, target); dt = time.perf_counter() - t
                pts = sample(v.float(), f.long(), 300000, seed=1)
                lost = ref_tree.query(pts)[0] / unit            # result -> raw: surface that should not be there
                miss = cKDTree(pts).query(ref)[0] / unit        # raw -> result: raw surface the result no longer reaches
                m = trimesh.Trimesh(v.detach().float().cpu().numpy(), f.detach().cpu().numpy(), process=False)
                glb = m.export(file_type="glb"); parts = None
                rec(kind="clean", image=stem, mode=mode, target=target, faces=len(m.faces), verts=len(m.vertices), s=round(dt, 2),
                    peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), glb_kb=len(glb) // 1024,
                    raw_to_result_p50_p95_p99_max=pct(miss), result_to_raw_p50_p95_p99_max=pct(lost),
                    raw_missed_over_2vox=round(float((miss > 2).mean()), 4))
                if target in (20000, 100000, 500000): open(f"{OUT}/{stem}_{mode}_{target}.glb", "wb").write(glb)
                keep[target] = m
            except Exception as e:
                rec(kind="clean", image=stem, mode=mode, target=target, error=repr(e)[:300], tb=traceback.format_exc()[-600:])
            torch.cuda.empty_cache()
        if stem == "alice1":
            vox = float(raw.voxel_size); origin = raw.origin.detach().float().cpu().numpy().astype(np.float64)
            rgb = raw.attrs[:, raw.layout["base_color"]].detach().float().clamp(0, 1).cpu().numpy()
            cloud = GaussianCloud(xyz=origin + (raw.coords.detach().cpu().numpy().astype(np.float64) + 0.5) * vox, features_dc=rgb,
                                  opacity=np.ones(len(rgb), np.float32), is_rgb=True, spacing=vox)
            for target, size in ((20000, 1024), (20000, 2048), (100000, 2048), (100000, 4096), (500000, 4096)):
                if target not in keep: continue
                try:
                    t = time.perf_counter(); glb, cov = _texture_from_gaussian(keep[target], cloud, size, None); dt = time.perf_counter() - t
                    rec(kind="texture", image=stem, mode=mode, target=target, size=size, s=round(dt, 1), glb_kb=len(glb) // 1024, coverage=round(float(cov), 3))
                    open(f"{OUT}/{stem}_{mode}_{target}_tex{size}.glb", "wb").write(glb)
                except Exception as e:
                    rec(kind="texture", image=stem, mode=mode, target=target, size=size, error=repr(e)[:300])
        del raw, rv, rf
print("SWEEP_DONE", TAG, flush=True)
