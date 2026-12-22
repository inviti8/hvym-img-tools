"""Same mesh + UVs as TRELLIS.2's own export; only the texture comes from OUR baker."""
import sys, time, json, numpy as np, trimesh
from PIL import Image
from hvym_img_tools.core.gsbake import ColorField, bake_texture
from hvym_img_tools.core.meshops import textured_glb
npz, their_glb, out, size = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
z = np.load(npz); vs = float(z["voxel_size"]); origin = z["origin"].astype(np.float64)
xyz = origin + (z["coords"].astype(np.float64) + 0.5) * vs
rgb = z["base_color"].astype(np.float32) / 255.0
m = trimesh.load(their_glb, process=False)
if not isinstance(m, trimesh.Trimesh): m = trimesh.util.concatenate(list(m.geometry.values()))
vy = np.asarray(m.vertices, float); f = np.asarray(m.faces); uv = np.asarray(m.visual.uv, float)
v = vy.copy(); v[:, 1] = -vy[:, 2]; v[:, 2] = vy[:, 1]          # glTF Y-up back to the model's Z-up
span = float((xyz.max(0) - xyz.min(0)).max()); res = int(round(span / vs)) + 1
t0 = time.perf_counter()
field = ColorField(xyz, rgb, None, resolution=res, growth=2)
tex, cov = bake_texture(v, f, uv, field, size=size, samples=4_000_000)
t1 = time.perf_counter()
# distance from each delivered vertex to the nearest coloured voxel, in voxels
from scipy.spatial import cKDTree
d, _ = cKDTree(xyz).query(v[:: max(1, len(v) // 20000)])
glb = textured_glb(vy, f, uv, Image.fromarray(tex, "RGB")); open(out, "wb").write(glb)
theirs = np.asarray(m.visual.material.baseColorTexture.convert("RGB").resize((size, size)), np.float32)
print(json.dumps(dict(faces=len(f), field_res=res, coverage=round(cov, 3), bake_s=round(t1 - t0, 2), glb_mb=round(len(glb) / 1e6, 2),
    vert_to_voxel_p50=round(float(np.median(d) / vs), 2), vert_to_voxel_p99=round(float(np.percentile(d, 99) / vs), 2),
    mean_abs_diff_vs_theirs=round(float(np.abs(tex.astype(np.float32) - theirs).mean()), 1))))
Image.fromarray(tex).save(out.replace(".glb", "_tex.png")); m.visual.material.baseColorTexture.convert("RGB").save(out.replace(".glb", "_theirs_tex.png"))
