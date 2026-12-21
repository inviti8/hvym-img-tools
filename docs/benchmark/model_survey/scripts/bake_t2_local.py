"""Feed TRELLIS.2's voxel colours through OUR baker (core.gsbake), no nvdiffrast."""
import sys, time, json, numpy as np, trimesh
from PIL import Image
from hvym_img_tools.core.gsbake import ColorField, bake_texture, texel_matched_resolution
from hvym_img_tools.core.meshops import textured_glb, decimate
npz, out, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
offset = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
z = np.load(npz)
vs = float(z["voxel_size"]); origin = z["origin"].astype(np.float64)
xyz = origin + (z["coords"].astype(np.float64) + offset) * vs
rgb = z["base_color"].astype(np.float32) / 255.0
V, F = z["vertices"].astype(np.float64), z["faces"]
t0 = time.perf_counter()
mesh = decimate(trimesh.Trimesh(V, F, process=False), 30000)
t1 = time.perf_counter()
un = mesh.unwrap()
uv = np.asarray(un.visual.uv, float); v = np.asarray(un.vertices, float); f = np.asarray(un.faces)
t2 = time.perf_counter()
span = float((xyz.max(0) - xyz.min(0)).max())
grid_res = int(round(span / vs)) + 1                      # one cell per source voxel
want = texel_matched_resolution(v, f, uv, size)
res = min(want, grid_res)
field = ColorField(xyz, rgb, None, resolution=res, growth=2)
tex, cov = bake_texture(v, f, uv, field, size=size)
t3 = time.perf_counter()
# TRELLIS.2 is Z-up; glTF is Y-up (same swap its own exporter does)
vy = v.copy(); vy[:, 1], vy[:, 2] = v[:, 2], -v[:, 1]
glb = textured_glb(vy, f, uv, Image.fromarray(tex, "RGB"))
open(out, "wb").write(glb if isinstance(glb, bytes) else bytes(glb))
# how far is the delivered surface from the nearest coloured voxel?
colour, hit = field.sample(v)
print(json.dumps(dict(voxels=len(xyz), faces_in=len(F), faces_out=len(f), texel_matched=want, grid_res=grid_res, used_res=res,
    coverage=round(cov, 3), decimate_s=round(t1 - t0, 2), unwrap_s=round(t2 - t1, 2), bake_s=round(t3 - t2, 2), glb_mb=round(len(glb) / 1e6, 2))))
