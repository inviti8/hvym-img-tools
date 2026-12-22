
import sys, io, numpy as np, trimesh
from PIL import Image
glb, out = sys.argv[1], sys.argv[2]; yaws = [float(a) for a in sys.argv[3].split(",")]; S = int(sys.argv[4]) if len(sys.argv) > 4 else 1100
m = trimesh.load(glb, process=False)
if not isinstance(m, trimesh.Trimesh): m = trimesh.util.concatenate(list(m.geometry.values()))
tex_img = m.visual.material.baseColorTexture
print("texture", tex_img.size, tex_img.mode, "faces", len(m.faces), "verts", len(m.vertices))
tex = np.asarray(tex_img.convert("RGBA")).astype(np.float32); H, W = tex.shape[:2]
V = m.vertices - m.bounds.mean(0); V = V / np.abs(V).max(); V = V[:, [0, 2, 1]] * np.array([1, 1, -1])
uv = np.asarray(m.visual.uv); F = m.faces
tiles = []
for yaw in yaws:
    t = np.radians(yaw); R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    v = V @ R.T
    xy = (v[:, :2] * np.array([1, -1]) * 0.47 + 0.5) * S; z = v[:, 2]
    img = np.full((S, S, 3), 255, np.float32); zb = np.full((S, S), -1e9, np.float32)
    for f in F:
        p = xy[f]; x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, S - 1), min(y1, S - 1)
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-12: continue
        a = ((p[1, 1] - p[2, 1]) * (gx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (gy - p[2, 1])) / d
        b = ((p[2, 1] - p[0, 1]) * (gx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (gy - p[2, 1])) / d
        c = 1 - a - b; ins = (a >= 0) & (b >= 0) & (c >= 0)
        if not ins.any(): continue
        zz = a * z[f[0]] + b * z[f[1]] + c * z[f[2]]
        sub = zb[y0:y1 + 1, x0:x1 + 1]; win = ins & (zz > sub)
        if not win.any(): continue
        u = a * uv[f[0], 0] + b * uv[f[1], 0] + c * uv[f[2], 0]; w = a * uv[f[0], 1] + b * uv[f[1], 1] + c * uv[f[2], 1]
        tx = np.clip(u * (W - 1), 0, W - 1).astype(int); ty = np.clip((1 - w) * (H - 1), 0, H - 1).astype(int)
        s = tex[ty, tx]; al = s[..., 3:4] / 255.0; col = s[..., :3] * al + 255 * (1 - al)
        sub[win] = zz[win]; img[y0:y1 + 1, x0:x1 + 1][win] = col[win]
    tiles.append(Image.fromarray(img.astype(np.uint8)))
sheet = Image.new("RGB", (S * len(tiles), S), (255, 255, 255))
for i, tl in enumerate(tiles): sheet.paste(tl, (S * i, 0))
sheet.save(out); print("saved", out)
