"""Textured contact sheet without a GPU rasteriser: each face takes the texture
colour at its UV centroid, then a painter's-algorithm draw. Good enough to judge
whether a texture is right; not a substitute for opening the .glb."""
import sys, numpy as np, trimesh
from PIL import Image, ImageDraw
src, glb, out, label = sys.argv[1:5]
up = int(sys.argv[5]) if len(sys.argv) > 5 else 1
S = 520
m = trimesh.load(glb, process=False)
if not isinstance(m, trimesh.Trimesh): m = trimesh.util.concatenate(list(m.geometry.values()))
tex = np.asarray(m.visual.material.baseColorTexture.convert("RGB")); H, W = tex.shape[:2]
uv = m.visual.uv[m.faces].mean(axis=1)
px = np.clip((uv[:, 0] % 1.0) * (W - 1), 0, W - 1).astype(int); py = np.clip((1 - uv[:, 1] % 1.0) * (H - 1), 0, H - 1).astype(int)
col = tex[py, px].astype(float)
def view(yaw, pitch):
    v = m.vertices - m.bounds.mean(axis=0); v = v / np.abs(v).max()
    if up == 2: v = v[:, [0, 2, 1]] * np.array([1, 1, -1])
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    v = v @ Ry.T @ Rx.T
    tri = v[m.faces]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    L = np.array([0.3, 0.4, 0.86]); sh = np.clip(np.abs(n @ L), 0, 1) * 0.45 + 0.55
    order = np.argsort(tri[:, :, 2].mean(axis=1))
    im = Image.new("RGB", (S, S), (255, 255, 255)); d = ImageDraw.Draw(im)
    xy = (tri[:, :, :2] * np.array([1, -1]) * 0.46 + 0.5) * S
    c = np.clip(col * sh[:, None], 0, 255).astype(int)
    for i in order: d.polygon([tuple(p) for p in xy[i]], fill=tuple(c[i]))
    return im
views = [view(np.radians(a), np.radians(12)) for a in (0, 45, 90, 180, 270)]
im = Image.open(src).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); im = Image.alpha_composite(bg, im).convert("RGB"); im.thumbnail((S - 20, S - 20))
sheet = Image.new("RGB", (S * 6, S + 34), (255, 255, 255)); sheet.paste(im, ((S - im.width) // 2, 34 + (S - im.height) // 2))
for i, v in enumerate(views): sheet.paste(v, (S * (i + 1), 34))
d = ImageDraw.Draw(sheet); d.text((8, 8), "input drawing", fill=(0, 0, 0)); d.text((S + 8, 8), label + "  (views at 0 / 45 / 90 / 180 / 270 deg)", fill=(0, 0, 0))
sheet.save(out); print("saved", out, len(m.faces), "faces")
