import sys, numpy as np, trimesh
from PIL import Image, ImageDraw
def load(p):
    m = trimesh.load(p, process=False)
    if not isinstance(m, trimesh.Trimesh): m = trimesh.util.concatenate(list(m.geometry.values()))
    return m
def view(m, yaw, pitch, size=420, up=1):
    v = m.vertices - m.bounds.mean(axis=0); v = v / np.abs(v).max()
    if up == 2: v = v[:, [0, 2, 1]] * np.array([1, 1, -1])
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    v = v @ Ry.T @ Rx.T
    tri = v[m.faces]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    L = np.array([0.35, 0.5, 0.8]); L = L / np.linalg.norm(L)
    sh = np.clip(np.abs(n @ L), 0, 1) * 0.8 + 0.2
    order = np.argsort(tri[:, :, 2].mean(axis=1))
    im = Image.new("RGB", (size, size), (255, 255, 255)); d = ImageDraw.Draw(im)
    xy = (tri[:, :, :2] * np.array([1, -1]) * 0.46 + 0.5) * size
    for i in order:
        c = int(sh[i] * 225); d.polygon([tuple(p) for p in xy[i]], fill=(c, c, min(255, c + 12)))
    return im
if __name__ == "__main__":
    args = sys.argv[1:]; out = args[0]; items = args[1:]
    rows = []
    for it in items:
        path, up = it.split("@") if "@" in it else (it, "1"); m = load(path)
        rows.append([view(m, np.radians(a), np.radians(15), up=int(up)) for a in (0, 40, 90, 180)])
    W = 420; sheet = Image.new("RGB", (W * 4, W * len(rows)), (255, 255, 255))
    for r, row in enumerate(rows):
        for c, im in enumerate(row): sheet.paste(im, (c * W, r * W))
    sheet.save(out); print("saved", out, sheet.size)
