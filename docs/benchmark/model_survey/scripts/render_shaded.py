
import sys, numpy as np, trimesh
from PIL import Image, ImageDraw
out = sys.argv[1]; S = int(sys.argv[2]); crop = [float(x) for x in sys.argv[3].split(",")]; yaw = float(sys.argv[4]); items = sys.argv[5:]
tiles = []
for it in items:
    label, path = it.split("=", 1)
    m = trimesh.load(path, process=False)
    if not isinstance(m, trimesh.Trimesh): m = trimesh.util.concatenate(list(m.geometry.values()))
    V = np.asarray(m.vertices, float); V = V - (V.min(0) + V.max(0)) / 2; V = V / np.abs(V).max(); V = V[:, [0, 2, 1]] * np.array([1, 1, -1])
    t = np.radians(yaw); R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]); v = V @ R.T
    cx, cy, half = crop; xy = np.column_stack([(v[:, 0] - cx) / half, -(v[:, 1] - cy) / half]) * 0.5 * S + 0.5 * S; z = v[:, 2]
    F = np.asarray(m.faces); tri = v[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    sh = 40 + 200 * np.clip(np.abs(n @ np.array([0.35, 0.45, 0.82])), 0, 1)
    P = xy[F]; lo = np.floor(P.min(1)).astype(int); hi = np.ceil(P.max(1)).astype(int)
    vis = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < S) & (lo[:, 1] < S)
    img = np.full((S, S), 255.0, np.float32); zb = np.full((S, S), -1e9, np.float32)
    for i in np.nonzero(vis)[0]:
        p = P[i]; x0, y0 = max(lo[i, 0], 0), max(lo[i, 1], 0); x1, y1 = min(hi[i, 0], S - 1), min(hi[i, 1], S - 1)
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-12: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        a = ((p[1, 1] - p[2, 1]) * (gx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (gy - p[2, 1])) / d
        b = ((p[2, 1] - p[0, 1]) * (gx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (gy - p[2, 1])) / d
        c = 1 - a - b; zz = a * z[F[i, 0]] + b * z[F[i, 1]] + c * z[F[i, 2]]
        sub = zb[y0:y1 + 1, x0:x1 + 1]; win = (a >= 0) & (b >= 0) & (c >= 0) & (zz > sub)
        if win.any(): sub[win] = zz[win]; img[y0:y1 + 1, x0:x1 + 1][win] = sh[i]
    im = Image.fromarray(img.astype(np.uint8)).convert("RGB"); ImageDraw.Draw(im).text((8, 8), f"{label}  ({len(F):,} faces)", fill=(200, 0, 0)); tiles.append(im)
sheet = Image.new("RGB", (S * len(tiles), S), (255, 255, 255))
for i, tl in enumerate(tiles): sheet.paste(tl, (S * i, 0))
sheet.save(out); print("saved", out)
