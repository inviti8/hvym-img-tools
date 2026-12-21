import sys, json
from pathlib import Path
import numpy as np, trimesh
from PIL import Image
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import trellis_reangle_probe as probe
from hvym_img_tools.core.imageio import DEFAULT_SIZE
from hvym_img_tools.core.meshops import decimate
from hvym_img_tools.tools.reangle.uvbake import detect_front_view, front_planar_uv
out = Path(sys.argv[2]); jobs = json.loads(Path(sys.argv[3]).read_text())
for subject, _img, meshes in jobs:
    art_small = Image.open(out / f"{subject}_matte.png").resize((DEFAULT_SIZE, DEFAULT_SIZE), Image.LANCZOS); alpha = np.asarray(art_small)[:, :, 3]
    strips = []
    for label, glb in meshes:
        m = probe.load_mesh(glb); m = decimate(trimesh.Trimesh(np.asarray(m.vertices, float), np.asarray(m.faces), process=False), 20000)
        V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
        base = detect_front_view(V, alpha, F); up = base.v_axis; a, b = [i for i in range(3) if i != up]
        best = (base.silhouette_iou, 0, V, base)
        for deg in range(-90, 91, 5):
            if deg == 0: continue
            t = np.radians(deg); R = V.copy(); c = V[:, [a, b]].mean(0)
            x, y = V[:, a] - c[0], V[:, b] - c[1]
            R[:, a] = x * np.cos(t) - y * np.sin(t) + c[0]; R[:, b] = x * np.sin(t) + y * np.cos(t) + c[1]
            v = detect_front_view(R, alpha, F)
            if v.v_axis == up and v.silhouette_iou > best[0]: best = (v.silhouette_iou, deg, R, v)
        iou, deg, R, view = best
        print(json.dumps(dict(subject=subject, mesh=label, axis_aligned_iou=round(base.silhouette_iou, 4), best_yaw_deg=deg, best_iou=round(iou, 4))), flush=True)
        uv_px = probe.uv_to_pixels(front_planar_uv(R, view), DEFAULT_SIZE)
        strips.append((f"{label}, yaw {deg} deg, IoU {iou:.3f}", probe.orbit_strip(R, F, uv_px, np.asarray(art_small), (view.h_axis, view.v_axis, view.d_axis), view.sign, [-20, -10, 0, 10, 20], DEFAULT_SIZE)))
    from PIL import ImageDraw
    W = strips[0][1].width; sheet = Image.new("RGB", (W, (DEFAULT_SIZE + 26) * len(strips)), (255, 255, 255)); d = ImageDraw.Draw(sheet)
    for i, (label, s) in enumerate(strips):
        y = i * (DEFAULT_SIZE + 26); d.text((8, y + 6), label + "   (-20 / -10 / 0 / +10 / +20 deg)", fill=(0, 0, 0)); sheet.paste(s, (0, y + 26))
    sheet.save(out / f"{subject}_orbits_yaw.png")
