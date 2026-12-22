"""Score candidate meshes as reangle depth proxies, with the repo's own metric and bake."""
import sys, json, os
from pathlib import Path
import numpy as np, trimesh
from PIL import Image
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import onnxruntime as ort
import trellis_reangle_probe as probe
from hvym_img_tools.core.imageio import DEFAULT_SIZE, decode_image, isnet_matte
from hvym_img_tools.core.meshops import decimate
from hvym_img_tools.tools.reangle.uvbake import detect_front_view, front_planar_uv, bake_glb
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
jobs = json.loads(Path(sys.argv[3]).read_text())
isnet = ort.InferenceSession(str(probe.ensure_isnet(out / "isnet_dis.onnx")), providers=["CPUExecutionProvider"])
rows = []
for subject, image_path, meshes in jobs:
    matte = isnet_matte(decode_image(Path(image_path).read_bytes(), "RGB"), isnet, size=2048)
    matte.image.save(out / f"{subject}_matte.png")
    art_small = matte.image.resize((DEFAULT_SIZE, DEFAULT_SIZE), Image.LANCZOS); alpha = np.asarray(art_small)[:, :, 3]
    box = np.argwhere(alpha > 12); hgt = np.ptp(box[:, 0]) + 1; wid = np.ptp(box[:, 1]) + 1
    strips = []
    for label, glb in meshes:
        m = probe.load_mesh(glb); faces_in = len(m.faces)
        m = decimate(trimesh.Trimesh(np.asarray(m.vertices, float), np.asarray(m.faces), process=False), 20000)
        V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
        view = detect_front_view(V, alpha, F)
        uv = front_planar_uv(V, view)
        tag = f"{subject}_{label}"
        (out / f"{tag}.glb").write_bytes(bake_glb(V, F, uv, matte.image))
        uv_px = probe.uv_to_pixels(uv, DEFAULT_SIZE)
        mask = probe.coverage_mask(uv_px, F, DEFAULT_SIZE)
        probe.overlay(alpha, mask).save(out / f"{tag}_overlay.png")
        ext = V.max(0) - V.min(0)
        strip = probe.orbit_strip(V, F, uv_px, np.asarray(art_small), (view.h_axis, view.v_axis, view.d_axis), view.sign, [-20, -10, 0, 10, 20], DEFAULT_SIZE)
        strip.save(out / f"{tag}_orbit.png"); strips.append((label, strip))
        row = dict(subject=subject, mesh=label, faces_in=faces_in, faces=len(F), iou=round(view.silhouette_iou, 4), delivered_iou=round(probe.iou(mask, alpha > 12), 4),
                   front=(view.h_axis, view.v_axis, view.d_axis, view.sign), width_over_height=round(float(ext[view.h_axis] / ext[view.v_axis]), 3),
                   depth_over_height=round(float(ext[view.d_axis] / ext[view.v_axis]), 3), art_width_over_height=round(float(wid / hgt), 3))
        rows.append(row); print(json.dumps(row), flush=True)
    from PIL import ImageDraw
    W = strips[0][1].width; sheet = Image.new("RGB", (W, (DEFAULT_SIZE + 26) * len(strips)), (255, 255, 255)); d = ImageDraw.Draw(sheet)
    for i, (label, s) in enumerate(strips):
        y = i * (DEFAULT_SIZE + 26); d.text((8, y + 6), f"{label}   (-20 / -10 / 0 / +10 / +20 deg)", fill=(0, 0, 0)); sheet.paste(s, (0, y + 26))
    sheet.save(out / f"{subject}_orbits.png")
(out / "summary.json").write_text(json.dumps(rows, indent=1))
