import os, sys, numpy as np, trimesh
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import load, view
src, glb, out, label = sys.argv[1:5]
up = int(sys.argv[5]) if len(sys.argv) > 5 else 1   # 2 for Z-up meshes (TRELLIS)
S = 420
m = load(glb)
views = [view(m, np.radians(a), np.radians(15), up=up) for a in (0, 40, 90, 180)]
im = Image.open(src).convert("RGB"); im.thumbnail((S - 20, S - 20))
sheet = Image.new("RGB", (S * 5, S + 34), (255, 255, 255))
sheet.paste(im, ((S - im.width) // 2, 34 + (S - im.height) // 2))
for i, v in enumerate(views): sheet.paste(v, (S * (i + 1), 34))
d = ImageDraw.Draw(sheet)
d.text((8, 8), "input drawing", fill=(0, 0, 0)); d.text((S + 8, 8), label + "  (20,000 faces; views at 0 / 40 / 90 / 180 deg)", fill=(0, 0, 0))
sheet.save(out); print("saved", out)
