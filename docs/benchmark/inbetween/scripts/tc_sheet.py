import sys, os
from PIL import Image, ImageDraw
# usage: tc_sheet.py out.jpg scale id1[=label] id2 ...
out, scale, ids = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
cols = [0, 2, 4, 6, 9, 11, 13, 15]
w, h = int(512 * scale), int(320 * scale); LW = 110
sh = Image.new('RGB', (LW + w * len(cols), h * len(ids)), 'white'); d = ImageDraw.Draw(sh)
for r, spec in enumerate(ids):
    rid, _, lab = spec.partition('=')
    p = f'/workspace/out/full/{rid}.jpg'
    d.text((4, r * h + 4), lab or rid, fill='black')
    if not os.path.exists(p): d.text((4, r * h + 20), 'MISSING', fill='red'); continue
    im = Image.open(p)
    for c, i in enumerate(cols):
        f = im.crop(((i % 8) * 512, (i // 8) * 320, (i % 8) * 512 + 512, (i // 8) * 320 + 320)).resize((w, h), Image.LANCZOS)
        sh.paste(f, (LW + c * w, r * h))
    d.line([(0, r * h), (sh.width, r * h)], fill=(200, 200, 200))
sh.save(out, quality=85)
print('SHEET', out, sh.size)
