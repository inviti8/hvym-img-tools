import sys, json
sys.path.insert(0, '/workspace/in')
import tc_sweep as S
import torch
from PIL import Image
from lvdm.models.samplers.ddim import DDIMSampler
model, info = S.load()
K = '/workspace/in/keys/'
a, b = Image.open(K + 'horse_2.png'), Image.open(K + 'horse_4.png')
orig = DDIMSampler.p_sample_ddim
log = []
def patched(self, x, c, t, index, *args, **kw):
    r = orig(self, x, c, t, index, *args, **kw)
    xp, x0 = r[0], r[1]
    log.append((int(index), int(t[0]), bool(torch.isnan(xp).any()), round(float(xp.float().abs().max()), 2), bool(torch.isnan(x0).any()), round(float(x0.float().abs().max()), 2)))
    return r
DDIMSampler.p_sample_ddim = patched
uo = model.apply_model
ulog = []
def um(*a_, **k):
    r = uo(*a_, **k); ulog.append((bool(torch.isnan(r).any()), str(r.dtype), round(float(r.float().abs().max()), 1))); return r
model.apply_model = um
def go(tag, **kw):
    log.clear(); ulog.clear()
    fr, perf = S.gen(model, a, b, 'a line drawing of a horse trotting', **kw)
    first = next((l for l in log if l[2] or l[4]), None)
    print('DBG', tag, 'mean', round(float(fr.mean()), 1), 'first_nan', first, 'unet_nan_calls', sum(1 for u in ulog if u[0]), 'of', len(ulog), 'unet_absmax', max(u[2] for u in ulog), flush=True)
    if first: print('  around', [l for l in log if abs(l[0] - first[0]) <= 2], ulog[:4], flush=True)
for n in (20, 25, 24, 21, 10, 15, 18, 22, 28, 35, 45, 50): go(f'steps{n}', steps=n)
go('steps20_seed7', steps=20, seed=7)
go('steps20_eta0', steps=20, eta=0.0)
go('steps20_cfg5', steps=20, cfg=5.0)
print('DBG_DONE', flush=True)
