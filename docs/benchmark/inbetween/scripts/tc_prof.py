import sys, json, time
sys.path.insert(0, '/workspace/in')
import tc_sweep as S
import torch, inference
from PIL import Image
from einops import rearrange
GB = 2 ** 30
model, info = S.load(); print('LOAD', json.dumps(info), flush=True)
phases = {}
def track(name, fn):
    def w(*a, **k):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        r = fn(*a, **k)
        torch.cuda.synchronize()
        p = phases.setdefault(name, dict(calls=0, peak_gb=0.0, s=0.0))
        p['calls'] += 1; p['s'] = round(p['s'] + time.time() - t, 2)
        p['peak_gb'] = max(p['peak_gb'], round(torch.cuda.max_memory_allocated() / GB, 2))
        return r
    return w
model.first_stage_model.encode = track('vae_encode', model.first_stage_model.encode)
model.first_stage_model.decode = track('vae_decode', model.first_stage_model.decode)
model.apply_model = track('unet', model.apply_model)
model.embedder.forward = track('clip_image', model.embedder.forward)
model.get_learned_conditioning = track('clip_text', model.get_learned_conditioning)
K = '/workspace/in/keys/'
a, b = Image.open(K + 'horse_2.png'), Image.open(K + 'horse_4.png')
def go(tag, **kw):
    phases.clear()
    try:
        fr, perf = S.gen(model, a, b, 'a line drawing of a horse trotting', **kw)
        S.save(fr, 'prof_' + tag)
        print('PROF', tag, json.dumps(perf), json.dumps(phases), flush=True)
        return fr
    except Exception as e:
        print('PROF', tag, 'ERROR', repr(e)[:300], json.dumps(phases), flush=True); torch.cuda.empty_cache()
f0 = go('default', steps=20)
# variant: encode only the two distinct key frames instead of 16 copies
orig = inference.get_latent_z_with_hidden_states
def two_frame(model, videos):
    b_, c, t, h, w = videos.shape
    x = torch.stack([videos[:, :, 0], videos[:, :, -1]], dim=2)
    z2, hs = orig(model, x)
    z = torch.cat([z2[:, :, :1].repeat(1, 1, t // 2, 1, 1), z2[:, :, 1:].repeat(1, 1, t // 2, 1, 1)], dim=2)
    return z, hs
inference.get_latent_z_with_hidden_states = two_frame
f1 = go('encode2', steps=20)
if f0 is not None and f1 is not None:
    import numpy as np
    d = np.abs(f0.astype(int) - f1.astype(int)); print('DIFF encode2 vs default', float(d.mean()), int(d.max()), flush=True)
model.perframe_ae = False
go('encode2_batchdecode', steps=20)
model.perframe_ae = True
print('MEMSUM', torch.cuda.memory_summary(abbreviated=True)[:1500], flush=True)
print('PROF_DONE', flush=True)
