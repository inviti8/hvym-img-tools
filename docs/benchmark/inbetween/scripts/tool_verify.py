import os, sys, time, json, base64, io
os.environ.update(HVYM_TOONCRAFTER_DIR='/workspace/ToonCrafter', HVYM_MODELS_DIR='/workspace/models', HVYM_CACHE_DIR='/workspace/cache', HVYM_WORKSPACE_DIR='/workspace/work', HF_HUB_OFFLINE='1')
sys.path.insert(0, '/workspace/repo')
import torch, numpy as np
from PIL import Image
GB = 2 ** 30
from hvym_img_tools import serverless
t = time.time(); ctx = serverless.init()
print('INIT', json.dumps(dict(init_s=round(time.time() - t, 1), resident_gb=round(torch.cuda.memory_allocated() / GB, 2), loaded=ctx.models.loaded(), load_times={k: round(v, 1) for k, v in ctx.models.load_times().items()})), flush=True)
O = '/workspace/out/verify'; os.makedirs(O, exist_ok=True)
b64 = lambda p: base64.b64encode(open(p, 'rb').read()).decode()
K, E = '/workspace/in/keys/', '/workspace/in/extra/'
def job(tag, a, b, **kw):
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    out = serverless.handler({'input': {'tool': 'inbetween', 'image_a': b64(a), 'image_b': b64(b), **kw}})
    dt = time.time() - t
    if 'error' in out: print('JOB', tag, 'ERROR', out['error'][:400], flush=True); return None
    data = base64.b64decode(out['data']); open(f'{O}/{tag}.png', 'wb').write(data)
    im = Image.open(io.BytesIO(data))
    print('JOB', tag, json.dumps(dict(s=round(dt, 2), cached=out['cached'], size=im.size, mode=im.mode, bytes=len(data), mean=round(float(np.asarray(im).mean()), 1), peak_gb=round(torch.cuda.max_memory_allocated() / GB, 2), reserved_gb=round(torch.cuda.max_memory_reserved() / GB, 2), version=out['tool_version'])), flush=True)
    return data
job('horse_3', K + 'horse_2.png', K + 'horse_4.png', frames='3', seed='1', prompt='a line drawing of a horse trotting')
job('horse_3_again', K + 'horse_2.png', K + 'horse_4.png', frames='3', seed='1', prompt='a line drawing of a horse trotting')
job('horse_14', K + 'horse_2.png', K + 'horse_4.png', frames='14', seed='1', prompt='a line drawing of a horse trotting')
job('legs_default', K + 'legs_1.png', K + 'legs_3.png')
job('alice_5', E + 'alice_a.png', E + 'alice_b.png', frames='5', seed='2')
job('alicetop_7', E + 'alicetop_a.png', E + 'alicetop_b.png', frames='7', seed='2')
for n in (20, 25, 15, 35): pass
e = serverless.handler({'input': {'tool': 'inbetween', 'image_a': b64(K + 'horse_2.png'), 'image_b': b64('/workspace/in/big.png')}})
print('BADSIZE', str(e)[:200], flush=True)
# port check: the tool's sampling against the upstream script's function, same model, same seed
sys.path.insert(0, '/workspace/in')
import tc_sweep as S
tc = ctx.models.get('tooncrafter'); m = tc.model; m._acc = {'decode': 0.0}
a, b = Image.open(K + 'horse_2.png'), Image.open(K + 'horse_4.png')
up, _ = S.gen(m, a, b, 'a line drawing of a horse trotting', steps=25, seed=1)
mine = tc.generate(a, b, prompt='a line drawing of a horse trotting', seed=1, steps=25, stride=10, guidance=7.5, eta=1.0, rescale=0.7)
d = np.abs(up.astype(int) - mine.astype(int))
print('PORT', json.dumps(dict(mean_abs=round(float(d.mean()), 4), max_abs=int(d.max()), frac_gt8=round(float((d > 8).mean()), 5), shape=list(mine.shape))), flush=True)
strip = np.asarray(Image.open(f'{O}/horse_14.png'))
print('STRIP_MATCH', bool((strip.reshape(320, 14, 512, 3).transpose(1, 0, 2, 3) == mine[1:15]).all()), flush=True)
print('VERIFY_DONE', flush=True)
