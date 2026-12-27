import sys, json, time
T0 = time.time()
sys.path.insert(0, '/workspace/in')
import tc_sweep as S
import torch, numpy as np
from PIL import Image
from omegaconf import OmegaConf
from utils.utils import instantiate_from_config
from inference import load_model_checkpoint
print('IMPORT_S', round(time.time() - T0, 1), flush=True)
K = '/workspace/in/keys/'
a, b = Image.open(K + 'horse_2.png'), Image.open(K + 'horse_4.png')
def build(skip_clip, half):
    t = time.time()
    config = OmegaConf.load('configs/inference_512_v1.0.yaml'); mc = config.pop('model')
    mc['params']['unet_config']['params']['use_checkpoint'] = False
    if skip_clip:
        mc['params']['cond_stage_config']['params']['version'] = None
        mc['params']['img_cond_stage_config']['params']['version'] = None
    m = instantiate_from_config(mc); t1 = time.time()
    m = load_model_checkpoint(m, 'checkpoints/tooncrafter_512_interp_v1/model.ckpt'); t2 = time.time()
    if half: m.half()
    m = m.cuda(); m.perframe_ae = True; m.eval(); torch.cuda.synchronize(); t3 = time.time()
    m._acc = {'decode': 0.0}
    f, perf = S.gen(m, a, b, 'a line drawing of a horse trotting', steps=8)
    print('LOADTEST', json.dumps(dict(skip_clip=skip_clip, half=half, build_s=round(t1 - t, 1), ckpt_s=round(t2 - t1, 1), cuda_s=round(t3 - t2, 1), ready_s=round(t3 - t, 1), first_job_s=perf['total_s'], peak=perf['peak_alloc_gb'])), flush=True)
    del m; import gc; gc.collect(); torch.cuda.empty_cache()
    return f
f0 = build(False, False)
f1 = build(True, False)
print('SAME_OUTPUT', bool((f0 == f1).all()), float(np.abs(f0.astype(int) - f1.astype(int)).mean()), flush=True)
f2 = build(True, True)
print('HALF_DIFF', float(np.abs(f0.astype(int) - f2.astype(int)).mean()), flush=True)
print('LOAD_DONE', flush=True)
