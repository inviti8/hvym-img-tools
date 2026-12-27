import os, sys, json, time, argparse, glob
REPO = '/workspace/ToonCrafter'
sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/scripts/evaluation')
os.chdir(REPO)
import torch, numpy as np
from PIL import Image
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from inference import load_model_checkpoint, image_guided_synthesis
from utils.utils import instantiate_from_config

OUT = '/workspace/out'; os.makedirs(OUT + '/full', exist_ok=True)
GB = 2 ** 30

def load(half=False, perframe=True):
    t = time.time()
    config = OmegaConf.load('configs/inference_512_v1.0.yaml')
    mc = config.pop('model', OmegaConf.create())
    mc['params']['unet_config']['params']['use_checkpoint'] = False
    model = instantiate_from_config(mc)
    t1 = time.time()
    model = load_model_checkpoint(model, 'checkpoints/tooncrafter_512_interp_v1/model.ckpt')
    t2 = time.time()
    model = model.cuda(); model.perframe_ae = perframe; model.eval()
    if half: model.half()
    torch.cuda.synchronize()
    info = dict(build_s=round(t1 - t, 1), ckpt_s=round(t2 - t1, 1), cuda_s=round(time.time() - t2, 1),
                resident_gb=round(torch.cuda.memory_allocated() / GB, 2), half=half, perframe=perframe,
                params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 1))
    acc = {'decode': 0.0}
    orig = model.decode_first_stage
    def timed(*a, **k):
        torch.cuda.synchronize(); t0 = time.time(); r = orig(*a, **k); torch.cuda.synchronize(); acc['decode'] += time.time() - t0; return r
    model.decode_first_stage = timed
    model._acc = acc
    return model, info

def rgb(img):
    img = img.convert('RGB')
    if img.size != (512, 320): img = img.resize((512, 320), Image.LANCZOS)
    return img

def to_t(img):
    arr = np.asarray(rgb(img), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)

def gen(model, a, b, prompt, steps=50, fs=10, cfg=7.5, seed=123, eta=1.0, rescale=0.7):
    seed_everything(seed)
    ta, tb = to_t(a), to_t(b)
    vid = torch.cat([ta[:, None].repeat(1, 8, 1, 1), tb[:, None].repeat(1, 8, 1, 1)], dim=1)[None].cuda()
    vid = vid.to(next(model.parameters()).dtype)
    model._acc['decode'] = 0.0
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.no_grad(), torch.cuda.amp.autocast():
        out = image_guided_synthesis(model, [prompt], vid, [1, 4, 16, 40, 64], n_samples=1, ddim_steps=steps, ddim_eta=eta,
                                     unconditional_guidance_scale=cfg, cfg_img=None, fs=fs, text_input=True,
                                     multiple_cond_cfg=False, loop=False, interp=True,
                                     timestep_spacing='uniform_trailing', guidance_rescale=rescale)
    torch.cuda.synchronize(); dt = time.time() - t
    v = out[0, 0].float().clamp(-1, 1)
    frames = ((v + 1) / 2 * 255).permute(1, 2, 3, 0).cpu().numpy().round().astype(np.uint8)
    return frames, dict(total_s=round(dt, 2), decode_s=round(model._acc['decode'], 2),
                        peak_alloc_gb=round(torch.cuda.max_memory_allocated() / GB, 2),
                        peak_reserved_gb=round(torch.cuda.max_memory_reserved() / GB, 2))

def gray(x):
    if not isinstance(x, Image.Image): x = Image.fromarray(x)
    return np.asarray(rgb(x).convert('L').resize((128, 80), Image.BILINEAR), np.float32) / 255

def metrics(frames, a, b, truth):
    g = [gray(f) for f in frames]; ga, gb = gray(a), gray(b)
    d = [float(np.abs(g[i + 1] - g[i]).mean()) for i in range(15)]
    ink = [float((x < 0.5).mean()) for x in g]
    m = dict(end_a=round(float(np.abs(g[0] - ga).mean()), 4), end_b=round(float(np.abs(g[15] - gb).mean()), 4),
             step_mean=round(float(np.mean(d)), 4), step_max=round(float(np.max(d)), 4),
             jump=round(float(np.max(d) / (np.median(d) + 1e-6)), 2),
             ab_dist=round(float(np.abs(ga - gb).mean()), 4),
             ink_ends=round((ink[0] + ink[15]) / 2, 4), ink_max=round(max(ink), 4), ink_min=round(min(ink), 4))
    if truth is not None:
        gt = gray(truth)
        e = [float(np.abs(x - gt).mean()) for x in g[1:15]]
        m.update(truth_best=round(min(e), 4), truth_idx=int(np.argmin(e)) + 1, truth_mid=round((e[6] + e[7]) / 2, 4),
                 truth_a=round(float(np.abs(ga - gt).mean()), 4), truth_b=round(float(np.abs(gb - gt).mean()), 4),
                 truth_fade=round(float(np.abs((ga + gb) / 2 - gt).mean()), 4))
    return m

def save(frames, rid):
    sheet = Image.new('RGB', (512 * 8, 320 * 2), 'white')
    for i, f in enumerate(frames): sheet.paste(Image.fromarray(f), ((i % 8) * 512, (i // 8) * 320))
    sheet.save(f'{OUT}/full/{rid}.jpg', quality=90)

def pairs():
    K = '/workspace/in/keys/'
    P = [dict(name='horse', a=K + 'horse_2.png', b=K + 'horse_4.png', truth=K + 'horse_3.png', prompt='a line drawing of a horse trotting', kind='line'),
         dict(name='cow', a=K + 'cow_1.png', b=K + 'cow_3.png', truth=K + 'cow_2.png', prompt='a line drawing of a cow walking', kind='line'),
         dict(name='legs', a=K + 'legs_1.png', b=K + 'legs_3.png', truth=K + 'legs_2.png', prompt='a line drawing of legs walking', kind='line')]
    d = REPO + '/prompts/512_interp'
    fl = sorted(sum([glob.glob(f'{d}/*.{e}') for e in ('png', 'jpg', 'jpeg')], []))
    pr = [l.strip() for l in open(glob.glob(d + '/*.txt')[0]) if l.strip()]
    for i in range(min(2, len(pr))):
        P.append(dict(name=f'anime{i + 1}', a=fl[2 * i], b=fl[2 * i + 1], truth=None, prompt=pr[i], kind='colour'))
    for x in sorted(glob.glob('/workspace/in/extra/*_a.png')):
        n = os.path.basename(x)[:-6]
        pf = x[:-6] + '.txt'
        P.append(dict(name=n, a=x, b=x[:-6] + '_b.png', truth=None, prompt=open(pf).read().strip() if os.path.exists(pf) else 'an animation', kind='colour'))
    return P

def run(model, p, rid, stage, **kw):
    a, b = Image.open(p['a']), Image.open(p['b'])
    truth = Image.open(p['truth']) if p.get('truth') else None
    prompt = kw.pop('prompt', p['prompt'])
    try:
        frames, perf = gen(model, a, b, prompt, **kw)
    except Exception as e:
        rec = dict(id=rid, stage=stage, pair=p['name'], error=repr(e)[:300], **kw)
        torch.cuda.empty_cache()
    else:
        save(frames, rid)
        rec = dict(id=rid, stage=stage, pair=p['name'], kind=p['kind'], prompt=prompt, **kw, **perf, **metrics(frames, a, b, truth))
    print('RUN', json.dumps(rec), flush=True)
    with open(OUT + '/results.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
    return rec

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='base')
    ap.add_argument('--w', type=int, default=25)
    args = ap.parse_args()
    stages = args.stages.split(','); W = args.w
    P = pairs(); L = [p for p in P if p['kind'] == 'line']; C = [p for p in P if p['kind'] == 'colour']
    print('PAIRS', json.dumps([(p['name'], Image.open(p['a']).size, p['prompt']) for p in P]), flush=True)
    model = None
    if any(s != 'half' for s in stages):
        model, info = load(); print('LOAD', json.dumps(info), flush=True)
        open(OUT + '/load.jsonl', 'a').write(json.dumps(info) + '\n')
        gen(model, Image.open(L[0]['a']), Image.open(L[0]['b']), 'warm up', steps=2)
    for s in stages:
        if s == 'base':
            for p in P: run(model, p, f'base_{p["name"]}', s)
            run(model, L[0], 'base_horse_repeat', s)
        elif s == 'steps':
            for n in (8, 12, 16, 20, 25, 30, 40):
                for p in L: run(model, p, f'steps{n}_{p["name"]}', s, steps=n)
            for n in (12, 20, 30):
                for p in C: run(model, p, f'steps{n}_{p["name"]}', s, steps=n)
        elif s == 'stepsfix':
            for n in (15, 20, 25, 35):
                for p in L: run(model, p, f'steps{n}_{p["name"]}', s, steps=n)
            for n in (20, 25):
                for p in C: run(model, p, f'steps{n}_{p["name"]}', s, steps=n)
        elif s == 'fs':
            for v in (3, 5, 20, 30):
                for p in L + C[:1]: run(model, p, f'fs{v}_{p["name"]}', s, steps=W, fs=v)
        elif s == 'cfg':
            for v in (1.0, 3.0, 5.0, 10.0):
                for p in L + C[:1]: run(model, p, f'cfg{v}_{p["name"]}', s, steps=W, cfg=v)
        elif s == 'seeds':
            for v in (1, 2, 3, 4):
                for p in P: run(model, p, f'seed{v}_{p["name"]}', s, steps=W, seed=v)
        elif s == 'prompt':
            for tag, txt in (('neutral', 'an animation'), ('empty', '')):
                for p in P: run(model, p, f'prompt-{tag}_{p["name"]}', s, steps=W, prompt=txt)
        elif s == 'eta':
            for p in L: run(model, p, f'eta0_{p["name"]}', s, steps=W, eta=0.0)
            for p in L: run(model, p, f'rescale0_{p["name"]}', s, steps=W, rescale=0.0)
        elif s == 'w':
            for p in P: run(model, p, f'w{W}_{p["name"]}', s, steps=W)
        elif s == 'batchae':
            model.perframe_ae = False
            run(model, L[0], 'batchae_horse', s)
            model.perframe_ae = True
        elif s == 'half':
            if model is not None:
                del model; import gc; gc.collect(); torch.cuda.empty_cache()
            model, info = load(half=True); print('LOAD', json.dumps(info), flush=True)
            open(OUT + '/load.jsonl', 'a').write(json.dumps(info) + '\n')
            for p in L[:2] + C[:1]:
                run(model, p, f'half_{p["name"]}', s)
                run(model, p, f'half-w{W}_{p["name"]}', s, steps=W)
    print('STAGES_DONE', args.stages, flush=True)
