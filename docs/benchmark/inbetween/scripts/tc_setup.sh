#!/usr/bin/env bash
cd /workspace
[ -d ToonCrafter ] || git clone --depth 1 https://github.com/Doubiiu/ToonCrafter.git
pip install -q "numpy<2" omegaconf einops pytorch_lightning==1.9.3 open_clip_torch==2.22.0 kornia timm transformers==4.25.1 opencv-python-headless decord av tqdm 2>&1 | tail -5
pip install -q xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -3 || echo XFORMERS_FAIL
python -c "import torch,xformers,numpy;print('VERS',torch.__version__, xformers.__version__, numpy.__version__, torch.cuda.is_available())"
mkdir -p ToonCrafter/checkpoints/tooncrafter_512_interp_v1
T0=$(date +%s)
[ -s ToonCrafter/checkpoints/tooncrafter_512_interp_v1/model.ckpt ] || wget -q -O ToonCrafter/checkpoints/tooncrafter_512_interp_v1/model.ckpt https://huggingface.co/Doubiiu/ToonCrafter/resolve/main/model.ckpt
echo "CKPT_SECONDS $(( $(date +%s) - T0 ))"
ls -la ToonCrafter/checkpoints/tooncrafter_512_interp_v1/ ToonCrafter/prompts/512_interp | head -40
echo SETUP_DONE
