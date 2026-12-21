#!/usr/bin/env bash
# One-shot env for the TripoSG / TRELLIS.2 survey on a RunPod pod.
# Base image: runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04 (needs nvcc).
# Every line here is a fix for a failure hit on 2026-12-20; see README.md.
set -x
export PATH="$HOME/.local/bin:$PATH"
apt-get update -qq && apt-get install -y -qq python3.10-dev libjpeg-dev libgl1 libglib2.0-0   # Python.h for the CUDA extensions
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh)
cd /workspace

# ---- TripoSG (+ scribble) ----
[ -d TripoSG ] || git clone --depth 1 https://github.com/VAST-AI-Research/TripoSG.git
uv venv --seed --python 3.10 /workspace/venv-sg
( . /workspace/venv-sg/bin/activate
  # torch 2.6: current diffusers/transformers call torch.accelerator, absent in 2.4
  pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  pip install -q wheel setuptools ninja scipy fast-simplification
  pip install diso --no-build-isolation            # builds against the installed torch
  grep -v -E '^diso' TripoSG/requirements.txt > /tmp/sg_req.txt && pip install -q -r /tmp/sg_req.txt
  python -c "import torch, diso, diffusers, pymeshlab; print('SG ok', torch.__version__)" )

# ---- TRELLIS.2 ----
[ -d TRELLIS.2 ] || git clone -b main https://github.com/microsoft/TRELLIS.2.git --recursive
uv venv --seed --python 3.10 /workspace/venv-t2
( . /workspace/venv-t2/bin/activate
  pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  pip install -q imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers pandas lpips zstandard kornia timm pillow wheel setuptools huggingface_hub accelerate safetensors scipy fast-simplification
  pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
  pip install flash-attn==2.7.3 --no-build-isolation
  mkdir -p /tmp/extensions
  git clone https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh --recursive && pip install /tmp/extensions/CuMesh --no-build-isolation
  git clone https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM --recursive && pip install /tmp/extensions/FlexGEMM --no-build-isolation
  # o_voxel/postprocess.py imports nvdiffrast at module load, so the package will not
  # import without it. nvdiffrast is under NVIDIA's research-only licence: fine for this
  # measurement, NOT shippable -- a production image needs that import made lazy.
  git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast && pip install /tmp/extensions/nvdiffrast --no-build-isolation
  cp -r TRELLIS.2/o-voxel /tmp/extensions/o-voxel && pip install /tmp/extensions/o-voxel --no-build-isolation
  python -c "import torch, cumesh, flex_gemm, o_voxel, flash_attn; print('T2 ok', torch.__version__)" )
# TRELLIS.2 then needs HF_TOKEN for an account that has accepted the DINOv3 licence:
#   https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
# Its pipeline.json also names briaai/RMBG-2.0 (gated, CC BY-NC); the bench scripts
# substitute ZhengPeng7/BiRefNet (MIT) instead of requesting access to it.
echo SETUP_DONE
