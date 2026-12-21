#!/usr/bin/env bash
# TRELLIS.2 WITHOUT nvdiffrast: proves generation does not need it.
set -x
export PATH="$HOME/.local/bin:$PATH"
apt-get update -qq && apt-get install -y -qq python3.10-dev libjpeg-dev libgl1 libglib2.0-0
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh)
cd /workspace
[ -d TRELLIS.2 ] || git clone -b main https://github.com/microsoft/TRELLIS.2.git --recursive
uv venv --seed --python 3.10 /workspace/venv-t2
. /workspace/venv-t2/bin/activate
pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers pandas lpips zstandard kornia timm pillow wheel setuptools huggingface_hub accelerate safetensors scipy fast-simplification
pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
pip install flash-attn==2.7.3 --no-build-isolation
mkdir -p /tmp/extensions
git clone https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh --recursive && pip install /tmp/extensions/CuMesh --no-build-isolation
git clone https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM --recursive && pip install /tmp/extensions/FlexGEMM --no-build-isolation
cp -r TRELLIS.2/o-voxel /tmp/extensions/o-voxel
# the one line that drags nvdiffrast in: o_voxel/__init__ imports postprocess eagerly
sed -i '/^ *postprocess, *\r\?$/d' /tmp/extensions/o-voxel/o_voxel/__init__.py
cat /tmp/extensions/o-voxel/o_voxel/__init__.py
pip install /tmp/extensions/o-voxel --no-build-isolation
pip list 2>/dev/null | grep -i nvdiffrast || echo "NVDIFFRAST_ABSENT"
grep -n "import" /workspace/TRELLIS.2/trellis2/pipelines/__init__.py | head -20
python -c "import torch, cumesh, flex_gemm, o_voxel, flash_attn; print('T2 ok', torch.__version__)"
echo SETUP_DONE
