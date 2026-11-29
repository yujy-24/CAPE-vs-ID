#!/bin/bash
# Build WSL conda env for V-JEPA-Policy (log entry 二十四). Logs to /mnt/e.
set -ex
B=/home/yjy/miniconda3/bin
$B/conda create -y -n vjepa-policy python=3.10 || true
PY=/home/yjy/miniconda3/envs/vjepa-policy/bin/python
PIP="$PY -m pip"
$PIP install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
# torch cu126 (4070 sm_89) first, then the repo.
$PIP install -i https://pypi.tuna.tsinghua.edu.cn/simple torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126 || \
$PIP install torch torchvision --index-url https://download.pytorch.org/whl/cu126
cd /mnt/e/world_model/vjepa_policy/VJEPA-Policy || exit 9
$PIP install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
$PY -c 'import torch; print("torch", torch.__version__, "cuda_ok", torch.cuda.is_available())'
$PY -c 'from vjepa_policy.encoders import encoder_names; print("\n".join(encoder_names()))'
echo "SETUP_DONE"
