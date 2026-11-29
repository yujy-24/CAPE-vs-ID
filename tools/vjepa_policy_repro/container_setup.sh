#!/bin/bash
# [SHELVED 2026-11-30: 4090 container unavailable; pipeline moved fully local.
#  Kept for the day a big-GPU box returns — asset layout unchanged.]
# V-JEPA Policy container-side master script (log entry 二十四). Phase-gated:
#   bash container_setup.sh env     - conda env + repo clone + pip install
#   bash container_setup.sh cache   - T5-XXL cache build on CPU (needs assets pushed)
#   bash container_setup.sh smoke   - MAX_STEPS=20 pipeline check (1 GPU)
#   bash container_setup.sh train   - full From Scratch run (21360 steps, 1 GPU)
# Assets layout on /root/shared-nvme/vjepa_policy/:
#   weights/vjepa2_1_vitl_dist_vitG_384.pt   weights/t5-v1_1-xxl/
#   data/libero_lerobot/<suite>_no_noops_1.0.0_lerobot x4   cache/libero_t5/
set -e
BASE=/root/shared-nvme/vjepa_policy
REPO=$BASE/VJEPA-Policy
PY=/root/.conda/envs/vjepa-policy/bin/python
PHASE=${1:-env}

case "$PHASE" in
env)
  set -x
  mkdir -p $BASE/weights $BASE/data $BASE/cache $BASE/runs
  [ -d $REPO ] || git clone --branch release https://github.com/breez3young/VJEPA-Policy.git $REPO
  /root/.conda/bin/conda create -y -n vjepa-policy python=3.10
  $PY -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
  $PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
  cd $REPO && $PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
  $PY -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))'
  $PY -c 'from vjepa_policy.encoders import encoder_names; print(encoder_names())'
  ;;
cache)
  set -x
  cd $REPO
  PYTHONPATH=$REPO:$REPO/src $PY - << 'EOF'
from vjepa_policy.text_embeddings import encode_prompts
from vjepa_policy.datasets import DEFAULT_PROMPT, read_instructions
from pathlib import Path
import os
prompts = set()
root = Path('/root/shared-nvme/vjepa_policy/data/libero_lerobot')
for d in sorted(root.iterdir()):
    for ins in read_instructions(str(d), 'task').values():
        prompts.add(DEFAULT_PROMPT.format(task=ins))
print(f'{len(prompts)} unique prompts')
encode_prompts(sorted(prompts), '/root/shared-nvme/vjepa_policy/cache/libero_t5',
               'google/t5-v1_1-xxl', 128, device='cpu')
EOF
  ;;
smoke|train)
  set -x
  cd $REPO
  if [ "$PHASE" = smoke ]; then
    export MAX_STEPS=20 OUTDIR=$BASE/runs/smoke_$(date -u +%Y%m%dT%H%M%SZ)
    export NUM_GPUS=1 BATCH_SIZE=16 GRAD_ACCUM=8
  else
    export MAX_STEPS=21360 OUTDIR=$BASE/runs/libero_fresh_gbs128_seed7_$(date -u +%Y%m%dT%H%M%SZ)
    export NUM_GPUS=1 BATCH_SIZE=8 GRAD_ACCUM=16
  fi
  export LIBERO_DATA_ROOT=$BASE/data/libero_lerobot
  export VJEPA2_ENCODER_CHECKPOINT=$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt
  export TEXT_EMBEDDING_CACHE=$BASE/cache/libero_t5
  export SAVE_EVERY=4000 MAIN_PROCESS_PORT=29501
  nohup bash scripts/train_vjepa_policy_fresh_packed48.sh > $OUTDIR.launch.log 2>&1 &
  echo "launched pid $! -> $OUTDIR.launch.log ; tail -f $OUTDIR/train.log"
  ;;
*)
  echo "unknown phase: $PHASE"; exit 64 ;;
esac
