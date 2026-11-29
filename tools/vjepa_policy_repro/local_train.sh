#!/bin/bash
# Local (RTX 4070 12GB / WSL 15GB RAM) launcher for V-JEPA-Policy training.
# Zero-diff to official code: every knob below is an env override the official
# launcher already supports (configs/recipes/libero.env uses ${VAR:-default}).
#   bash local_train.sh smoke  - 20 steps, GBS=2x B1 xA2, prints VRAM peak + s/step
#   bash local_train.sh full   - local reproduction tier; set LOCAL_GBS/LOCAL_STEPS
#                               (defaults GBS=32 -> BATCH 2 x ACCUM 16, steps TBD by bench)
# Asset roots on /mnt/e (E:) so nothing lives in volatile /tmp.
set -euo pipefail
BASE=/mnt/e/world_model/vjepa_policy
REPO=$BASE/VJEPA-Policy
PHASE=${1:-smoke}

export LIBERO_DATA_ROOT=$BASE/data/libero_lerobot
export VJEPA2_ENCODER_CHECKPOINT=$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt
export TEXT_EMBEDDING_CACHE=$BASE/cache/libero_t5
# WSL RAM ceiling: fewer decode workers than the official 8.
export NUM_WORKERS=${NUM_WORKERS:-4}
export PREFETCH_FACTOR=${PREFETCH_FACTOR:-2}
export MAIN_PROCESS_PORT=${MAIN_PROCESS_PORT:-29507}

case "$PHASE" in
smoke)
  export NUM_GPUS=1 BATCH_SIZE=1 GRAD_ACCUM=2 GLOBAL_BATCH_SIZE=2
  export MAX_STEPS=20
  export OUTDIR=$BASE/runs/smoke_$(date -u +%Y%m%dT%H%M%SZ)
  ;;
full)
  export NUM_GPUS=1
  export BATCH_SIZE=${LOCAL_BATCH:-2} GRAD_ACCUM=${LOCAL_ACCUM:-16}
  export GLOBAL_BATCH_SIZE=${LOCAL_GBS:-32}
  export MAX_STEPS=${LOCAL_STEPS:-40000}
  # keep official lr (1e-4) unchanged: minimal-diff principle, recorded in log
  export ACTIVATION_CHECKPOINTING_BLOCKS=${LOCAL_CKPT_BLOCKS:-24}
  export OUTDIR=$BASE/runs/libero_local_gbs${LOCAL_GBS:-32}_step${LOCAL_STEPS:-40000}_seed7
  ;;
*)
  echo "usage: local_train.sh smoke|full" >&2; exit 64 ;;
esac

cd "$REPO"
mkdir -p "$OUTDIR"
echo "=== $PHASE: GBS=$GLOBAL_BATCH_SIZE (B$BATCH_SIZE x A$GRAD_ACCUM x $NUM_GPUS gpu), steps=$MAX_STEPS, out=$OUTDIR"
/usr/bin/time -v bash scripts/train_vjepa_policy_fresh_packed48.sh 2>&1 | tee "$OUTDIR/launch.log"
