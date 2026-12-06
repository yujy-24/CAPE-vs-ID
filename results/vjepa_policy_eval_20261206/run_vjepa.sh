#!/usr/bin/env bash
set -uo pipefail

BASE=/root/shared-nvme/vjepa_policy
REPO="$BASE/VJEPA-Policy"
PY="$BASE/.venv/bin/python"
MODE="${1:?使用 smoke 或 full}"

case "$MODE" in
  smoke) MAX_STEPS=20 ;;
  full)  MAX_STEPS=21360 ;;
  *) echo "模式只能是 smoke 或 full" >&2; exit 2 ;;
esac

export PYTHON="$PY"
export LIBERO_DATA_ROOT="$BASE/data/libero_lerobot"
export VJEPA2_ENCODER_CHECKPOINT="$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt"
export TEXT_EMBEDDING_CACHE="$BASE/cache/libero_t5"
export DATASET_STATS="$BASE/cache/libero_quantile_stats.json"
export CUDA_VISIBLE_DEVICES=0
export NUM_GPUS=1 BATCH_SIZE=8 GRAD_ACCUM=16 GLOBAL_BATCH_SIZE=128
export ACTIVATION_CHECKPOINTING_BLOCKS=24 SAVE_EVERY=4000
export NUM_WORKERS=8 PREFETCH_FACTOR=2
export SEED=7 MAX_STEPS
export WANDB_MODE=offline

export OUTDIR="$BASE/runs/${MODE}_seed7_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUTDIR"
export WANDB_DIR="$OUTDIR"
printf '%s\n' "$OUTDIR" > "$BASE/runs/latest_${MODE}.txt"

{
  printf 'mode=%s\nstarted_at=%s\n' "$MODE" "$(date -Is)"
  printf 'code_commit=%s\n' "$(git -C "$REPO" rev-parse HEAD)"
  printf 'gpu=1 batch=8 accumulate=16 global_batch=128 steps=%s seed=7\n' "$MAX_STEPS"
} > "$OUTDIR/status.txt"
"$PY" -m pip freeze > "$OUTDIR/pip-freeze.txt"
nvidia-smi > "$OUTDIR/gpu_start.txt"
df -h "$BASE" > "$OUTDIR/storage_start.txt"

cd "$REPO" || exit 1
bash scripts/train_vjepa_policy_fresh_packed48.sh --video-backend pyav \
  2>&1 | tee "$OUTDIR/launcher.log"
rc=${PIPESTATUS[0]}

printf 'exit_code=%s finished_at=%s\n' "$rc" "$(date -Is)" >> "$OUTDIR/status.txt"
exit "$rc"
