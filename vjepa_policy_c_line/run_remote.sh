#!/usr/bin/env bash
# Run from the rented 4x4090 container after cloning CAPE-vs-ID into BASE.
set -euo pipefail

BASE=${VJEPA_POLICY_BASE:-/root/shared-nvme/vjepa_policy}
RELEASE=$BASE/VJEPA-Policy
CLINE=$BASE/CAPE-vs-ID/vjepa_policy_c_line
PY=$BASE/.venv/bin/python
BASE_CKPT=$BASE/runs/full_4gpu_seed7_20261202T015921Z/checkpoint_step021360.pt
MODE=${1:?usage: run_remote.sh calibrate|smoke|train none|id|cape [lambda]}
ARM=${2:?specify none, id, or cape}
MICRO_BATCH=${C_BATCH_SIZE:-8}
ACCUM=${C_GRAD_ACCUM:-4}
if (( 4 * MICRO_BATCH * ACCUM != 128 )); then
  echo "Expected 4*C_BATCH_SIZE*C_GRAD_ACCUM=128" >&2; exit 2
fi

case "$ARM" in none|id|cape) ;; *) echo "unknown arm: $ARM" >&2; exit 2;; esac
case "$MODE" in
  calibrate)
    [[ "$ARM" != none ]] || { echo 'calibrate id or cape' >&2; exit 2; }
    STEPS=50; LAM=0; EXTRA_ARGS=(--lr 0)
    export AUX_CALIBRATE=1 AUX_CALIB_ACCUM=$ACCUM
    ;;
  smoke)
    STEPS=2; LAM=${3:-$( [[ "$ARM" == none ]] && echo 0 || echo 0.05 )}; EXTRA_ARGS=()
    ;;
  train)
    STEPS=6000; LAM=${3:?pass a calibrated lambda}; EXTRA_ARGS=()
    export AUX_LOG_EVERY=$(( ACCUM * 10 ))
    ;;
  *) echo "unknown mode: $MODE" >&2; exit 2;;
esac
if [[ "$ARM" == none && "$LAM" != 0 ]]; then
  echo 'control arm needs lambda=0' >&2; exit 2
fi

for path in "$RELEASE/scripts/train_vjepa_policy_fresh_packed48.sh" \
            "$CLINE/c_train_entry.py" "$PY" "$BASE_CKPT" \
            "$BASE/cache/libero_quantile_stats.json"; do
  [[ -s "$path" ]] || { echo "missing: $path" >&2; exit 2; }
done
[[ $(git -C "$RELEASE" rev-parse HEAD) == d0e75c44463f85942f3580813fbcfe904cc0cf15 ]] || {
  echo 'official VJEPA-Policy revision mismatch' >&2; exit 2;
}

export PYTHON=$PY
export TRAIN_SCRIPT=$CLINE/c_train_entry.py
export VJEPA_POLICY_RELEASE=$RELEASE
export AUX_ARM=$ARM AUX_LAM=$LAM AUX_INIT_CKPT=$BASE_CKPT
export LIBERO_DATA_ROOT=$BASE/data/libero_lerobot
export VJEPA2_ENCODER_CHECKPOINT=$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt
export TEXT_EMBEDDING_CACHE=$BASE/cache/libero_t5
export DATASET_STATS=$BASE/cache/libero_quantile_stats.json
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NUM_GPUS=4 BATCH_SIZE=$MICRO_BATCH GRAD_ACCUM=$ACCUM GLOBAL_BATCH_SIZE=128
export ACTIVATION_CHECKPOINTING_BLOCKS=24 NUM_WORKERS=8 PREFETCH_FACTOR=2
export SAVE_EVERY=0 SEED=7 MAX_STEPS=$STEPS
export WANDB_MODE=offline
export MAIN_PROCESS_PORT=$((29600 + RANDOM % 1000))
export OUTDIR=$BASE/runs/c_line_${MODE}_${ARM}_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUTDIR"
printf '%s\n' "$OUTDIR" > "$BASE/runs/latest_c_line_${MODE}_${ARM}.txt"
{
  printf 'started_at=%s\nmode=%s\narm=%s\nlambda=%s\nsteps=%s\nbatch_per_gpu=%s\ngrad_accum=%s\n' "$(date -Is)" "$MODE" "$ARM" "$LAM" "$STEPS" "$MICRO_BATCH" "$ACCUM"
  printf 'c_line_commit=%s\n' "$(git -C "$CLINE" rev-parse HEAD)"
  printf 'base_checkpoint=%s\n' "$BASE_CKPT"
} > "$OUTDIR/status.txt"
cd "$RELEASE"
set +e
bash scripts/train_vjepa_policy_fresh_packed48.sh --video-backend pyav "${EXTRA_ARGS[@]}" \
  > "$OUTDIR/launcher.log" 2>&1
rc=$?
if (( rc == 0 )) && [[ "$MODE" != train ]]; then
  CHECKPOINT=$OUTDIR/checkpoint_step$(printf '%06d' "$STEPS").pt
  "$PY" - "$CHECKPOINT" "$ARM" > "$OUTDIR/aux_head_check.txt" <<'PY'
import sys, torch
p = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)
keys = [k for k in p["predictor"] if k.startswith("aux_head.")]
expected = sys.argv[2] != "none"
assert (len(keys) > 0) == expected, (sys.argv[2], len(keys))
print("AUX_HEAD_CHECK_OK", "arm=", sys.argv[2], "step=", p["step"], "head_keys=", len(keys))
PY
  check_rc=$?
  if (( check_rc == 0 )); then
    # Scratch models are deliberately discarded; retain all logs and the
    # checkpoint-content audit without consuming scarce persistent storage.
    rm -- "$CHECKPOINT"
  else
    rc=$check_rc
  fi
fi
printf 'exit_code=%s\nfinished_at=%s\n' "$rc" "$(date -Is)" >> "$OUTDIR/status.txt"
exit "$rc"
