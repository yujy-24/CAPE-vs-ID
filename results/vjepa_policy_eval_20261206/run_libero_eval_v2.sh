#!/usr/bin/env bash
set -uo pipefail

BASE=/root/shared-nvme/vjepa_policy
REPO="$BASE/VJEPA-Policy"
MODE="${1:?请指定 smoke 或 full}"

export RUN_DIR="$BASE/runs/full_4gpu_seed7_20261202T015921Z"
export CHECKPOINT="$RUN_DIR/checkpoint_step021360.pt"
export DATASET_STATS="$RUN_DIR/dataset_stats.json"
export VJEPA2_ENCODER_CHECKPOINT="$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt"
export TEXT_EMBEDDING_CACHE="$BASE/cache/libero_t5"

export POLICY_PYTHON="$BASE/.venv/bin/python"
export LIBERO_PYTHON="$BASE/.venv-libero/bin/python"
export LIBERO_CONFIG_PATH="$BASE/libero_config"
export PYTHONPATH="$BASE/LIBERO-source${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

export EVAL_SEED=7 REPLAN_STEPS=16 FRAME_STRIDE=4
export LIBERO_MUJOCO_GL=egl RECORD_VIDEO=0

case "$MODE" in
  smoke)
    export EVAL_SUITES=libero_spatial EVAL_GPUS=0
    export NUM_TRIALS_PER_TASK=1
    ;;
  probe)
    export EVAL_SUITES=libero_spatial,libero_object,libero_goal,libero_10
    export EVAL_GPUS=0,1,2,3
    export NUM_TRIALS_PER_TASK=1 MAX_TASKS=1 ALLOW_INCOMPLETE=1
    ;;
  full)
    export EVAL_SUITES=libero_spatial,libero_object,libero_goal,libero_10
    export EVAL_GPUS=0,1,2,3
    export NUM_TRIALS_PER_TASK=50
    ;;
  *) echo "模式只能是 smoke 或 full" >&2; exit 2 ;;
esac

export EVAL_DIR="$BASE/runs/libero_eval_${MODE}_$(date -u +%Y%m%dT%H%M%SZ)"
printf '%s\n' "$EVAL_DIR" > "$BASE/runs/latest_eval_${MODE}.txt"

cd "$REPO" || exit 1
bash examples/libero/evaluate_policy.sh "$RUN_DIR" "$CHECKPOINT" \
  > "$EVAL_DIR.launch.log" 2>&1
rc=$?

printf 'mode=%s\nexit_code=%s\nfinished_at=%s\n' \
  "$MODE" "$rc" "$(date -Is)" > "$EVAL_DIR/run_status.txt"
exit "$rc"
