#!/bin/bash
# Download V-JEPA Policy training assets (log entry 二十四): RLDS datasets via hf-mirror.
set -x
cd /mnt/e/world_model/vjepa_policy || exit 9
/home/yjy/miniconda3/envs/lawam/bin/python - << 'PYEOF'
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="openvla/modified_libero_rlds",
    repo_type="dataset",
    local_dir="/mnt/e/world_model/vjepa_policy/data/rlds",
    allow_patterns=["libero_10_no_noops/**", "libero_goal_no_noops/**",
                    "libero_object_no_noops/**", "libero_spatial_no_noops/**", "README.md"],
    max_workers=8,
)
print("DONE", p)
PYEOF
echo "RLDS_EXIT=$?"
