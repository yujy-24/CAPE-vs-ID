#!/bin/bash
# Download google/t5-v1_1-xxl (fp32 bin 44.5GB) via hf-mirror (log entry 二十四).
set -x
/home/yjy/miniconda3/envs/lawam/bin/python - << 'PYEOF'
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="google/t5-v1_1-xxl",
    local_dir="/mnt/e/world_model/vjepa_policy/weights/t5-v1_1-xxl",
    allow_patterns=["pytorch_model.bin", "config.json", "spiece.model",
                    "special_tokens_map.json", "tokenizer_config.json"],
    max_workers=4,
)
print("DONE", p)
PYEOF
echo "T5_EXIT=$?"
