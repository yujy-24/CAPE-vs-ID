#!/bin/bash
# Upload V-JEPA Policy assets to Tsinghua cloud share dir (log entry 24.8).
# Layout at share root (flat, subdir creation not allowed by this deployment):
#   vjepa2_1_vitl_dist_vitG_384.pt / .sha256 / rlds.tar
set -u
TOKEN=fe99fb6fd8664eaa9c40
API="https://cloud.tsinghua.edu.cn/api/v2.1/share-links/$TOKEN/upload/?path=%2F"
BASE=/mnt/e/world_model/vjepa_policy
PHASE=${1:-all}

fresh_link() { curl -s "$API" | grep -oE 'https://[^"]+'; }

up() {  # up <local_file>  — uploads to share root, 3 attempts
  local f="$1" link code i
  for i in 1 2 3; do
    link=$(fresh_link)
    code=$(curl -s -o /tmp/up_resp.$$ -w "%{http_code}" --connect-timeout 30 \
             -X POST "$link" -F "file=@$f" -F "parent_dir=/")
    if [ "$code" = "200" ]; then
      echo "$(date -u +%FT%TZ) OK  $(basename "$f")"
      return 0
    fi
    echo "$(date -u +%FT%TZ) retry$i http=$code resp=$(head -c 120 /tmp/up_resp.$$) f=$f"
    sleep 10
  done
  echo "$(date -u +%FT%TZ) FAIL $f"
  return 1
}

case "$PHASE" in
  sha)    up "$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt.sha256" || exit 1 ;;
  encoder) up "$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt" || exit 1 ;;
  tar)    up "$BASE/rlds.tar" || exit 1 ;;
  all)
    up "$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt.sha256" || exit 1
    up "$BASE/weights/vjepa2_1_vitl_dist_vitG_384.pt" || exit 1
    up "$BASE/rlds.tar" || exit 1 ;;
  *) echo "usage: upload_to_tsinghua.sh sha|encoder|tar|all" >&2; exit 64 ;;
esac
echo "UPLOAD_${PHASE}_DONE"
