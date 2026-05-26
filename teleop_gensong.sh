#!/bin/bash
set -euo pipefail

script_dir=$(dirname "$(realpath "$0")")

cd "$script_dir"
python3 -m deploy_gensong.xrobot_to_gensong_stream \
  --redis_ip localhost \
  --target_fps 100 \
  --stale_timeout 0.2 \
  "$@"
