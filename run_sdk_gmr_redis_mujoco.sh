#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONDA_ENV="${CONDA_ENV:-gmr}"
REDIS_IP="${REDIS_IP:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_DB="${REDIS_DB:-0}"
TARGET_FPS="${TARGET_FPS:-100}"
VIEWER_FPS="${VIEWER_FPS:-60}"
STALE_TIMEOUT="${STALE_TIMEOUT:-0.2}"
ROBOT="${ROBOT:-gensong_wheel}"
STREAM_SOURCE="${STREAM_SOURCE:-sdk}"
CSV_DIR="${CSV_DIR:-./logs/sdk_csv}"
CSV_FILE="${CSV_FILE:-}"
CSV_LOOP="${CSV_LOOP:-false}"

SDK_DEMO_DIR="${SCRIPT_DIR}/DataRead_Python_Linux_SDK/DataRead_Python_Demo"
SDK_2204_DIR="${SCRIPT_DIR}/DataRead_Python_Linux_SDK/SDK/Linux SDK/ubuntu_22_04_x64"
export LD_LIBRARY_PATH="${SDK_DEMO_DIR}:${SDK_2204_DIR}:${LD_LIBRARY_PATH:-}"

PUBLISHER_PID=""

if [[ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]] && command -v conda >/dev/null 2>&1; then
  # Activate once so long-running child processes receive signals cleanly.
  set +u
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
  set -u
fi

cleanup() {
  if [[ -n "${PUBLISHER_PID}" ]] && kill -0 "${PUBLISHER_PID}" 2>/dev/null; then
    echo
    echo "[Pipeline] Stopping GMR Redis publisher (${PUBLISHER_PID})..."
    kill "${PUBLISHER_PID}" 2>/dev/null || true
    wait "${PUBLISHER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

run_python() {
  python "$@"
}

redis_ping() {
  run_python - "$REDIS_IP" "$REDIS_PORT" "$REDIS_DB" <<'PY'
import sys
import redis

host, port, db = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
redis.Redis(host=host, port=port, db=db, socket_connect_timeout=0.3).ping()
PY
}

start_redis_if_needed() {
  if redis_ping >/dev/null 2>&1; then
    echo "[Pipeline] Redis is ready: ${REDIS_IP}:${REDIS_PORT}/${REDIS_DB}"
    return
  fi

  if [[ "${REDIS_IP}" != "localhost" && "${REDIS_IP}" != "127.0.0.1" ]]; then
    echo "[Pipeline] Redis ${REDIS_IP}:${REDIS_PORT}/${REDIS_DB} is not reachable."
    echo "[Pipeline] Remote Redis must be started on that machine first."
    exit 1
  fi

  if command -v redis-server >/dev/null 2>&1; then
    echo "[Pipeline] Redis is not running; starting local redis-server..."
    redis-server --daemonize yes --port "${REDIS_PORT}"
    sleep 0.5
  else
    echo "[Pipeline] redis-server was not found. Please install/start Redis first."
    exit 1
  fi

  redis_ping >/dev/null
  echo "[Pipeline] Redis is ready: ${REDIS_IP}:${REDIS_PORT}/${REDIS_DB}"
}

echo "[Pipeline] Repo: ${SCRIPT_DIR}"
echo "[Pipeline] Conda env: ${CONDA_ENV}"
echo "[Pipeline] Robot: ${ROBOT}"
echo "[Pipeline] Stream source: ${STREAM_SOURCE}"
if [[ "${STREAM_SOURCE}" == "csv" ]]; then
  if [[ -n "${CSV_FILE}" ]]; then
    echo "[Pipeline] CSV file: ${CSV_FILE}"
  else
    echo "[Pipeline] CSV dir: ${CSV_DIR} (newest *.csv)"
  fi
  echo "[Pipeline] CSV loop: ${CSV_LOOP}"
fi

start_redis_if_needed

echo "[Pipeline] Starting ${STREAM_SOURCE} -> GMR -> Redis publisher..."
PUBLISHER_ARGS=(
  -m deploy_gensong.xrobot_to_gensong_stream
  --redis_ip "${REDIS_IP}" \
  --redis_port "${REDIS_PORT}" \
  --redis_db "${REDIS_DB}" \
  --stream_source "${STREAM_SOURCE}" \
  --target_fps "${TARGET_FPS}" \
  --stale_timeout "${STALE_TIMEOUT}"
)

if [[ "${STREAM_SOURCE}" == "csv" ]]; then
  PUBLISHER_ARGS+=(--csv_dir "${CSV_DIR}")
  if [[ -n "${CSV_FILE}" ]]; then
    PUBLISHER_ARGS+=(--csv_file "${CSV_FILE}")
  fi
  if [[ "${CSV_LOOP}" == "1" || "${CSV_LOOP}" == "true" || "${CSV_LOOP}" == "TRUE" || "${CSV_LOOP}" == "yes" ]]; then
    PUBLISHER_ARGS+=(--csv_loop)
  fi
fi

run_python "${PUBLISHER_ARGS[@]}" "$@" &
PUBLISHER_PID="$!"

echo "[Pipeline] Publisher PID: ${PUBLISHER_PID}"
sleep 0.5
if ! kill -0 "${PUBLISHER_PID}" 2>/dev/null; then
  echo "[Pipeline] Publisher exited before Redis data became available."
  wait "${PUBLISHER_PID}" 2>/dev/null || true
  exit 1
fi

echo "[Pipeline] Waiting for traj_qpos_${ROBOT}..."
run_python - "$REDIS_IP" "$REDIS_PORT" "$REDIS_DB" "traj_qpos_${ROBOT}" <<'PY'
import sys
import time
import redis

host, port, db, key = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
r = redis.Redis(host=host, port=port, db=db)
deadline = time.time() + 15.0
while time.time() < deadline:
    if r.get(key) is not None:
        print(f"[Pipeline] Redis key is live: {key}")
        break
    time.sleep(0.1)
else:
    print(f"[Pipeline] Still waiting for {key}; opening viewer anyway.")
PY

echo "[Pipeline] Starting Redis -> MuJoCo viewer..."
run_python scripts/redis_gensong_mujoco_viewer.py \
  --robot "${ROBOT}" \
  --redis_ip "${REDIS_IP}" \
  --redis_port "${REDIS_PORT}" \
  --redis_db "${REDIS_DB}" \
  --fps "${VIEWER_FPS}" \
  --stale_timeout "${STALE_TIMEOUT}" \
  --camera_follow \
  --print_status
