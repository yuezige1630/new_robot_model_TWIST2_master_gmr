#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONDA_ENV="${CONDA_ENV:-gmr}"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/${ROS_DISTRO}/setup.bash}"
ROS_WS_SETUP="${ROS_WS_SETUP:-}"
REDIS_IP="${REDIS_IP:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"
REDIS_DB="${REDIS_DB:-0}"
RATE="${RATE:-100}"
COMMAND_TOPIC="${COMMAND_TOPIC:-/command}"
DESCRIPTION_TOPIC="${DESCRIPTION_TOPIC:-/command_description}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"

# Activate conda once so downstream shell/process environment is consistent.
if [[ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]] && command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  set +u
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
  set -u
fi

if [[ -f "${ROS_SETUP}" ]]; then
  # shellcheck disable=SC1090
  set +u
  source "${ROS_SETUP}"
  set -u
else
  echo "[RedisROS2] ROS setup file not found: ${ROS_SETUP}"
  echo "[RedisROS2] Set ROS_SETUP=/path/to/setup.bash if your ROS2 install is elsewhere."
  exit 1
fi

if [[ -n "${ROS_WS_SETUP}" ]]; then
  if [[ -f "${ROS_WS_SETUP}" ]]; then
    # shellcheck disable=SC1090
    set +u
    source "${ROS_WS_SETUP}"
    set -u
  else
    echo "[RedisROS2] ROS workspace setup file not found: ${ROS_WS_SETUP}"
    exit 1
  fi
fi

ensure_python_modules() {
  # Jazzy's rclpy is tied to system Python (3.12 on Ubuntu 24.04).
  if ! "${PYTHON_BIN}" -c "import rclpy" >/dev/null 2>&1; then
    echo "[RedisROS2] rclpy is unavailable in ${PYTHON_BIN}."
    echo "[RedisROS2] For ROS2 Jazzy, use system Python: PYTHON_BIN=/usr/bin/python3"
    exit 1
  fi

  # Drop incompatible full conda site-packages from PYTHONPATH (py3.10 vs py3.12).
  CONDA_SITE_PACKAGES="$(python -c "import site; print(site.getsitepackages()[0])" 2>/dev/null || true)"
  if [[ -n "${CONDA_SITE_PACKAGES}" && -n "${PYTHONPATH:-}" ]]; then
    CLEAN_PYTHONPATH=""
    IFS=':' read -r -a _pp_parts <<< "${PYTHONPATH}"
    for _p in "${_pp_parts[@]}"; do
      if [[ "${_p}" == "${CONDA_SITE_PACKAGES}" ]]; then
        continue
      fi
      if [[ -z "${CLEAN_PYTHONPATH}" ]]; then
        CLEAN_PYTHONPATH="${_p}"
      else
        CLEAN_PYTHONPATH="${CLEAN_PYTHONPATH}:${_p}"
      fi
    done
    export PYTHONPATH="${CLEAN_PYTHONPATH}"
  fi

  # redis-py may live in conda gmr (python3.10). It is pure Python, so vendor only
  # the redis package path into a tiny shim dir to avoid importing py3.10 binary wheels.
  if ! "${PYTHON_BIN}" -c "import redis" >/dev/null 2>&1; then
    CONDA_REDIS_DIR="$(python -c "import importlib.util as u; s=u.find_spec('redis'); print(s.submodule_search_locations[0] if s and s.submodule_search_locations else '')" 2>/dev/null || true)"
    if [[ -n "${CONDA_REDIS_DIR}" && -d "${CONDA_REDIS_DIR}" ]]; then
      REDIS_VENDOR_DIR="${SCRIPT_DIR}/.py_vendor_redis"
      mkdir -p "${REDIS_VENDOR_DIR}"
      ln -sfn "${CONDA_REDIS_DIR}" "${REDIS_VENDOR_DIR}/redis"
      export PYTHONPATH="${REDIS_VENDOR_DIR}:${PYTHONPATH:-}"
    fi
  fi

  if ! "${PYTHON_BIN}" -c "import redis" >/dev/null 2>&1; then
    echo "[RedisROS2] redis-py is unavailable for ${PYTHON_BIN}."
    echo "[RedisROS2] Install one of the following:"
    echo "  sudo apt install python3-redis"
    echo "  ${PYTHON_BIN} -m pip install redis"
    exit 1
  fi
}

ensure_python_modules

echo "[RedisROS2] Conda env: ${CONDA_DEFAULT_ENV:-<none>} (target: ${CONDA_ENV})"
echo "[RedisROS2] ROS distro: ${ROS_DISTRO}"
echo "[RedisROS2] Redis: ${REDIS_IP}:${REDIS_PORT}/${REDIS_DB}"
echo "[RedisROS2] Publishing: ${COMMAND_TOPIC}"
echo "[RedisROS2] Description: ${DESCRIPTION_TOPIC}"
echo "[RedisROS2] Python: ${PYTHON_BIN}"
echo "[RedisROS2] PYTHONPATH: ${PYTHONPATH:-<empty>}"

"${PYTHON_BIN}" scripts/redis_gensong_to_ros2_command.py \
  --redis_ip "${REDIS_IP}" \
  --redis_port "${REDIS_PORT}" \
  --redis_db "${REDIS_DB}" \
  --rate "${RATE}" \
  --command_topic "${COMMAND_TOPIC}" \
  --description_topic "${DESCRIPTION_TOPIC}" \
  "$@"
