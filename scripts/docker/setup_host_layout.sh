#!/usr/bin/env bash

set -euo pipefail

# Source this file to persist the environment variables in your current shell:
#   source scripts/docker/setup_host_layout.sh
#
# Running it as a normal script is also safe: it will create the directories
# and print the resolved paths, but the exports will not persist in the caller.

export OPENPI_ROOT="${OPENPI_ROOT:-/raid/hdliu/openpi}"
export OPENPI_DOCKER_HOME="${OPENPI_DOCKER_HOME:-/raid/hdliu/openpi_docker}"
export OPENPI_OCC_ROOT="${OPENPI_OCC_ROOT:-/raid/hdliu/occ_grasp_fall/occ_grasp_models}"

export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$OPENPI_DOCKER_HOME/openpi_assets}"
export OPENPI_ROOT_CACHE="${OPENPI_ROOT_CACHE:-$OPENPI_DOCKER_HOME/root_cache}"
export OPENPI_LEROBOT_HOME="${OPENPI_LEROBOT_HOME:-$OPENPI_DOCKER_HOME/lerobot_home}"
export OPENPI_RLBENCH_EXPORT="${OPENPI_RLBENCH_EXPORT:-$OPENPI_DOCKER_HOME/rlbench_export}"
export OPENPI_RUNTIME_DATA="${OPENPI_RUNTIME_DATA:-$OPENPI_DOCKER_HOME/runtime_data}"
export OPENPI_OCC_EVAL_LOGDIR="${OPENPI_OCC_EVAL_LOGDIR:-$OPENPI_DOCKER_HOME/occ_eval_logs}"

export OPENPI_RLBENCH_TRAIN_ROOT="${OPENPI_RLBENCH_TRAIN_ROOT:-/raid/hdliu_raid/datasets/rlbench_base}"
export OPENPI_RLBENCH_EVAL_ROOT="${OPENPI_RLBENCH_EVAL_ROOT:-/raid/hdliu_raid/datasets/rlbench_data}"
export OPENPI_RLBENCH_CLOSEDLOOP_ROOT="${OPENPI_RLBENCH_CLOSEDLOOP_ROOT:-$OPENPI_DOCKER_HOME/rlbench_closedloop_test}"

required_paths=(
  "$OPENPI_ROOT"
  "$OPENPI_OCC_ROOT"
  "$OPENPI_RLBENCH_TRAIN_ROOT"
  "$OPENPI_RLBENCH_EVAL_ROOT"
)

for path in "${required_paths[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

mkdir -p \
  "$OPENPI_DATA_HOME" \
  "$OPENPI_ROOT_CACHE" \
  "$OPENPI_LEROBOT_HOME" \
  "$OPENPI_RLBENCH_EXPORT" \
  "$OPENPI_RUNTIME_DATA" \
  "$OPENPI_OCC_EVAL_LOGDIR" \
  "$OPENPI_RLBENCH_CLOSEDLOOP_ROOT"

cat <<EOF
Configured host-side layout:
  OPENPI_ROOT=$OPENPI_ROOT
  OPENPI_DOCKER_HOME=$OPENPI_DOCKER_HOME
  OPENPI_OCC_ROOT=$OPENPI_OCC_ROOT
  OPENPI_DATA_HOME=$OPENPI_DATA_HOME
  OPENPI_ROOT_CACHE=$OPENPI_ROOT_CACHE
  OPENPI_LEROBOT_HOME=$OPENPI_LEROBOT_HOME
  OPENPI_RLBENCH_EXPORT=$OPENPI_RLBENCH_EXPORT
  OPENPI_RUNTIME_DATA=$OPENPI_RUNTIME_DATA
  OPENPI_OCC_EVAL_LOGDIR=$OPENPI_OCC_EVAL_LOGDIR
  OPENPI_RLBENCH_TRAIN_ROOT=$OPENPI_RLBENCH_TRAIN_ROOT
  OPENPI_RLBENCH_EVAL_ROOT=$OPENPI_RLBENCH_EVAL_ROOT
  OPENPI_RLBENCH_CLOSEDLOOP_ROOT=$OPENPI_RLBENCH_CLOSEDLOOP_ROOT
EOF

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Note: this script was executed, not sourced. Run 'source scripts/docker/setup_host_layout.sh' if you also want the exports in your current shell."
fi
