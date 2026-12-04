#!/usr/bin/env bash
set -eo pipefail

runtime="${TINYNAV_JETPACK51_MAPPER_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/tinynav/jetpack51-mapper}"
source /opt/ros/foxy/setup.bash
if [[ -f "$runtime/tinynav-msgs/local_setup.bash" ]]; then
    source "$runtime/tinynav-msgs/local_setup.bash"
fi
export PYTHONPATH="$runtime/source:$runtime/ros-python:$runtime/gtsam-native/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$runtime/gtsam-native/gtsam${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TINYNAV_MODEL_DIR="$runtime/models"
export TINYNAV_TRT_CUDA_GRAPH=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "${ROBOT_TYPE:-}" == r1 && -f "$runtime/r1-reverse.env" ]]; then
    source "$runtime/r1-reverse.env"
fi

module=$1
shift
cd "$runtime/source"
exec "$runtime/venv/bin/python" -u -m "$module" "$@"
