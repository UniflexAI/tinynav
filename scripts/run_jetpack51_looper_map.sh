#!/usr/bin/env bash
set -eo pipefail

runtime="${TINYNAV_JETPACK51_MAPPER_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/tinynav/jetpack51-mapper}"
source /opt/ros/foxy/setup.bash
unset FASTRTPS_DEFAULT_PROFILES_FILE CYCLONEDDS_URI
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=118 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export PYTHONPATH="$runtime/source:$runtime/ros-python:$runtime/gtsam-native/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$runtime/gtsam-native/gtsam${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TINYNAV_MODEL_DIR="$runtime/models"
export TINYNAV_TRT_CUDA_GRAPH=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

exec "$runtime/venv/bin/python" -u -m tinynav.core.build_map_node --looper --no_verbose_timer "$@"
