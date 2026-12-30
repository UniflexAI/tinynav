#!/bin/bash
set -euo pipefail

ROBOT_TYPE="${ROBOT_TYPE:-go2}"
ISAAC_SIM_PYTHON="${ISAAC_SIM_PYTHON:-/isaac-sim/python.sh}"
ISAAC_CONTROLLER="${ISAAC_CONTROLLER:-kinematic}"
EXTRA_SCENE_ARGS="${EXTRA_SCENE_ARGS:-}"

mkdir -p logs

if [ ! -x "$ISAAC_SIM_PYTHON" ]; then
  echo "ISAAC_SIM_PYTHON not executable at: $ISAAC_SIM_PYTHON"
  echo "Set ISAAC_SIM_PYTHON=/path/to/isaac-sim/python.sh before running."
  exit 1
fi

tmux new-session \; \
  split-window -h \; \
  split-window -v \; \
  select-pane -t 0 \; split-window -v \; \
  select-pane -t 2 \; split-window -v \; \
  select-pane -t 0 \; send-keys "ROBOT_TYPE=$ROBOT_TYPE $ISAAC_SIM_PYTHON tool/simulator/isaac_sim_unitree_scene.py --robot-type $ROBOT_TYPE --controller $ISAAC_CONTROLLER $EXTRA_SCENE_ARGS 2>&1 | tee logs/isaac_sim_unitree.log" C-m \; \
  select-pane -t 1 \; send-keys "ROBOT_TYPE=$ROBOT_TYPE uv run python tinynav/core/perception_node.py" C-m \; \
  select-pane -t 2 \; send-keys "ROBOT_TYPE=$ROBOT_TYPE uv run python tinynav/core/planning_node.py" C-m \; \
  select-pane -t 3 \; send-keys "ROBOT_TYPE=$ROBOT_TYPE uv run python tinynav/platforms/isaac_sim_unitree_control.py --robot-type $ROBOT_TYPE" C-m \; \
  select-pane -t 4 \; send-keys "rviz2 -d /tinynav/docs/vis.rviz" C-m
