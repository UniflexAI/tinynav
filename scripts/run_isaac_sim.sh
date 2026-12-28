#!/bin/bash
# Isaac Sim + TinyNav navigation loop for Unitree Go2
#
# Runs TinyNav's perception/planning stack while Isaac Sim provides
# stereo images and IMU over the ROS 2 bridge. Works natively on Windows
# with Isaac Sim + ROS 2 bridge, or on Ubuntu 24.04 with ROS 2 Jazzy.
#
# Prerequisites:
#   - Isaac Sim installed (Windows or Ubuntu)
#   - ROS 2 Jazzy installed
#   - ROS 2 bridge enabled in Isaac Sim (forwarding stereo images, IMU, cmd_vel)
#   - TinyNav Python dependencies installed (uv sync --extra unitree)
#
# Usage:
#   bash scripts/run_isaac_sim.sh [map_path]

set -e

map_path="${1:-PATH/TO/MAP}"

# Isaac Sim bridges these topics to TinyNav:
#   /camera/camera/infra1/image_rect_raw  (stereo left)
#   /camera/camera/infra2/image_rect_raw  (stereo right)
#   /camera/camera/accel/sample           (IMU)
#   /cmd_vel                              (velocity commands to robot)
#
# TinyNav publishes back:
#   /cmd_vel                              (echo for closed-loop verification)

echo "Starting TinyNav + Isaac Sim navigation loop for Unitree Go2"
echo "Map path: $map_path"
echo ""

tmux new-session \; \
  split-window -h \; \
  split-window -v \; \
  select-pane -t 0 \; split-window -v \; \
  select-pane -t 3 \; split-window -v \; \
  select-pane -t 0 \; send-keys 'echo "=== Isaac Sim control node ===" && uv run python tinynav/platforms/isaac_sim_control.py --robot-type go2 --image-width 848 --image-height 480 --camera-fps 30 --imu-fps 200 --stereo-baseline 0.051 --camera-mount-height 0.25' C-m \; \
  select-pane -t 1 \; send-keys "echo '=== Perception node ===' && uv run python tinynav/core/perception_node.py" C-m \; \
  select-pane -t 2 \; send-keys "echo '=== Planning node ===' && uv run python tinynav/core/planning_node.py" C-m \; \
  select-pane -t 3 \; send-keys "echo '=== Map node ===' && uv run python tinynav/core/map_node.py --tinynav_map_path $map_path" C-m \; \
  select-pane -t 4 \; send-keys 'echo "=== RViz ===" && rviz2 -d /tinynav/docs/vis.rviz' C-m \;

echo ""
echo "Isaac Sim navigation loop started. In Isaac Sim, enable the ROS 2 bridge"
echo "and map these topics to the Go2's stereo cameras and IMU:"
echo "  /camera/camera/infra1/image_rect_raw"
echo "  /camera/camera/infra2/image_rect_raw"
echo "  /camera/camera/accel/sample"
echo "  /cmd_vel"
