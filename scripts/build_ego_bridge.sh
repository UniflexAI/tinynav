#!/usr/bin/env bash
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output="${1:-$repo/build/ego_bridge}"
mkdir -p "$(dirname "$output")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

commit=7f5be6d4cee34871e85aa1f15285cfaf17b23877
git init -q "$work/upstream"
git -C "$work/upstream" fetch -q --depth 1 https://github.com/JackJu-HIT/Ego-Planner-2D-ROS2.git "$commit"
git -C "$work/upstream" checkout -q --detach FETCH_HEAD
test "$(git -C "$work/upstream" rev-parse HEAD)" = "$commit"
git -C "$work/upstream" apply --unidiff-zero "$repo/tinynav/cpp/ego/upstream.patch"

planner="$work/upstream/src/EgoPlanner-ROS2/planner"
"${CXX:-g++}" -std=c++17 -O2 \
  -I"${EIGEN_INCLUDE_DIR:-/usr/include/eigen3}" \
  -I"$planner/include" \
  -I"$planner/plan_manage/include" \
  -I"$planner/plan_manage/include/plan_manage" \
  -I"$planner/GridMap2D/include" \
  -I"$planner/GridMap2D/include/plan_env" \
  -I"$planner/path_searching/include" \
  -I"$planner/bspline_opt/include" \
  "$repo/tinynav/cpp/ego/bridge.cpp" \
  "$planner/plan_manage/src/planner_interface.cpp" \
  "$planner/GridMap2D/src/grid_map.cpp" \
  "$planner/path_searching/src/dyn_a_star.cpp" \
  "$planner/bspline_opt/src/uniform_bspline.cpp" \
  "$planner/bspline_opt/src/bspline_optimizer.cpp" \
  "$planner/bspline_opt/src/gradient_descent_optimizer.cpp" \
  -o "$work/ego_bridge"
install -m 755 "$work/ego_bridge" "$output"
