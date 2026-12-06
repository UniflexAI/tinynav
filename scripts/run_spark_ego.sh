#!/usr/bin/env bash
set -eo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:---nodes}"
if [[ ! -r /scene/spark-pilot-env.sh || ! -x /opt/venv/bin/python ]]; then
  echo "Run inside the Spark metacam-pilot-spark simulator container." >&2
  exit 1
fi
domain="${ROS_DOMAIN_ID:-}"
source /scene/spark-pilot-env.sh
export PYTHONPATH="$repo:$PYTHONPATH"
export TINYNAV_EGO_SPARK=1 TINYNAV_PLANNER=ego ROBOT_TYPE=go2
export TINYNAV_EGO_BINARY="${TINYNAV_EGO_BINARY:-$repo/build/ego_bridge}"
if [[ ! -x "$TINYNAV_EGO_BINARY" ]]; then
  bash "$repo/scripts/build_ego_bridge.sh" "$TINYNAV_EGO_BINARY"
fi

case "$mode" in
  --pilot-server)
    export ROS_DOMAIN_ID="${domain:-$ROS_DOMAIN_ID}"
    export TINYNAV_SPARK_FULL_NAV_SOURCE="$repo" TINYNAV_SPARK_FULL_NAV_MODE=ego
    cd /workspace
    exec /opt/venv/bin/python -m servers.nav /pilot/nav
    ;;
  --nodes)
    export ROS_DOMAIN_ID="${domain:-176}"
    cd /tmp
    /opt/venv/bin/python -m tinynav.core.planning_node &
    planner=$!
    /opt/venv/bin/python -m tinynav.platforms.cmd_vel_control &
    controller=$!
    trap 'kill "$planner" "$controller" 2>/dev/null || true; wait || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    wait -n "$planner" "$controller"
    ;;
  *)
    echo "Usage: $0 [--nodes|--pilot-server]" >&2
    exit 2
    ;;
esac
