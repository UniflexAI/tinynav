#!/usr/bin/env bash
set -euo pipefail
: "${VIEW_BIND:?Set VIEW_BIND to the private address of this Nano}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
runtime="${VIEW_RUNTIME:-$HOME/v81power}"
if docker ps --format '{{.Names}}' | grep -Eq '^uniflex-v(77|81)$';then
  echo "A native stack is already running. Do not launch a second stack." >&2
  exit 1
fi
test -r "$runtime/project.so"
test -r "$runtime/go2-v80.plan"
cd ~/workspaces/tn-jet-lab
f=$(ls gdbm/usr/lib/python3.10/lib-dynload/_gdbm*.so)
mkdir -p ~/.local/share/tinynav-native/live

docker run \
  -v "$repo/scripts/go2_view:/view:ro" \
  -v "$repo/app/frontend/web/go2:/web:ro" \
  -v "$runtime:/unified:ro" -e VIEW_BIND="$VIEW_BIND" \
  -v "$HOME/.local/share/tinynav-native/live:/live" -d --network host --ipc host --runtime nvidia -e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES=all --init \
  --name uniflex-v81 --log-opt max-size=5m --entrypoint bash \
  -v "$PWD/inputs/sdk/lib:/jet:ro" \
  -v /usr/lib/python3.10/dist-packages/tensorrt:/python/tensorrt:ro \
  -v "$PWD/$f:/usr/lib/python3.10/lib-dynload/${f##*/}:ro" \
  -v "$PWD/runs/gomap/map:/reference:ro" \
  -v "$PWD/../tinynav-native:/tinynav:ro" \
  -v "$PWD/models107:/tinynav/tinynav/models:ro" \
  -v "$PWD/cache107-H:/cache" -w /tinynav uniflexai/tinynav:latest -ec '
mkdir -p /tmp/db
cp -a /reference /map
source /opt/ros/$ROS_DISTRO/setup.bash
source /3rdparty/message_filters_ws/install/local_setup.bash
export PYTHONPATH=/python:/tinynav:$PYTHONPATH LD_LIBRARY_PATH=/jet:$LD_LIBRARY_PATH
export NUMBA_CACHE_DIR=/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RMW_FASTRTPS_PUBLICATION_MODE=ASYNCHRONOUS PYTHONUNBUFFERED=1
python3 /live/imu.py &
python3 /live/status.py &
PYTHONPATH=/view:$PYTHONPATH python3 -c "import rclpy,logging;from tinynav.core import perception_node as p;import early;early.install(p);logging.basicConfig(level=logging.INFO);init=rclpy.init;rclpy.init=lambda args=None:init(args=[\"--ros-args\",\"-r\",\"/camera/camera/imu:=/go2_v77_dryrun/imu\"]);p.main()" &
python3 -m tinynav.core.planning_node &
python3 -m tinynav.platforms.cmd_vel_control --ros-args -r /cmd_vel:=/go2_v77_dryrun/cmd_vel &
bash /live/map-limited.sh &
nice -n 6 python3 -Bu /view/observer.py >/tmp/go2.log 2>&1 &
wait'
