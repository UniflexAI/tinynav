# NVIDIA Isaac Sim Integration for Unitree Robots

TinyNav supports running Unitree robots (`go2`, `go2w`, `b2`, `b2w`, `g1`) inside **NVIDIA Isaac Sim** (4.2 and 4.5+) with the exact same ROS 2 Jazzy topics consumed by `perception_node.py`, `planning_node.py`, `map_node.py`, and `cmd_vel_control.py`.

## Supported Unitree Platforms

All geometry, obstacle height bands, and velocity limits are shared directly with `tinynav/core/robot_specs.py` via `ROBOT_TYPE`:

| `ROBOT_TYPE` | Default Nucleus USD | Camera Mount `z` (m) | Velocity Bounds (`v`, `w`) | Controllers |
| --- | --- | ---: | --- | --- |
| `go2` | `/Isaac/Robots/Unitree/Go2/go2.usd` | 0.38 | `1.0 m/s`, `0.75 rad/s` | `kinematic`, `policy` |
| `go2w` | `/Isaac/Robots/Unitree/Go2/go2.usd` | 0.40 | `1.0 m/s`, `0.75 rad/s` | `kinematic` |
| `b2` | `/Isaac/Robots/Unitree/B2/b2.usd` | 0.56 | `1.0 m/s`, `0.75 rad/s` | `kinematic` |
| `b2w` | `/Isaac/Robots/Unitree/B2/b2.usd` | 0.58 | `1.0 m/s`, `0.75 rad/s` | `kinematic` |
| `g1` | `/Isaac/Robots/Unitree/G1/g1.usd` | 1.25 | `1.0 m/s`, `0.75 rad/s` | `kinematic` |

Use `--robot-usd` and `--world-usd` to override the default Nucleus USD paths with local assets.

## ROS 2 Topic Contract

No existing TinyNav topics are altered:

| Direction | Topic | Message Type | Notes |
| --- | --- | --- | --- |
| Sim -> TinyNav | `/camera/camera/infra1/image_rect_raw` | `sensor_msgs/Image` | 848x480 left stereo camera (30 Hz) |
| Sim -> TinyNav | `/camera/camera/infra2/image_rect_raw` | `sensor_msgs/Image` | 848x480 right stereo camera (30 Hz) |
| Sim -> TinyNav | `/camera/camera/infra1/camera_info` | `sensor_msgs/CameraInfo` | Rectified pinhole `K`, `P[3] = 0` |
| Sim -> TinyNav | `/camera/camera/infra2/camera_info` | `sensor_msgs/CameraInfo` | Rectified stereo `P[3] = -fx * 0.050` |
| Sim -> TinyNav | `/camera/camera/imu` | `sensor_msgs/Imu` | 200 Hz, `BEST_EFFORT`, optical camera frame |
| Sim -> TinyNav | `/robot_status` | `std_msgs/String` | `"standup"` or `"sitting"` (1 Hz) |
| Sim -> TinyNav | `/battery` | `std_msgs/Float32` | Latched (`TRANSIENT_LOCAL`) for quadrupeds |
| TinyNav -> Sim | `/cmd_vel` | `geometry_msgs/Twist` | Clamped to `ROBOT_CONFIG`, 0.5 s stale-cmd watchdog |
| TinyNav -> Sim | `/service/command` | `std_msgs/String` | `"play stand"` / `"play sit"` |

## Prerequisites

1. NVIDIA Isaac Sim 4.2 or 4.5+ installed with the ROS 2 Jazzy bridge (`isaacsim.ros2.bridge` or `omni.isaac.ros2_bridge`).
2. ROS 2 Jazzy environment configured on the host/container:
   ```bash
   export ROS_DISTRO=jazzy
   export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
   ```
3. TinyNav TensorRT engines generated (`bash scripts/check_env.sh`).

## Quick Start

Launch the full tmux session (Isaac Sim + Perception + Planning + Unitree Isaac Control + RViz2):

```bash
ROBOT_TYPE=go2 ISAAC_SIM_PYTHON=/isaac-sim/python.sh bash scripts/run_isaac_sim_unitree.sh
```

Run with Go2 flat-terrain RL policy controller or headless mode:

```bash
ROBOT_TYPE=go2 ISAAC_CONTROLLER=policy EXTRA_SCENE_ARGS="--headless" \
  ISAAC_SIM_PYTHON=/isaac-sim/python.sh bash scripts/run_isaac_sim_unitree.sh
```

Or launch the Isaac Sim scene standalone with custom local USDs:

```bash
ROBOT_TYPE=g1 /isaac-sim/python.sh tool/simulator/isaac_sim_unitree_scene.py \
  --robot-type g1 \
  --robot-usd /path/to/g1.usd \
  --world-usd /path/to/office.usd
```

## Verification

Run the offline unit test suite (no Isaac Sim runtime required):

```bash
python tests/test_isaac_sim_unitree.py
```

In a live Isaac Sim session, confirm stereo calibration and topic rates:

```bash
ros2 topic hz /camera/camera/infra1/image_rect_raw /camera/camera/imu
ros2 topic echo --once /camera/camera/infra2/camera_info
```
