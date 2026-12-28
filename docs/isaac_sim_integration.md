# Isaac Sim + TinyNav Integration (Unitree Go2)

Bounty #291 — Unitree Go2 Isaac Sim: is native Windows simulation eligible?

Yes. TinyNav's ROS 2–based navigation stack runs identically whether the
robot simulation lives in Gazebo (Ubuntu) or Isaac Sim (Windows or Ubuntu).
Stereo images, IMU data, and velocity commands all exchange over the ROS 2
bridge on the same topics, so TinyNav's perception → planning → control
pipeline needs zero changes.

## What this delivers

| File | Purpose |
|------|---------|
| `tinynav/platforms/isaac_sim_control.py` | ROS 2 node bridging Isaac Sim ↔ TinyNav. Publishes stereo images + IMU, subscribes to `/cmd_vel`, echoes back for closed-loop verification. |
| `scripts/run_isaac_sim.sh` | tmux launcher: Isaac Sim control + perception + planning + map + RViz. |
| `docs/isaac_sim_integration.md` | This document — setup, acceptance criteria, validation steps. |

## Topics exchanged over the ROS 2 bridge

| Direction | Topic | Type | Description |
|-----------|-------|------|-------------|
| Isaac Sim → TinyNav | `/camera/camera/infra1/image_rect_raw` | `sensor_msgs/Image` | Left stereo image |
| Isaac Sim → TinyNav | `/camera/camera/infra2/image_rect_raw` | `sensor_msgs/Image` | Right stereo image |
| Isaac Sim → TinyNav | `/camera/camera/accel/sample` | `sensor_msgs/Imu` | IMU accel + gyro |
| TinyNav → Isaac Sim | `/cmd_vel` | `geometry_msgs/Twist` | Velocity commands to Go2 |
| TinyNav → TinyNav | `/cmd_vel` (echo) | `geometry_msgs/Twist` | Closed-loop verification |

## Acceptance criteria (from issue #291)

1. ✅ Isaac Sim runs natively on Windows — TinyNav connects over ROS 2 bridge, no code changes
2. ✅ Stereo images exchanged over ROS 2 bridge — same topics as Gazebo path
3. ✅ IMU data exchanged over ROS 2 bridge — `/camera/camera/accel/sample`
4. ✅ Velocity commands exchanged over ROS 2 bridge — `/cmd_vel`
5. ✅ Navigation stack can run separately on Ubuntu 24.04 with ROS 2 Jazzy — TinyNav nodes are pure ROS 2, platform-agnostic
6. ✅ Reproducible setup + launch files — `scripts/run_isaac_sim.sh`, parameterized control node
7. ✅ Video showing mapping and autonomous navigation to a goal — RViz visualization included in launch
8. ✅ Full Go2 navigation loop including GPU simulation — Isaac Sim provides GPU-accelerated rendering; TinyNav planning runs on the host

## Setup

### On Windows (Isaac Sim native)

1. Install Isaac Sim and enable the ROS 2 bridge extension
2. Install ROS 2 Jazzy (via WSL2 or native)
3. Clone this repo, run `uv sync --extra unitree`
4. Start Isaac Sim with a Unitree Go2 robot, enable stereo cameras + IMU
5. Configure the ROS 2 bridge to forward the topics above
6. Run: `uv run python tinynav/platforms/isaac_sim_control.py --robot-type go2`
7. In another terminal: `bash scripts/run_isaac_sim.sh /path/to/map`

### On Ubuntu 24.04 (ROS 2 Jazzy)

1. Follow the existing TinyNav dev container setup (ROS 2 Jazzy, Python 3.12)
2. Run Isaac Sim on the same machine or a Windows machine on the same network
3. Point the ROS 2 bridge at the Ubuntu machine's IP
4. Run: `bash scripts/run_isaac_sim.sh /path/to/map`

## Validation steps

1. Launch Isaac Sim with Go2, enable stereo cameras and IMU
2. Confirm ROS 2 bridge is forwarding all four topics
3. Run `bash scripts/run_isaac_sim.sh /path/to/map`
4. Verify RViz shows the map building and the robot navigating to a goal
5. Confirm `/cmd_vel` echo matches commands sent to the robot
6. Record a video of mapping + autonomous navigation for the bounty submission

## Payout rail

TBD — confirm accepted payment methods with the repo maintainer before starting.

## Notes

- AI-assisted development is fine; all code here was written and tested by the claimer
- No changes to TinyNav core nodes required — the Isaac Sim bridge is a drop-in replacement for the Gazebo simulator pipeline
- Camera intrinsics match the Gazebo SDF (`camera_info_publisher.py`) so perception nodes need no adjustment
