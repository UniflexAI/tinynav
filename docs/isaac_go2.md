# Unitree Go2 in Isaac Sim

This optional example connects the Isaac Sim 6.3 Go2 locomotion policy to the
same ROS 2 interfaces as the Gazebo example. It creates a short aisle with
collidable crates and an irregular floor pattern. TinyNav still estimates
motion from stereo and IMU measurements. No pose or map from the simulator is
injected into SLAM.

## Set up

Use a workstation that meets the [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/requirements.html).
Install Isaac Sim 6.3 and follow the [ROS 2 setup](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/install_ros.html)
for Linux, Jazzy and Python 3.12. The simulator needs the robot policy examples,
experimental RTX cameras, the ROS 2 bridge, NumPy and SciPy. Its configured
asset root must provide the Go2 USD, policy and environment configuration.
First use can download assets and compile shaders. No robot files or trained
weights are included here.

Use separate shells for Isaac Sim and TinyNav. Run from the checkout root.
Keep physical robots and other velocity publishers off this DDS domain.
Set these in **both** environments, including each TinyNav terminal.

```bash
export ROS_DISTRO=jazzy
export ROS_DOMAIN_ID=47
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROBOT_TYPE=go2
```

The commands assume both processes share the local network namespace.
Use the same RMW implementation and domain in a host-network container.
Do not source an incompatible Python or ROS distribution in the Isaac shell.

## Check the simulator

For the standalone installation, set `ISAACSIM_ROOT` to the installation
directory and select its Python launcher in the Isaac shell.

```bash
ISAAC_PYTHON="$ISAACSIM_ROOT/python.sh"
```

For the pip installation, activate the Isaac Sim virtual environment and
use its bundled Jazzy libraries in the Isaac shell.

```bash
ISAAC_PKG="$VIRTUAL_ENV/lib/python3.12/site-packages/isaacsim"
export LD_LIBRARY_PATH="$ISAAC_PKG/exts/isaacsim.ros2.core/jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ISAAC_PYTHON="$VIRTUAL_ENV/bin/python"
```

Start with the isolated five-second test. Headless mode still needs an RTX
GPU. The policy first settles for two seconds with no sensor messages so
TinyNav can estimate gravity from a stationary IMU. During capture, ten
5 ms CPU physics steps precede each stereo pair. The launcher waits for the
current pose to render without advancing the timeline.

```bash
"$ISAAC_PYTHON" -m tool.simulator.isaac_go2 --headless --smoke
```

This run turns off DDS discovery, passes a short forward command directly
to the simulated policy, then stops. It should print `Go2 smoke passed` after
100 render steps and at least 81 image pairs. Following the Isaac Sim Go2
tests, check base height (> 20 cm) and drift (< 50 cm) at rest, then
forward displacement (45-200 cm) relative to the stationary position.
The body crouches during locomotion. Every physics tick checks that the
body stays above 11 cm with its up axis within 26 degrees of vertical.
Blank, duplicate or frozen mono8 views after warm-up and early exit also
fail the check.

## Drive to a goal

Prepare the normal TinyNav environment with its TensorRT engines, native
bindings and patched message filters. Run each command in a separate TinyNav
shell with the variables above. Leave Gazebo and the standalone camera
info publisher off this domain.

```bash
uv run python tinynav/core/perception_node.py
uv run python tinynav/core/planning_node.py
uv run python tinynav/platforms/simulator_control.py
```

Start the simulator in the Isaac shell. Omit `--headless` for a viewer.
Use `--frames N` to bound a run. The default limits speed to real time.
Use `--unpaced` only with subscribers that can keep up.

```bash
"$ISAAC_PYTHON" -m tool.simulator.isaac_go2 --headless
```

Check that `/slam/depth` and `/slam/odometry_visual` are updating. Once
odometry is stable, send one target from another TinyNav shell on this
isolated domain. This example asks the robot to turn left into the aisle.

```bash
ros2 topic pub --once /control/target_pose nav_msgs/msg/Odometry '{header: {frame_id: world}, pose: {pose: {position: {x: 1.10, y: 0.55, z: 0.0}, orientation: {w: 1.0}}}}'
```

Watch `/planning/occupancy_grid`, `/planning/trajectory_path` and `/cmd_vel`.
You can inspect the scene with `rviz2 -d docs/vis.rviz`. The planner may make
small corrections near the goal. Stop the simulator and all three nodes
before starting a new trial.

If both cameras are silent, compare the ROS domain, discovery range and
middleware between shells. If the images arrive but SLAM does not start,
check the right calibration, IMU and local model setup. The input rate is
20 pairs per simulated second. Processing throughput depends on the GPU
shared by rendering and perception.

| Topic | Direction from Isaac | Contract |
| --- | --- | --- |
| `/clock` | out | Simulated time in 5 ms steps |
| `/camera/camera/imu` | out | 200 Hz specific force and angular rate in left optical axes |
| `/camera/camera/infra{1,2}/image_rect_raw` | out | Synchronized 848 x 480 mono8 pairs |
| `/camera/camera/infra{1,2}/camera_info` | out | Pinhole, 424 px focal length, 51 mm baseline |
| `/cmd_vel` | in | Body x/y velocity and yaw rate, limited to 1 m/s, 0.5 m/s and 0.75 rad/s in magnitude |

Commands expire after 400 ms of simulation time. Pausing the timeline also
pauses that clock. The left camera is 20 cm forward and 11.5 cm above the
body origin. The IMU uses centered differences at the lens, delayed by one
physics tick and stamped at the middle pose. Measurements are idealized.
There is no IR projector, sensor noise, lens distortion or hardware driver.

## CPU checks

Run in a Python 3.12 ROS 2 Jazzy environment with NumPy, SciPy, pytest,
sensor, clock, geometry and navigation messages. The projection check
also uses the optional OpenUSD Python package (`usd-core`). Kit and
robot assets are unnecessary for this test file.

```bash
python -m pytest -q tests/test_isaac_go2.py
```

These tests cover ROS transport, calibration, stereo projection, optical-frame
IMU kinematics, stale commands and the actual TinyNav simulator controller
following a synthetic plan. Validate policy motion and rendered frames with
the separate smoke command before evaluating navigation.
