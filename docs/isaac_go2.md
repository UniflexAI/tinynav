# Unitree Go2 and H1 in Isaac Sim

Run a quadruped or a humanoid in a short aisle with collidable crates.
The [Isaac Sim 6.3 policies](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/robot_simulation/ext_isaacsim_robot_policy_example.html)
drive the joints. TinyNav estimates motion and depth from the rendered stereo
pair and simulated IMU, builds a local obstacle map and sends velocity requests.
The simulator never publishes a pose estimate, depth image or map to TinyNav.

## Set up

Use a workstation that meets the [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/requirements.html).
Install Isaac Sim 6.3 and follow the [ROS 2 setup](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/install_ros.html)
for Linux, Jazzy and Python 3.12. Isaac Sim needs the robot policy examples,
experimental RTX cameras, the ROS 2 bridge, NumPy and SciPy. Its asset root
must provide the selected USD, PhysX policy and environment configuration.
First use can download assets and compile shaders. This example ships no
robot assets or trained weights.

Use separate shells for Isaac Sim and TinyNav. Run from the checkout root.
Keep physical robots and other velocity publishers off this DDS domain.
Set these in **every** shell. To run H1, replace the last line with
`export ROBOT_TYPE=isaac_h1` everywhere, including the planner.

```bash
export ROS_DISTRO=jazzy
export ROS_DOMAIN_ID=47
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROBOT_TYPE=go2
```

The commands assume both processes share a local network namespace.
Use the same middleware and domain in a host-network container.
Do not source an incompatible Python or ROS distribution in the Isaac shell.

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

## Check the simulator

Start with the isolated five-second test. Headless mode still needs an RTX GPU.

```bash
"$ISAAC_PYTHON" -m tool.simulator.isaac_go2 --headless --smoke
```

The launcher keeps the same module name for both robots. This test disables
DDS discovery and drives the policy directly. Look for `Go2 smoke passed`
or `H1 smoke passed` after 100 render steps. It checks posture throughout
motion, 45-200 cm of forward travel, and at least 81 stereo pairs. Blank,
duplicate or frozen mono8 views after warm-up fail the check.

| Check | Go2 | H1 |
| --- | ---: | ---: |
| Height after the first second | > 20 cm | > 75 cm |
| Drift over the first second | < 50 cm | < 12 cm |
| Minimum height during motion | > 11 cm | > 65 cm |
| Displacement in the last second of braking | reported | < 12 cm |

## Drive to a goal

Prepare the normal TinyNav environment with its TensorRT engines, native
bindings and patched message filters. Run each command in a separate TinyNav
shell. Leave Gazebo, the standalone camera info publisher and the map node
off this domain.

```bash
uv run python tinynav/core/perception_node.py
uv run python tinynav/core/planning_node.py
uv run python tinynav/platforms/simulator_control.py
```

In the Isaac shell, choose one target in meters in TinyNav's world frame.

```bash
# Go2
"$ISAAC_PYTHON" -m tool.simulator.isaac_go2 --headless --goal 1.10 0.55
# H1, with ROBOT_TYPE=isaac_h1 in every shell
"$ISAAC_PYTHON" -m tool.simulator.isaac_go2 --headless --goal 1.20 0.20
```

`--goal` waits for recent `/slam/odometry_visual` at or after two simulated
seconds and subscribers on the planner's target and clear topics. It sends
one `/control/target_pose`. When the estimated control center passes within
25 cm (Go2) or 15 cm (H1) in XY it clears the target via `/mapping/poi_change`,
as the map node does on arrival. Both events use `nav_msgs/msg/Odometry`.
The radii approximate half the shortest straight rollout in the default
trajectory library. They are acceptance thresholds, not bounds on the
true final error. The policy can keep stepping and the robot can coast.

For a harder H1 trial use `--goal 3.95 0.50 --frames 720`. The direct
route crosses the first crate. The planner needs to turn right and then
left using the depth map. This is a single local goal without waypoints.
On H1 the lens is about 98 cm above the floor. The usual ten 5 cm layers
only extend 25 cm down, clipping most of the 80 cm crate before the
20 cm wall-span check. This preset uses 36 layers to cover its configured
height band. Other presets keep ten. Watch `/planning/obstacle_mask`
while it runs. Goals close to a crate can trigger reverse requests that
H1 cannot execute.

To send targets yourself, omit `--goal` and wait for odometry and depth.
The bridge then neither sends nor clears targets.

```bash
ros2 topic pub --once /control/target_pose nav_msgs/msg/Odometry '{header: {frame_id: world}, pose: {pose: {position: {x: 1.10, y: 0.55, z: 0.0}, orientation: {w: 1.0}}}}'
```

Watch `/planning/occupancy_grid`, `/planning/trajectory_path` and `/cmd_vel`.
Use `rviz2 -d docs/vis.rviz` to inspect the scene. Omit `--headless` for a
viewer or use `--frames N` to bound a run. Use `--unpaced` only with subscribers
that can keep up. Stop all nodes before changing robots or restarting.

If the cameras are silent, compare ROS domain, discovery range and middleware.
If images arrive but SLAM does not start, check right camera calibration, IMU
and local model setup. Processing throughput depends on the shared GPU.

## Sensors and control

| Topic | Direction from Isaac | Contract |
| --- | --- | --- |
| `/clock` | out | Simulation time in 5 ms steps |
| `/camera/camera/imu` | out | 200 Hz specific force and angular rate in left optical axes |
| `/camera/camera/infra{1,2}/image_rect_raw` | out | Synchronized 848 x 480 mono8 at 20 Hz |
| `/camera/camera/infra{1,2}/camera_info` | out | Pinhole, 424 px focal length, 51 mm baseline |
| `/cmd_vel` | in | Body x/y velocity and yaw rate |

The left camera sits 20 cm forward and 11.5 cm above the body origin. The
IMU uses centered differences at the lens, delayed by one physics tick and
stamped at the middle pose. Before publishing, the CPU physics simulation
settles for 2 s (Go2) or 3.4 s (H1). H1 keeps stepping. This delay reduces
lateral acceleration during TinyNav's initial gravity estimate in our test.
Each pair follows ten physics steps. Rendering waits for the current pose
without advancing the timeline. There is no IR projector or added noise.

Requests expire after 400 ms of simulation time. Pausing freezes this clock.
Go2 limits x, y and yaw magnitudes to 1 m/s, 0.5 m/s and 0.75 rad/s.
H1 accepts forward motion up to 0.6 m/s and turns up to 0.5 rad/s. It ignores
sideways and reverse requests, so it cannot back out of a blocked path.
The 6.3 PhysX H1 policy walked forward at a zero setpoint in this scene.
We subtract 0.15 m/s after clipping, including at rest and on timeout.
This empirical trim can fall below the training range. It does not change
ROS messages. The trim and approximate H1 footprint are for this simulation
only. Never use this example as a hardware controller.

## CPU checks

Run in a Python 3.12 ROS 2 Jazzy environment with NumPy, SciPy, pytest and
the ROS message packages. The projection check also uses the optional
OpenUSD Python package (`usd-core`). Kit and robot assets are unnecessary.

```bash
python -m pytest -q tests/test_isaac_go2.py
```

The tests cover calibration, projection, optical-frame IMU kinematics, DDS
transport, command expiry, goal handling and TinyNav's simulator controller
following a synthetic plan. Check the policy and renderer separately with
`--smoke`.
