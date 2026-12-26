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
export ROS_DOMAIN_ID=47
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROBOT_TYPE=go2
```

The commands assume both processes share the local network namespace.
Use the same RMW implementation and domain in a host-network container.
Do not source an incompatible Python or ROS distribution in the Isaac shell.

## Start the simulator

Set `ISAACSIM_ROOT` to the installation directory. Start with the isolated
five-second test. The launcher requests zero render delay, CPU physics at
200 Hz and RTX camera rendering at 20 Hz. Headless mode still needs an RTX GPU.

```bash
"$ISAACSIM_ROOT/python.sh" -m tool.simulator.isaac_go2 --headless --smoke
```

This run turns off DDS discovery, passes a short forward command directly
to the simulated policy, then stops. It should print `Go2 smoke passed` after
100 render steps, at least 81 image pairs and at least 20 cm forward travel.
The test checks the published mono8 images after warm-up. Blank, duplicate
or frozen views, early exit and a low final body height fail the check.
It does not publish velocity commands.

For navigation, leave this running in its own shell. Use `--headless` to omit
the viewer or `--frames N` to bound a run. Real-time pacing is on by default.
Use `--unpaced` only with subscribers that can keep up.

```bash
"$ISAACSIM_ROOT/python.sh" -m tool.simulator.isaac_go2
```

## Connect TinyNav

Use the normal TinyNav development environment with its TensorRT engines,
native bindings and patched message filters. Start each line separately.
Do not start Gazebo or the standalone camera info publisher on the same domain.

```bash
uv run python tinynav/core/perception_node.py
uv run python tinynav/core/planning_node.py
uv run python tinynav/platforms/simulator_control.py
rviz2 -d docs/vis.rviz
```

Inspect the left and right images, then check for `/slam/depth`,
`/slam/odometry_visual`, `/planning/trajectory_path` and `/cmd_vel` in that
order. If the first topics are silent, compare the ROS domain, discovery
range and middleware between shells. If the images arrive but SLAM does
not start, check the right calibration, IMU and local model setup.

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
