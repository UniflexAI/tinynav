# Unitree planning in Isaac Sim

Drive a Unitree Go2 or H1 in the planning lab's L-shaped corridor.
Isaac Sim runs its bundled flat-ground locomotion policy. TinyNav chooses
the path and velocity. A goal two metres ahead makes a short first run.

## What the loop measures

The simulator reads the articulation's world position and yaw after physics
steps. It uses the same level virtual camera and box raycaster as the web
planning lab. The USD collision boxes and depth renderer share the eight
wall definitions. The camera is 0.45 m above the floor for both robots.
The H1 footprint is an approximate planning envelope for this example.
Its bundled `Isaac/Samples/Policies/h1/physx_env.yaml` specifies a forward
speed range of 0 to 1 m/s. The planner omits the reverse manoeuvre for H1
and the policy input clips negative speeds to zero. Go2 retains reverse.

The planner gets a metric `32FC1` image and the matching optical pose on
`/slam/depth` and `/slam/odometry_visual`. The two stamps are identical.
The right camera info carries a horizontal 0.06 m baseline. The simulator
also publishes `/slam/odometry` and the goal on `/control/target_pose`.
The existing simulator controller turns `/planning/trajectory_path` into
a robot-specific velocity command. The command expires after 0.5 seconds
of simulation time without a refresh.

This isolates planning and locomotion. The virtual sensor sees the static
corridor and floor only. It does not model body sway, moving objects or
camera noise. Skip the perception and mapping nodes for this example.
It does not exercise visual SLAM or require TensorRT engines.

## Run

Use a Linux machine with [Isaac Sim 6.3](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/requirements.html)
and its [robot policy examples](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/robot_simulation/ext_isaacsim_robot_policy_example.html).
Check the stock standalone example for your robot first. The simulator
needs access to the default grid, the robot USD and the pretrained policy
assets. An [offline asset root](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/accessing_assets.html)
also works when it contains those files.

Run from the repository root in three terminals on one host. Use a
fresh ROS domain reserved for this run. Keep the ROS processes on the
same network namespace. Leave physical robot drivers and other simulators
off this domain. Set these variables in **all three terminals**.

```bash
export ROS_DOMAIN_ID=92
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROBOT_TYPE=go2  # or h1
```

**1. Planner.** In the TinyNav ROS 2 Jazzy environment, run

```bash
python -m tinynav.core.planning_node
```

**2. Controller.** In a second TinyNav terminal, remap the command topic

```bash
python -m tinynav.platforms.simulator_control --ros-args \
  -r "/cmd_vel:=/isaac/${ROBOT_TYPE}/cmd_vel"
```

Give both nodes time to start before launching the simulator, especially
on a cold filesystem. From a Jazzy shell in the same ROS domain,
`ros2 topic info /planning/trajectory_path` should show one publisher and
one subscription. The planner also compiles Numba kernels on its first frame.

**3. Simulator.** Use a clean shell with Isaac Sim's Python and its bundled
[ROS 2 bridge](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/install_ros.html).
Keep the TinyNav virtual environment out of this shell. Set `ISAAC_ROOT`
to the directory containing Isaac Sim's `python.sh`. For a pip installation
use the Isaac Sim environment's `python` in place of `"${ISAAC_ROOT}/python.sh"`
and use the following command to locate its extensions.

```bash
# Only for a pip installation
ISAAC_ROOT="$(python -c 'import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec("isaacsim").origin).parent)')"
```

In the simulator terminal only, expose the bundled Jazzy libraries
**before** starting Kit. Otherwise the bridge check can fail to load
`libament_index_cpp.so`, followed by a missing `rclpy` error.

```bash
export ROS_DISTRO=jazzy
export LD_LIBRARY_PATH="${ISAAC_ROOT}/exts/isaacsim.ros2.core/jazzy/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
"${ISAAC_ROOT}/python.sh" tool/simulator/isaac_unitree.py --goal 2 0 --headless
```

Omit `--headless` to see the scene. The policy runs on the physics clock.
The first second allows the robot to settle. A walking policy can drift even
when commanded to stand still. While waiting for the first command, the
simulator pauses physics for up to four seconds per sensor frame to let ROS
discover the nodes and the planner compile. If no command arrives within
about two minutes of wall time, check the controller and topic remap.

Look for a rising command count, a decreasing distance and a final `reached`
line. Arrival uses the same 0.5 m horizontal radius as TinyNav's POIs, measured
from the control centre. Each goal also requires a nonzero forward or reverse
command within the last 0.5 s of simulation time.
A wall overlap, a fallen robot, or the time limit ends the run without
success. Use `--timeout 150` for a longer route. This adjusts simulation
time only. The startup wait has its own wall-clock limit.

### Go2 corner example

Restart all three processes with `ROBOT_TYPE=go2` to clear the occupancy grid.
A local planner can stall when the destination is behind the inside wall.
Give it a visible intermediate point on the first leg. Each `--via`
advances at the same arrival radius without stopping the policy.

```bash
"${ISAAC_ROOT}/python.sh" tool/simulator/isaac_unitree.py --via 4.3 0 --goal 3.9 4.4 --headless
```

Use the straight run for H1. In a headless test, H1 kept drifting forward
as it turned at the Go2 waypoint and its planning footprint touched the
outer wall. The example stopped and reported failure.

If the command count stays at zero, compare the domain and robot names,
then check `ros2 topic info /isaac/$ROBOT_TYPE/cmd_vel`.

## Check without Isaac Sim

In the TinyNav environment, the first command tests camera geometry,
message serialization, the command timeout and stopping conditions.
The USD bounds test also needs the optional `pxr` module from OpenUSD.

```bash
python -m pytest -q tests/test_isaac_unitree.py tests/test_sim_collision.py
```

With the same isolated domain settings and no other nodes running,
exercise both routes through ROS, the planner and the controller.
These checks use an ideal planar drive in place of the learned policy.
They check the ROS loop independently of Isaac Sim. The ideal drive does
not reproduce H1's forward drift during a turn.

```bash
ROBOT_TYPE=go2 python -m tests.check_isaac_planning_loop
ROBOT_TYPE=h1 python -m tests.check_isaac_planning_loop
```
