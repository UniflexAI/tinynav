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
H1 can move forward even at zero requested speed. From its starting pose
at the origin facing +X, the simulator measures forward displacement
during the settling interval. It subtracts this average speed from H1's
forward requests, with a lower bound of zero. This is an estimate. The
policy can still creep while turning.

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
assets. For an [offline asset root](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/accessing_assets.html),
set `ISAACSIM_ASSET_ROOT` to the directory **containing** `Isaac/` in
the simulator shell. Check for `Isaac/Environments/Grid/default_environment.usd`
and `Isaac/Samples/Policies/go2/` or `Isaac/Samples/Policies/h1/`.
The robot USD references must also resolve.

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

The simulator waits for a publisher and a subscriber on
`/planning/trajectory_path` and a publisher on the remapped command topic
before playing the physics timeline. For a startup error, check the following
from a Jazzy shell in the same ROS domain. With all three processes
ready, expect one publisher and one subscriber on each topic.

```bash
ros2 topic info /planning/trajectory_path
ros2 topic info "/isaac/${ROBOT_TYPE}/cmd_vel"
```

**3. Simulator.** Use a clean shell with Isaac Sim's Python and its bundled
[ROS 2 bridge](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/installation/install_ros.html).
Keep the TinyNav virtual environment out of this shell. Pick **one** launcher.
For the standalone distribution, set `ISAAC_ROOT` to the directory
containing Isaac Sim's `python.sh` first.

```bash
# Standalone distribution
ISAAC_PYTHON="${ISAAC_ROOT}/python.sh"
```

```bash
# Pip installation with the Isaac Sim environment activated
ISAAC_PYTHON=python
ISAAC_ROOT="$(python -c 'import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec("isaacsim").origin).parent)')"
```

In the simulator terminal only, expose the bundled Jazzy libraries
**before** starting Kit. Otherwise the bridge check can fail to load
`libament_index_cpp.so`, followed by a missing `rclpy` error.

```bash
export ROS_DISTRO=jazzy
export LD_LIBRARY_PATH="${ISAAC_ROOT}/exts/isaacsim.ros2.core/jazzy/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
"${ISAAC_PYTHON}" tool/simulator/isaac_unitree.py --goal 2 0 --headless
```

Omit `--headless` to see the scene. The policy runs on the physics clock.
The first simulation second allows the robot to settle. The planner may
compile Numba kernels on the first frame. Until the first command arrives,
the simulator pauses physics for up to four wall seconds per sensor frame,
then steps Kit to get a fresh timestamp. If the graph is ready but no
command arrives, check both ROS processes for errors. The default
`--startup-timeout 300` allows five minutes of wall time for discovery
and another five for the first command after the first frame. Loading
Kit and the assets can take additional time on a cold filesystem.

Look for a rising command count, a decreasing distance and a final `reached`
line. Arrival uses the same 0.5 m horizontal radius as TinyNav's POIs, measured
from the control centre. Each goal also requires a nonzero forward or reverse
command after compensation within the last 0.5 s of simulation time.
A wall overlap, a fallen robot, or the time limit ends the run without
success. Use `--timeout 150` to increase the route limit from 90 to 150
simulation seconds. This does not change either startup limit.

### Go2 and H1 corner example

Restart all three processes to clear the occupancy grid. Use the same
`ROBOT_TYPE` in each shell, either `go2` or `h1`.
A local planner can stall when the destination is behind the inside wall.
Give it a visible intermediate point on the first leg. Each `--via`
advances at the same arrival radius without stopping the policy.

```bash
"${ISAAC_PYTHON}" tool/simulator/isaac_unitree.py --via 4.3 0 --goal 3.9 4.4 --headless
```

The reported distance can increase at the corner because the active
target has changed. Both policies reached the
final goal with these coordinates in headless CPU PhysX runs. The
approximate H1 footprint can come close to the outside wall. Timing and
policy versions can affect the turn. An overlap still stops the example
with a nonzero exit code.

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
