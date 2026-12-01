# Local A* with DWA in the simulator

Run in the TinyNav ROS 2 Humble development environment, from the repository root.
Use a ROS domain reserved for the simulator.

```bash
export ROS_DOMAIN_ID=87
export TINYNAV_SIM_LOCAL_ASTAR=1
export TINYNAV_SIM_OCC_DILATION_M=0.20
uv run python -m tool.simulator.ros_planning_web
```

Open http://localhost:8766 and start the wide-box scene. For a DWA-only
comparison, start another instance with `TINYNAV_SIM_LOCAL_ASTAR=0` and
a different ROS domain and `TINYNAV_PLANNING_WEB_PORT`. Set OCC dilation to
`0` to compare narrow-door clearance while retaining the DWA collision check.
The DWA weights default to their original values.

## Reuse

`tool/simulator/local_astar.py` depends on NumPy and SciPy. Call
`GridRoute.update(mask, position, goal)` with an x-major flattened occupancy
mask and its `height` (x dimension), `width` (y dimension), `origin` and
`resolution`. Nonzero entries are occupied. The mask may already be inflated.
Position and goal are world XYZ in metres. The method returns a sampled world
XYZ detour or `None` when the caller should use its normal reference path.
Keep one instance per navigation session and reset it when replacing the map.
The simulator exposes the current local target, detour and search timings via
`GET /api/sim-state`.

A* checks the occupancy map about twice per second and limits searches to
once per second. The controller still gets normal DWA trajectories. The
prototype treats unobserved space as free, uses a simple centerline radius,
and expects the downstream planner to do footprint collision checks.
The simulator uses a straight nominal route from start to goal. A moving box
on the selected detour can trigger a new route on the opposite side, but
executing the switch and connecting the detour back to the nominal route can
still stall. This branch is for simulation and reuse experiments.

## B-spline tracking

To run the configuration used on the right side of the main-DWA comparison:

```bash
export ROS_DOMAIN_ID=87
export TINYNAV_SIM_LOCAL_ASTAR=1
export TINYNAV_SIM_SPLINE=1
export TINYNAV_SIM_OCC_DILATION_M=0.10
uv run python -m tool.simulator.ros_planning_web
```

Spline mode runs the planning node for depth-to-OCC processing and uses the
simulator's tracking controller to publish `/cmd_vel`. The controller fits a
cubic B-spline where clearance permits, falls back to a polyline, and computes a
speed profile from curvature and acceleration limits. The web frame exposes
the sampled path and its spline degree. Set `TINYNAV_SIM_SPLINE=0` for A* + DWA.

In the Spark obstacle comparison, spline mode entered the 0.5 m goal region
in all four layouts without a simulated collision. These trials ended at the
goal region. Final settling and real robot operation were outside the test.
