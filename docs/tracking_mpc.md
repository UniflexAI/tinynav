# Tracking a moving arc with delayed odometry

The default command comes from the first two planned poses. If the platform drifts sideways between two plans, those poses still give the same velocity. The optional controller uses the latest camera odometry at every command tick. It can slow down when ahead of the plan and steer back towards the arc after a lateral disturbance.

The startup parameter for `cmd_vel_control_node` is `use_tracking_mpc`. It defaults to `false`. For a simulation, append `--ros-args -p use_tracking_mpc:=true` to the command for `tinynav/platforms/cmd_vel_control.py`. The separate simulator and LeKiwi nodes are unchanged.

## Reference and control

- The planner starts at the control center, integrates for 0.1 s before storing a pose, then publishes every tenth pose. All poses carry the same header time. Use that spacing and the difference between odometry and path stamps. Convert only the measured camera pose to the control center. Heading comes from the projection of camera +Z into world XY.
- Recover the starting pose by stepping the first chord back by 0.1 s on the sampled arc. Its length also gives the speed before projection onto the first heading. The sinc form stays continuous through zero turn. Advance the starting pose to the odometry stamp with a constant twist. This avoids feeding discretization error from the planner's right-end Euler steps back into steering at every replan.
- At 12 Hz the controller looks one second ahead. It generates nine forward speed ramps with the existing acceleration limit and minimum speed. The target advances along the arc at the speed reachable under the nominal command. For each candidate ramp the controller linearizes position about the nominal turn, solves a regularized least-squares problem for the turn sequence and bounds those rates. Tight curves leave less room for opposite steering. The final choice uses the nonlinear constant-twist motion for each step. Only the first command goes to the timer.
- Straight reverse, rotate-in-place and stop remain planner decisions. Pause, stale plans and navigation handoff retain priority. With tracking enabled, a missing reference, unsuitable frame, invalid pose, excessive time mismatch or 250 ms without a new odometry stamp causes a zero command. Recovery requires a fresh path. Source times align the reference. Monotonic receive times drive the watchdogs.

## CPU checks

Use ROS 2 Jazzy with Python 3.12, NumPy, SciPy and pytest. Run from the repository root. The tests remap the velocity topic and capture commands using a mock. The pure geometry tests also run without ROS.

```sh
python -m pytest -q tests/test_tracking_mpc.py
TINYNAV_TRACKING_BENCH=1 python -m pytest -q -s tests/test_tracking_mpc.py -k rollouts
```

Each pair drives the two versions of the command timer for 60 ticks. New paths arrive every other tick. We measure both trajectories against the same ideal constant-twist motion. Each run starts at rest or at the reference speed.

- Moving reference. For 360 seeded draws, sample the planner's positive speed and yaw grid, perturb the initial position and heading, delay the path by up to 225 ms and vary the yaw gain from 0.70 to 1.24.
- Replanning. For 270 pairs, start on the reference and generate each new plan from the respective vehicle's measured pose zero, one or two ticks earlier. Cross three speeds, five yaw rates, three delays, three yaw gains and two starting speeds.

| Trial | Mean of per-run metrics | Default | Tracker |
| --- | --- | ---: | ---: |
| Moving reference | Position RMSE (m) | 0.4422 | 0.2617 |
| | Heading RMSE (rad) | 0.2542 | 0.1669 |
| | Absolute yaw command change per tick (rad/s) | 0.0000 | 0.0191 |
| Replanning | Position RMSE (m) | 0.2735 | 0.2404 |
| | Heading RMSE (rad) | 0.1336 | 0.1186 |
| | Absolute yaw command change per tick (rad/s) | 0.0000 | 0.0117 |

Position RMSE fell in 341 moving-reference pairs and rose in 19 by up to 0.0716 m. With replanning it fell in 186 pairs, stayed within 1e-8 m in 54 and rose in 30 by up to 0.0911 m. The default yaw command is constant on these arcs. Feedback adds steering activity.

These trials use a planar model with a yaw gain error and fixed nominal commands. They omit tire slip, obstacles, SLAM jumps and changes in the planner's choice of arc. The controller has no costmap input. Check path clearance, timing and command changes in a simulator before considering hardware. No physical robot results are claimed.
