# Tracking a moving arc with delayed odometry

The default command comes from the first two planned poses. If the platform drifts sideways between two plans, those poses still give the same velocity. The optional controller uses the latest camera odometry at every command tick. It can slow down when ahead of the plan and steer back towards the arc after a lateral disturbance.

The startup parameter for `cmd_vel_control_node` is `use_tracking_mpc`. It defaults to `false`. For a simulation, append `--ros-args -p use_tracking_mpc:=true` to the command for `tinynav/platforms/cmd_vel_control.py`. The separate simulator and LeKiwi nodes are unchanged.

## Reference and control

- The planner starts at the control center, integrates for 0.1 s before storing a pose, then publishes every tenth pose. All poses carry the same header time. Use that spacing and the difference between odometry and path stamps. Convert only the measured camera pose to the control center. Heading comes from the projection of camera +Z into world XY.
- A constant turn advances a chord by a rotation. Interpolating its angle and scaling the chord by the ratio of sines gives the intermediate poses. The sinc form stays continuous through zero turn. The first two poses define the arc, including a short extrapolation for the last prediction steps.
- At 12 Hz the controller looks one second ahead. It generates nine forward speed ramps with the existing acceleration limit and minimum speed. For each ramp it linearizes position about the nominal turn, solves a regularized least-squares problem for the turn sequence and bounds those rates. Tight curves leave less room for opposite steering. The final choice uses the nonlinear constant-twist motion for each step. Only the first command goes to the timer.
- Straight reverse, rotate-in-place and stop remain planner decisions. Pause, stale plans and navigation handoff retain priority. With tracking enabled, a missing reference, unsuitable frame, invalid pose, excessive time mismatch or 250 ms without a new odometry stamp causes a zero command. Recovery requires a fresh path. Source times align the reference. Monotonic receive times drive the watchdogs.

## CPU checks

Use ROS 2 Jazzy with Python 3.12, NumPy, SciPy and pytest. Run from the repository root. The tests remap the velocity topic and capture commands using a mock. The pure geometry tests also run without ROS.

```sh
python -m pytest -q tests/test_tracking_mpc.py
TINYNAV_TRACKING_BENCH=1 python -m pytest -q -s tests/test_tracking_mpc.py -k paired_rollouts
```

Each pair tracks the same independently generated moving reference for 60 ticks. New paths arrive every other tick. The seeded draws cover the planner's positive speed and yaw grid, initial position and heading errors, path delays up to 225 ms, yaw gains from 0.70 to 1.24, and both stationary and moving starts.

| Mean over 360 pairs | Default | Tracker |
| --- | ---: | ---: |
| Position RMSE (m) | 0.4422 | 0.2589 |
| Heading RMSE (rad) | 0.2542 | 0.1649 |
| Absolute change in yaw command per tick (rad/s) | 0.0000 | 0.0270 |

Position error fell on 346 pairs. On the other 14 it increased by up to 0.0793 m. The default yaw command is constant on these constant-turn references. Feedback adds steering activity.

These trials use an ideal planar model with a yaw gain error. They omit tire slip, obstacles, SLAM jumps and the planner's repeated re-anchoring to the measured pose. The controller has no costmap input. Check path clearance, timing and command changes in a simulator before considering hardware. No physical robot results are claimed.
