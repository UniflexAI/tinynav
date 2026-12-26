# Closed-loop PID path tracking (`cmd_vel_control_node`)

The legacy control node differentiates the first two published planner poses
and sends that open-loop command until the next plan arrives. Odometry is only
used to gate on freshness: a lateral offset, heading error, yaw-rate gain error
or actuator lag never changes the command.

`tracking_mode:=pid` (default) replaces that command with a closed-loop PID
tracker while keeping the node's existing safety behaviour untouched. Set
`-p tracking_mode:=legacy` to restore the open-loop first-segment command.

## Files

| File | Role |
| --- | --- |
| `tinynav/platforms/pid_tracker.py` | Pure NumPy reference path + PID tracker (no ROS imports). |
| `tinynav/platforms/cmd_vel_control.py` | Node wiring: odometry pose, reference updates, timer, safety gates. |
| `tests/test_pid_tracker.py` | Offline unit tests, closed-loop unicycle checks and node integration tests with ROS stand-ins. |

## Reference path

`planning_node` integrates the trajectory library with right-end Euler steps
(`q = q @ dq` first, then `p += v_world * dt`) and publishes every 10th pose
(indices 0, 10, 20, ...). The first published pose is therefore one 0.1 s step
after the planning state, and published poses are `planner_dt * path_pose_stride`
apart.

`PathReference` reconstructs that trajectory on the planner step grid from the
published poses:

* each segment's turn rate is `wrap(yaw[k+1] - yaw[k]) / pose_dt` clipped to the
  robot limit;
* its speed is recovered from the chord length with the exact constant-turn
  factor `|sin(N w dt / 2) / (N sin(w dt / 2))|`;
* the planning state (one step before pose 0) is reconstructed by stepping
  backwards, so arc length 0 is where the robot was when the plan was built.

Reconstructing the fine path avoids steering on coarse 1 s chords: the chord
sagitta of a 0.3 rad/s turn at 0.5 m/s is about 1.5 cm (and grows with
curvature), which would otherwise appear as a periodic heading bias.

Arc-length projection of the robot onto this path gives the lateral error and
the progress `s` used by the tracker.

## Control law

Look-ahead distance `L = clip(lookahead_min + lookahead_time * v_ref,
lookahead_min, lookahead_max)` with defaults `0.45 m`, `0.9 s`, `1.4 m`.

**Bearing PID (lateral guidance).** At `s + L` the reference point is
evaluated; `bearing` is the angle from the robot heading to that point.

```
kp  = angular_kp * max(v_ref, v_min) / L      # angular_kp = 2.0 = pure pursuit
wz  = kp * bearing + angular_ki * I_bearing + angular_kd * d(bearing)/dt
```

`wz` is clamped to `max_angular_vel`; the integral is clamped and frozen while
the command saturates in the same direction (anti-windup); the derivative is
low-pass filtered. No separate turn-rate feed-forward is added because the
bearing to the look-ahead point already contains the path curvature.

**Longitudinal PID (speed).** `e_v = v_ref - v_measured`, where `v_measured`
is the forward speed of the control centre estimated from consecutive
`/slam/odometry` messages and low-pass filtered:

```
vx = v_ref + speed_kp * e_v + speed_ki * I_v
```

`vx` is clamped to `[0, max_linear_vel]` and slows down proportionally when
`|lateral| > lateral_slow_start` (floor `lateral_slow_min_scale`). When no
speed measurement is available the loop degrades to `vx = v_ref`.

**Behaviour preserved from the legacy node**

* Large bearing error (`> 0.45 rad`) turns in place (`vx = 0`): gain 1.6 at up
  to 0.6 rad/s, or direct bearing rate up to `max_angular_vel` beyond 80 deg.
* Reverse trajectories (`reverse` vocabulary) pass through as
  `vx = -fixed_reverse_speed, wz = 0`.
* Pure rotation paths (no translation) fall back to the legacy first-segment
  command; the tracker does not need a geometric reference for them.
* Minimum-speed snapping, forward acceleration limit, stale-path slow-down and
  stop, pause (`/nav/paused`), navigation handoff (`/nav/active`) are unchanged.
* In PID mode the command is computed every timer tick. Missing or stale
  odometry (`odom_timeout`, default 0.5 s) commands zero instead of driving
  open loop. The PID state is reset on pause, navigation handoff, stale-path
  stop, odometry timeout and reverse segments.

## Numerical fixes in the shared legacy path

These apply in both modes:

* **World-origin invariance.** The relative pose between two path poses is
  computed as `R1.T @ (p2 - p1)` instead of `inv(T1) @ T2`. Inverting a world
  pose far from the origin left a ~1e-16 m longitudinal residual that turned
  zero-translation in-place turns into a `-0.3 m/s` reverse command.
* **Timestamp epoch invariance.** The spacing between two published poses is
  taken from exact integer-nanosecond differences when the gap is between 1 ms
  and 5 s, and from the nominal `planner_dt * path_pose_stride` otherwise.
  Identical stamps (what the planner publishes today) or sub-millisecond gaps
  keep the nominal spacing; shifting the epoch no longer changes it.

## Node parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `tracking_mode` | `pid` | `pid` = closed-loop tracker; `legacy` = open-loop first-segment command. |
| `lookahead_min` | `0.45` | Minimum look-ahead distance (m). |
| `lookahead_time` | `0.9` | Speed-dependent look-ahead (s). |
| `lookahead_max` | `1.4` | Maximum look-ahead distance (m). |
| `angular_ki` | `0.55` | Bearing integral gain (1/s^2). |
| `angular_kd` | `0.10` | Bearing derivative gain (s). |
| `speed_kp` | `0.55` | Speed proportional gain. |
| `speed_ki` | `1.20` | Speed integral gain (1/s). |
| `odom_timeout` | `0.5` | Maximum odometry age in PID mode (s). |

Example:

```bash
python tinynav/platforms/cmd_vel_control.py --ros-args -p tracking_mode:=pid
python tinynav/platforms/cmd_vel_control.py --ros-args -p tracking_mode:=legacy
```

## Offline checks

No ROS installation is required (minimal ROS stand-ins are installed by the
test module when `rclpy` is missing):

```bash
python -m unittest tests.test_pid_tracker -v
uvx ruff check ./tinynav
```

The 25 tests cover: reference reconstruction, projection signs, lateral and
heading error signs, rotate-in-place gate, speed PID and integral clamp,
missing speed measurement, minimum-speed semantics, reverse and rotation-only
paths, world-origin invariance, closed-loop single-plan tracking versus the
legacy controller, legacy command reproduction, rotation path at a far world
origin, timestamp epoch invariance, stale odometry/path handling, pause and
navigation gates, and camera-offset pose conversion.

### Closed-loop offline results

`run_single_plan` in `tests/test_pid_tracker.py` steps a planar unicycle at
12 Hz for one published plan (0.5 m/s unless noted). The robot starts 0.25 m
left of the path and 0.12 rad off heading, odometry speed carries a 0.9 speed
gain bias and the yaw rate carries the listed gain bias. Values are lateral
error to the reference: RMSE / final (m).

| Plan | Yaw gain | Legacy RMSE / final | PID RMSE / final |
| --- | ---: | ---: | ---: |
| straight, 0.5 m/s | 0.85 | 0.331 / 0.403 | 0.194 / 0.032 |
| arc 0.3 rad/s, 0.5 m/s | 0.85 | 0.276 / 0.262 | 0.179 / 0.004 |
| arc -0.5 rad/s, 0.3 m/s | 0.90 | 0.251 / 0.203 | 0.195 / 0.019 |
| arc 0.2 rad/s, 0.8 m/s | 0.90 | 0.355 / 0.432 | 0.180 / 0.014 |
| arc 0.3 rad/s, 0.5 m/s | 1.00 | 0.305 / 0.338 | 0.181 / 0.011 |
| arc 0.6 rad/s, 0.3 m/s | 0.90 | 0.164 / 0.007 | 0.163 / 0.024 |

In a randomized sweep of 300 single-plan draws (v in [0.1, 1.0] m/s, w in
[-0.75, 0.75] rad/s, yaw gain in [0.7, 1.3], speed gain in [0.7, 1.2], lateral
offset within +/-0.3 m, heading offset within +/-0.3 rad) all commands stayed
finite; the PID tracker had lower lateral RMSE in 248 of 300 draws, mean RMSE
0.111 m versus 0.185 m for the legacy command, mean final lateral error
0.052 m, maximum final lateral error 0.254 m.

When the planner replans from the current pose every 0.125 s (as in
navigation), both controllers stay within a few millimetres of the latest
plan; the PID tracker adds feedback activity of a few mrad/s.

Limitations: these are planar unicycle simulations with constant-speed
constant-turn plans. They omit tire slip, SLAM jumps, obstacle changes and
planner switching between arcs. Validate in simulation before hardware.

## Disclosure

Implemented with AI assistance (OpenCode coding agent) and reviewed/tested
locally by the contributor.
