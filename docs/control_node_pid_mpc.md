# Control Node Closed-Loop PID & LTV-MPC Path Tracker

`tinynav/platforms/cmd_vel_control.py` now delegates path tracking and output-stage
conditioning to a ROS-free module, `tinynav/core/path_tracker.py`. The default mode
remains `legacy` so existing deployments keep identical open-loop behavior unless
closed-loop tracking is explicitly enabled.

## Architecture

```text
/planning/trajectory_path ──► PathReference (SE(3)->SE(2) invariant arc reconstruction)
                                       │
/slam/odometry ──► LatencyCompensator ─┼──► Controller (legacy | pid | mpc)
                                       │           │ (MPC timeout/NaN -> PID fallback)
                                       ▼           ▼
                                 OutputStage (stale safety, curvature-preserving
                                              ramps, min-speed engagement) ──► /cmd_vel
```

### Key Properties

- **Zero-regression default (`controller_mode:=legacy`):** Preserves existing open-loop
  first-segment behavior while fixing world-origin and epoch-shift numerical edge cases.
- **World-origin & timestamp-shift invariance:** Computes relative robot poses via
  `R1.T @ (p2 - p1)` (eliminating `1e-16` residuals that could flip zero-translation
  in-place turns to reverse) and integer-nanosecond waypoint deltas.
- **Continuous SE(2) arc reconstruction:** Reconstructs constant-curvature unicycle
  arcs from sparse 1.0 s planner poses (`step=10`, `planner_dt=0.1`).
- **Odometry latency compensation:** Propagates the latest odometry pose forward over
  `clip(now - odom_stamp, 0, max_latency_s)` using unicycle kinematics.
- **PID mode (`controller_mode:=pid`):** Speed-scheduled Kanayama/Stanley lateral +
  heading + longitudinal speed PID with conditional anti-windup, low-pass derivative
  filtering, curvature speed limiting, and smooth goal braking.
- **MPC mode (`controller_mode:=mpc`):** Pure-NumPy warm-started constrained unicycle
  LTV-MPC (`N=10`, `dt=0.1 s`) enforcing `ROBOT_CONFIG` velocity and acceleration
  bounds, penalizing tracking error and control jerk, with a hard wall-clock budget
  (`mpc_max_solve_ms`, default 8.0 ms) and automatic fallback to PID.
- **Hardware-aware output stage (active in `pid` and `mpc` modes):**
  - Minimum-speed engagement using `linear_engage_threshold` (resolves Unitree G1
    low-speed stall on short straight plans, #323).
  - Curvature-preserving yaw scaling during stale-path slowdown (#304) and forward
    acceleration ramps.
  - Stale-command suppression immediately after unpausing until a fresh plan arrives.

## Usage

```bash
# Default (existing open-loop behavior)
python3 -m tinynav.platforms.cmd_vel_control

# Closed-loop PID
python3 -m tinynav.platforms.cmd_vel_control --ros-args -p controller_mode:=pid

# Closed-loop constrained LTV-MPC (with automatic PID fallback)
python3 -m tinynav.platforms.cmd_vel_control --ros-args -p controller_mode:=mpc
```

## ROS 2 Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `controller_mode` | string | `legacy` | Tracking mode: `legacy`, `pid`, or `mpc`. |
| `enable_latency_compensation` | bool | `true` | Forward-propagate odometry pose by timestamp lag. |
| `max_latency_s` | float | `0.25` | Upper clamp on latency compensation window (s). |
| `enable_engage_floor` | bool | `true` | Engage `min_linear_vel` when target >= `linear_engage_threshold` (fixes G1 stall #323). |
| `preserve_stale_curvature` | bool | `true` | Scale yaw with ramped linear speed during stale slowdown (#304). |
| `preserve_accel_curvature` | bool | `true` | Scale yaw with ramped linear speed during forward acceleration. |
| `suppress_stale_after_pause` | bool | `true` | Hold zero after unpausing if stored path is already stale. |
| `mpc_horizon` | int | `10` | MPC prediction horizon steps (`0.1 s` each). |
| `mpc_max_solve_ms` | float | `8.0` | Hard wall-clock solve budget before falling back to PID (ms). |
| `pid_kp_lat`, `pid_ki_lat`, `pid_kd_lat` | float | `1.8`, `0.12`, `0.22` | Lateral cross-track PID gains. |
| `pid_kp_yaw`, `pid_ki_yaw`, `pid_kd_yaw` | float | `2.0`, `0.08`, `0.12` | Heading PID gains. |
| `pid_kp_v`, `pid_ki_v`, `pid_kd_v` | float | `1.0`, `0.12`, `0.04` | Longitudinal speed PID gains. |

Velocity bounds (`min_linear_vel`, `max_linear_vel`, `min_angular_vel`,
`max_angular_vel`) are inherited automatically from `ROBOT_CONFIG` (`ROBOT_TYPE=go2|b2|g1`).

## Offline Tests & End-to-End Benchmark

No ROS 2 installation is required to run the unit tests or benchmark:

```bash
python3 -m unittest -v tests/test_path_tracker.py
python3 -m tests.benchmark_path_tracker
```

All benchmark trials run at 12 Hz **through the real `OutputStage`** (including
acceleration ramps, minimum-speed deadbands, and stale-path protection). Results
measured on Python 3.13 / NumPy 2.5 (CPU only):

| Scenario | Mode | RMS CTE (m) | Max CTE (m) | RMS Yaw (deg) | Goal Dist (m) | Time (s) | Yaw Jerk (rad/s^2) | Solve mean/p99 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Straight + 0.35m offset | legacy | 0.350 | 0.350 | 0.0 | 1.395 | n/a | 0.00 | 0.09 / 0.16 |
| 1. Straight + 0.35m offset | pid | 0.170 | 0.350 | 10.6 | 0.076 | 5.25 | 0.62 | 0.02 / 0.04 |
| 1. Straight + 0.35m offset | mpc | 0.187 | 0.350 | 7.9 | 0.069 | 4.33 | 0.53 | 1.95 / 6.31 |
| 2. S-curve chicane | legacy | 1.289 | 2.974 | 97.5 | 4.023 | n/a | 0.38 | 0.08 / 0.13 |
| 2. S-curve chicane | pid | 0.044 | 0.100 | 3.3 | 0.075 | 5.25 | 1.62 | 0.02 / 0.04 |
| 2. S-curve chicane | mpc | 0.047 | 0.100 | 3.1 | 0.063 | 5.50 | 0.57 | 2.27 / 6.05 |
| 3. Tight 75-deg turn | legacy | 0.466 | 0.823 | 62.1 | 3.887 | n/a | 0.00 | 0.08 / 0.16 |
| 3. Tight 75-deg turn | pid | 0.046 | 0.100 | 3.9 | 0.075 | 4.50 | 1.77 | 0.03 / 0.05 |
| 3. Tight 75-deg turn | mpc | 0.050 | 0.100 | 4.7 | 0.064 | 4.42 | 0.60 | 3.22 / 7.27 |
| 4. Reverse 1.0m segment | legacy | 0.000 | 0.000 | 0.0 | 0.075 | 1.75 | 0.00 | 0.08 / 0.21 |
| 4. Reverse 1.0m segment | pid | 0.000 | 0.000 | 0.0 | 0.075 | 1.75 | 0.00 | 0.01 / 0.02 |
| 4. Reverse 1.0m segment | mpc | 0.000 | 0.000 | 0.0 | 0.075 | 1.75 | 0.00 | 0.01 / 0.01 |
| 5. Noisy/100ms delay + 20% slow | legacy | 1.000 | 2.579 | 88.3 | 3.521 | n/a | 0.37 | 0.09 / 0.18 |
| 5. Noisy/100ms delay + 20% slow | pid | 0.085 | 0.199 | 6.7 | 0.060 | 5.92 | 1.69 | 0.02 / 0.03 |
| 5. Noisy/100ms delay + 20% slow | mpc | 0.090 | 0.199 | 5.4 | 0.071 | 5.92 | 0.66 | 3.04 / 7.71 |
| 6. Late replan on turn (#304) | legacy | 0.196 | 0.618 | 24.3 | 1.499 | n/a | 0.64 | 0.09 / 0.17 |
| 6. Late replan on turn (#304) | pid | 0.006 | 0.009 | 0.9 | 0.054 | 4.42 | 0.62 | 0.02 / 0.04 |
| 6. Late replan on turn (#304) | mpc | 0.003 | 0.006 | 0.9 | 0.078 | 4.50 | 0.47 | 1.78 / 4.09 |
| 7. G1 0.70m straight (#323) | legacy | 0.000 | 0.000 | 0.0 | 0.683 | n/a | 0.00 | 0.09 / 0.16 |
| 7. G1 0.70m straight (#323) | pid | 0.000 | 0.000 | 0.0 | 0.067 | 3.08 | 0.00 | 0.02 / 0.03 |
| 7. G1 0.70m straight (#323) | mpc | 0.000 | 0.000 | 0.0 | 0.067 | 3.08 | 0.00 | 0.88 / 2.29 |

## Limitations

- Validated offline via kinematic closed-loop simulation and unit tests; not yet
  tested on physical Unitree Go2/B2/G1 hardware or a Jetson Orin ROS 2 stack.
- On physical humanoids (G1), low-speed engagement and gait transitions should be
  verified in a safe open area before enabling `pid` or `mpc` by default.
