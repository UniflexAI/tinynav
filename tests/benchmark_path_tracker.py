"""End-to-end closed-loop benchmark comparing legacy, PID, and LTV-MPC controllers.

All trials run through the real 12 Hz OutputStage (acceleration limits, minimum-
speed locks, and stale-path handling) so scores reflect actual published /cmd_vel.
"""

from __future__ import annotations

import numpy as np

from tinynav.core.path_tracker import (
    OdometryState,
    PathTracker,
    Pose2D,
    TrackerConfig,
    pose2d_to_cam_matrix,
    propagate_pose_unicycle,
    wrap_angle,
)
from tinynav.core.robot_specs import G1_CONFIG, GO2_CONFIG


def _arc_poses(start: Pose2D, v: float, w: float, n_poses: int = 5, seg_dt: float = 1.0):
    poses = []
    cur = start
    for _ in range(n_poses):
        poses.append(pose2d_to_cam_matrix(cur))
        cur = propagate_pose_unicycle(cur, v, w, seg_dt)
    return poses


def _s_curve_poses():
    poses = []
    cur = Pose2D(0.0, 0.0, 0.0)
    segments = [(0.55, 0.35), (0.55, 0.35), (0.55, -0.35), (0.55, -0.35), (0.55, 0.0)]
    poses.append(pose2d_to_cam_matrix(cur))
    for v, w in segments:
        cur = propagate_pose_unicycle(cur, v, w, 1.0)
        poses.append(pose2d_to_cam_matrix(cur))
    return poses


def _tight_turn_poses():
    poses = []
    cur = Pose2D(0.0, 0.0, 0.0)
    segments = [(0.6, 0.0), (0.5, 0.65), (0.5, 0.65), (0.6, 0.0)]
    poses.append(pose2d_to_cam_matrix(cur))
    for v, w in segments:
        cur = propagate_pose_unicycle(cur, v, w, 1.0)
        poses.append(pose2d_to_cam_matrix(cur))
    return poses


def run_scenario(
    name: str,
    poses: list[np.ndarray],
    start_pose: Pose2D,
    mode: str,
    robot_cfg=GO2_CONFIG,
    duration_s: float = 8.0,
    rate_hz: float = 12.0,
    odom_delay_s: float = 0.0,
    gain_v: float = 1.0,
    gain_w: float = 1.0,
    noise_xy: float = 0.0,
    noise_yaw: float = 0.0,
    stale_window: tuple[float, float] | None = None,
    seed: int = 7,
) -> dict:
    rng = np.random.default_rng(seed)
    cfg = TrackerConfig.from_robot_config(robot_cfg, mode=mode)
    tracker = PathTracker(cfg)
    tracker.set_path(poses)
    ref = tracker.reference
    assert ref is not None

    dt = 1.0 / rate_hz
    n_steps = int(round(duration_s * rate_hz))
    delay_steps = int(round(odom_delay_s * rate_hz))

    true_pose = start_pose
    true_v, true_w = 0.0, 0.0
    hist = []
    ctes, yaws, d_vs, d_ws, solve_ms = [], [], [], [], []
    prev_v, prev_w = 0.0, 0.0
    time_to_goal: float | None = None

    for step in range(n_steps):
        t_s = step * dt
        now_ns = int(t_s * 1e9)
        hist.append((true_pose, true_v, true_w, now_ns))
        p_d, v_d, w_d, t_d = hist[max(0, len(hist) - 1 - delay_steps)]
        meas = Pose2D(
            x=p_d.x + (float(rng.normal(0.0, noise_xy)) if noise_xy > 0 else 0.0),
            y=p_d.y + (float(rng.normal(0.0, noise_xy)) if noise_xy > 0 else 0.0),
            yaw=wrap_angle(p_d.yaw + (float(rng.normal(0.0, noise_yaw)) if noise_yaw > 0 else 0.0)),
        )
        odom = OdometryState(pose=meas, vx=v_d, vyaw=w_d, stamp_ns=t_d, valid=True)

        path_age = 0.05
        if stale_window is not None and stale_window[0] <= t_s <= stale_window[1]:
            path_age = 0.45 + (t_s - stale_window[0])

        cmd = tracker.step_output(
            odom=odom,
            dt=dt,
            path_age_s=path_age,
            path_period_ema=0.12,
            paused=False,
            now_ns=now_ns,
        )
        d_vs.append((cmd.vx - prev_v) / dt)
        d_ws.append((cmd.vyaw - prev_w) / dt)
        prev_v, prev_w = cmd.vx, cmd.vyaw
        solve_ms.append(cmd.solve_time_ms)

        true_v = cmd.vx * gain_v
        true_w = cmd.vyaw * gain_w
        true_pose = propagate_pose_unicycle(true_pose, true_v, true_w, dt)

        _, _, e_lat, e_yaw, _, d_goal = ref.project(true_pose)
        ctes.append(abs(e_lat))
        yaws.append(abs(e_yaw))
        if d_goal < 0.08:
            time_to_goal = (step + 1) * dt
            break

    _, _, _, _, _, final_dist = ref.project(true_pose)
    return {
        'scenario': name,
        'mode': mode,
        'rms_cte': float(np.sqrt(np.mean(np.square(ctes)))),
        'max_cte': float(np.max(ctes)),
        'rms_yaw_deg': float(np.rad2deg(np.sqrt(np.mean(np.square(yaws))))),
        'final_dist': float(final_dist),
        'ttg': time_to_goal,
        'rms_dw': float(np.sqrt(np.mean(np.square(d_ws)))),
        'mean_ms': float(np.mean(solve_ms)),
        'p99_ms': float(np.percentile(solve_ms, 99)),
    }


def main() -> None:
    scenarios = [
        ('1. Straight + 0.35m offset', _arc_poses(Pose2D(0, 0, 0), 0.5, 0.0, 6), Pose2D(0.0, 0.35, 0.0), {}),
        ('2. S-curve chicane', _s_curve_poses(), Pose2D(0.0, -0.10, 0.05), {'duration_s': 10.0}),
        ('3. Tight 75-deg turn', _tight_turn_poses(), Pose2D(0.0, 0.10, -0.05), {'duration_s': 9.0}),
        (
            '4. Reverse 1.0m segment',
            [pose2d_to_cam_matrix(Pose2D(x, 0.0, 0.0)) for x in (0.0, -0.5, -1.0)],
            Pose2D(0.0, 0.0, 0.0),
            {'duration_s': 5.0},
        ),
        (
            '5. Noisy/100ms delay + 20% slow',
            _s_curve_poses(),
            Pose2D(0.0, 0.20, -0.10),
            {'duration_s': 11.0, 'odom_delay_s': 0.10, 'gain_v': 0.80, 'gain_w': 0.85, 'noise_xy': 0.015, 'noise_yaw': 0.015},
        ),
        (
            '6. Late replan on turn (#304)',
            _arc_poses(Pose2D(0, 0, 0), 0.55, 0.40, 5),
            Pose2D(0.0, 0.0, 0.0),
            {'duration_s': 7.0, 'stale_window': (1.5, 1.85)},
        ),
        (
            '7. G1 0.70m straight (#323)',
            [pose2d_to_cam_matrix(Pose2D(x, 0.0, 0.0)) for x in (0.0167, 0.1833, 0.3500, 0.5167, 0.6833)],
            Pose2D(0.0, 0.0, 0.0),
            {'robot_cfg': G1_CONFIG, 'duration_s': 6.0},
        ),
    ]

    print('| Scenario | Mode | RMS CTE (m) | Max CTE (m) | RMS Yaw (deg) | Goal Dist (m) | Time (s) | Yaw Jerk (rad/s^2) | Solve mean/p99 (ms) |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, poses, start, kwargs in scenarios:
        for mode in ('legacy', 'pid', 'mpc'):
            r = run_scenario(name, poses, start, mode, **kwargs)
            ttg_s = f"{r['ttg']:.2f}" if r['ttg'] is not None else 'n/a'
            print(
                f"| {name} | {mode} | {r['rms_cte']:.3f} | {r['max_cte']:.3f} | "
                f"{r['rms_yaw_deg']:.1f} | {r['final_dist']:.3f} | {ttg_s} | "
                f"{r['rms_dw']:.2f} | {r['mean_ms']:.2f} / {r['p99_ms']:.2f} |"
            )


if __name__ == '__main__':
    main()
