"""Unit and closed-loop regression tests for tinynav.core.path_tracker (ROS-free)."""

import math
import unittest

import numpy as np

from tinynav.core.path_tracker import (
    OdometryState,
    PathTracker,
    Pose2D,
    TrackerConfig,
    pose2d_to_cam_matrix,
    propagate_pose_unicycle,
    relative_robot_pose,
    segment_dt_from_stamps_ns,
    wrap_angle,
)
from tinynav.core.robot_specs import B2_CONFIG, G1_CONFIG, GO2_CONFIG


def make_arc_path_poses(
    start: Pose2D,
    v: float,
    w: float,
    n_poses: int = 5,
    seg_dt: float = 1.0,
) -> list[np.ndarray]:
    """Generate sparse camera pose matrices spaced by seg_dt along a constant (v, w) arc."""
    poses = []
    cur = start
    for _ in range(n_poses):
        poses.append(pose2d_to_cam_matrix(cur))
        cur = propagate_pose_unicycle(cur, v, w, seg_dt)
    return poses


def make_polyline_path(points: list[tuple[float, float]]) -> list[np.ndarray]:
    """Build camera pose matrices from 2D waypoints with tangent headings."""
    poses = []
    for i, (x, y) in enumerate(points):
        if i < len(points) - 1:
            nx, ny = points[i + 1]
            yaw = math.atan2(ny - y, nx - x)
        else:
            px, py = points[i - 1]
            yaw = math.atan2(y - py, x - px)
        poses.append(pose2d_to_cam_matrix(Pose2D(x, y, yaw)))
    return poses


def simulate_closed_loop(
    mode: str,
    path_poses: list[np.ndarray],
    start_pose: Pose2D,
    robot_cfg=GO2_CONFIG,
    duration_s: float = 8.0,
    rate_hz: float = 12.0,
    odom_delay_s: float = 0.0,
    actuator_gain_v: float = 1.0,
    actuator_gain_w: float = 1.0,
    noise_xy: float = 0.0,
    noise_yaw: float = 0.0,
    seed: int = 42,
) -> dict:
    """Run closed-loop unicycle simulation through the real 12 Hz OutputStage."""
    rng = np.random.default_rng(seed)
    cfg = TrackerConfig.from_robot_config(robot_cfg, mode=mode)
    tracker = PathTracker(cfg)
    tracker.set_path(path_poses)
    ref = tracker.reference
    assert ref is not None

    dt = 1.0 / rate_hz
    n_steps = int(round(duration_s * rate_hz))
    delay_steps = int(round(odom_delay_s * rate_hz))

    true_pose = start_pose
    true_vx = 0.0
    true_vyaw = 0.0
    history: list[tuple[Pose2D, float, float, int]] = []

    ctes: list[float] = []
    yaw_errs: list[float] = []
    cmds: list[tuple[float, float]] = []
    solve_times: list[float] = []

    for step in range(n_steps):
        now_ns = int(step * dt * 1e9)
        history.append((true_pose, true_vx, true_vyaw, now_ns))
        src_idx = max(0, len(history) - 1 - delay_steps)
        p_del, v_del, w_del, t_del = history[src_idx]

        meas_pose = Pose2D(
            x=p_del.x + float(rng.normal(0.0, noise_xy)) if noise_xy > 0 else p_del.x,
            y=p_del.y + float(rng.normal(0.0, noise_xy)) if noise_xy > 0 else p_del.y,
            yaw=wrap_angle(p_del.yaw + float(rng.normal(0.0, noise_yaw))) if noise_yaw > 0 else p_del.yaw,
        )
        odom = OdometryState(pose=meas_pose, vx=v_del, vyaw=w_del, stamp_ns=t_del, valid=True)

        cmd = tracker.step_output(
            odom=odom,
            dt=dt,
            path_age_s=0.05,
            path_period_ema=0.12,
            paused=False,
            now_ns=now_ns,
        )
        cmds.append((cmd.vx, cmd.vyaw))
        solve_times.append(cmd.solve_time_ms)

        # Plant with actuator gain mismatch
        true_vx = cmd.vx * actuator_gain_v
        true_vyaw = cmd.vyaw * actuator_gain_w
        true_pose = propagate_pose_unicycle(true_pose, true_vx, true_vyaw, dt)

        _, _, e_lat, e_yaw, _, dist_goal = ref.project(true_pose)
        ctes.append(abs(e_lat))
        yaw_errs.append(abs(e_yaw))
        if dist_goal < 0.08:
            break

    _, _, _, _, _, final_dist = ref.project(true_pose)
    arr_cte = np.array(ctes)
    arr_yaw = np.array(yaw_errs)
    return {
        'rms_cte': float(np.sqrt(np.mean(arr_cte ** 2))),
        'max_cte': float(np.max(arr_cte)),
        'rms_yaw_deg': float(np.rad2deg(np.sqrt(np.mean(arr_yaw ** 2)))),
        'final_dist': float(final_dist),
        'steps': len(cmds),
        'cmds': cmds,
        'mean_ms': float(np.mean(solve_times)),
        'max_ms': float(np.max(solve_times)),
        'fallbacks': tracker.mpc_fallback_count,
    }


class TestPathTracker(unittest.TestCase):
    def test_world_origin_invariance_inplace_turn(self):
        T1 = pose2d_to_cam_matrix(Pose2D(0.0, 0.0, 0.0))
        T2 = pose2d_to_cam_matrix(Pose2D(0.0, 0.0, 0.5))
        p0, R0 = relative_robot_pose(T1, T2)

        # Shift world origin by 10,000 m
        T1_shift = T1.copy()
        T2_shift = T2.copy()
        T1_shift[:3, 3] += np.array([10000.0, -7500.0, 250.0])
        T2_shift[:3, 3] += np.array([10000.0, -7500.0, 250.0])
        p1, R1 = relative_robot_pose(T1_shift, T2_shift)

        np.testing.assert_allclose(p0, p1, atol=1e-12)
        np.testing.assert_allclose(R0, R1, atol=1e-12)

        # Must never flip to reverse in any mode
        for mode in ('legacy', 'pid', 'mpc'):
            tracker = PathTracker(TrackerConfig(mode=mode))
            tracker.set_path([T1_shift, T2_shift])
            odom = OdometryState(pose=Pose2D(10000.0, -7500.0, 0.0))
            cmd = tracker.compute_command(odom, dt=1.0 / 12.0)
            self.assertGreaterEqual(cmd.vx, 0.0, f'Mode {mode} flipped to reverse!')
            self.assertGreater(cmd.vyaw, 0.0, f'Mode {mode} failed to turn CCW!')

    def test_timestamp_epoch_shift_invariance(self):
        stamps_a = [0, 500_000_000, 1_000_000_000]
        epoch = 1_767_000_000_000_000_000
        stamps_b = [t + epoch for t in stamps_a]
        dt_a = segment_dt_from_stamps_ns(stamps_a, 0, 1, 1.0)
        dt_b = segment_dt_from_stamps_ns(stamps_b, 0, 1, 1.0)
        self.assertAlmostEqual(dt_a, 0.5, places=12)
        self.assertAlmostEqual(dt_a, dt_b, places=12)

        # Identical timestamps fall back to nominal default_dt
        self.assertEqual(segment_dt_from_stamps_ns([epoch, epoch], 0, 1, 1.0), 1.0)
        # 1 ms gap is valid even after Unix epoch shift
        self.assertAlmostEqual(
            segment_dt_from_stamps_ns([epoch, epoch + 1_000_000], 0, 1, 1.0),
            0.001,
            places=12,
        )

    def test_issue_323_g1_stall_regression(self):
        # G1 profile: min_linear_vel=0.20, goal 0.70 m ahead, planner picks 1/6 m/s straight path
        xs = [0.0167, 0.1833, 0.3500, 0.5167, 0.6833]
        poses = [pose2d_to_cam_matrix(Pose2D(x, 0.0, 0.0)) for x in xs]

        # Legacy reproduces issue #323: stays at 0.0 indefinitely
        res_legacy = simulate_closed_loop('legacy', poses, Pose2D(0.0, 0.0, 0.0), robot_cfg=G1_CONFIG, duration_s=6.0)
        self.assertTrue(all(vx == 0.0 for vx, _ in res_legacy['cmds']))

        # PID and MPC engage cleanly and reach the 0.70 m goal
        for mode in ('pid', 'mpc'):
            res = simulate_closed_loop(mode, poses, Pose2D(0.0, 0.0, 0.0), robot_cfg=G1_CONFIG, duration_s=6.0)
            self.assertGreater(max(vx for vx, _ in res['cmds']), 0.0, f'{mode} stalled on G1!')
            self.assertLess(res['final_dist'], 0.10, f'{mode} failed to reach G1 0.70 m goal!')

    def test_issue_304_stale_curvature_preservation(self):
        # Start at (0.50 m/s, 0.40 rad/s) -> turn radius 1.25 m
        # When path enters stale_slow_s, legacy drops yaw immediately to 0.20 while vx ramps to 0.45 (radius 2.25 m).
        # PID/MPC output stage scales yaw proportionally to actual ramped vx, keeping radius ~1.25 m.
        cfg_leg = TrackerConfig(mode='legacy')
        cfg_mpc = TrackerConfig(mode='mpc')
        t_leg = PathTracker(cfg_leg)
        t_mpc = PathTracker(cfg_mpc)
        t_leg.output_stage.prev_vx = 0.50
        t_mpc.output_stage.prev_vx = 0.50

        vx_l, w_l = t_leg.output_stage.apply(0.50, 0.40, dt=1.0 / 12.0, path_age_s=0.50, path_period_ema=0.12)
        vx_m, w_m = t_mpc.output_stage.apply(0.50, 0.40, dt=1.0 / 12.0, path_age_s=0.50, path_period_ema=0.12)

        self.assertAlmostEqual(vx_l, 0.45, places=3)
        self.assertAlmostEqual(w_l, 0.20, places=3)  # Legacy widens radius to 2.25 m
        self.assertAlmostEqual(vx_m, 0.45, places=3)
        self.assertAlmostEqual(vx_m / w_m, 1.25, places=2)  # Preserves 1.25 m turn radius!

    def test_pause_resume_suppresses_stale_command(self):
        tracker = PathTracker(TrackerConfig(mode='pid'))
        tracker.output_stage.on_resume()
        vx, vyaw = tracker.output_stage.apply(1.0, 0.0, dt=1.0 / 12.0, path_age_s=0.50, path_period_ema=0.12)
        self.assertEqual(vx, 0.0)
        self.assertEqual(vyaw, 0.0)

    def test_reverse_segment_and_clean_exit(self):
        poses = [
            pose2d_to_cam_matrix(Pose2D(0.0, 0.0, 0.0)),
            pose2d_to_cam_matrix(Pose2D(-0.5, 0.0, 0.0)),
            pose2d_to_cam_matrix(Pose2D(-1.0, 0.0, 0.0)),
        ]
        for mode in ('legacy', 'pid', 'mpc'):
            tracker = PathTracker(TrackerConfig(mode=mode))
            tracker.set_path(poses)
            odom = OdometryState(pose=Pose2D(0.0, 0.0, 0.0))
            cmd = tracker.step_output(odom, dt=1.0 / 12.0, path_age_s=0.05, path_period_ema=0.12)
            self.assertAlmostEqual(cmd.vx, -0.3, places=3)
            self.assertAlmostEqual(cmd.vyaw, 0.0, places=3)

            # Transition to forward: must not leak reverse command
            fwd = make_arc_path_poses(Pose2D(0.0, 0.0, 0.0), v=0.5, w=0.0, n_poses=3)
            tracker.set_path(fwd)
            cmd2 = tracker.step_output(odom, dt=1.0 / 12.0, path_age_s=0.05, path_period_ema=0.12)
            self.assertGreaterEqual(cmd2.vx, 0.0)

    def test_velocity_and_acceleration_limits_all_robots(self):
        poses = make_arc_path_poses(Pose2D(0.0, 0.0, 0.0), v=0.9, w=0.6, n_poses=5)
        for robot in (GO2_CONFIG, B2_CONFIG, G1_CONFIG):
            for mode in ('pid', 'mpc'):
                res = simulate_closed_loop(mode, poses, Pose2D(0.0, -0.25, 0.1), robot_cfg=robot, duration_s=4.0)
                for vx, vyaw in res['cmds']:
                    self.assertLessEqual(vx, robot.max_linear_vel + 1e-6)
                    self.assertGreaterEqual(vx, -0.3 - 1e-6)
                    self.assertLessEqual(abs(vyaw), robot.max_angular_vel + 1e-6)

    def test_mpc_timeout_fallback_to_pid(self):
        cfg = TrackerConfig(mode='mpc', mpc_max_solve_ms=1e-6)
        tracker = PathTracker(cfg)
        tracker.set_path(make_arc_path_poses(Pose2D(0.0, 0.0, 0.0), v=0.5, w=0.2, n_poses=4))
        odom = OdometryState(pose=Pose2D(0.0, 0.2, 0.0))
        cmd = tracker.compute_command(odom, dt=1.0 / 12.0)
        self.assertTrue(cmd.fallback_used)
        self.assertEqual(tracker.mpc_fallback_count, 1)
        self.assertTrue(math.isfinite(cmd.vx) and math.isfinite(cmd.vyaw))

    def test_closed_loop_beats_legacy_on_offset_and_arc(self):
        straight = make_arc_path_poses(Pose2D(0.0, 0.0, 0.0), v=0.5, w=0.0, n_poses=5)
        leg = simulate_closed_loop('legacy', straight, Pose2D(0.0, 0.35, 0.0), duration_s=8.0)
        pid = simulate_closed_loop('pid', straight, Pose2D(0.0, 0.35, 0.0), duration_s=8.0)
        mpc = simulate_closed_loop('mpc', straight, Pose2D(0.0, 0.35, 0.0), duration_s=8.0)

        self.assertLess(pid['rms_cte'], leg['rms_cte'] * 0.60)
        self.assertLess(mpc['rms_cte'], leg['rms_cte'] * 0.60)
        self.assertLess(pid['final_dist'], 0.10)
        self.assertLess(mpc['final_dist'], 0.10)

    def test_latency_compensation_improves_delayed_tracking(self):
        arc = make_arc_path_poses(Pose2D(0.0, 0.0, 0.0), v=0.6, w=0.35, n_poses=5)
        # Compare MPC with latency compensation on vs off under 150 ms odom delay
        def run(comp: bool) -> float:
            cfg = TrackerConfig.from_robot_config(GO2_CONFIG, mode='mpc', enable_latency_compensation=comp)
            tracker = PathTracker(cfg)
            tracker.set_path(arc)
            ref = tracker.reference
            assert ref is not None
            dt = 1.0 / 12.0
            true_pose = Pose2D(0.0, 0.15, 0.0)
            true_vx, true_w = 0.0, 0.0
            hist = []
            ctes = []
            for step in range(72):
                now_ns = int(step * dt * 1e9)
                hist.append((true_pose, true_vx, true_w, now_ns))
                p_d, v_d, w_d, t_d = hist[max(0, len(hist) - 3)]  # ~167 ms delay
                odom = OdometryState(pose=p_d, vx=v_d, vyaw=w_d, stamp_ns=t_d, valid=True)
                cmd = tracker.step_output(odom, dt=dt, path_age_s=0.05, path_period_ema=0.12, now_ns=now_ns)
                true_vx, true_w = cmd.vx, cmd.vyaw
                true_pose = propagate_pose_unicycle(true_pose, true_vx, true_w, dt)
                _, _, e_lat, _, _, d_goal = ref.project(true_pose)
                ctes.append(abs(e_lat))
                if d_goal < 0.08:
                    break
            return float(np.sqrt(np.mean(np.square(ctes))))

        cte_on = run(True)
        cte_off = run(False)
        self.assertLessEqual(cte_on, cte_off + 0.01)


if __name__ == '__main__':
    unittest.main()
