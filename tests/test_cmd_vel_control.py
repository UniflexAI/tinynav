import math
import time
import numpy as np
import pytest
from tinynav.core.control import (
    T_ROBOT_TO_CAMERA,
    ControllerConfig,
    PathTrackerController,
    wrap_angle,
)


def _robot_se2_to_cam_se3(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T_robot = np.array(
        [
            [c, -s, 0.0, x],
            [s, c, 0.0, y],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T_robot @ np.linalg.inv(T_ROBOT_TO_CAMERA)


def _build_arc_path_cam(
    x0: float, y0: float, yaw0: float, v: float, w: float, n_poses: int = 4, dt_seg: float = 1.0
) -> list[np.ndarray]:
    poses = []
    x, y, yaw = x0, y0, yaw0
    poses.append(_robot_se2_to_cam_se3(x, y, yaw))
    for _ in range(n_poses - 1):
        if abs(w) < 1e-6:
            x += v * math.cos(yaw) * dt_seg
            y += v * math.sin(yaw) * dt_seg
        else:
            dth = w * dt_seg
            r = v / w
            x += r * (math.sin(yaw + dth) - math.sin(yaw))
            y += r * (math.cos(yaw) - math.cos(yaw + dth))
            yaw = wrap_angle(yaw + dth)
        poses.append(_robot_se2_to_cam_se3(x, y, yaw))
    return poses


def _transform_world(T_cam: np.ndarray, T_world: np.ndarray) -> np.ndarray:
    return T_world @ T_cam


def _run_closed_loop_sim(
    mode: str,
    v_ref: float,
    w_ref: float,
    init_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    v_gain: float = 1.0,
    w_gain: float = 1.0,
    w_bias: float = 0.0,
    duration_s: float = 4.0,
    ctrl_dt: float = 1.0 / 12.0,
) -> tuple[float, float]:
    """Simulate a unicycle tracking a constant-curvature arc; return (rms_cte, final_cte)."""
    cfg = ControllerConfig(mode=mode, max_forward_speed=1.0, max_angular_speed=0.75)
    ctrl = PathTrackerController(cfg)

    # True robot starts at init_offset relative to reference start (0, 0, 0)
    x, y, yaw = init_offset
    ref_path = _build_arc_path_cam(0.0, 0.0, 0.0, v_ref, w_ref, n_poses=6, dt_seg=1.0)
    ctrl.update_odometry(_robot_se2_to_cam_se3(x, y, yaw), stamp_s=0.0)
    ctrl.update_path(ref_path)

    # Precompute dense reference points for exact cross-track error measurement
    n_dense = 400
    ref_pts = []
    rx, ry, ryaw = 0.0, 0.0, 0.0
    dense_dt = (5.0) / n_dense
    for _ in range(n_dense + 1):
        ref_pts.append((rx, ry))
        rx += v_ref * math.cos(ryaw) * dense_dt
        ry += v_ref * math.sin(ryaw) * dense_dt
        ryaw += w_ref * dense_dt
    ref_pts_arr = np.array(ref_pts, dtype=np.float64)

    n_steps = int(round(duration_s / ctrl_dt))
    ctes = []
    t = 0.0
    for _ in range(n_steps):
        vx_cmd, vyaw_cmd = ctrl.compute_command(now_s=t)
        v_actual = vx_cmd * v_gain
        w_actual = vyaw_cmd * w_gain + w_bias

        # Integrate plant kinematics with substeps
        sub = 4
        sdt = ctrl_dt / sub
        for _ in range(sub):
            x += v_actual * math.cos(yaw) * sdt
            y += v_actual * math.sin(yaw) * sdt
            yaw = wrap_angle(yaw + w_actual * sdt)
        t += ctrl_dt
        ctrl.update_odometry(_robot_se2_to_cam_se3(x, y, yaw), stamp_s=t)

        dists = np.hypot(ref_pts_arr[:, 0] - x, ref_pts_arr[:, 1] - y)
        ctes.append(float(np.min(dists)))

    rms_cte = float(np.sqrt(np.mean(np.square(ctes))))
    return rms_cte, ctes[-1]


@pytest.mark.parametrize("mode", ["open_loop", "pid", "mpc"])
def test_world_origin_invariance_forward_and_in_place_turn(mode: str):
    """Shifting and rotating the world frame must produce identical commands."""
    # Forward curved arc
    path = _build_arc_path_cam(0.0, 0.0, 0.0, v=0.6, w=0.25, n_poses=4)
    odom = _robot_se2_to_cam_se3(0.05, -0.12, 0.08)

    # Large world translation + arbitrary yaw rotation (tests cancellation bug #295)
    c, s = math.cos(1.23), math.sin(1.23)
    T_world = np.array(
        [
            [c, -s, 0.0, 12345.67],
            [s, c, 0.0, -98765.43],
            [0.0, 0.0, 1.0, 42.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    c1 = PathTrackerController(ControllerConfig(mode=mode))
    c1.update_odometry(odom, stamp_s=1.0)
    c1.update_path(path)
    cmd1 = c1.compute_command(now_s=1.0)

    c2 = PathTrackerController(ControllerConfig(mode=mode))
    c2.update_odometry(_transform_world(odom, T_world), stamp_s=1.0)
    c2.update_path([_transform_world(p, T_world) for p in path])
    cmd2 = c2.compute_command(now_s=1.0)

    assert cmd1 == pytest.approx(cmd2, abs=1e-6)

    # Zero-translation in-place turn
    turn_path = [_robot_se2_to_cam_se3(0.0, 0.0, 0.0), _robot_se2_to_cam_se3(0.0, 0.0, 0.6)]
    turn_odom = _robot_se2_to_cam_se3(0.0, 0.0, 0.0)

    t1 = PathTrackerController(ControllerConfig(mode=mode))
    t1.update_odometry(turn_odom, stamp_s=1.0)
    t1.update_path(turn_path)
    tcmd1 = t1.compute_command(now_s=1.0)

    t2 = PathTrackerController(ControllerConfig(mode=mode))
    t2.update_odometry(_transform_world(turn_odom, T_world), stamp_s=1.0)
    t2.update_path([_transform_world(p, T_world) for p in turn_path])
    tcmd2 = t2.compute_command(now_s=1.0)

    assert tcmd1 == pytest.approx(tcmd2, abs=1e-6)
    assert tcmd1[0] == pytest.approx(0.0, abs=1e-6)
    assert tcmd1[1] > 0.2


@pytest.mark.parametrize("mode", ["open_loop", "pid", "mpc"])
def test_timestamp_shift_invariance(mode: str):
    """Shifting all timestamps by a constant offset must yield identical commands."""
    path = _build_arc_path_cam(0.0, 0.0, 0.0, v=0.5, w=0.2, n_poses=4)
    odom1 = _robot_se2_to_cam_se3(0.0, 0.0, 0.0)
    odom2 = _robot_se2_to_cam_se3(0.05, 0.01, 0.02)

    offset = 10000.0
    c1 = PathTrackerController(ControllerConfig(mode=mode))
    c1.update_odometry(odom1, stamp_s=1.0)
    c1.update_odometry(odom2, stamp_s=1.1)
    c1.update_path(path)
    cmd1 = c1.compute_command(now_s=1.1)

    c2 = PathTrackerController(ControllerConfig(mode=mode))
    c2.update_odometry(odom1, stamp_s=1.0 + offset)
    c2.update_odometry(odom2, stamp_s=1.1 + offset)
    c2.update_path(path)
    cmd2 = c2.compute_command(now_s=1.1 + offset)

    assert cmd1 == pytest.approx(cmd2, abs=1e-9)


def test_odometry_speed_estimate_with_paired_jitter():
    """Odometry arriving in jittery pairs must still estimate 0.60 m/s from header stamps."""
    ctrl = PathTrackerController(ControllerConfig(mode="pid"))
    # 41 poses at 0.60 m/s, 60 ms header spacing (dx = 0.036 m), delivered in paired bursts
    for i in range(41):
        stamp = 0.060 * i
        T_cam = _robot_se2_to_cam_se3(0.036 * i, 0.0, 0.0)
        ctrl.update_odometry(T_cam, stamp_s=stamp)
        # Also simulate a duplicate zero-dt packet occasionally
        if i % 5 == 0:
            ctrl.update_odometry(T_cam, stamp_s=stamp)

    v_est, w_est = ctrl.estimated_velocity
    assert v_est == pytest.approx(0.60, abs=0.02)
    assert w_est == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("mode", ["open_loop", "pid", "mpc"])
def test_reverse_segment_preserves_fixed_reverse_vocabulary(mode: str):
    path = [_robot_se2_to_cam_se3(0.0, 0.0, 0.0), _robot_se2_to_cam_se3(-0.5, 0.0, 0.0)]
    ctrl = PathTrackerController(ControllerConfig(mode=mode, fixed_reverse_speed=0.3))
    ctrl.update_odometry(_robot_se2_to_cam_se3(0.0, 0.0, 0.0), stamp_s=0.0)
    ctrl.update_path(path)
    vx, vyaw = ctrl.compute_command(now_s=0.0)
    assert vx == pytest.approx(-0.3)
    assert vyaw == pytest.approx(0.0)


@pytest.mark.parametrize("mode", ["pid", "mpc"])
def test_closed_loop_beats_open_loop_on_initial_lateral_and_heading_error(mode: str):
    """PID and MPC must converge to a curved arc from initial lateral/heading error."""
    ol_rms, ol_final = _run_closed_loop_sim(
        "open_loop", v_ref=0.6, w_ref=0.2, init_offset=(0.0, 0.25, math.radians(-15.0))
    )
    cl_rms, cl_final = _run_closed_loop_sim(
        mode, v_ref=0.6, w_ref=0.2, init_offset=(0.0, 0.25, math.radians(-15.0))
    )
    assert cl_rms < 0.6 * ol_rms
    assert cl_final < 0.05


@pytest.mark.parametrize("mode", ["pid", "mpc"])
def test_closed_loop_rejects_actuator_gain_mismatch_and_yaw_bias(mode: str):
    """PID and MPC must reject gain mismatch + constant yaw disturbance."""
    ol_rms, _ = _run_closed_loop_sim(
        "open_loop", v_ref=0.6, w_ref=0.2, v_gain=0.85, w_gain=0.8, w_bias=-0.06
    )
    cl_rms, cl_final = _run_closed_loop_sim(
        mode, v_ref=0.6, w_ref=0.2, v_gain=0.85, w_gain=0.8, w_bias=-0.06
    )
    assert cl_rms < 0.35 * ol_rms
    assert cl_final < 0.12


def test_mpc_solve_latency_and_bounds():
    """MPC must respect velocity bounds and run well under real-time budget (< 5 ms/step)."""
    cfg = ControllerConfig(mode="mpc", max_forward_speed=0.8, max_angular_speed=0.6)
    ctrl = PathTrackerController(cfg)
    path = _build_arc_path_cam(0.0, 0.0, 0.0, v=0.7, w=0.35, n_poses=4)
    ctrl.update_odometry(_robot_se2_to_cam_se3(0.0, -0.2, 0.1), stamp_s=0.0)
    ctrl.update_path(path)

    # Warm up + time 50 iterations
    ctrl.compute_command(now_s=0.0)
    t0 = time.perf_counter()
    for i in range(50):
        vx, vyaw = ctrl.compute_command(now_s=0.08 * (i + 1))
        assert 0.0 <= vx <= cfg.max_forward_speed + 1e-9
        assert -cfg.max_angular_speed - 1e-9 <= vyaw <= cfg.max_angular_speed + 1e-9
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    assert avg_ms < 5.0, f"MPC too slow: {avg_ms:.2f} ms/step"


def test_reset_clears_pid_integrators():
    ctrl = PathTrackerController(ControllerConfig(mode="pid"))
    path = _build_arc_path_cam(0.0, 0.0, 0.0, v=0.6, w=0.2, n_poses=4)
    ctrl.update_odometry(_robot_se2_to_cam_se3(0.0, 0.2, 0.0), stamp_s=0.0)
    ctrl.update_path(path)
    for i in range(10):
        ctrl.compute_command(now_s=0.1 * i)
    assert abs(ctrl._yaw_integral) > 0.0
    ctrl.reset()
    assert ctrl._yaw_integral == 0.0
    assert ctrl._v_integral == 0.0


def test_invalid_controller_mode_raises():
    with pytest.raises(ValueError, match="Unsupported controller mode"):
        PathTrackerController(ControllerConfig(mode="unknown"))
