from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation as R


T_ROBOT_TO_CAMERA = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def camera_pose_to_robot_pose(T_cam: np.ndarray) -> np.ndarray:
    return np.asarray(T_cam, dtype=np.float64) @ T_ROBOT_TO_CAMERA


def relative_se3(T_from: np.ndarray, T_to: np.ndarray) -> np.ndarray:
    """Compute T_from^{-1} @ T_to without catastrophic cancellation at large origins."""
    R_from = T_from[:3, :3]
    dp = T_to[:3, 3] - T_from[:3, 3]
    T_rel = np.eye(4, dtype=np.float64)
    T_rel[:3, :3] = R_from.T @ T_to[:3, :3]
    T_rel[:3, 3] = R_from.T @ dp
    return T_rel


def se3_to_se2(T: np.ndarray) -> tuple[float, float, float]:
    x = float(T[0, 3])
    y = float(T[1, 3])
    yaw = float(math.atan2(T[1, 0], T[0, 0]))
    return x, y, yaw


def pose_to_matrix(x: float, y: float, z: float, qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = [x, y, z]
    return T


def _integrate_se2_arc(T_start: np.ndarray, v: float, w: float, tau: float) -> np.ndarray:
    """Integrate constant body-frame twist (v, w) from SE(3) pose T_start for duration tau."""
    if abs(w) < 1e-6:
        dx = v * tau
        dy = 0.0
        dtheta = 0.0
    else:
        dtheta = w * tau
        radius = v / w
        dx = radius * math.sin(dtheta)
        dy = radius * (1.0 - math.cos(dtheta))

    c = math.cos(dtheta)
    s = math.sin(dtheta)
    T_step = np.array(
        [
            [c, -s, 0.0, dx],
            [s, c, 0.0, dy],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T_start @ T_step


@dataclass
class ControllerConfig:
    mode: str = "pid"  # "open_loop", "pid", or "mpc"
    max_forward_speed: float = 1.0
    max_angular_speed: float = 0.75
    max_linear_acc: float = 0.6
    max_angular_acc: float = 0.8
    min_effective_linear_speed: float = 0.1
    min_effective_angular_speed: float = 0.1
    fixed_reverse_speed: float = 0.3
    force_turn_heading_threshold: float = math.radians(80.0)
    rotate_first_heading_threshold: float = 0.45
    planner_dt: float = 0.1
    path_pose_stride: int = 10
    lookahead_steps: int = 1

    # Odometry velocity estimation
    odom_vel_tau: float = 0.08
    odom_min_dt: float = 1e-3
    odom_max_dt: float = 1.0

    # PID parameters
    pid_lookahead_s: float = 0.35
    kp_x: float = 0.6
    kp_v: float = 0.5
    ki_v: float = 0.25
    kd_v: float = 0.02
    v_integral_limit: float = 0.35
    kp_yaw: float = 1.6
    ki_yaw: float = 0.2
    kd_yaw: float = 0.08
    k_cte: float = 1.5
    yaw_integral_limit: float = 0.4
    d_filter_alpha: float = 0.35

    # MPC parameters
    mpc_horizon: int = 10
    mpc_dt: float = 0.1
    mpc_iterations: int = 5
    mpc_q_x: float = 4.0
    mpc_q_y: float = 28.0
    mpc_q_yaw: float = 12.0
    mpc_q_terminal: float = 2.0
    mpc_r_v: float = 0.4
    mpc_r_w: float = 0.15
    mpc_rd_v: float = 0.8
    mpc_rd_w: float = 0.15
    mpc_damping: float = 1e-3


@dataclass
class _PathSegment:
    T_start: np.ndarray
    v_ref: float
    w_ref: float
    dt: float
    is_backward: bool
    is_in_place: bool
    heading_err: float


class PathTrackerController:
    """Closed-loop PID / LTV-MPC path tracker (with open-loop fallback) in robot SE(2)."""

    def __init__(self, config: ControllerConfig | None = None):
        self.config = config or ControllerConfig()
        if self.config.mode not in ("open_loop", "pid", "mpc"):
            raise ValueError(f"Unsupported controller mode: {self.config.mode!r}")

        self._robot_pose: np.ndarray | None = None
        self._last_odom_pose: np.ndarray | None = None
        self._last_odom_stamp: float | None = None
        self._odom_vx: float = 0.0
        self._odom_vyaw: float = 0.0
        self._has_odom_vel: bool = False

        self._path_poses: list[np.ndarray] = []
        self._segments: list[_PathSegment] = []
        self._path_total_time: float = 0.0

        # PID state
        self._v_integral: float = 0.0
        self._prev_v_err: float | None = None
        self._v_deriv_filt: float = 0.0
        self._yaw_integral: float = 0.0
        self._prev_yaw_err: float | None = None
        self._yaw_deriv_filt: float = 0.0
        self._last_compute_time: float | None = None

        # MPC warm-start state
        self._mpc_prev_u: np.ndarray | None = None
        self._last_cmd_v: float = 0.0
        self._last_cmd_w: float = 0.0

    @property
    def estimated_velocity(self) -> tuple[float, float]:
        return self._odom_vx, self._odom_vyaw

    def reset(self) -> None:
        """Reset integrators and warm-start state (e.g. on pause, stop, or deactivation)."""
        self._v_integral = 0.0
        self._prev_v_err = None
        self._v_deriv_filt = 0.0
        self._yaw_integral = 0.0
        self._prev_yaw_err = None
        self._yaw_deriv_filt = 0.0
        self._last_compute_time = None
        self._mpc_prev_u = None
        self._last_cmd_v = 0.0
        self._last_cmd_w = 0.0

    def update_odometry(self, T_cam: np.ndarray, stamp_s: float | None = None) -> None:
        """Update robot pose and header-timestamped body velocity estimate."""
        T_robot = camera_pose_to_robot_pose(T_cam)
        self._robot_pose = T_robot

        if stamp_s is not None:
            if self._last_odom_pose is not None and self._last_odom_stamp is not None:
                dt = float(stamp_s - self._last_odom_stamp)
                if self.config.odom_min_dt <= dt <= self.config.odom_max_dt:
                    T_rel = relative_se3(self._last_odom_pose, T_robot)
                    v_meas = float(T_rel[0, 3] / dt)
                    w_meas = float(math.atan2(T_rel[1, 0], T_rel[0, 0]) / dt)
                    if not self._has_odom_vel:
                        self._odom_vx = v_meas
                        self._odom_vyaw = w_meas
                        self._has_odom_vel = True
                    else:
                        alpha = 1.0 - math.exp(-dt / max(self.config.odom_vel_tau, 1e-3))
                        self._odom_vx = (1.0 - alpha) * self._odom_vx + alpha * v_meas
                        self._odom_vyaw = (1.0 - alpha) * self._odom_vyaw + alpha * w_meas
                    self._last_odom_pose = T_robot
                    self._last_odom_stamp = float(stamp_s)
                elif dt > self.config.odom_max_dt:
                    # Gap too large: re-anchor without corrupting velocity estimate.
                    self._last_odom_pose = T_robot
                    self._last_odom_stamp = float(stamp_s)
                    self._has_odom_vel = False
                # Duplicate or paired zero-dt packets (dt < odom_min_dt) are ignored for
                # velocity differentiation so delivery jitter does not spike the speed estimate.
            else:
                self._last_odom_pose = T_robot
                self._last_odom_stamp = float(stamp_s)

    def update_path(self, cam_poses: list[np.ndarray]) -> None:
        """Store a new planner path (list of 4x4 camera SE(3) poses in world frame)."""
        if len(cam_poses) < 2:
            self._path_poses = []
            self._segments = []
            self._path_total_time = 0.0
            return

        robot_poses = [camera_pose_to_robot_pose(T) for T in cam_poses]
        self._path_poses = robot_poses
        dt_seg = self.config.planner_dt * self.config.path_pose_stride
        segments: list[_PathSegment] = []

        for i in range(len(robot_poses) - 1):
            T1 = robot_poses[i]
            T2 = robot_poses[i + 1]
            T_rel = relative_se3(T1, T2)
            dx = float(T_rel[0, 3])
            dy = float(T_rel[1, 3])
            dtheta = float(math.atan2(T_rel[1, 0], T_rel[0, 0]))
            chord = math.hypot(dx, dy)

            if chord < 1e-4:
                is_in_place = True
                is_backward = False
                heading_err = dtheta
                v_ref = 0.0
                w_ref = float(np.clip(dtheta / dt_seg, -self.config.max_angular_speed, self.config.max_angular_speed))
            else:
                is_in_place = False
                is_backward = dx < -1e-4
                heading_err = float(math.atan2(dy, dx))
                if is_backward:
                    v_ref = -self.config.fixed_reverse_speed
                    w_ref = 0.0
                else:
                    if abs(dtheta) > 1e-3:
                        arc_len = chord * (0.5 * dtheta) / math.sin(0.5 * dtheta)
                    else:
                        arc_len = chord
                    v_ref = float(np.clip(arc_len / dt_seg, 0.0, self.config.max_forward_speed))
                    w_ref = float(np.clip(dtheta / dt_seg, -self.config.max_angular_speed, self.config.max_angular_speed))

            segments.append(
                _PathSegment(
                    T_start=T1,
                    v_ref=v_ref,
                    w_ref=w_ref,
                    dt=dt_seg,
                    is_backward=is_backward,
                    is_in_place=is_in_place,
                    heading_err=heading_err,
                )
            )

        self._segments = segments
        self._path_total_time = dt_seg * len(segments)

    def _sample_path(self, t: float) -> tuple[np.ndarray, float, float, _PathSegment]:
        t_clamped = float(np.clip(t, 0.0, self._path_total_time))
        dt_seg = self.config.planner_dt * self.config.path_pose_stride
        idx = min(int(t_clamped / dt_seg), len(self._segments) - 1)
        tau = t_clamped - idx * dt_seg
        seg = self._segments[idx]
        T_ref = _integrate_se2_arc(seg.T_start, seg.v_ref, seg.w_ref, tau)
        return T_ref, seg.v_ref, seg.w_ref, seg

    def _project_robot_to_path_time(self, T_robot: np.ndarray) -> float:
        """Find path time t* whose reconstructed pose is closest to T_robot."""
        n_samples = max(12, int(round(self._path_total_time / 0.05)) + 1)
        ts = np.linspace(0.0, self._path_total_time, n_samples)
        best_t = 0.0
        best_d2 = float("inf")
        for t in ts:
            T_ref, _, _, _ = self._sample_path(float(t))
            dp = T_ref[:2, 3] - T_robot[:2, 3]
            d2 = float(dp[0] * dp[0] + dp[1] * dp[1])
            if d2 < best_d2:
                best_d2 = d2
                best_t = float(t)
        return best_t

    def _apply_safety_gates(
        self, vx: float, vyaw: float, heading_err: float, is_backward: bool
    ) -> tuple[float, float]:
        if is_backward:
            return -self.config.fixed_reverse_speed, 0.0

        if abs(heading_err) > self.config.force_turn_heading_threshold:
            vx = 0.0
            vyaw = float(
                np.clip(heading_err, -self.config.max_angular_speed, self.config.max_angular_speed)
            )
        elif vx > 0.0 and abs(heading_err) > self.config.rotate_first_heading_threshold:
            vx = 0.0
            vyaw = float(np.clip(1.6 * heading_err, -0.6, 0.6))

        vx = float(np.clip(vx, 0.0, self.config.max_forward_speed))
        vyaw = float(np.clip(vyaw, -self.config.max_angular_speed, self.config.max_angular_speed))
        return vx, vyaw

    def _compute_open_loop(self) -> tuple[float, float]:
        step_idx = int(min(self.config.lookahead_steps, len(self._path_poses) - 1))
        T1 = self._path_poses[0]
        T2 = self._path_poses[step_idx]
        T_rel = relative_se3(T1, T2)
        p = T_rel[:3, 3]
        dt = self.config.planner_dt * self.config.path_pose_stride * max(1, step_idx)
        yaw_delta = float(math.atan2(T_rel[1, 0], T_rel[0, 0]))

        if math.hypot(float(p[0]), float(p[1])) < 1e-4:
            heading_err = yaw_delta
            raw_vx = 0.0
        else:
            heading_err = float(math.atan2(p[1], p[0]))
            raw_vx = float(p[0] / dt)

        vyaw = float(np.clip(yaw_delta / dt, -self.config.max_angular_speed, self.config.max_angular_speed))
        is_backward = raw_vx < 0.0
        if is_backward:
            return -self.config.fixed_reverse_speed, 0.0

        vx = float(np.clip(raw_vx, 0.0, self.config.max_forward_speed))
        return self._apply_safety_gates(vx, vyaw, heading_err, is_backward=False)

    def _compute_pid(self, dt: float) -> tuple[float, float]:
        assert self._robot_pose is not None
        first_seg = self._segments[0]
        if first_seg.is_backward:
            self._v_integral = 0.0
            self._yaw_integral = 0.0
            return -self.config.fixed_reverse_speed, 0.0

        t_star = self._project_robot_to_path_time(self._robot_pose)
        T_near, v_near, w_near, seg_near = self._sample_path(t_star)
        t_la = min(t_star + self.config.pid_lookahead_s, self._path_total_time)
        T_la, v_la, w_la, _ = self._sample_path(t_la)

        T_err_near = relative_se3(self._robot_pose, T_near)
        e_x_near, e_y_near, e_yaw_near = se3_to_se2(T_err_near)

        T_err_la = relative_se3(self._robot_pose, T_la)
        e_x_la, e_y_la, e_yaw_la = se3_to_se2(T_err_la)

        if seg_near.is_in_place:
            # In-place turn: track target yaw directly using relative rotation.
            T_end = self._path_poses[min(self.config.lookahead_steps, len(self._path_poses) - 1)]
            _, _, yaw_err = se3_to_se2(relative_se3(self._robot_pose, T_end))
            vx_cmd = 0.0
            steer_err = yaw_err
            w_ff = 0.0
            gate_heading_err = yaw_err
        else:
            # Heading error toward lookahead point for rotate-first safety check
            gate_heading_err = (
                float(math.atan2(e_y_la, e_x_la)) if math.hypot(e_x_la, e_y_la) > 1e-3 else e_yaw_la
            )

            # Cross-track + heading error (Stanley-style nonlinear lateral term)
            v_ref_eff = max(0.25, abs(v_la))
            cte_angle = math.atan2(self.config.k_cte * e_y_near, v_ref_eff)
            steer_err = wrap_angle(0.65 * e_yaw_near + 0.35 * e_yaw_la + cte_angle)
            w_ff = 0.5 * (w_near + w_la)

            # Longitudinal target velocity with heading cosine attenuation
            v_ff = 0.5 * (v_near + v_la)
            v_target = v_ff + self.config.kp_x * e_x_near
            v_target *= max(0.0, math.cos(e_yaw_near))
            v_target = float(np.clip(v_target, 0.0, self.config.max_forward_speed))

            if self._has_odom_vel:
                v_err = v_target - self._odom_vx
                self._v_integral = float(
                    np.clip(
                        self._v_integral + v_err * dt,
                        -self.config.v_integral_limit,
                        self.config.v_integral_limit,
                    )
                )
                raw_dv = 0.0 if self._prev_v_err is None else (v_err - self._prev_v_err) / dt
                self._prev_v_err = v_err
                a = self.config.d_filter_alpha
                self._v_deriv_filt = (1.0 - a) * self._v_deriv_filt + a * raw_dv
                v_corr = (
                    self.config.kp_v * v_err
                    + self.config.ki_v * self._v_integral
                    + self.config.kd_v * self._v_deriv_filt
                )
                vx_cmd = float(np.clip(v_target + v_corr, 0.0, self.config.max_forward_speed))
            else:
                vx_cmd = v_target

        # Angular PID with anti-windup and filtered derivative
        self._yaw_integral = float(
            np.clip(
                self._yaw_integral + steer_err * dt,
                -self.config.yaw_integral_limit,
                self.config.yaw_integral_limit,
            )
        )
        raw_dyaw = 0.0 if self._prev_yaw_err is None else wrap_angle(steer_err - self._prev_yaw_err) / dt
        self._prev_yaw_err = steer_err
        a = self.config.d_filter_alpha
        self._yaw_deriv_filt = (1.0 - a) * self._yaw_deriv_filt + a * raw_dyaw

        vyaw_cmd = (
            w_ff
            + self.config.kp_yaw * steer_err
            + self.config.ki_yaw * self._yaw_integral
            + self.config.kd_yaw * self._yaw_deriv_filt
        )

        # Conditional anti-windup: undo integral accumulation when saturated in same direction.
        if (vyaw_cmd > self.config.max_angular_speed and steer_err > 0.0) or (
            vyaw_cmd < -self.config.max_angular_speed and steer_err < 0.0
        ):
            self._yaw_integral = float(
                np.clip(
                    self._yaw_integral - steer_err * dt,
                    -self.config.yaw_integral_limit,
                    self.config.yaw_integral_limit,
                )
            )

        return self._apply_safety_gates(vx_cmd, vyaw_cmd, gate_heading_err, is_backward=False)

    def _compute_mpc(self) -> tuple[float, float]:
        assert self._robot_pose is not None
        first_seg = self._segments[0]
        if first_seg.is_backward:
            self._mpc_prev_u = None
            return -self.config.fixed_reverse_speed, 0.0

        cfg = self.config
        N = cfg.mpc_horizon
        dt = cfg.mpc_dt
        t_star = self._project_robot_to_path_time(self._robot_pose)

        # Sample reference poses & feedforward controls in the current robot body frame.
        x_ref = np.zeros((N, 3), dtype=np.float64)
        u_ref = np.zeros((N, 2), dtype=np.float64)
        for k in range(N):
            tk = min(t_star + (k + 1) * dt, self._path_total_time)
            Tk, vk, wk, _ = self._sample_path(tk)
            T_rel = relative_se3(self._robot_pose, Tk)
            x_ref[k] = se3_to_se2(T_rel)
            u_ref[k, 0] = max(0.0, vk)
            u_ref[k, 1] = wk

        # Gate check uses trajectory heading mismatch so pure lateral offset does not stall forward motion.
        gate_idx = min(2, N - 1)
        gate_heading = float(x_ref[gate_idx, 2])
        if abs(gate_heading) > cfg.force_turn_heading_threshold:
            self._mpc_prev_u = None
            return self._apply_safety_gates(0.0, gate_heading, gate_heading, is_backward=False)

        # Warm-start control sequence
        if self._mpc_prev_u is not None and self._mpc_prev_u.shape == (N, 2):
            u = np.vstack([self._mpc_prev_u[1:], self._mpc_prev_u[-1:]])
        else:
            u = u_ref.copy()

        v_min, v_max = 0.0, cfg.max_forward_speed
        w_min, w_max = -cfg.max_angular_speed, cfg.max_angular_speed
        dv_max = cfg.max_linear_acc * dt

        def project_controls(u_seq: np.ndarray) -> np.ndarray:
            u_proj = u_seq.copy()
            prev_v = float(np.clip(self._last_cmd_v if self._mpc_prev_u is not None else u_ref[0, 0], v_min, v_max))
            for k in range(N):
                v_k = float(np.clip(u_proj[k, 0], max(v_min, prev_v - dv_max), min(v_max, prev_v + dv_max)))
                # Yaw is bounded by max_angular_speed and softened by mpc_rd_w (matching
                # cmd_vel_control's unthrottled turn-rate policy for crisp recovery/in-place turns).
                w_k = float(np.clip(u_proj[k, 1], w_min, w_max))
                u_proj[k, 0] = v_k
                u_proj[k, 1] = w_k
                prev_v = v_k
            return u_proj

        u = project_controls(u)

        sq_qx = math.sqrt(cfg.mpc_q_x)
        sq_qy = math.sqrt(cfg.mpc_q_y)
        sq_qyaw = math.sqrt(cfg.mpc_q_yaw)
        sq_qterm = math.sqrt(cfg.mpc_q_terminal)
        sq_rv = math.sqrt(cfg.mpc_r_v)
        sq_rw = math.sqrt(cfg.mpc_r_w)
        sq_rdv = math.sqrt(cfg.mpc_rd_v)
        sq_rdw = math.sqrt(cfg.mpc_rd_w)

        def eval_residuals_and_jacobian(u_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Rollout unicycle dynamics from x0 = [0, 0, 0]
            states = np.zeros((N + 1, 3), dtype=np.float64)
            A_list = []
            B_list = []
            for k in range(N):
                v_k, w_k = u_seq[k, 0], u_seq[k, 1]
                th = states[k, 2]
                c = math.cos(th)
                s = math.sin(th)
                states[k + 1, 0] = states[k, 0] + v_k * c * dt
                states[k + 1, 1] = states[k, 1] + v_k * s * dt
                states[k + 1, 2] = states[k, 2] + w_k * dt

                A_k = np.array(
                    [
                        [1.0, 0.0, -v_k * s * dt],
                        [0.0, 1.0, v_k * c * dt],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                B_k = np.array(
                    [
                        [c * dt, 0.0],
                        [s * dt, 0.0],
                        [0.0, dt],
                    ],
                    dtype=np.float64,
                )
                A_list.append(A_k)
                B_list.append(B_k)

            # Sensitivity of state k+1 wrt all controls u[0..N-1]
            dx_du = np.zeros((N, 3, 2 * N), dtype=np.float64)
            for k in range(N):
                if k > 0:
                    dx_du[k] = A_list[k] @ dx_du[k - 1]
                dx_du[k, :, 2 * k : 2 * k + 2] += B_list[k]

            n_res = 3 * N + 2 * N + 2 * N
            res = np.zeros(n_res, dtype=np.float64)
            J = np.zeros((n_res, 2 * N), dtype=np.float64)

            row = 0
            for k in range(N):
                mult = sq_qterm if k == N - 1 else 1.0
                wx = sq_qx * mult
                wy = sq_qy * mult
                wyaw = sq_qyaw * mult
                res[row] = wx * (states[k + 1, 0] - x_ref[k, 0])
                res[row + 1] = wy * (states[k + 1, 1] - x_ref[k, 1])
                res[row + 2] = wyaw * wrap_angle(states[k + 1, 2] - x_ref[k, 2])
                J[row] = wx * dx_du[k, 0]
                J[row + 1] = wy * dx_du[k, 1]
                J[row + 2] = wyaw * dx_du[k, 2]
                row += 3

            for k in range(N):
                res[row] = sq_rv * (u_seq[k, 0] - u_ref[k, 0])
                res[row + 1] = sq_rw * (u_seq[k, 1] - u_ref[k, 1])
                J[row, 2 * k] = sq_rv
                J[row + 1, 2 * k + 1] = sq_rw
                row += 2

            for k in range(N):
                prev_v = self._last_cmd_v if k == 0 else u_seq[k - 1, 0]
                prev_w = self._last_cmd_w if k == 0 else u_seq[k - 1, 1]
                res[row] = sq_rdv * (u_seq[k, 0] - prev_v)
                res[row + 1] = sq_rdw * (u_seq[k, 1] - prev_w)
                J[row, 2 * k] = sq_rdv
                J[row + 1, 2 * k + 1] = sq_rdw
                if k > 0:
                    J[row, 2 * (k - 1)] = -sq_rdv
                    J[row + 1, 2 * (k - 1) + 1] = -sq_rdw
                row += 2

            return res, J

        reg = cfg.mpc_damping * np.eye(2 * N, dtype=np.float64)
        for _ in range(cfg.mpc_iterations):
            res, J = eval_residuals_and_jacobian(u)
            cost = float(res @ res)
            H = J.T @ J + reg
            g = J.T @ res
            delta = -np.linalg.solve(H, g).reshape(N, 2)

            # Backtracking line search with feasible projection
            accepted = False
            step = 1.0
            for _ in range(4):
                u_cand = project_controls(u + step * delta)
                res_cand, _ = eval_residuals_and_jacobian(u_cand)
                if float(res_cand @ res_cand) <= cost:
                    u = u_cand
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break

        self._mpc_prev_u = u.copy()
        vx_cmd = float(u[0, 0])
        vyaw_cmd = float(u[0, 1])
        return self._apply_safety_gates(vx_cmd, vyaw_cmd, gate_heading, is_backward=False)

    def compute_command(self, now_s: float | None = None) -> tuple[float, float]:
        """Compute (vx, vyaw) using the configured mode."""
        if len(self._segments) == 0 or self._robot_pose is None:
            return 0.0, 0.0

        if now_s is not None:
            if self._last_compute_time is None:
                dt = 1.0 / 12.0
            else:
                dt = float(np.clip(now_s - self._last_compute_time, 1e-3, 0.5))
            self._last_compute_time = float(now_s)
        else:
            dt = 1.0 / 12.0

        if self.config.mode == "open_loop":
            vx, vyaw = self._compute_open_loop()
        elif self.config.mode == "pid":
            vx, vyaw = self._compute_pid(dt)
        else:
            vx, vyaw = self._compute_mpc()

        self._last_cmd_v = vx
        self._last_cmd_w = vyaw
        return vx, vyaw
