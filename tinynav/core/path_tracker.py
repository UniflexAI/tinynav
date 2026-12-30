"""ROS-free closed-loop path tracking controllers (legacy, PID, and constrained LTV-MPC).

Provides a unified, testable control stack for TinyNav:
  1. World-origin and epoch-shift invariant SE(3)->SE(2) path reconstruction.
  2. Short-horizon odometry latency compensation.
  3. Selectable tracking modes:
       - "legacy": matches the original open-loop first-segment controller.
       - "pid": speed-scheduled Kanayama/Stanley cross-track + heading + speed PID
                with conditional anti-windup and low-pass derivative filtering.
       - "mpc": warm-started constrained unicycle LTV-MPC respecting velocity and
                acceleration bounds, with a hard solve-time budget and automatic
                fallback to PID.
  4. Hardware-aware output stage implementing stale-path protection, curvature-
     preserving ramps, pause/resume safety, and minimum-speed engagement
     (resolving low-speed stall on robots with high minimum-speed floors such as
     Unitree G1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from tinynav.core.robot_specs import RobotConfig

T_ROBOT_TO_CAMERA = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Minimum valid inter-waypoint timestamp gap (1 ms in nanoseconds).
MIN_WAYPOINT_DT_NS = 1_000_000
# Numerical deadzone to prevent floating-point noise from flipping a zero-translation
# in-place turn into a reverse segment.
_REVERSE_DX_EPS = 1e-4


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def stamp_to_ns(sec: int, nanosec: int) -> int:
    """Convert ROS (sec, nanosec) pair to exact integer nanoseconds."""
    return int(sec) * 1_000_000_000 + int(nanosec)


def segment_dt_from_stamps_ns(
    stamps_ns: Sequence[int] | None,
    idx0: int,
    idx1: int,
    default_dt: float,
) -> float:
    """Compute epoch-shift invariant segment dt using exact integer nanosecond subtraction.

    Falls back to default_dt when timestamps are absent, identical, non-monotonic,
    or separated by less than MIN_WAYPOINT_DT_NS.
    """
    if stamps_ns is None or idx0 < 0 or idx1 >= len(stamps_ns) or idx1 <= idx0:
        return float(default_dt)
    delta_ns = int(stamps_ns[idx1]) - int(stamps_ns[idx0])
    if delta_ns < MIN_WAYPOINT_DT_NS:
        return float(default_dt)
    return float(delta_ns) * 1e-9


def relative_robot_pose(
    T1_cam: np.ndarray,
    T2_cam: np.ndarray,
    T_robot_to_camera: np.ndarray = T_ROBOT_TO_CAMERA,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-origin invariant relative robot transform from pose 1 to pose 2.

    Subtracts world translations before rotating into robot frame 1 so shifting
    the world origin by thousands of meters does not introduce 1e-16 longitudinal
    residuals that could misclassify an in-place turn as a reverse segment.

    Returns:
        (p_rel, R_rel): 3-vector position of robot 2 in robot 1 frame, and 3x3
        rotation matrix from robot 2 to robot 1.
    """
    R_rc = T_robot_to_camera[:3, :3]
    t_rc = T_robot_to_camera[:3, 3]

    R1_cam = T1_cam[:3, :3]
    R2_cam = T2_cam[:3, :3]
    p1_cam = T1_cam[:3, 3]
    p2_cam = T2_cam[:3, 3]

    R1_rob = R1_cam @ R_rc
    R2_rob = R2_cam @ R_rc

    dp_world = p2_cam - p1_cam
    if np.any(t_rc != 0.0):
        dp_world = dp_world + (R2_cam - R1_cam) @ t_rc

    p_rel = R1_rob.T @ dp_world
    R_rel = R1_rob.T @ R2_rob
    return p_rel, R_rel


@dataclass(frozen=True)
class Pose2D:
    """Planar robot pose in world frame (+x forward, +y left, yaw CCW)."""

    x: float
    y: float
    yaw: float


def cam_matrix_to_robot_pose2d(
    T_world_cam: np.ndarray,
    T_robot_to_camera: np.ndarray = T_ROBOT_TO_CAMERA,
) -> Pose2D:
    """Extract planar robot Pose2D from a 4x4 camera pose in world frame."""
    R_rob = T_world_cam[:3, :3] @ T_robot_to_camera[:3, :3]
    p_rob = T_world_cam[:3, 3] + T_world_cam[:3, :3] @ T_robot_to_camera[:3, 3]
    yaw = float(math.atan2(R_rob[1, 0], R_rob[0, 0]))
    return Pose2D(x=float(p_rob[0]), y=float(p_rob[1]), yaw=yaw)


def pose2d_to_cam_matrix(
    pose: Pose2D,
    T_robot_to_camera: np.ndarray = T_ROBOT_TO_CAMERA,
) -> np.ndarray:
    """Convert planar robot Pose2D to a 4x4 camera pose matrix in world frame."""
    c = math.cos(pose.yaw)
    s = math.sin(pose.yaw)
    T_rob = np.array(
        [
            [c, -s, 0.0, pose.x],
            [s, c, 0.0, pose.y],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T_rob @ np.linalg.inv(T_robot_to_camera)


@dataclass
class OdometryState:
    """Robot odometry snapshot in world frame."""

    pose: Pose2D
    vx: float = 0.0
    vyaw: float = 0.0
    stamp_ns: int | None = None
    valid: bool = True


@dataclass
class ControlCommand:
    """Computed velocity command with diagnostics."""

    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0
    mode_used: str = "legacy"
    solve_time_ms: float = 0.0
    fallback_used: bool = False


@dataclass
class TrackerConfig:
    """Configuration for path tracking and hardware-aware output stage."""

    mode: str = "legacy"  # "legacy" | "pid" | "mpc"

    # Velocity & acceleration bounds (defaults match RobotConfig / cmd_vel_control)
    max_linear_vel: float = 1.0
    min_linear_vel: float = 0.1
    max_angular_vel: float = 0.75
    min_angular_vel: float = 0.1
    max_linear_acc: float = 0.6
    max_angular_acc: float = 0.8

    # Engagement & legacy thresholds
    linear_engage_threshold: float = 0.04
    angular_engage_threshold: float = 0.04
    fixed_reverse_speed: float = 0.3
    force_turn_heading_threshold: float = float(np.deg2rad(80.0))
    rotate_first_heading_threshold: float = 0.45

    # Planner timing
    planner_dt: float = 0.1
    path_pose_stride: int = 10
    lookahead_steps: int = 1

    # Stale-path protection
    path_stale_slow_s: float = 0.35
    path_stale_stop_s: float = 0.8
    path_stale_slow_factor: float = 3.5
    path_stale_stop_factor: float = 5.0

    # Hardware-aware output-stage improvements (active in pid/mpc modes)
    enable_engage_floor: bool = True
    preserve_stale_curvature: bool = True
    preserve_accel_curvature: bool = True
    suppress_stale_after_pause: bool = True

    # Odometry latency compensation
    enable_latency_compensation: bool = True
    max_latency_s: float = 0.25

    # PID gains & shaping
    pid_kp_lat: float = 1.8
    pid_ki_lat: float = 0.12
    pid_kd_lat: float = 0.22
    pid_kp_yaw: float = 2.0
    pid_ki_yaw: float = 0.08
    pid_kd_yaw: float = 0.12
    pid_kp_v: float = 1.0
    pid_ki_v: float = 0.12
    pid_kd_v: float = 0.04
    pid_deriv_tau: float = 0.08
    pid_integral_limit: float = 0.35
    goal_tolerance_m: float = 0.06
    goal_slowdown_dist_m: float = 0.45

    # MPC parameters (pure NumPy, bounded solve time)
    mpc_horizon: int = 10
    mpc_dt: float = 0.1
    mpc_q_lon: float = 4.0
    mpc_q_lat: float = 26.0
    mpc_q_yaw: float = 10.0
    mpc_r_v: float = 0.25
    mpc_r_w: float = 0.20
    mpc_rd_v: float = 1.2
    mpc_rd_w: float = 0.8
    mpc_terminal_scale: float = 2.0
    mpc_max_iters: int = 5
    mpc_max_solve_ms: float = 8.0
    mpc_curvature_speed_gain: float = 1.0

    @classmethod
    def from_robot_config(cls, robot: RobotConfig, **overrides) -> "TrackerConfig":
        """Build a TrackerConfig populated with velocity limits from RobotConfig."""
        params = dict(
            max_linear_vel=float(robot.max_linear_vel),
            min_linear_vel=float(robot.min_linear_vel),
            max_angular_vel=float(robot.max_angular_vel),
            min_angular_vel=float(robot.min_angular_vel),
        )
        params.update(overrides)
        return cls(**params)


@dataclass
class ReferenceSample:
    """Single sampled point on the reconstructed SE(2) reference trajectory."""

    x: float
    y: float
    yaw: float
    v_ref: float
    w_ref: float
    curvature: float
    s: float
    is_reverse: bool


class PathReference:
    """Continuous SE(2) unicycle-arc reference reconstructed from sparse planner poses.

    TinyNav's planning_node publishes every 10th pose of a 0.1 s trajectory (~1.0 s
    spacing). Rather than connecting sparse poses with straight chords, each pair
    is reconstructed as a constant-curvature unicycle arc in the local robot frame
    using world-origin invariant relative transforms.
    """

    def __init__(
        self,
        poses_cam: Sequence[np.ndarray],
        stamps_ns: Sequence[int] | None = None,
        planner_dt: float = 0.1,
        path_pose_stride: int = 10,
        fixed_reverse_speed: float = 0.3,
        max_linear_vel: float = 1.0,
        max_angular_vel: float = 0.75,
        T_robot_to_camera: np.ndarray = T_ROBOT_TO_CAMERA,
    ) -> None:
        if len(poses_cam) < 2:
            raise ValueError("PathReference requires at least 2 poses")

        self.samples: list[ReferenceSample] = []
        self.total_length: float = 0.0
        self.is_reverse_start: bool = False
        self.first_segment_heading_err: float = 0.0
        self.first_segment_vx: float = 0.0
        self.first_segment_vyaw: float = 0.0
        self.first_segment_dist: float = 0.0

        nominal_seg_dt = max(1e-3, float(planner_dt) * max(1, int(path_pose_stride)))
        sub_dt = max(0.02, float(planner_dt))

        anchor = cam_matrix_to_robot_pose2d(poses_cam[0], T_robot_to_camera)
        cur_x, cur_y, cur_yaw = anchor.x, anchor.y, anchor.yaw
        cur_s = 0.0

        for seg_idx in range(len(poses_cam) - 1):
            p_rel, R_rel = relative_robot_pose(
                poses_cam[seg_idx], poses_cam[seg_idx + 1], T_robot_to_camera
            )
            seg_dt = segment_dt_from_stamps_ns(stamps_ns, seg_idx, seg_idx + 1, nominal_seg_dt)
            dx = float(p_rel[0])
            dy = float(p_rel[1])
            dyaw = float(math.atan2(R_rel[1, 0], R_rel[0, 0]))
            chord = math.hypot(dx, dy)

            is_reverse = dx < -_REVERSE_DX_EPS
            if seg_idx == 0:
                self.is_reverse_start = is_reverse
                self.first_segment_dist = chord
                self.first_segment_heading_err = (
                    float(math.atan2(dy, dx)) if chord > _REVERSE_DX_EPS else dyaw
                )

            if is_reverse:
                v_seg = -abs(fixed_reverse_speed)
                w_seg = 0.0
                arc_len = chord
            elif chord <= _REVERSE_DX_EPS:
                v_seg = 0.0
                w_seg = float(np.clip(dyaw / seg_dt, -max_angular_vel, max_angular_vel))
                arc_len = 0.0
            else:
                if abs(dyaw) > 1e-4:
                    half = 0.5 * dyaw
                    sinc = math.sin(half) / half
                    arc_len = chord / max(abs(sinc), 1e-4)
                else:
                    arc_len = chord
                v_seg = float(np.clip(arc_len / seg_dt, 0.0, max_linear_vel))
                w_seg = float(np.clip(dyaw / seg_dt, -max_angular_vel, max_angular_vel))

            if seg_idx == 0:
                self.first_segment_vx = v_seg
                self.first_segment_vyaw = w_seg

            curvature = (w_seg / v_seg) if abs(v_seg) > 1e-4 else 0.0
            n_sub = max(1, int(round(seg_dt / sub_dt)))
            step_dt = seg_dt / n_sub

            for k in range(n_sub):
                if seg_idx == 0 and k == 0:
                    self.samples.append(
                        ReferenceSample(
                            x=cur_x,
                            y=cur_y,
                            yaw=cur_yaw,
                            v_ref=v_seg,
                            w_ref=w_seg,
                            curvature=curvature,
                            s=cur_s,
                            is_reverse=is_reverse,
                        )
                    )
                if abs(w_seg) > 1e-5:
                    new_yaw = wrap_angle(cur_yaw + w_seg * step_dt)
                    r = v_seg / w_seg
                    cur_x += r * (math.sin(cur_yaw + w_seg * step_dt) - math.sin(cur_yaw))
                    cur_y -= r * (math.cos(cur_yaw + w_seg * step_dt) - math.cos(cur_yaw))
                    cur_yaw = new_yaw
                else:
                    cur_x += v_seg * step_dt * math.cos(cur_yaw)
                    cur_y += v_seg * step_dt * math.sin(cur_yaw)
                    cur_yaw = wrap_angle(cur_yaw + w_seg * step_dt)

                cur_s += abs(v_seg) * step_dt
                self.samples.append(
                    ReferenceSample(
                        x=cur_x,
                        y=cur_y,
                        yaw=cur_yaw,
                        v_ref=v_seg,
                        w_ref=w_seg,
                        curvature=curvature,
                        s=cur_s,
                        is_reverse=is_reverse,
                    )
                )

        self.total_length = cur_s
        self._xy = np.array([[s.x, s.y] for s in self.samples], dtype=np.float64)

    @property
    def goal_pose(self) -> Pose2D:
        last = self.samples[-1]
        return Pose2D(x=last.x, y=last.y, yaw=last.yaw)

    def project(self, pose: Pose2D) -> tuple[int, float, float, float, ReferenceSample, float]:
        """Project robot pose onto the reference trajectory.

        Returns:
            (nearest_idx, e_lon, e_lat, e_yaw, ref_sample, dist_to_goal)
            with errors expressed in robot body frame (+x forward, +y left).
        """
        dx = self._xy[:, 0] - pose.x
        dy = self._xy[:, 1] - pose.y
        dists_sq = dx * dx + dy * dy
        idx = int(np.argmin(dists_sq))
        ref = self.samples[idx]

        c = math.cos(pose.yaw)
        s = math.sin(pose.yaw)
        rx = ref.x - pose.x
        ry = ref.y - pose.y
        e_lon = c * rx + s * ry
        e_lat = -s * rx + c * ry
        e_yaw = wrap_angle(ref.yaw - pose.yaw)

        goal = self.samples[-1]
        dist_to_goal = math.hypot(goal.x - pose.x, goal.y - pose.y)
        return idx, e_lon, e_lat, e_yaw, ref, dist_to_goal

    def sample_horizon(self, start_idx: int, horizon: int) -> list[ReferenceSample]:
        """Return horizon + 1 reference samples starting at start_idx (clamped at end)."""
        n = len(self.samples)
        return [self.samples[min(start_idx + k, n - 1)] for k in range(horizon + 1)]


def propagate_pose_unicycle(pose: Pose2D, vx: float, vyaw: float, dt: float) -> Pose2D:
    """Propagate a planar robot pose forward by dt seconds under constant (vx, vyaw)."""
    if dt <= 0.0:
        return pose
    if abs(vyaw) > 1e-5:
        dtheta = vyaw * dt
        r = vx / vyaw
        nx = pose.x + r * (math.sin(pose.yaw + dtheta) - math.sin(pose.yaw))
        ny = pose.y - r * (math.cos(pose.yaw + dtheta) - math.cos(pose.yaw))
        nyaw = wrap_angle(pose.yaw + dtheta)
    else:
        nx = pose.x + vx * dt * math.cos(pose.yaw)
        ny = pose.y + vx * dt * math.sin(pose.yaw)
        nyaw = wrap_angle(pose.yaw + vyaw * dt)
    return Pose2D(x=float(nx), y=float(ny), yaw=float(nyaw))


class OutputStage:
    """Hardware-aware command timer stage (stale protection, ramping, deadband handling).

    In legacy mode, reproduces CmdVelControlNode.cmd_timer_callback exactly.
    In pid / mpc modes, activates four targeted fixes:
      - Minimum-speed engagement using linear_engage_threshold (fixes G1 stall #323).
      - Curvature-preserving yaw scaling during stale-path slowdown (fixes #304).
      - Curvature-preserving yaw scaling during forward acceleration from rest.
      - Suppression of stale commands immediately after unpausing.
    """

    def __init__(self, config: TrackerConfig) -> None:
        self.cfg = config
        self.prev_vx: float = 0.0
        self.prev_vyaw: float = 0.0
        self._just_resumed: bool = False

    def reset(self) -> None:
        self.prev_vx = 0.0
        self.prev_vyaw = 0.0
        self._just_resumed = False

    def on_resume(self) -> None:
        self.prev_vx = 0.0
        self.prev_vyaw = 0.0
        self._just_resumed = True

    def on_fresh_path(self) -> None:
        self._just_resumed = False

    @staticmethod
    def _clamp_step(target: float, current: float, max_delta: float) -> float:
        return float(np.clip(target - current, -max_delta, max_delta) + current)

    def apply(
        self,
        target_vx: float,
        target_vyaw: float,
        dt: float,
        path_age_s: float,
        path_period_ema: float,
        paused: bool = False,
    ) -> tuple[float, float]:
        """Compute the final published (vx, vyaw) for one timer tick."""
        if paused:
            self.prev_vx = 0.0
            self.prev_vyaw = 0.0
            return 0.0, 0.0

        dt = max(1e-3, float(dt))
        is_legacy = self.cfg.mode == "legacy"

        stale_slow_s = max(
            self.cfg.path_stale_slow_s,
            path_period_ema * self.cfg.path_stale_slow_factor,
        )
        stale_stop_s = max(
            self.cfg.path_stale_stop_s,
            path_period_ema * self.cfg.path_stale_stop_factor,
        )

        if (
            not is_legacy
            and self.cfg.suppress_stale_after_pause
            and self._just_resumed
            and path_age_s > stale_slow_s
        ):
            self.prev_vx = 0.0
            self.prev_vyaw = 0.0
            return 0.0, 0.0

        orig_vx = float(target_vx)
        orig_vyaw = float(target_vyaw)
        t_vx = orig_vx
        t_vyaw = orig_vyaw
        in_stale_slow = False

        if path_age_s > stale_stop_s:
            t_vx = 0.0
            t_vyaw = 0.0
        elif path_age_s > stale_slow_s:
            in_stale_slow = True
            t_vx *= 0.3
            t_vyaw *= 0.5

        if t_vx < 0.0:
            self.prev_vx = t_vx
            self.prev_vyaw = 0.0
            return float(t_vx), 0.0

        max_dv = self.cfg.max_linear_acc * dt
        prev_lin = 0.0 if self.prev_vx < 0.0 else self.prev_vx
        out_vx = self._clamp_step(t_vx, prev_lin, max_dv)

        if not is_legacy and orig_vx > self.cfg.linear_engage_threshold and abs(orig_vyaw) > 1e-4:
            if in_stale_slow and self.cfg.preserve_stale_curvature:
                ratio = float(np.clip(out_vx / max(orig_vx, 1e-4), 0.0, 1.0))
                t_vyaw = orig_vyaw * ratio
            elif (
                not in_stale_slow
                and self.cfg.preserve_accel_curvature
                and out_vx < orig_vx - 1e-4
                and out_vx > 0.0
            ):
                ratio = float(np.clip(out_vx / max(orig_vx, 1e-4), 0.0, 1.0))
                t_vyaw = orig_vyaw * ratio

        out_vyaw = float(
            np.clip(t_vyaw, -self.cfg.max_angular_vel, self.cfg.max_angular_vel)
        )

        min_v = self.cfg.min_linear_vel
        if 0.0 < out_vx < min_v:
            if is_legacy or not self.cfg.enable_engage_floor:
                out_vx = min_v if t_vx >= min_v else 0.0
            else:
                engage_v = min(min_v, self.cfg.linear_engage_threshold)
                out_vx = min_v if t_vx >= engage_v else 0.0
        elif abs(out_vx) < min_v:
            out_vx = 0.0

        min_w = self.cfg.min_angular_vel
        if 0.0 < abs(out_vyaw) < min_w:
            if is_legacy or not self.cfg.enable_engage_floor:
                if abs(t_vyaw) >= min_w:
                    out_vyaw = float(math.copysign(min_w, t_vyaw))
                else:
                    out_vyaw = 0.0
            else:
                engage_w = min(min_w, self.cfg.angular_engage_threshold)
                if out_vx == 0.0 and abs(t_vyaw) >= engage_w:
                    out_vyaw = float(math.copysign(min_w, t_vyaw))
                elif abs(t_vyaw) >= min_w * 0.5:
                    out_vyaw = float(math.copysign(min_w, t_vyaw))
                else:
                    out_vyaw = 0.0

        self.prev_vx = out_vx
        self.prev_vyaw = out_vyaw
        return float(out_vx), float(out_vyaw)


class PathTracker:
    """Unified closed-loop path tracker supporting legacy, PID, and LTV-MPC modes."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        T_robot_to_camera: np.ndarray = T_ROBOT_TO_CAMERA,
    ) -> None:
        self.cfg = config if config is not None else TrackerConfig()
        self.T_robot_to_camera = np.array(T_robot_to_camera, dtype=np.float64)
        self.output_stage = OutputStage(self.cfg)

        self.reference: PathReference | None = None
        self._raw_poses_cam: list[np.ndarray] = []
        self._raw_stamps_ns: list[int] | None = None

        self._int_lat: float = 0.0
        self._int_yaw: float = 0.0
        self._int_v: float = 0.0
        self._prev_e_lat: float | None = None
        self._prev_e_yaw: float | None = None
        self._prev_e_v: float | None = None
        self._d_lat_filt: float = 0.0
        self._d_yaw_filt: float = 0.0
        self._d_v_filt: float = 0.0

        self._mpc_warm_u: np.ndarray | None = None
        self.mpc_fallback_count: int = 0
        self.mpc_solve_count: int = 0

        self._prev_odom_pose: Pose2D | None = None
        self._prev_odom_stamp_ns: int | None = None
        self._est_vx: float = 0.0
        self._est_vyaw: float = 0.0
        self._last_cmd_vx: float = 0.0
        self._last_cmd_vyaw: float = 0.0

    def reset(self) -> None:
        """Reset all controller integrators, warm starts, and output state."""
        self._int_lat = 0.0
        self._int_yaw = 0.0
        self._int_v = 0.0
        self._prev_e_lat = None
        self._prev_e_yaw = None
        self._prev_e_v = None
        self._d_lat_filt = 0.0
        self._d_yaw_filt = 0.0
        self._d_v_filt = 0.0
        self._mpc_warm_u = None
        self.output_stage.reset()

    def update_odometry_from_matrix(
        self,
        T_world_cam: np.ndarray,
        stamp_ns: int | None = None,
    ) -> OdometryState:
        """Convert a camera odometry pose matrix to OdometryState with finite-diff velocity."""
        pose = cam_matrix_to_robot_pose2d(T_world_cam, self.T_robot_to_camera)

        if (
            self._prev_odom_pose is not None
            and stamp_ns is not None
            and self._prev_odom_stamp_ns is not None
        ):
            dt_ns = int(stamp_ns) - int(self._prev_odom_stamp_ns)
            if MIN_WAYPOINT_DT_NS <= dt_ns <= 1_000_000_000:
                dt = float(dt_ns) * 1e-9
                dx = pose.x - self._prev_odom_pose.x
                dy = pose.y - self._prev_odom_pose.y
                c = math.cos(self._prev_odom_pose.yaw)
                s = math.sin(self._prev_odom_pose.yaw)
                raw_vx = (c * dx + s * dy) / dt
                raw_vyaw = wrap_angle(pose.yaw - self._prev_odom_pose.yaw) / dt
                alpha = 0.4
                vx = alpha * raw_vx + (1.0 - alpha) * self._est_vx
                vyaw = alpha * raw_vyaw + (1.0 - alpha) * self._est_vyaw
                self._est_vx = float(
                    np.clip(vx, -2.0 * self.cfg.max_linear_vel, 2.0 * self.cfg.max_linear_vel)
                )
                self._est_vyaw = float(
                    np.clip(vyaw, -2.0 * self.cfg.max_angular_vel, 2.0 * self.cfg.max_angular_vel)
                )

        self._prev_odom_pose = pose
        self._prev_odom_stamp_ns = stamp_ns
        return OdometryState(
            pose=pose,
            vx=self._est_vx,
            vyaw=self._est_vyaw,
            stamp_ns=stamp_ns,
            valid=True,
        )

    def set_path(
        self,
        poses_cam: Sequence[np.ndarray],
        stamps_ns: Sequence[int] | None = None,
    ) -> None:
        """Ingest a new planned path (camera poses in world frame)."""
        if len(poses_cam) < 2:
            return
        self._raw_poses_cam = [np.asarray(T, dtype=np.float64) for T in poses_cam]
        self._raw_stamps_ns = [int(t) for t in stamps_ns] if stamps_ns is not None else None
        self.reference = PathReference(
            poses_cam=self._raw_poses_cam,
            stamps_ns=self._raw_stamps_ns,
            planner_dt=self.cfg.planner_dt,
            path_pose_stride=self.cfg.path_pose_stride,
            fixed_reverse_speed=self.cfg.fixed_reverse_speed,
            max_linear_vel=self.cfg.max_linear_vel,
            max_angular_vel=self.cfg.max_angular_vel,
            T_robot_to_camera=self.T_robot_to_camera,
        )
        self.output_stage.on_fresh_path()

    def _compensate_latency(self, odom: OdometryState, now_ns: int | None) -> Pose2D:
        if (
            not self.cfg.enable_latency_compensation
            or now_ns is None
            or odom.stamp_ns is None
        ):
            return odom.pose
        lag_ns = int(now_ns) - int(odom.stamp_ns)
        if lag_ns <= 0:
            return odom.pose
        lag_s = min(float(lag_ns) * 1e-9, self.cfg.max_latency_s)
        vx_pred = 0.5 * odom.vx + 0.5 * self._last_cmd_vx
        vyaw_pred = 0.5 * odom.vyaw + 0.5 * self._last_cmd_vyaw
        return propagate_pose_unicycle(odom.pose, vx_pred, vyaw_pred, lag_s)

    def _compute_legacy(self) -> ControlCommand:
        """Exact legacy open-loop first-segment controller (with invariant relative pose)."""
        t0 = time.perf_counter()
        if len(self._raw_poses_cam) < 2:
            return ControlCommand(mode_used="legacy")

        step_idx = int(min(self.cfg.lookahead_steps, len(self._raw_poses_cam) - 1))
        p, R_rel = relative_robot_pose(
            self._raw_poses_cam[0],
            self._raw_poses_cam[step_idx],
            self.T_robot_to_camera,
        )
        heading_err = float(math.atan2(p[1], p[0]))
        nominal_dt = self.cfg.planner_dt * self.cfg.path_pose_stride * max(1, step_idx)
        dt = segment_dt_from_stamps_ns(self._raw_stamps_ns, 0, step_idx, nominal_dt)
        linear_vel = p / dt
        angular_vel = R.from_matrix(R_rel).as_rotvec() / dt

        raw_vx = float(linear_vel[0])
        is_backward = raw_vx < -_REVERSE_DX_EPS
        if is_backward:
            vx = -self.cfg.fixed_reverse_speed
            vyaw = 0.0
        else:
            vx = float(np.clip(max(0.0, raw_vx), 0.0, self.cfg.max_linear_vel))
            vyaw = float(
                np.clip(angular_vel[2], -self.cfg.max_angular_vel, self.cfg.max_angular_vel)
            )

        if (not is_backward) and abs(heading_err) > self.cfg.force_turn_heading_threshold:
            vx = 0.0
            vyaw = float(
                np.clip(heading_err, -self.cfg.max_angular_vel, self.cfg.max_angular_vel)
            )
        elif vx > 0.0 and abs(heading_err) > self.cfg.rotate_first_heading_threshold:
            vx = 0.0
            vyaw = float(np.clip(1.6 * heading_err, -0.6, 0.6))

        vyaw = float(np.clip(vyaw, -self.cfg.max_angular_vel, self.cfg.max_angular_vel))
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return ControlCommand(vx=vx, vy=0.0, vyaw=vyaw, mode_used="legacy", solve_time_ms=elapsed_ms)

    def _compute_pid(self, pose: Pose2D, odom: OdometryState, dt: float) -> ControlCommand:
        """Closed-loop Kanayama/Stanley PID tracker with anti-windup and derivative filtering."""
        t0 = time.perf_counter()
        assert self.reference is not None
        dt = max(1e-3, float(dt))

        idx, e_lon, e_lat, e_yaw, ref, dist_to_goal = self.reference.project(pose)

        if ref.is_reverse or (idx == 0 and self.reference.is_reverse_start):
            self._int_lat = 0.0
            self._int_yaw = 0.0
            self._int_v = 0.0
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return ControlCommand(
                vx=-abs(self.cfg.fixed_reverse_speed),
                vy=0.0,
                vyaw=0.0,
                mode_used="pid",
                solve_time_ms=elapsed_ms,
            )

        if self.reference.total_length > self.cfg.goal_tolerance_m and dist_to_goal < self.cfg.goal_tolerance_m:
            self._int_lat *= 0.5
            self._int_yaw *= 0.5
            self._int_v = 0.0
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return ControlCommand(vx=0.0, vy=0.0, vyaw=0.0, mode_used="pid", solve_time_ms=elapsed_ms)

        lookahead_idx = min(idx + 2, len(self.reference.samples) - 1)
        la = self.reference.samples[lookahead_idx]
        heading_to_la = wrap_angle(math.atan2(la.y - pose.y, la.x - pose.x) - pose.yaw)
        la_dist = math.hypot(la.x - pose.x, la.y - pose.y)

        if self.reference.total_length <= _REVERSE_DX_EPS:
            vyaw = float(
                np.clip(
                    self.cfg.pid_kp_yaw * e_yaw + ref.w_ref,
                    -self.cfg.max_angular_vel,
                    self.cfg.max_angular_vel,
                )
            )
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return ControlCommand(vx=0.0, vy=0.0, vyaw=vyaw, mode_used="pid", solve_time_ms=elapsed_ms)

        if abs(e_yaw) > self.cfg.force_turn_heading_threshold or (
            la_dist > 0.15 and abs(heading_to_la) > self.cfg.force_turn_heading_threshold
        ):
            turn_err = heading_to_la if la_dist > 0.15 else e_yaw
            vyaw = float(
                np.clip(
                    self.cfg.pid_kp_yaw * turn_err,
                    -self.cfg.max_angular_vel,
                    self.cfg.max_angular_vel,
                )
            )
            self._int_lat *= 0.8
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            return ControlCommand(vx=0.0, vy=0.0, vyaw=vyaw, mode_used="pid", solve_time_ms=elapsed_ms)

        curv_limit = self.cfg.max_linear_vel / (1.0 + self.cfg.mpc_curvature_speed_gain * abs(ref.curvature))
        v_target = min(max(ref.v_ref, 0.0), curv_limit)
        if dist_to_goal < self.cfg.goal_slowdown_dist_m:
            v_brake = math.sqrt(max(0.0, 2.0 * self.cfg.max_linear_acc * max(dist_to_goal - 0.02, 0.0)))
            v_target = min(v_target, v_brake)

        v_target *= max(0.0, math.cos(min(abs(e_yaw), math.pi * 0.5)))

        alpha_d = dt / (self.cfg.pid_deriv_tau + dt)
        if self._prev_e_lat is not None:
            raw_d_lat = (e_lat - self._prev_e_lat) / dt
            raw_d_yaw = wrap_angle(e_yaw - (self._prev_e_yaw or 0.0)) / dt
            self._d_lat_filt += alpha_d * (raw_d_lat - self._d_lat_filt)
            self._d_yaw_filt += alpha_d * (raw_d_yaw - self._d_yaw_filt)
        self._prev_e_lat = e_lat
        self._prev_e_yaw = e_yaw

        v_sched = max(abs(odom.vx), v_target, 0.25)
        lat_term = math.atan2(self.cfg.pid_kp_lat * e_lat, v_sched)
        w_unsat = (
            ref.w_ref
            + self.cfg.pid_kp_yaw * e_yaw
            + lat_term
            + self.cfg.pid_ki_lat * self._int_lat
            + self.cfg.pid_ki_yaw * self._int_yaw
            + self.cfg.pid_kd_lat * self._d_lat_filt
            + self.cfg.pid_kd_yaw * self._d_yaw_filt
        )
        vyaw = float(np.clip(w_unsat, -self.cfg.max_angular_vel, self.cfg.max_angular_vel))

        w_sat = abs(w_unsat - vyaw) > 1e-6
        if not w_sat or (e_lat * (vyaw - w_unsat) > 0.0):
            self._int_lat = float(
                np.clip(
                    self._int_lat + e_lat * dt,
                    -self.cfg.pid_integral_limit,
                    self.cfg.pid_integral_limit,
                )
            )
        if not w_sat or (e_yaw * (vyaw - w_unsat) > 0.0):
            self._int_yaw = float(
                np.clip(
                    self._int_yaw + e_yaw * dt,
                    -self.cfg.pid_integral_limit,
                    self.cfg.pid_integral_limit,
                )
            )

        e_v = v_target - odom.vx
        if self._prev_e_v is not None:
            raw_d_v = (e_v - self._prev_e_v) / dt
            self._d_v_filt += alpha_d * (raw_d_v - self._d_v_filt)
        self._prev_e_v = e_v

        v_unsat = (
            v_target
            + 0.35 * self.cfg.pid_kp_v * e_v
            + self.cfg.pid_ki_v * self._int_v
            + self.cfg.pid_kd_v * self._d_v_filt
            + 0.25 * max(0.0, e_lon)
        )
        vx = float(np.clip(v_unsat, 0.0, self.cfg.max_linear_vel))
        v_sat = abs(v_unsat - vx) > 1e-6
        if not v_sat or (e_v * (vx - v_unsat) > 0.0):
            self._int_v = float(
                np.clip(
                    self._int_v + e_v * dt,
                    -self.cfg.pid_integral_limit,
                    self.cfg.pid_integral_limit,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return ControlCommand(vx=vx, vy=0.0, vyaw=vyaw, mode_used="pid", solve_time_ms=elapsed_ms)

    def _project_controls(self, U: np.ndarray, u_prev: np.ndarray, dt: float) -> np.ndarray:
        """Project control sequence (N, 2) onto velocity and acceleration-rate bounds."""
        N = U.shape[0]
        out = U.copy()
        max_dv = self.cfg.max_linear_acc * dt
        max_dw = self.cfg.max_angular_acc * dt
        pv, pw = float(u_prev[0]), float(u_prev[1])
        for k in range(N):
            v = float(np.clip(out[k, 0], 0.0, self.cfg.max_linear_vel))
            w = float(np.clip(out[k, 1], -self.cfg.max_angular_vel, self.cfg.max_angular_vel))
            v = float(np.clip(v, pv - max_dv, pv + max_dv))
            w = float(np.clip(w, pw - max_dw, pw + max_dw))
            v = float(np.clip(v, 0.0, self.cfg.max_linear_vel))
            w = float(np.clip(w, -self.cfg.max_angular_vel, self.cfg.max_angular_vel))
            out[k, 0] = v
            out[k, 1] = w
            pv, pw = v, w
        return out

    def _rollout_cost(
        self,
        pose0: Pose2D,
        U: np.ndarray,
        refs: list[ReferenceSample],
        u_prev: np.ndarray,
        dt: float,
    ) -> tuple[float, np.ndarray]:
        """Roll out unicycle dynamics and evaluate quadratic tracking + smoothness cost."""
        N = U.shape[0]
        states = np.empty((N + 1, 3), dtype=np.float64)
        states[0] = (pose0.x, pose0.y, pose0.yaw)
        cost = 0.0

        q_lon = self.cfg.mpc_q_lon
        q_lat = self.cfg.mpc_q_lat
        q_yaw = self.cfg.mpc_q_yaw
        r_v = self.cfg.mpc_r_v
        r_w = self.cfg.mpc_r_w
        rd_v = self.cfg.mpc_rd_v
        rd_w = self.cfg.mpc_rd_w

        pv, pw = float(u_prev[0]), float(u_prev[1])
        for k in range(N):
            x, y, yaw = states[k]
            v, w = float(U[k, 0]), float(U[k, 1])
            nx = x + v * dt * math.cos(yaw + 0.5 * w * dt)
            ny = y + v * dt * math.sin(yaw + 0.5 * w * dt)
            nyaw = wrap_angle(yaw + w * dt)
            states[k + 1] = (nx, ny, nyaw)

            ref = refs[k + 1]
            c = math.cos(ref.yaw)
            s = math.sin(ref.yaw)
            dx = nx - ref.x
            dy = ny - ref.y
            e_lon = c * dx + s * dy
            e_lat = -s * dx + c * dy
            e_yaw = wrap_angle(nyaw - ref.yaw)

            scale = self.cfg.mpc_terminal_scale if k == N - 1 else 1.0
            cost += scale * (q_lon * e_lon * e_lon + q_lat * e_lat * e_lat + q_yaw * e_yaw * e_yaw)

            v_ref = min(
                max(ref.v_ref, 0.0),
                self.cfg.max_linear_vel / (1.0 + self.cfg.mpc_curvature_speed_gain * abs(ref.curvature)),
            )
            dv_ref = v - v_ref
            dw_ref = w - ref.w_ref
            cost += r_v * dv_ref * dv_ref + r_w * dw_ref * dw_ref
            cost += rd_v * (v - pv) * (v - pv) + rd_w * (w - pw) * (w - pw)
            pv, pw = v, w

        return float(cost), states

    def _compute_mpc(self, pose: Pose2D, odom: OdometryState, dt_ctrl: float) -> ControlCommand:
        """Warm-started constrained unicycle LTV-MPC with bounded solve time and PID fallback."""
        t0 = time.perf_counter()
        assert self.reference is not None

        idx, _, _, e_yaw, ref0, dist_to_goal = self.reference.project(pose)

        if (
            ref0.is_reverse
            or (idx == 0 and self.reference.is_reverse_start)
            or self.reference.total_length <= _REVERSE_DX_EPS
            or (self.reference.total_length > self.cfg.goal_tolerance_m and dist_to_goal < self.cfg.goal_tolerance_m)
            or abs(e_yaw) > self.cfg.force_turn_heading_threshold
        ):
            cmd = self._compute_pid(pose, odom, dt_ctrl)
            cmd.mode_used = "mpc"
            return cmd

        N = max(3, int(self.cfg.mpc_horizon))
        dt = max(0.02, float(self.cfg.mpc_dt))
        refs = self.reference.sample_horizon(idx, N)

        u_prev = np.array(
            [max(0.0, self._last_cmd_vx), self._last_cmd_vyaw], dtype=np.float64
        )

        if self._mpc_warm_u is not None and self._mpc_warm_u.shape == (N, 2):
            U = np.vstack([self._mpc_warm_u[1:], self._mpc_warm_u[-1:]])
        else:
            U = np.empty((N, 2), dtype=np.float64)
            for k in range(N):
                rk = refs[k]
                vk = min(
                    max(rk.v_ref, 0.0),
                    self.cfg.max_linear_vel
                    / (1.0 + self.cfg.mpc_curvature_speed_gain * abs(rk.curvature)),
                )
                U[k, 0] = vk
                U[k, 1] = rk.w_ref

        U = self._project_controls(U, u_prev, dt)
        cost, states = self._rollout_cost(pose, U, refs, u_prev, dt)

        q_lon = self.cfg.mpc_q_lon
        q_lat = self.cfg.mpc_q_lat
        q_yaw = self.cfg.mpc_q_yaw
        r_v = self.cfg.mpc_r_v
        r_w = self.cfg.mpc_r_w
        rd_v = self.cfg.mpc_rd_v
        rd_w = self.cfg.mpc_rd_w
        budget_s = self.cfg.mpc_max_solve_ms * 1e-3

        n_u = 2 * N
        timed_out = False
        reg = 1e-2

        for _ in range(self.cfg.mpc_max_iters):
            if (time.perf_counter() - t0) > budget_s:
                timed_out = True
                break

            S = np.zeros((N, 3, n_u), dtype=np.float64)
            for k in range(N):
                yaw = states[k, 2]
                v = U[k, 0]
                w = U[k, 1]
                mid_yaw = yaw + 0.5 * w * dt
                cm = math.cos(mid_yaw)
                sm = math.sin(mid_yaw)

                A = np.array(
                    [
                        [1.0, 0.0, -v * dt * sm],
                        [0.0, 1.0, v * dt * cm],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                B = np.array(
                    [
                        [dt * cm, -0.5 * v * dt * dt * sm],
                        [dt * sm, 0.5 * v * dt * dt * cm],
                        [0.0, dt],
                    ],
                    dtype=np.float64,
                )
                if k > 0:
                    S[k, :, : 2 * k] = A @ S[k - 1, :, : 2 * k]
                S[k, :, 2 * k : 2 * k + 2] = B

            H = np.zeros((n_u, n_u), dtype=np.float64)
            g = np.zeros(n_u, dtype=np.float64)

            for k in range(N):
                ref = refs[k + 1]
                c = math.cos(ref.yaw)
                s = math.sin(ref.yaw)
                R_err = np.array(
                    [
                        [c, s, 0.0],
                        [-s, c, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                dx = states[k + 1, 0] - ref.x
                dy = states[k + 1, 1] - ref.y
                err = np.array(
                    [
                        c * dx + s * dy,
                        -s * dx + c * dy,
                        wrap_angle(states[k + 1, 2] - ref.yaw),
                    ],
                    dtype=np.float64,
                )
                scale = self.cfg.mpc_terminal_scale if k == N - 1 else 1.0
                W = scale * np.array([q_lon, q_lat, q_yaw], dtype=np.float64)
                col_end = 2 * (k + 1)
                J = R_err @ S[k, :, :col_end]
                WJ = W[:, None] * J
                H[:col_end, :col_end] += J.T @ WJ
                g[:col_end] += J.T @ (W * err)

                v_ref = min(
                    max(ref.v_ref, 0.0),
                    self.cfg.max_linear_vel
                    / (1.0 + self.cfg.mpc_curvature_speed_gain * abs(ref.curvature)),
                )
                iv = 2 * k
                iw = 2 * k + 1
                H[iv, iv] += r_v
                H[iw, iw] += r_w
                g[iv] += r_v * (U[k, 0] - v_ref)
                g[iw] += r_w * (U[k, 1] - ref.w_ref)

                if k == 0:
                    H[iv, iv] += rd_v
                    H[iw, iw] += rd_w
                    g[iv] += rd_v * (U[0, 0] - u_prev[0])
                    g[iw] += rd_w * (U[0, 1] - u_prev[1])
                else:
                    piv = 2 * (k - 1)
                    piw = 2 * (k - 1) + 1
                    H[iv, iv] += rd_v
                    H[piv, piv] += rd_v
                    H[iv, piv] -= rd_v
                    H[piv, iv] -= rd_v
                    dv = U[k, 0] - U[k - 1, 0]
                    g[iv] += rd_v * dv
                    g[piv] -= rd_v * dv

                    H[iw, iw] += rd_w
                    H[piw, piw] += rd_w
                    H[iw, piw] -= rd_w
                    H[piw, iw] -= rd_w
                    dw = U[k, 1] - U[k - 1, 1]
                    g[iw] += rd_w * dw
                    g[piw] -= rd_w * dw

            H_reg = H + reg * np.eye(n_u)
            try:
                du = np.linalg.solve(H_reg, -g)
            except np.linalg.LinAlgError:
                timed_out = True
                break

            if not np.all(np.isfinite(du)):
                timed_out = True
                break

            improved = False
            step = 1.0
            for _ in range(5):
                U_cand = self._project_controls(U + step * du.reshape(N, 2), u_prev, dt)
                cand_cost, cand_states = self._rollout_cost(pose, U_cand, refs, u_prev, dt)
                if cand_cost < cost - 1e-6:
                    rel_imp = (cost - cand_cost) / max(cost, 1.0)
                    U = U_cand
                    cost = cand_cost
                    states = cand_states
                    improved = True
                    reg = max(1e-3, reg * 0.5)
                    if rel_imp < 1e-3:
                        step = 0.0
                    break
                step *= 0.5

            if improved and step == 0.0:
                break
            if not improved:
                if float(np.linalg.norm(du)) < 5e-3:
                    break
                reg = min(10.0, reg * 4.0)

        self.mpc_solve_count += 1
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        if timed_out or not np.all(np.isfinite(U)):
            self.mpc_fallback_count += 1
            fb = self._compute_pid(pose, odom, dt_ctrl)
            fb.fallback_used = True
            fb.solve_time_ms = elapsed_ms + fb.solve_time_ms
            return fb

        self._mpc_warm_u = U.copy()
        vx = float(U[0, 0])
        vyaw = float(U[0, 1])

        if odom.valid and vx > self.cfg.linear_engage_threshold:
            v_err = vx - odom.vx
            vx = float(np.clip(vx + 0.15 * v_err, 0.0, self.cfg.max_linear_vel))

        return ControlCommand(
            vx=vx,
            vy=0.0,
            vyaw=vyaw,
            mode_used="mpc",
            solve_time_ms=elapsed_ms,
            fallback_used=False,
        )

    def compute_command(
        self,
        odom: OdometryState | None,
        dt: float,
        now_ns: int | None = None,
    ) -> ControlCommand:
        """Compute raw target velocity command for the current odometry and path."""
        if self.reference is None or len(self._raw_poses_cam) < 2:
            return ControlCommand(mode_used=self.cfg.mode)

        if self.cfg.mode == "legacy" or odom is None or not odom.valid:
            cmd = self._compute_legacy()
        else:
            pose = self._compensate_latency(odom, now_ns)
            if self.cfg.mode == "pid":
                cmd = self._compute_pid(pose, odom, dt)
            elif self.cfg.mode == "mpc":
                cmd = self._compute_mpc(pose, odom, dt)
            else:
                raise ValueError(f"Unsupported controller mode: {self.cfg.mode!r}")

        self._last_cmd_vx = cmd.vx
        self._last_cmd_vyaw = cmd.vyaw
        return cmd

    def step_output(
        self,
        odom: OdometryState | None,
        dt: float,
        path_age_s: float,
        path_period_ema: float,
        paused: bool = False,
        now_ns: int | None = None,
    ) -> ControlCommand:
        """Run closed-loop control + hardware-aware output stage in one step."""
        raw = self.compute_command(odom=odom, dt=dt, now_ns=now_ns)
        vx, vyaw = self.output_stage.apply(
            target_vx=raw.vx,
            target_vyaw=raw.vyaw,
            dt=dt,
            path_age_s=path_age_s,
            path_period_ema=path_period_ema,
            paused=paused,
        )
        self._last_cmd_vx = vx
        self._last_cmd_vyaw = vyaw
        return ControlCommand(
            vx=vx,
            vy=0.0,
            vyaw=vyaw,
            mode_used=raw.mode_used,
            solve_time_ms=raw.solve_time_ms,
            fallback_used=raw.fallback_used,
        )
