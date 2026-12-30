"""Closed-loop PID trajectory tracking for the cmd_vel control node.

The planner publishes world-frame poses of the selected trajectory every
``planner_dt * path_pose_stride`` seconds.  The legacy controller only
differentiates the first two poses, so it is open loop: an odometry offset,
heading error or yaw-gain error never changes the command.

This module keeps a small number of pure NumPy helpers (no ROS imports) so the
controller can be unit tested and tuned on a laptop:

* :class:`PathReference` - arc-length parameterised reference built from the
  planner poses, including the arc-length projection of the robot on it.
* :class:`PidTracker` - bearing PID around a speed-scheduled look-ahead point
  with path turn-rate feed-forward, plus a longitudinal speed PID driven by
  odometry.  The node keeps ownership of pause, stale-path, reverse and limit
  handling; the tracker only returns a forward (vx, wz) pair.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, pi, sin

import numpy as np

_EPS = 1e-9


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (angle + pi) % (2.0 * pi) - pi


@dataclass(frozen=True)
class Projection:
    """Result of projecting the robot onto the reference path."""

    s: float
    lateral: float  # metres, positive when the robot is left of the path
    heading: float  # reference heading at s, radians
    closest_x: float
    closest_y: float


class PathReference:
    """Arc-length parameterised reference reconstructed from planner poses.

    ``poses`` are ``(x, y, yaw)`` triples of the control centre in the world
    frame, uniformly spaced by ``pose_dt`` seconds and produced by the planner's
    trajectory library: each planner step rotates the heading first and then
    translates along the new heading (right-end Euler).  Because the planner
    integrates that model with constant speed and turn rate, the path can be
    reconstructed at the planner step resolution ``planner_dt`` from the
    published poses.  Doing so (a) recovers the planning state one planner step
    before the first published pose and (b) replaces the coarse 1 s chords by
    the real curved trajectory.  That keeps bearings and arc lengths accurate
    on tight turns instead of feeding chord discretisation error back into the
    steering command.
    """

    def __init__(self, poses, pose_dt: float, max_turn_rate: float, planner_dt: float = 0.1):
        data = np.asarray(poses, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3 or len(data) < 2:
            raise ValueError("poses must be an (N, 3) array with N >= 2")
        if not np.isfinite(data).all():
            raise ValueError("poses contain non-finite values")
        if pose_dt <= 0.0 or planner_dt <= 0.0:
            raise ValueError("pose_dt and planner_dt must be positive")
        self.poses = data
        self.pose_dt = float(pose_dt)
        self.planner_dt = float(planner_dt)
        self.substeps = max(1, int(round(self.pose_dt / self.planner_dt)))
        self.dt = self.pose_dt / self.substeps
        n = len(data)
        yaw = np.array([wrap_angle(v) for v in data[:, 2]], dtype=float)
        chord_vec = np.diff(data[:, :2], axis=0)
        chord = np.hypot(chord_vec[:, 0], chord_vec[:, 1])
        dyaw = np.array([wrap_angle(b - a) for a, b in zip(yaw[:-1], yaw[1:])])
        self.node_turn_rate = np.clip(dyaw / self.pose_dt, -max_turn_rate, max_turn_rate)
        # Recover the sampled speed from the chord length.  With the planner's
        # right-end Euler steps, a constant turn rate w shrinks the chord over
        # ``substeps`` planner steps by |sin(N w dt / 2) / (N sin(w dt / 2))|.
        factors = []
        for w in self.node_turn_rate:
            half = 0.5 * w * self.dt
            if abs(sin(half)) < 1e-9:
                factors.append(1.0)
            else:
                factors.append(abs(sin(self.substeps * half) / (self.substeps * sin(half))))
        self.node_speed = chord / (self.pose_dt * np.maximum(np.asarray(factors), 1e-3))
        # Reverse trajectories keep the heading constant and step backwards.
        forward0 = np.array([cos(yaw[0]), sin(yaw[0])])
        self.reverse = bool(float(chord_vec[0] @ forward0) < 0.0) if chord[0] > 1e-6 else False

        # Reconstruct the trajectory on the planner step grid.  The planner
        # stores a pose after every integration step and publishes indices
        # 0, stride, 2*stride, ...; hence fine index 0 is the planning state,
        # index 1 is the first published pose and pose k sits at
        # 1 + k * substeps.
        m = 2 + (n - 1) * self.substeps
        fx = np.empty(m)
        fy = np.empty(m)
        fyaw = np.empty(m)
        fomega = np.empty(m)
        fspeed = np.empty(m)
        w0 = self.node_turn_rate[0]
        v0 = self.node_speed[0]
        fyaw[0] = wrap_angle(yaw[0] - w0 * self.dt)
        fx[0] = data[0, 0] - v0 * self.dt * cos(yaw[0])
        fy[0] = data[0, 1] - v0 * self.dt * sin(yaw[0])
        for j in range(1, m):
            # j = 1 is the first planner step (planning state -> pose 0); the
            # following substeps of segment k lead to pose k + 1.
            k = min(n - 2, max(0, (j - 2) // self.substeps))
            wk = self.node_turn_rate[k]
            vk = self.node_speed[k]
            fyaw[j] = wrap_angle(fyaw[j - 1] + wk * self.dt)
            fx[j] = fx[j - 1] + vk * self.dt * cos(fyaw[j])
            fy[j] = fy[j - 1] + vk * self.dt * sin(fyaw[j])
            fomega[j - 1] = wk
            fspeed[j - 1] = vk
        fomega[-1] = fomega[-2]
        fspeed[-1] = fspeed[-2]
        self.node_index = [1 + k * self.substeps for k in range(n)]
        if self.reverse:
            # Reverse vocabulary: straight backwards motion, no heading change.
            fx = data[0, 0] + chord_vec[0, 0] * (np.arange(m) - 1) / max(m - 2, 1)
            fy = data[0, 1] + chord_vec[0, 1] * (np.arange(m) - 1) / max(m - 2, 1)
            fyaw[:] = yaw[0]
        self.fx, self.fy, self.fyaw = fx, fy, fyaw
        self.fomega, self.fspeed = fomega, fspeed
        fdx = np.diff(fx)
        fdy = np.diff(fy)
        fs = np.concatenate(([0.0], np.cumsum(np.hypot(fdx, fdy))))
        self.s = fs
        self.length = float(fs[-1])
        self.is_rotation_only = (not self.reverse) and self.length < 1e-4

    # ------------------------------------------------------------------ queries
    def segment_index(self, s: float) -> int:
        idx = int(np.searchsorted(self.s, s, side="right")) - 1
        return int(np.clip(idx, 0, len(self.s) - 2))

    def interpolate(self, s: float):
        """Return ``(x, y, yaw, turn_rate, speed)`` at arc length ``s``."""
        s = float(np.clip(s, 0.0, self.length))
        k = self.segment_index(s)
        seg = max(self.s[k + 1] - self.s[k], _EPS)
        f = (s - self.s[k]) / seg
        x = self.fx[k] + (self.fx[k + 1] - self.fx[k]) * f
        y = self.fy[k] + (self.fy[k + 1] - self.fy[k]) * f
        yaw = wrap_angle(self.fyaw[k] + wrap_angle(self.fyaw[k + 1] - self.fyaw[k]) * f)
        return float(x), float(y), float(yaw), float(self.fomega[k]), float(self.fspeed[k])

    def project(self, x: float, y: float) -> Projection:
        """Closest point on the polyline to ``(x, y)`` in the plane."""
        ax = self.fx[:-1]
        ay = self.fy[:-1]
        dx = self.fx[1:] - ax
        dy = self.fy[1:] - ay
        seg2 = dx * dx + dy * dy
        safe = np.maximum(seg2, _EPS * _EPS)
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / safe, 0.0, 1.0)
        cx = ax + t * dx
        cy = ay + t * dy
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        k = int(np.argmin(d2))
        tk = float(t[k])
        s = float(self.s[k] + tk * (self.s[k + 1] - self.s[k]))
        heading = wrap_angle(self.fyaw[k] + wrap_angle(self.fyaw[k + 1] - self.fyaw[k]) * tk)
        # Positive when the robot lies to the left of the reference heading.
        lateral = cos(heading) * (y - cy[k]) - sin(heading) * (x - cx[k])
        return Projection(s=s, lateral=float(lateral), heading=float(heading),
                          closest_x=float(cx[k]), closest_y=float(cy[k]))


@dataclass
class TrackerConfig:
    """Gains and limits.  Distances in metres, angles in radians, gains in SI."""

    # Look-ahead point s_ref = s + lookahead_min + lookahead_time * v_ref.
    lookahead_min: float = 0.45
    lookahead_time: float = 0.9
    lookahead_max: float = 1.4
    # Bearing PID: kp = angular_kp * v / L.  angular_kp = 2 is the classic
    # pure-pursuit law omega = 2 v sin(bearing) / L; the path curvature is
    # already encoded in the bearing to the look-ahead point.
    angular_kp: float = 2.0
    angular_ki: float = 0.55
    angular_kd: float = 0.10
    # Longitudinal PID on (v_ref - v_measured).
    speed_kp: float = 0.55
    speed_ki: float = 1.20
    speed_kd: float = 0.0
    # Integral clamp for the bearing loop (rad*s) and speed loop (m).
    angular_integral_limit: float = 0.6
    speed_integral_limit: float = 0.30
    # Bearing above which the robot turns in place, as in the legacy node.
    rotate_first_angle: float = 0.45
    rotate_gain: float = 1.6
    rotate_rate: float = 0.6
    # Derivative low-pass factor in (0, 1]; 1 disables filtering.
    derivative_alpha: float = 0.55
    # Slow down when the lateral error is large.
    lateral_slow_start: float = 0.35
    lateral_slow_min_scale: float = 0.35


@dataclass
class TrackerOutput:
    vx: float
    wz: float
    rotating: bool = False
    reverse: bool = False
    valid: bool = True
    lateral: float = 0.0
    bearing: float = 0.0


class PidTracker:
    """Speed-scheduled bearing PID + longitudinal PID.

    ``step`` is called on every command tick with the current robot pose
    ``(x, y, yaw)`` at the control centre, the measured forward speed from
    odometry (``None`` when unavailable) and a :class:`PathReference`.
    """

    def __init__(self, config: TrackerConfig, *, min_speed: float, max_speed: float,
                 max_turn_rate: float, min_turn_rate: float):
        self.cfg = config
        self.min_speed = float(min_speed)
        self.max_speed = float(max_speed)
        self.max_turn_rate = float(max_turn_rate)
        self.min_turn_rate = float(min_turn_rate)
        self.reset()

    def reset(self) -> None:
        self._i_ang = 0.0
        self._i_speed = 0.0
        self._prev_bearing = None
        self._prev_t = None
        self._d_bearing = 0.0
        self._v_cmd = 0.0

    # ---------------------------------------------------------------- helpers
    def _clamp(self, value: float, limit: float) -> float:
        return float(np.clip(value, -limit, limit))

    def _bearing_and_ref(self, x, y, yaw, ref: PathReference, proj: Projection, v_ref: float):
        cfg = self.cfg
        lookahead = cfg.lookahead_min + cfg.lookahead_time * max(v_ref, 0.0)
        lookahead = float(np.clip(lookahead, cfg.lookahead_min, cfg.lookahead_max))
        s_ref = min(proj.s + lookahead, ref.length)
        rx, ry, yaw_ref, omega_ref, _ = ref.interpolate(s_ref)
        dist = float(np.hypot(rx - x, ry - y))
        bearing = wrap_angle(atan2(ry - y, rx - x) - yaw)
        return rx, ry, yaw_ref, omega_ref, dist, bearing, lookahead

    # ------------------------------------------------------------------- step
    def step(self, robot_pose, v_measured, now: float, ref: PathReference) -> TrackerOutput:
        x, y, yaw = (float(robot_pose[0]), float(robot_pose[1]), wrap_angle(float(robot_pose[2])))
        cfg = self.cfg
        if ref.reverse:
            self.reset()
            return TrackerOutput(vx=-0.3, wz=0.0, reverse=True)
        if ref.is_rotation_only or ref.length < 1e-6:
            return TrackerOutput(vx=0.0, wz=0.0, valid=False)

        proj = ref.project(x, y)
        dt = 0.0 if self._prev_t is None else float(np.clip(now - self._prev_t, 1e-3, 0.25))
        self._prev_t = float(now)

        # Reference speed at the projection; the planner keeps a constant
        # speed along one trajectory, so sampling at the look-ahead point gives
        # the same value and stays valid at the end of the path.
        _, _, _, _, v_ref = ref.interpolate(proj.s)
        v_ref = float(np.clip(v_ref, 0.0, self.max_speed))

        rx, ry, yaw_ref, omega_ref, dist, bearing, lookahead = self._bearing_and_ref(x, y, yaw, ref, proj, v_ref)

        # Large bearing error: rotate in place, do not drive forward.
        if abs(bearing) > cfg.rotate_first_angle:
            self._i_ang = 0.0
            self._prev_bearing = bearing
            self._d_bearing = 0.0
            self._v_cmd = 0.0
            if abs(bearing) > np.deg2rad(80.0):
                wz = self._clamp(bearing, self.max_turn_rate)
            else:
                wz = self._clamp(cfg.rotate_gain * bearing, cfg.rotate_rate)
            return TrackerOutput(vx=0.0, wz=wz, rotating=True, lateral=proj.lateral, bearing=bearing)

        # Derivative of the bearing error with a first-order low-pass filter.
        if dt > 0.0 and self._prev_bearing is not None:
            raw_d = wrap_angle(bearing - self._prev_bearing) / dt
            raw_d = self._clamp(raw_d, 10.0)
            self._d_bearing += cfg.derivative_alpha * (raw_d - self._d_bearing)
        self._prev_bearing = bearing

        # Bearing PID.  Proportional gain follows pure pursuit: kp = k * v / L.
        # No separate turn-rate feed-forward is added: the bearing to the
        # look-ahead point already carries the path curvature.
        v_eff = max(v_ref, self.min_speed)
        kp = cfg.angular_kp * v_eff / max(lookahead, 0.1)
        self._i_ang = self._clamp(self._i_ang + bearing * dt, cfg.angular_integral_limit)
        # Anti-windup: do not integrate while the yaw command is saturated in
        # the same direction.
        wz_unsat = kp * bearing + cfg.angular_ki * self._i_ang + cfg.angular_kd * self._d_bearing
        if abs(wz_unsat) > self.max_turn_rate and wz_unsat * bearing > 0.0:
            self._i_ang -= bearing * dt
        wz = self._clamp(wz_unsat, self.max_turn_rate)
        if abs(wz) < self.min_turn_rate and abs(bearing) < np.deg2rad(4.0):
            wz = 0.0

        # Longitudinal PID: odometry speed feedback removes drag / gain bias.
        if v_measured is None or not np.isfinite(v_measured):
            v_meas = None
        else:
            v_meas = float(np.clip(v_measured, -self.max_speed, self.max_speed))
        if v_meas is None:
            v_cmd = v_ref
            self._i_speed = 0.0
        else:
            e_v = v_ref - v_meas
            self._i_speed = self._clamp(self._i_speed + e_v * dt, cfg.speed_integral_limit)
            v_cmd = v_ref + cfg.speed_kp * e_v + cfg.speed_ki * self._i_speed
        # Slow down when laterally far from the path; never reverse here.
        excess = abs(proj.lateral) - cfg.lateral_slow_start
        if excess > 0.0:
            scale = max(cfg.lateral_slow_min_scale, 1.0 - excess)
            v_cmd *= scale
        v_cmd = float(np.clip(v_cmd, 0.0, self.max_speed))
        # Same minimum-speed semantics as the legacy node: either engage at
        # the executable minimum or stay at zero when the reference stops.
        if 0.0 < v_cmd < self.min_speed:
            v_cmd = self.min_speed if v_ref >= self.min_speed else 0.0
        self._v_cmd = v_cmd
        return TrackerOutput(vx=v_cmd, wz=float(wz), lateral=proj.lateral, bearing=bearing)
