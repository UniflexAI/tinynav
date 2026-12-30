"""Yaw control for forward, constant-curvature segments of the planner lattice."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


class ArcRatePID:
    # Gains operate on yaw rate error (rad/s). Times are in seconds.
    kp, ki, kd = 0.7, 1.2, 0.015
    derivative_tau = 0.12
    trim_tau = 0.08
    max_age_ns = 200_000_000

    def __init__(self):
        self.reset()

    def reset(self):
        self.curvature = 0.0
        self.reset_feedback()

    def reset_feedback(self):
        self.stamp = None
        self.error = self.integral = self.derivative = self.correction = 0.0

    def set_segment(self, chord, turn):
        # Recover signed curvature from chord length and change in heading.
        curvature = 2.0 * math.sin(turn / 2.0) / chord if chord > 1e-6 else 0.0
        if not math.isclose(curvature, self.curvature, rel_tol=1e-4, abs_tol=1e-6):
            self.reset()
        self.curvature = curvature

    def _measurement(self, odom, now_ns):
        # imu_propagator_node publishes world velocity but camera-frame gyro.
        if odom is None or odom.header.frame_id != 'world' or odom.child_frame_id != 'camera':
            return None
        ts = odom.header.stamp
        stamp = ts.sec * 1_000_000_000 + ts.nanosec
        if stamp <= 0 or not 0 <= now_ns - stamp <= self.max_age_ns:
            return None
        q = odom.pose.pose.orientation
        quat = [q.x, q.y, q.z, q.w]
        v = odom.twist.twist.linear
        yaw = -odom.twist.twist.angular.y
        if not np.isfinite([v.x, v.y, v.z, yaw]).all() or not 0.99 < np.linalg.norm(quat) < 1.01:
            return None
        # Camera +Z points forward. All configured cameras are on the centerline.
        speed = Rotation.from_quat(quat).inv().apply([v.x, v.y, v.z])[2]
        return stamp, speed, yaw

    def command(self, speed, yaw, min_yaw, odom, now_ns):
        if self.curvature * yaw <= 0 or abs(yaw) < min_yaw:
            return yaw

        limit = abs(yaw)
        base = abs(self.curvature) * speed
        sample = self._measurement(odom, now_ns)
        if sample is None or (self.stamp is not None and sample[0] < self.stamp):
            self.reset_feedback()
        elif sample[0] != self.stamp:
            stamp, measured_speed, measured_yaw = sample
            dt = (stamp - self.stamp) * 1e-9 if self.stamp is not None else 0.0
            # Work in the direction of the requested turn for symmetric limits.
            err = abs(self.curvature) * measured_speed - math.copysign(1.0, yaw) * measured_yaw
            if 0.0 < dt <= self.max_age_ns * 1e-9:
                self.derivative += (err - self.error - dt * self.derivative) / (self.derivative_tau + dt)
            else:
                self.integral = self.derivative = dt = 0.0

            bound = min(0.15, 0.25 * limit)
            pd = self.kp * err + self.kd * self.derivative
            effort = pd + self.integral
            # Integrate only toward the executable range, including the trim limit.
            if (err > 0 and effort < min(bound, limit - base)) or (
                    err < 0 and effort > max(-bound, min_yaw - base)):
                self.integral = float(np.clip(self.integral + self.ki * err * dt, -bound, bound))
            # Tight arcs magnify speed noise. Smooth the trim in sample time,
            # leaving the geometric response and stale-path handling immediate.
            trim = float(np.clip(pd + self.integral, -bound, bound))
            if dt > 0.0:
                trim = self.correction + dt / (self.trim_tau + dt) * (trim - self.correction)
            self.correction = float(np.clip(trim, -bound, bound))
            self.stamp, self.error = stamp, err

        return math.copysign(float(np.clip(base + self.correction, min_yaw, limit)), yaw)
