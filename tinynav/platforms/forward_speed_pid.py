"""Bounded forward-speed feedback for the straight segments of a TinyNav path."""

import numpy as np
from scipy.spatial.transform import Rotation


def _ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


class ForwardSpeedPID:
    def __init__(self, robot):
        self.offset = robot.cam_offset_3d
        self.max_speed = robot.max_linear_vel
        self.min_speed = robot.min_linear_vel
        self.kp, self.ki, self.kd = 0.45, 0.8, 0.02
        self.reset()

    def reset(self):
        self.anchor = None
        self.speed = None
        self.latest_speed = None
        self.acceleration = 0.0
        self.clear_correction()

    def clear_correction(self):
        self.integral = 0.0
        self.reference = None
        self.last_sample = None
        self.settled_since = None

    def observe(self, msg, now):
        """Sample control-centre displacement in sensor time, with a wall-time watchdog."""
        pose = msg.pose.pose
        p, q = pose.position, pose.orientation
        xyz = np.array([p.x, p.y, p.z])
        quat = np.array([q.x, q.y, q.z, q.w])
        if not np.isfinite(xyz).all() or not 0.99 < quat @ quat < 1.01:
            self.reset()
            return
        rot = Rotation.from_quat(quat).as_matrix()
        # /slam/odometry is an optical camera pose. Its +Z axis points forward.
        center = (xyz - rot @ self.offset)[:2]
        forward = rot[:2, 2]
        stamp = _ns(msg.header.stamp)
        frame = (msg.header.frame_id, msg.child_frame_id)
        sample = (stamp, now, center, forward, frame)
        if self.anchor is None:
            self.anchor = sample
            return

        old_stamp, received, origin, heading, old_frame = self.anchor
        dt = (stamp - old_stamp) * 1e-9
        if dt < 0 or dt > 0.3 or now - received > 0.3 or frame != old_frame:
            self.reset()
            self.anchor = sample
            return
        if dt < 0.08:  # Accumulate high-rate odometry. Duplicates cannot refresh the watchdog.
            return

        delta = center - origin
        axis = forward + heading
        length = np.linalg.norm(axis)
        if length < 1 or np.linalg.norm(delta) > 1.5 * self.max_speed * dt:
            self.reset()
            return
        self.anchor = sample
        speed = float(delta @ axis / (length * dt))
        self.latest_speed = speed
        previous = self.speed if self.speed is not None else speed
        self.speed = previous + dt / (0.12 + dt) * (speed - previous)
        self.acceleration = (self.speed - previous) / dt

    def correct(self, target, previous, now, path_stamp):
        """Adjust a fresh cruise command. The caller still enforces the acceleration limit."""
        limit = min(0.12, 0.25 * target)
        if (
            self.speed is None
            or now - self.anchor[1] > 0.3
            or abs(_ns(path_stamp) - self.anchor[0]) > 300_000_000
            or min(self.speed, self.latest_speed) < 0.25 * target
            or abs(previous - target) > limit + 1e-6
        ):
            self.clear_correction()
            return target
        stamp = self.anchor[0]
        if self.reference is None or abs(target - self.reference) > 0.01:
            self.clear_correction()
            self.reference = target
        if self.last_sample is None:
            # Allow the normal acceleration ramp and sensor filter to settle.
            if abs(previous - target) > 0.01:
                self.settled_since = None
                return target
            if self.settled_since is None:
                self.settled_since = stamp
            if stamp - self.settled_since < 600_000_000:
                return target
            self.last_sample = stamp

        # Integrate once per sensor sample and differentiate the measurement,
        # so a new path cannot produce a derivative kick.
        dt = (stamp - self.last_sample) * 1e-9
        self.last_sample = stamp
        error = target - self.speed
        lo = max(-limit, self.min_speed - target)
        hi = min(limit, self.max_speed - target)
        if abs(error) < 0.01:
            return target + float(np.clip(self.integral, lo, hi))
        self.integral = float(np.clip(self.integral + self.ki * error * dt, lo, hi))
        feedback = self.kp * error + self.integral - self.kd * self.acceleration
        return target + float(np.clip(feedback, lo, hi))
