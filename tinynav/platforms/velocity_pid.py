"""Bounded velocity feedback for the cmd_vel controller."""

import math

import numpy as np
from scipy.spatial.transform import Rotation


MAX_SAMPLE_GAP = 0.25  # seconds


def body_rates(odom, camera_offset):
    """Return forward speed and yaw rate at the robot's control center."""
    # imu_propagator_node publishes world velocity but camera-frame gyro.
    q = odom.pose.pose.orientation
    quat = np.array([q.x, q.y, q.z, q.w])
    v = odom.twist.twist.linear
    gyro = odom.twist.twist.angular
    if not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-9:
        return None
    forward = Rotation.from_quat(quat).as_matrix()[:, 2]
    # Subtract the forward component of gyro x offset (camera offset.y is zero).
    speed = forward @ [v.x, v.y, v.z] + gyro.y * camera_offset[0]
    yaw = -gyro.y  # Camera +y points down.
    if not math.isfinite(speed) or not math.isfinite(yaw):
        return None
    return float(speed), yaw


class VelocityPID:
    """Add a bounded correction without changing the planner's direction."""

    def __init__(self, minimum, maximum, kp=0.4, ki=1.2, kd=0.015):
        self.minimum = minimum
        self.maximum = maximum
        self.kp, self.ki, self.kd = kp, ki, kd
        self.reset()

    def reset(self):
        self.stamp = None
        self.last_target = 0.0
        self.last_measured = 0.0
        self.integral = 0.0
        self.slope = 0.0

    def update(self, target, measured, stamp_ns, previous=0.0, max_step=math.inf):
        if target == 0 or abs(target) < self.minimum:
            self.reset()
            return target

        dt = (stamp_ns - self.stamp) * 1e-9 if self.stamp is not None else 0.0
        if dt < 0 or dt > MAX_SAMPLE_GAP or target * self.last_target < 0:
            self.reset()
            dt = 0.0

        # Differentiate the measurement, not a step in the planner command.
        if dt > 0:
            self.slope += (measured - self.last_measured - self.slope * dt) / (0.1 + dt)
        self.stamp = stamp_ns
        self.last_measured = measured
        self.last_target = target

        error = target - measured
        # Limit trim to 30%. Leave the node's speed and slew limits in charge.
        low = max(self.minimum, 0.7 * abs(target))
        high = min(self.maximum, 1.3 * abs(target))
        if target < 0:
            low, high = -high, -low
        request = target + self.kp * error - self.kd * self.slope
        self.integral = min(high - target, max(low - target, self.integral))
        delta = self.ki * error * dt
        candidate = request + self.integral + delta
        if low <= candidate <= high and abs(candidate - previous) <= max_step:
            self.integral += delta
        return min(high, max(low, request + self.integral))
