"""Optional visual feedback for the Gazebo controller. No ROS dependency."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from tinynav.core.robot_specs import ROBOT_CONFIG


STOP = (0.0, 0.0)
TIMEOUT = 0.35  # seconds without a fresh measurement or plan
PREVIEW = 0.35  # metres ahead of the control centre
PLANNER_DT = 0.1
STRIDE = 10


def _pose(pose, camera_offset=None):
    p, q = pose.position, pose.orientation
    xyz = np.array([p.x, p.y, p.z])
    rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    if camera_offset is not None:
        # Odometry is the camera pose. The planner has already subtracted
        # this offset from each path position (PlanningNode.camera_to_robot_center).
        xyz = xyz - rotation @ camera_offset
    forward = rotation[:2, 2]  # optical +Z projected into world XY
    if not np.isfinite(xyz).all() or not np.isfinite(rotation).all() or np.linalg.norm(forward) < 1e-6:
        raise ValueError("invalid planar pose")
    return xyz[:2], math.atan2(forward[1], forward[0])


def _direction(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)])


def _stamp(header):
    if header.frame_id != "world" or not 0 <= header.stamp.nanosec < 1_000_000_000:
        raise ValueError("expected a stamped world pose")
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


@dataclass
class _Plan:
    origin: np.ndarray
    yaw: float
    speed: float
    rate: float

    @classmethod
    def from_path(cls, path):
        if len(path.poses) < 2 or any(p.header.frame_id not in ("", "world") for p in path.poses[:2]):
            raise ValueError("need two world poses")
        (p, yaw), (q, end_yaw) = [_pose(item.pose) for item in path.poses[:2]]
        angle = math.remainder(end_yaw - yaw, math.tau)
        # PlanningNode publishes samples 0, 10, ... with identical stamps.
        # Each integration step turns first, then advances. Project onto the
        # displacement of a unit-speed arc, not onto the initial heading.
        basis = PLANNER_DT * sum(_direction(yaw + angle * k / STRIDE) for k in range(1, STRIDE + 1))
        speed = float((q - p) @ basis / (basis @ basis))
        rate = angle / (STRIDE * PLANNER_DT)
        if not math.isfinite(speed) or np.linalg.norm(q - p - speed * basis) > 0.05:
            raise ValueError("inconsistent arc")
        # Sample zero is already one integration step after the sensor stamp.
        return cls(p - PLANNER_DT * speed * _direction(yaw), yaw - rate * PLANNER_DT, speed, rate)

    def reference(self, age):
        half_angle = 0.5 * self.rate * age
        distance = self.speed * age * np.sinc(half_angle / math.pi)
        position = self.origin + distance * _direction(self.yaw + half_angle)
        forward = _direction(self.yaw + 2 * half_angle)
        left = np.array([-forward[1], forward[0]])
        return position + PREVIEW * forward, self.speed * forward + PREVIEW * self.rate * left


class SimulatorTracker:
    """Track a point ahead of the simulated base with a world-frame PID.

    Source stamps align odometry with the reference. Receipt times are from
    a monotonic clock, independent of Gazebo's time origin and pauses.
    """

    def __init__(self, robot=ROBOT_CONFIG):
        self.robot = robot
        self.plan = self.observation = None
        self.plan_stamp = self.odom_stamp = None
        self.plan_time = self.odom_time = -math.inf
        self._reset_feedback()

    def _reset_feedback(self):
        self.integral = np.zeros(2)
        self.derivative = np.zeros(2)
        self.previous = None
        self.last_command = STOP

    def set_path(self, msg, now):
        try:
            stamp = _stamp(msg.header)
            if self.plan_stamp is not None and stamp <= self.plan_stamp:
                raise ValueError("old plan")
            plan = _Plan.from_path(msg)
            if (abs(plan.speed) > self.robot.max_linear_vel + 1e-3 or
                    abs(plan.rate) > self.robot.max_angular_vel + 1e-3):
                raise ValueError("outside planner limits")
        except ValueError:
            self.plan = None
            self._reset_feedback()
            return False
        if (self.plan is None or now - self.plan_time > TIMEOUT or
                self.plan.speed <= 1e-6 or plan.speed <= 1e-6):
            self._reset_feedback()
        self.plan_stamp, self.plan_time = stamp, now
        self.plan = plan
        if abs(plan.speed) <= 1e-6 and abs(plan.rate) <= 1e-6:
            self.plan = None
            return False
        return True

    def set_odometry(self, msg, now):
        try:
            stamp = _stamp(msg.header)
            if self.odom_stamp is not None and stamp <= self.odom_stamp:
                raise ValueError("old odometry")
            if msg.child_frame_id != "camera":
                raise ValueError("expected camera odometry")
            pose = _pose(msg.pose.pose, self.robot.cam_offset_3d)
        except ValueError:
            self.observation = None
            self._reset_feedback()
            return False
        self.observation = pose
        self.odom_stamp, self.odom_time = stamp, now
        return True

    def command(self, now):
        if self.plan is None or self.observation is None:
            return STOP
        if now - min(self.plan_time, self.odom_time) > TIMEOUT:
            self.plan = self.observation = None
            self._reset_feedback()
            return STOP
        age = (self.odom_stamp - self.plan_stamp) * 1e-9
        if not 0 <= age <= TIMEOUT:
            self._reset_feedback()
            return STOP

        plan = self.plan
        vmax, wmax = self.robot.max_linear_vel, self.robot.max_angular_vel
        # Do not steer a reverse manoeuvre or add translation to a pivot.
        if plan.speed < -1e-6:
            return max(-vmax, plan.speed), 0.0
        if plan.speed <= 1e-6:
            return 0.0, float(np.clip(plan.rate, -wmax, wmax))

        position, yaw = self.observation
        forward = _direction(yaw)
        left = np.array([-forward[1], forward[0]])
        observed = position + PREVIEW * forward
        target, velocity = plan.reference(age)
        error = target - observed
        integral = self.integral
        if self.previous is not None:
            stamp, point, plan_stamp = self.previous
            dt = (self.odom_stamp - stamp) * 1e-9
            # A plan can arrive after the timer has consumed its odometry.
            # Recompute the command, but advance feedback only on a new sample.
            if dt == 0 and plan_stamp == self.plan_stamp:
                return self.last_command
            if dt > TIMEOUT:
                self._reset_feedback()
                integral = self.integral
            elif dt > 0:
                # Differentiate the measurement to avoid kicks on replans.
                # A 100 ms filter limits amplification of odometry jitter.
                self.derivative += ((velocity - self.derivative) * dt - (observed - point)) / (0.1 + dt)
                integral = np.clip(self.integral + error * dt, -0.15, 0.15)
        self.previous = self.odom_stamp, observed, self.plan_stamp

        # Invert the preview point's velocity: p_dot = v*fwd + L*omega*left.
        requested = velocity + 2.4 * error + 0.6 * integral + 0.12 * self.derivative
        v = float(forward @ requested)
        w = float(left @ requested / PREVIEW)
        if not (math.isfinite(v) and math.isfinite(w)):
            self._reset_feedback()
            return STOP
        if 0 <= v <= vmax and abs(w) <= wmax:
            self.integral = integral  # freeze on saturation
        self.last_command = (float(np.clip(v, 0, vmax)), float(np.clip(w, -wmax, wmax)))
        return self.last_command
