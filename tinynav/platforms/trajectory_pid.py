"""Time-indexed planar tracking using a planned twist and camera odometry."""

from bisect import bisect_right
from math import atan2, cos, hypot, isfinite, sin

from tinynav.core.trajectory_timing import reverse_speed_for_distance, stamp_ns


def wrap_angle(angle):
    return atan2(sin(angle), cos(angle))


def planar_pose(pose):
    """Return the world XY position and heading of optical +Z."""
    q = pose.orientation
    norm = hypot(q.x, q.y, q.z, q.w)
    if not isfinite(norm) or norm < 1e-6:
        raise ValueError("Invalid attitude")
    x, y, z, w = (q.x / norm, q.y / norm, q.z / norm, q.w / norm)
    fx = 2 * (x * z + w * y)
    fy = 2 * (y * z - w * x)
    p = pose.position
    if hypot(fx, fy) < 1e-6 or not all(isfinite(v) for v in (p.x, p.y)):
        raise ValueError("Invalid planar pose")
    return p.x, p.y, atan2(fy, fx)


class ReverseDistanceLimit:
    def __init__(self, distance, forward_offset, left_offset, deadband=None):
        self.distance = distance
        self.forward_offset = forward_offset
        self.left_offset = left_offset
        self.deadband = deadband
        self.last_pose = None
        self.last_stamp = None
        self.reset()

    def reset(self):
        self.reversing = False
        self.distance_used = 0.0
        self.forward_recovery = 0.0
        self.stopped_at_limit = False

    def observe(self, odom, commanded_vx):
        timestamp = stamp_ns(odom.header.stamp)
        if self.last_stamp is not None and timestamp <= self.last_stamp:
            return
        x, y, yaw = planar_pose(odom.pose.pose)
        x -= cos(yaw) * self.forward_offset - sin(yaw) * self.left_offset
        y -= sin(yaw) * self.forward_offset + cos(yaw) * self.left_offset
        if self.reversing and self.last_pose is not None:
            prev_x, prev_y, prev_yaw = self.last_pose
            heading = prev_yaw + wrap_angle(yaw - prev_yaw) / 2.0
            forward = cos(heading) * (x - prev_x) + sin(heading) * (y - prev_y)
            self.distance_used += max(0.0, -forward)
            if commanded_vx > 0.0:
                self.forward_recovery = max(0.0, self.forward_recovery + forward)
                if self.forward_recovery >= 0.10:
                    self.reset()
            elif commanded_vx < 0.0:
                self.forward_recovery = 0.0
        self.last_pose = x, y, yaw
        self.last_stamp = timestamp

    def limit(self, vx, deceleration, dt, previous_vx=0.0, fresh_path=True):
        if vx >= 0.0:
            return vx
        remaining = self.distance - self.distance_used
        if self.deadband is None:
            self.reversing = True
            return max(vx, -reverse_speed_for_distance(remaining, deceleration, dt))
        if self.stopped_at_limit:
            return 0.0
        if self.deadband.fixed_pulse_s is not None:
            if not fresh_path:
                return 0.0
            self.reversing = True
            if remaining <= self.deadband.pulse_stop_reserve + 1e-9:
                self.stopped_at_limit = True
                return 0.0
            return -self.deadband.start_speed
        minimum, maximum = self.deadband.speed_bounds(previous_vx, remaining, deceleration)
        if maximum < minimum:
            self.reversing = True
            self.stopped_at_limit = True
            return 0.0
        if not fresh_path and (previous_vx >= 0.0 or -vx < minimum):
            return 0.0
        self.reversing = True
        return -min(maximum, max(minimum, -vx))


class PID:
    def __init__(self, kp, ki, kd, limit, angular=False):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.limit = limit
        self.angular = angular
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.previous = None
        self.derivative = 0.0

    def step(self, error, dt):
        delta = 0.0 if self.previous is None else error - self.previous
        if self.angular:
            delta = wrap_angle(delta)
        self.previous = error
        alpha = dt / (0.15 + dt)
        self.derivative += alpha * (delta / dt - self.derivative)
        pd = self.kp * error + self.kd * self.derivative
        integral = self.integral + self.ki * error * dt
        if abs(pd + integral) < self.limit or error * (pd + self.integral) < 0.0:
            self.integral = max(-self.limit, min(self.limit, integral))
        return max(-self.limit, min(self.limit, pd + self.integral))


class TrajectoryPID:
    def __init__(self, forward_offset, left_offset):
        self.forward_offset = forward_offset
        self.left_offset = left_offset
        self.longitudinal = PID(0.8, 0.10, 0.05, 0.25)
        self.heading = PID(1.4, 0.06, 0.08, 0.45, angular=True)
        self.times = []
        self.points = []
        self.pending = None
        self.latest_stamp = 0

    def reset(self):
        self.longitudinal.reset()
        self.heading.reset()

    def clear(self):
        self.times = []
        self.points = []
        self.pending = None
        self.latest_stamp = 0
        self.reset()

    def queue_trajectory(self, msg):
        source_stamp = stamp_ns(msg.header.stamp)
        if msg.header.frame_id != "world" or source_stamp <= self.latest_stamp:
            return False
        if not msg.waypoints:
            self.clear()
            self.latest_stamp = source_stamp
            return True
        if len(msg.waypoints) < 2:
            return False
        times = [stamp_ns(point.stamp) for point in msg.waypoints]
        activation = stamp_ns(msg.activation_stamp)
        if (times[0] != source_stamp or not times[0] <= activation < times[-1]
                or any(a >= b for a, b in zip(times, times[1:]))):
            return False
        if self.pending is not None and activation != source_stamp and activation > self.pending[0]:
            return False  # A later replan must not keep postponing the pending handoff.
        points = []
        try:
            for point in msg.waypoints:
                x, y, yaw = planar_pose(point.pose)
                velocity = point.velocity
                vx = cos(yaw) * velocity.linear.x + sin(yaw) * velocity.linear.y
                yaw_rate = velocity.angular.z
                if not all(isfinite(value) for value in (vx, yaw_rate)):
                    return False
                points.append((x, y, yaw, vx, yaw_rate))
        except ValueError:
            return False
        self.pending = activation, msg.header.stamp, times, points
        self.latest_stamp = source_stamp
        return True

    def activate_due(self, odom):
        if self.pending is None or odom.header.frame_id != "world" or odom.child_frame_id != "camera":
            return None
        activation, stamp, times, points = self.pending
        now = stamp_ns(odom.header.stamp)
        if now < activation:
            return None
        self.pending = None
        if now >= times[-1]:
            return None
        if not self.times or activation == times[0]:
            self.reset()
        self.times, self.points = times, points
        return stamp

    def command(self, odom, dt):
        if not self.times or odom.header.frame_id != "world" or odom.child_frame_id != "camera":
            return None
        now = stamp_ns(odom.header.stamp)
        if now < self.times[0] or now >= self.times[-1]:
            return None
        try:
            x, y, yaw = planar_pose(odom.pose.pose)
        except ValueError:
            return None
        i = bisect_right(self.times, now) - 1
        a, b = self.points[i:i + 2]
        ratio = (now - self.times[i]) / (self.times[i + 1] - self.times[i])
        tx, ty, _, vx, yaw_rate = (v + ratio * (w - v) for v, w in zip(a, b))
        target_yaw = a[2] + ratio * wrap_angle(b[2] - a[2])

        x -= cos(yaw) * self.forward_offset - sin(yaw) * self.left_offset
        y -= sin(yaw) * self.forward_offset + cos(yaw) * self.left_offset
        ex, ey = tx - x, ty - y
        forward_error = cos(yaw) * ex + sin(yaw) * ey
        lateral_error = -sin(yaw) * ex + cos(yaw) * ey
        heading_error = wrap_angle(target_yaw - yaw)

        if vx < -1e-3:
            self.reset()
            return vx, yaw_rate
        if vx < 1e-3 or abs(heading_error) > 0.45:
            self.longitudinal.reset()
            return 0.0, yaw_rate + self.heading.step(heading_error, dt)
        heading_error = wrap_angle(heading_error + atan2(lateral_error, 0.5))
        return max(0.0, vx + self.longitudinal.step(forward_error, dt)), yaw_rate + self.heading.step(heading_error, dt)
