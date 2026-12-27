"""Small heading corrections for consecutive straight lattice segments."""

import math


def angle_delta(a, b):
    return math.remainder(a - b, math.tau)


class StraightHeadingPID:
    """Hold the initial bearing across replans that start at the latest pose."""

    kp, ki, kd = 3.0, 0.8, 0.2
    max_age = 0.2  # seconds
    max_error = 0.12  # rad; leave larger course changes to the planner

    def __init__(self, min_rate, max_rate):
        self.floor = min_rate
        self.limit = min(0.2, max_rate)  # rad/s
        self.reset()

    def reset(self):
        self.reference = None
        self.last_stamp = None
        self.integral = self.rate = self.output = 0.0

    def plan(self, bearing, stamp, now):
        if (self.reference is None or now - self.plan_time > self.max_age
                or not 0 < stamp - self.plan_stamp <= self.max_age
                or abs(angle_delta(bearing, self.reference)) > self.max_error):
            self.reset()
            self.reference = bearing
        self.plan_stamp = stamp
        self.plan_time = now

    def update(self, heading, stamp, now):
        """Use sensor time for the PID and monotonic receipt time for expiry."""
        if self.reference is None:
            return 0.0
        error = angle_delta(self.reference, heading)
        if (self.floor > self.limit or not math.isfinite(error) or abs(error) > self.max_error
                or stamp <= 0 or not math.isfinite(stamp)
                or now - self.plan_time > self.max_age or abs(stamp - self.plan_stamp) > self.max_age
                or (self.last_stamp is not None and now - self.last_time > self.max_age)):
            self.reset()
            return 0.0
        if self.last_stamp is not None:
            dt = stamp - self.last_stamp
            if dt == 0:
                return self.output
            if not 0.01 <= dt <= self.max_age:
                self.reset()
                return 0.0
            slope = (error - self.last_error) / dt
            self.rate += dt / (0.15 + dt) * (slope - self.rate)
            effort = self.kp * error + self.integral + self.kd * self.rate
            if abs(effort) < self.limit or effort * error < 0:
                self.integral = max(-0.08, min(0.08, self.integral + self.ki * error * dt))
            # Hysteresis around the platform's minimum executable yaw rate.
            engage = self.floor * (0.25 if effort * self.output > 0 else 0.75)
            if abs(effort) < engage:
                self.output = 0.0
            else:
                self.output = math.copysign(min(self.limit, max(self.floor, abs(effort))), effort)
        self.last_error = error
        self.last_stamp = stamp
        self.last_time = now
        return self.output
