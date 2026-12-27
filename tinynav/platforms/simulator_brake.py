"""Optional stop for the differential-drive simulator when plans go quiet.

Pass --ros-args -p sim_brake_mpc:=true to simulator_control.py in an
isolated simulation with a single command source. Fresh paths still issue
their usual twist. A steady clock starts at each such command, so a delayed
packet counts as new. After GRACE, replan at 20 Hz until one zero twist.

The budget tracks ideal commanded wheel travel. An executor stall beyond
MAX_HOLD can overrun it. Physical stopping distance is outside this model.
"""

from math import floor

# Base stale thresholds from cmd_vel_control and the 1.2 m track in robot_scene.sdf.
PERIOD = 0.05
MAX_HOLD = 0.075  # allow up to 25 ms of timer jitter when predicting each hold
GRACE = 0.35
EXPIRY = 0.80
HALF_TRACK = 0.6
TRAVEL = 0.15  # m of additional commanded wheel travel after the grace period


def _first_speed(speed, distance, holds):
    """Minimize the sum of squared speed changes, ending at rest.

    d[i] is the reduction before interval i. There are 'holds' intervals
    and a terminal reduction. The reductions must be nonnegative, sum to
    speed and satisfy MAX_HOLD * sum(i * d[i]) <= distance. The least-norm
    solution is a descending affine sequence clipped at zero. On a prefix
    of length n, its mean and first moment determine both coefficients.
    """
    if distance <= 0.0:
        return 0.0
    for n in range(holds + 1, 1, -1):
        center = (n - 1) / 2
        spread = n * (n * n - 1) / 12
        slope = max(0.0, (speed * center - distance / MAX_HOLD) / spread)
        if speed / n >= center * slope:
            return max(0.0, speed - (speed / n + center * slope))
    return 0.0


class SimulatorBrake:
    """Consume the travel budget at the previously commanded wheel speed."""

    def __init__(self):
        self.command = None

    def reset(self, now, linear, yaw):
        self.command = (linear, yaw) if linear or yaw else None
        self.last = now + GRACE
        self.deadline = now + EXPIRY
        self.remaining = TRAVEL

    def cancel(self):
        pending = self.command is not None
        self.command = None
        return pending

    def step(self, now):
        if self.command is None or now < self.last:
            return None

        linear, yaw = self.command
        # max(abs(v - b*w), abs(v + b*w)) for either travel direction.
        speed = abs(linear) + HALF_TRACK * abs(yaw)
        self.remaining -= speed * (now - self.last)
        self.last = now
        holds = floor((self.deadline - now) / MAX_HOLD + 1e-9)
        next_speed = _first_speed(speed, self.remaining, holds)
        if next_speed <= 1e-9:
            self.command = None
            return 0.0, 0.0

        # Apply one step to both wheels. Keep the signed curvature, including
        # reverse and pure spin, and replan using elapsed time on the next tick.
        scale = next_speed / speed
        self.command = linear * scale, yaw * scale
        return self.command
