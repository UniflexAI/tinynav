"""Optional yaw-rate feedback for stationary turns from the TinyNav lattice."""
import math


class TurnRatePID:
    """Update once per odometry sample. The publish timer only reads the result."""

    def __init__(self, minimum, maximum, kp=0.35, ki=0.8, kd=0.015):
        if not all(math.isfinite(x) and x >= 0 for x in (kp, ki, kd)):
            raise ValueError("Turn PID gains must be finite and nonnegative")
        self.minimum, self.maximum = minimum, maximum
        self.kp, self.ki, self.kd = kp, ki, kd
        self.timeout = 0.25
        self.reset()

    def reset(self):
        self.target = None
        self._clear_samples()

    def _clear_samples(self):
        self._sample = None
        self._ready = False
        self._output = 0.0
        self._clear_feedback()

    def _clear_feedback(self):
        self._filtered = None
        self._elapsed = 0.0
        self._integral = 0.0

    def request(self, rate):
        """Use only on zero-displacement segments, including a stationary hold."""
        if not math.isfinite(rate) or abs(rate) < self.minimum:
            rate = 0.0
        rate = max(-self.maximum, min(self.maximum, rate))
        if rate == 0 or (self.target is not None and rate * self.target <= 0):
            self._clear_samples()
        elif self.target is None or not math.isclose(self.target, rate, abs_tol=1e-6):
            # Same-direction replans can arrive faster than two odometry samples.
            # Keep the measurement interval and its original timeout, but never
            # carry a correction for the old setpoint into the new one.
            self._clear_feedback()
            if self._ready:
                self._output = rate
        self.target = rate

    def observe(self, stamp_ns, rotation, now):
        """rotation is camera-to-world. Camera +Z is forward, -Y is robot up."""
        if self.target == 0:
            return
        previous = self._sample
        if previous is not None:
            stamp, old_rotation, received = previous
            dt = (stamp_ns - stamp) * 1e-9
            if not 0.001 <= dt <= self.timeout or now - received > self.timeout:
                self._clear_samples()
            else:
                forward = old_rotation.T @ rotation[:, 2]
                rate = math.atan2(-forward[0], forward[2]) / dt
                if not math.isfinite(rate) or abs(rate) > 2 * self.maximum:
                    self._clear_samples()
                else:
                    # While idle, establish freshness only. Never accumulate
                    # feedback error or command a turn without a plan.
                    self._ready = True
                    if self.target is not None:
                        self._update(rate, dt)
        self._sample = (stamp_ns, rotation, now)

    def _update(self, rate, dt):
        # Start with the requested rate while the actuator spins up. A stationary
        # first sample is not evidence of a persistent tracking error.
        self._elapsed += dt
        if self._elapsed < 0.4:
            self._output = self.target
            return
        # Low-pass the measured rate before differentiating. Never differentiate the setpoint.
        previous = self._filtered if self._filtered is not None else rate
        self._filtered = previous + dt / (0.12 + dt) * (rate - previous)
        error = self.target - self._filtered
        derivative = (self._filtered - previous) / dt
        base = self.target + self.kp * error - self.kd * derivative
        # Bound the correction, never reverse a turn or cross the motor deadband.
        limit = min(0.2, 0.5 * abs(self.target))
        low = max(self.target - limit, self.minimum if self.target > 0 else -self.maximum)
        high = min(self.target + limit, self.maximum if self.target > 0 else -self.minimum)
        candidate = self._integral + self.ki * error * dt
        trial = base + candidate
        if not ((trial > high and error > 0) or (trial < low and error < 0)):
            self._integral = max(-limit, min(limit, candidate))
        self._output = max(low, min(high, base + self._integral))

    def command(self, now):
        if self._sample is None or now - self._sample[2] > self.timeout:
            self._clear_samples()
            return 0.0
        return self._output
