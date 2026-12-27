"""Command-space control of a turn that falls below the minimum yaw rate."""

from itertools import product
import math


# Timer timestamps are floating-point seconds. Allow one microsecond of roundoff.
_TIME_EPS = 1e-6


def _first_move(error, demand, held):
    """Rates are in units of one minimum command, time in dwell intervals."""
    best = math.inf
    first = held
    for sequence in product((held, 1 - held), repeat=3):
        score, start, prev = 0.0, error, held
        for action in sequence:
            end = start + demand - action
            # Exact integral of squared heading error over a constant-rate block.
            score += (start * start + start * end + end * end) / 3
            score += 0.2 * (action != prev)
            start, prev = end, action
        # Prefer the current action on numerical ties, independent of clock origin.
        if best - score > 1e-6:
            best, first = score, sequence[0]
    return first


class LowYawMPC:
    """Choose zero or signed minimum yaw. No estimate of physical motion."""

    def __init__(self, min_rate, frequency):
        self.min_rate = min_rate
        self.tick = 1.0 / frequency
        self.dwell = 3 * self.tick
        self.reset()

    def reset(self):
        self.last_time = None
        self.last_rate = 0.0
        self.error = 0.0
        self.on = 0
        self.lock_until = 0.0
        self.first_plan = None

    def step(self, rate, now, plan_time):
        if not (0 < self.min_rate / 4 <= abs(rate) < self.min_rate):
            self.reset()
            return 0.0

        expired = self.first_plan is not None and now - self.first_plan > self.dwell + _TIME_EPS
        if (self.last_time is None or expired or rate * self.last_rate <= 0
                or not 0 < now - self.last_time <= 2 * self.tick + _TIME_EPS):
            self.reset()
            self.first_plan = plan_time
            # Start in the zero block too. Reject short left/right bursts.
            self.lock_until = now + self.dwell
        else:
            # Integrate the previous interval before accepting the new request.
            self.error += (abs(self.last_rate) / self.min_rate - self.on) * (
                (now - self.last_time) / self.dwell
            )
        self.last_time, self.last_rate = now, rate
        # Arm only after two plans within one dwell. Don't bank an old turn.
        if plan_time == self.first_plan:
            return 0.0
        self.first_plan = None
        if self.lock_until - now <= _TIME_EPS:
            move = _first_move(self.error, abs(rate) / self.min_rate, self.on)
            if move != self.on:
                self.lock_until = now + self.dwell
                self.on = move
        return math.copysign(self.min_rate, rate) if self.on else 0.0
