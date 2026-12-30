"""Receding-horizon yaw allocation in commanded distance, without ROS."""

from itertools import product
from math import isfinite


_PLANS = tuple(product((0, 1), repeat=3))
_MAX_DT = 0.2


class ArcAllocator:
    """Match heading per metre while forward speed ramps through a yaw deadband."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.error = self.request = self.last = 0.0
        self.direction = 0
        self.hold = False

    def step(self, rate, speed, target, minimum, acceleration, dt):
        if not (0 < dt <= _MAX_DT and 0 < speed <= target and 0 < abs(rate)
                and minimum > 0 and acceleration > 0
                and all(map(isfinite, (rate, speed, target, minimum, acceleration)))):
            self.reset()
            return 0.0

        sign = 1 if rate > 0 else -1
        if self.direction != sign:
            self.reset()
        self.direction = sign
        # Bound by the longest two-tick hold so a short tick cannot erase
        # angle accumulated during a longer one.
        bound = minimum * _MAX_DT * 2
        self.error = max(-bound, min(bound, self.error + (self.request - self.last) * dt))
        self.request = rate * (speed / target)
        if abs(self.request) >= minimum:
            # Bleed off quantization error once continuous control is available.
            self.hold = False
            correction = sign * self.error / (3 * dt)
            self.last = sign * min(abs(rate), max(minimum, abs(self.request) + correction))
            return self.last

        if self.hold:
            self.hold = False
            return self.last
        self.hold = True
        # Predict the same forward slew as the publisher. Each decision spans
        # two ticks, except when we leave the deadband or a guard intervenes.
        residual = sign * self.error / (minimum * dt)
        ratios = [abs(rate) / minimum * min(1.0, (speed + i * acceleration * dt) / target)
                  for i in range(6)]

        def cost(plan):
            err = residual
            previous = int(self.last != 0)
            score = 0.0
            for i, ratio in enumerate(ratios):
                if ratio >= 1.0:
                    break
                state = plan[i // 2]
                score += 1.5 * (state != previous)
                err += ratio - state
                score += err * err
                previous = state
            return score

        self.last = sign * minimum * min(_PLANS, key=cost)[0]
        return self.last
