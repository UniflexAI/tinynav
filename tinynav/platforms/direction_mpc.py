"""Two-sample signed speed tracking for the simulator."""

from math import isfinite


class DirectionMPC:
    def __init__(self):
        self.previous_target = 0.0
        self.previous_output = 0.0

    def step(self, speed: float, yaw: float) -> tuple[float, float]:
        """Keep a new gear at rest for its first sample after a reversal."""
        if not (isfinite(speed) and isfinite(yaw)):
            speed = yaw = 0.0

        # Ignore roundoff in the forward component of an in-place pivot.
        if abs(speed) < 1e-9:
            speed = 0.0
        reversing = speed < 0 < self.previous_target or self.previous_target < 0 < speed
        self.previous_target = speed
        if speed == 0.0 or reversing:
            self.previous_output = 0.0
            return 0.0, (0.0 if reversing else yaw)

        # Predict a constant request r for two path callbacks. Minimize
        # (u-r)^2 + (v-r)^2 + (u-prev)^2 + (v-u)^2 over speeds u, v
        # between zero and r. Eliminating v=(u+r)/2 gives the first move.
        move = (3.0 * speed + 2.0 * self.previous_output) / 5.0
        scale = min(1.0, max(0.0, move / speed))
        self.previous_output = scale * speed
        return self.previous_output, scale * yaw
