"""Heading smoothing for the planar TinyNav simulator. No ROS dependencies."""

import math


class SimulatorYawMPC:
    """Replan one constant yaw rate over the next two path updates."""

    def __init__(self, max_yaw_rate):
        # The default planner samples 15 rates from -max to +max. Only
        # interpolate between straight and the first nonzero turn.
        self.small_turn = max_yaw_rate / 7
        self.reset()

    def reset(self):
        self.previous = None

    def update(self, stamp_ns, heading, speed, rate):
        if (speed <= 1e-6 or abs(rate) > self.small_turn + 1e-9
                or not all(map(math.isfinite, (heading, speed, rate)))):
            self.reset()
            return rate

        # Ignore round-off from the relative quaternion on straight paths.
        if abs(rate) < 1e-9:
            rate = 0.0
        command = rate
        reference = heading
        if self.previous is not None:
            last_ns, last_heading, last_rate, last_command = self.previous
            dt = (stamp_ns - last_ns) * 1e-9
            # Two straight plans must cancel a turn even if measured yaw is frozen.
            straight = rate == last_rate == 0.0
            if not straight and 0.01 <= dt <= 0.25 and rate * last_command >= 0.0:
                error = math.remainder(last_heading + last_rate * dt - heading, math.tau)
                if abs(error) <= math.radians(2):
                    # Minimize sum_{k=1,2} (error + k*dt*(rate-u))^2
                    # + (0.25 s)^2 * (u-last_command)^2. Constrain u to the
                    # interval between the last command and this plan's rate.
                    weight = 0.25 ** 2
                    u = (3 * dt * error + 5 * dt ** 2 * rate + weight * last_command) / (5 * dt ** 2 + weight)
                    low, high = sorted((last_command, rate))
                    command = min(high, max(low, u))
                    if abs(command - rate) < 1e-6:
                        command = rate
                    else:
                        # Carry only the heading error of a smoothed command.
                        reference += error

        self.previous = stamp_ns, reference, rate, command
        return command
