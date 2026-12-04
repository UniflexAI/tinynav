"""Timing for sampled local trajectories."""

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Optional

SAMPLE_PERIOD_NS = 100_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000
REVERSE_REACTION_TIME_S = 0.20


def reverse_speed_for_distance(remaining, deceleration, dt):
    """Reserve the next command interval and the distance needed to brake."""
    reaction_speed = deceleration * dt
    return sqrt(reaction_speed ** 2 + 2 * deceleration * max(0.0, remaining)) - reaction_speed


@dataclass(frozen=True)
class ReverseDeadband:
    start_speed: float
    sustain_speed: float
    stop_distance: float
    max_pulse_s: Optional[float] = None

    @property
    def fixed_pulse_s(self):
        if self.start_speed == self.sustain_speed:
            return self.max_pulse_s
        return None

    @property
    def pulse_stop_reserve(self):
        """Reserve travel while a stop takes effect and after the command reaches zero."""
        return self.start_speed * REVERSE_REACTION_TIME_S + self.stop_distance

    def fixed_pulse_steps(self, max_distance, dt, time_budget=None):
        duration = self.fixed_pulse_s
        if duration is None or max_distance <= self.pulse_stop_reserve:
            return 0
        # Bound the nominal path for collision scoring. The controller checks
        # the measured travel separately and may stop before the last sample.
        duration = min(duration, max_distance / self.start_speed)
        if time_budget is not None:
            duration = min(duration, max(0.0, time_budget))
        return int(duration / dt + 1e-9)

    def validate(self, max_speed, max_distance):
        values = (self.start_speed, self.sustain_speed, self.stop_distance)
        if not (all(isfinite(value) for value in values)
                and 0.0 < self.sustain_speed <= self.start_speed <= max_speed
                and 0.0 < self.stop_distance < max_distance):
            raise ValueError("Invalid R1 reverse calibration")
        if self.max_pulse_s is not None and not (isfinite(self.max_pulse_s) and self.max_pulse_s > 0.0):
            raise ValueError("R1 reverse pulse duration must be positive and finite")

    def speed_bounds(self, previous_vx, remaining, deceleration):
        minimum = self.sustain_speed if previous_vx < 0.0 else self.start_speed
        maximum = reverse_speed_for_distance(
            remaining - self.stop_distance, deceleration, REVERSE_REACTION_TIME_S,
        )
        return minimum, maximum


def stamp_ns(stamp):
    return stamp.sec * NANOSECONDS_PER_SECOND + stamp.nanosec


def waypoint_times_ns(poses):
    times = [stamp_ns(pose.header.stamp) for pose in poses]
    if times and times[0] > 0 and all(a < b for a, b in zip(times, times[1:])):
        return times
    return None


def lookahead_segment(poses):
    """Return the waypoint index and elapsed seconds for velocity estimation."""
    times = waypoint_times_ns(poses)
    if times is None:
        return 1, 1.0  # Older planners published unstamped waypoints one second apart.
    target_ns = times[0] + NANOSECONDS_PER_SECOND
    index = next((i for i in range(1, len(times)) if times[i] >= target_ns), len(times) - 1)
    return index, (times[index] - times[0]) / NANOSECONDS_PER_SECOND
