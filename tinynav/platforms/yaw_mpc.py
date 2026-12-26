"""Finite-control-set yaw MPC for forward segments. No ROS or solver dependency."""

import numpy as np


def _arc(speed, rate, duration):
    """Exact unicycle displacement in the initial body frame."""
    half_angle = 0.5 * rate * duration
    chord = speed * duration * np.sinc(half_angle / np.pi)
    return chord * np.cos(half_angle), chord * np.sin(half_angle)


def preview_yaw(goal, speed, horizon, nominal, min_rate, max_rate):
    """Track (x, y, yaw) in the current control frame at fixed forward speed.

    Optimize two constant yaw rates, applying only the first at each replan.
    The second lets the robot countersteer before reaching the waypoint.
    Units are metres, seconds and radians. Return the planner rate on bad input.
    """
    x, y, yaw = goal
    if not np.isfinite([x, y, yaw, speed, horizon, nominal, min_rate, max_rate]).all():
        return nominal
    if x <= 0 or speed <= 0 or horizon <= 0 or not 0 <= min_rate <= max_rate:
        return nominal

    # Include the original command when executable and avoid the yaw deadband.
    positive = np.linspace(min_rate, max_rate, 15)
    rates = np.r_[0.0, positive, -positive]
    if min_rate <= abs(nominal) <= max_rate:
        rates = np.append(rates, nominal)
    first, second = rates[:, None], rates[None, :]
    split = 0.4 * horizon
    dx, dy = _arc(speed, first, split)
    u, v = _arc(speed, second, horizon - split)
    angle = first * split
    c, s = np.cos(angle), np.sin(angle)
    ex = dx + c * u - s * v - x
    ey = dy + s * u + c * v - y
    heading = angle + second * (horizon - split) - yaw

    # Express terminal heading error as a chord on a 0.35 m radius.
    # A small bias toward the planner discourages unnecessary steering.
    cost = ex**2 + ey**2 + (0.7 * np.sin(heading / 2)) ** 2
    cost += 0.002 * ((first - nominal) ** 2 + (second - nominal) ** 2)
    return float(rates[np.argmin(cost.min(axis=1))])
