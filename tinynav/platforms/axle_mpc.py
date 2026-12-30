"""Planar MPC for the differential drive in tool/simulator/robot_scene.sdf."""

import numpy as np


HALF_TRACK = 0.6  # metres from vehicle_blue's axle center to either wheel


def axle_command(poses, planner_dt, stride, max_speed, max_yaw_rate):
    """Fit one bounded twist over the next planner intervals, refitting on each path.

    poses are axle-to-world transforms. The planner turns before translating,
    so even its first pose is one step into the arc. For a constant twist every
    interval has the same relative motion. Express targets in pose 0's frame.
    """
    if len(poses) < 2 or not np.isfinite(poses).all():
        return 0.0, 0.0
    interval = planner_dt * stride
    rotation = poses[0, :3, :3]
    targets = ((poses[1:, :3, 3] - poses[0, :3, 3]) @ rotation)[:, :2]
    forward = poses[1:, :3, 0] @ rotation
    headings = np.arctan2(forward[:, 1], forward[:, 0])
    rate = np.clip(headings[0] / interval, -max_yaw_rate, max_yaw_rate)
    speed = np.clip(targets[0, 0] / interval, -max_speed, max_speed)
    # Respect pivots, stops, the predefined reverse and straight motion.
    if speed <= 1e-7 or abs(rate) <= 1e-7:
        return float(speed), float(rate)

    # Search within one lattice integration step of the first interval's yaw.
    # Include the nominal rate and keep its sign.
    rates = rate * (1.0 + np.linspace(-1., 1., 33) / stride)
    rates = np.clip(rates, -max_yaw_rate, max_yaw_rate)
    times = interval * np.arange(1, len(poses))
    angle = rates[:, None] * times
    half = 0.5 * angle
    # Exact constant-twist displacement is linear in speed. Eliminate that
    # variable by projecting onto the unit-speed arcs, then applying bounds.
    arcs = (times * np.sinc(half / np.pi))[..., None] * np.stack(
        (np.cos(half), np.sin(half)), axis=-1
    )
    speeds = (arcs * targets).sum(axis=(1, 2)) / (arcs * arcs).sum(axis=(1, 2))
    speeds = np.clip(speeds, 0.0, max_speed)
    residuals = speeds[:, None, None] * arcs - targets
    # Mean squared error of the left and right wheel positions. The cross
    # terms cancel, leaving an axle translation and a wheel-rotation chord.
    chord = 2 * HALF_TRACK * np.sin(0.5 * (angle - headings))
    costs = (residuals ** 2).sum(axis=(1, 2)) + (chord ** 2).sum(axis=1)
    best = np.argmin(costs)
    return float(speeds[best]), float(rates[best])
