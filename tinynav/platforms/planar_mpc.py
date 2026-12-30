"""Track distance and heading along the XY trace of a simulator path."""

import numpy as np
from scipy.optimize import lsq_linear


def _first_move(increments, dt, limit):
    # Track cumulative displacement at each pose. Penalize changes between
    # future velocities, with no penalty tying a new plan to an old command.
    n = len(increments)
    identity = np.eye(n)
    model = np.vstack((np.tril(np.ones((n, n))), 0.5 * np.diff(identity, axis=0)))
    target = np.r_[np.cumsum(increments) / dt, np.zeros(n - 1)]
    solution = lsq_linear(model, target, bounds=(-limit, limit), method="bvls")
    return float(solution.x[0])


def planar_mpc(poses, dt, speed_limit, yaw_limit):
    """First bounded twist for 2-4 body poses in the planner's world frame.

    The planner flattens z but keeps the 3D orientations. Normalize forward
    axes in XY before measuring translation or yaw. Stop on invalid or
    nearly vertical axes or if two headings have no unique bisector.
    """
    if not np.isfinite(poses).all():
        return 0.0, 0.0
    axes = poses[:, :2, 0]
    lengths = np.linalg.norm(axes, axis=1)
    if np.any(lengths < 1e-6):
        return 0.0, 0.0
    headings = axes / lengths[:, None]
    a, b = headings[:-1], headings[1:]
    mid = a + b
    norms = np.linalg.norm(mid, axis=1)
    if np.any(norms < 1e-6):
        return 0.0, 0.0

    turns = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
    delta = np.diff(poses[:, :2, 3], axis=0)
    chord = (delta * mid).sum(axis=1) / norms
    # For a constant twist, chord length = signed arc length * sinc(yaw / 2).
    travel = chord / np.sinc(turns / (2 * np.pi))
    return _first_move(travel, dt, speed_limit), _first_move(turns, dt, yaw_limit)
