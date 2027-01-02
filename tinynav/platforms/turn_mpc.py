"""Swept rectangle constraint and receding-horizon yaw control for the Web sim."""

import numpy as np

STEP = 0.125
MAX_DT = 0.2
_LEVELS = np.indices((9,) * 4).reshape(4, -1).T / 8
_PROGRESS = _LEVELS.cumsum(axis=1)
_BRAKING = (np.diff(_LEVELS, axis=1) ** 2).sum(axis=1) + _LEVELS[:, -1] ** 2


def merge_obstacles(history, xy, cells, origin, resolution):
    """Keep observed cells at one control center as the camera grid rolls."""
    if history is not None:
        center, previous, old_origin, scale = history
        if np.all(abs(xy - center) <= 1e-6):
            shift = (old_origin - origin) / resolution
            offset = np.rint(shift)
            if scale != resolution or np.any(abs(shift - offset) > 1e-5):
                return None
            xy = center
            if np.all(abs(offset) < cells.shape):
                indices = np.argwhere(previous) + offset.astype(int)
                inside = ((indices >= 0) & (indices < cells.shape)).all(axis=1)
                cells[tuple(indices[inside].T)] = True
    return xy, cells, origin, resolution


def turn_budget(xy, yaw, rate, footprint, mask, origin, resolution):
    """Proven clear angle in the requested direction, up to four nominal steps."""
    front, rear, width = footprint
    radius = np.hypot(max(front, rear), width)
    local = np.asarray(xy) - origin
    if np.any(local < radius) or np.any(local + radius > np.array(mask.shape) * resolution):
        return 0.0

    half = resolution / 2
    cells = (np.argwhere(mask) + 0.5) * resolution - local
    cells = cells[np.hypot(*cells.T) <= radius + np.sqrt(2) * half]
    horizon = 4 * STEP * abs(rate)
    if not len(cells) or not horizon:
        return horizon

    count = int(np.ceil(horizon / 0.005))
    delta = horizon / count
    angles = yaw + np.sign(rate) * delta * (np.arange(count)[:, None] + 0.5)
    c, s = np.cos(angles), np.sin(angles)
    # Every body point moves at most this far from the interval midpoint.
    margin = 2 * radius * np.sin(delta / 4) + 1e-7
    length, offset = (front + rear) / 2, (front - rear) / 2
    x, y = cells.T
    cell_extent = half * (abs(c) + abs(s)) + margin
    # A positive separation on any of world X/Y or body forward/left suffices.
    separate = (
        (abs(x - offset * c) > abs(c) * length + abs(s) * width + half + margin)
        | (abs(y - offset * s) > abs(s) * length + abs(c) * width + half + margin)
        | (abs(x * c + y * s - offset) > length + cell_extent)
        | (abs(y * c - x * s) > width + cell_extent)
    )
    blocked = np.flatnonzero(~separate.all(axis=1))
    return float(blocked[0] * delta) if len(blocked) else horizon


def turn_rate(rate, budget):
    """Return only the first control. Replan from the next measured pose."""
    speed = abs(rate)
    if budget <= 0:
        return 0.0
    if budget >= 4 * STEP * speed:
        return rate
    limit = min(speed, budget / MAX_DT)
    # Measure progress error in radians and convert rate changes with STEP.
    target = np.minimum(np.arange(1, 5) * STEP * speed, budget)
    progress = _PROGRESS * (STEP * limit)
    cost = ((progress - target) ** 2).sum(axis=1) + 2 * (STEP * limit) ** 2 * _BRAKING
    cost[progress[:, -1] > budget] = np.inf
    return float(np.copysign(limit * _LEVELS[cost.argmin(), 0], rate))
