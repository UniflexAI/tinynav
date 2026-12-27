"""One-block, fixed-yaw MPC for the simulator's forward speed."""

import math


def predict_speed(points, yaw_rate, dt, speed_limit):
    """Fit one bounded speed to future (forward, left) positions in pose 0.

    With yaw rate fixed by the planner, constant-speed unicycle positions
    are linear in speed. Project onto the unit-speed rollout, then clamp
    the scalar least-squares minimizer. Re-solve on each new path.
    """
    if not points or not all(map(math.isfinite, (yaw_rate, dt, speed_limit))):
        return 0.0
    if dt <= 0 or speed_limit <= 0:
        return 0.0
    first_x = points[0][0]
    if not math.isfinite(first_x):
        return 0.0
    if first_x <= 0:
        return max(-speed_limit, first_x / dt)

    projection = norm_sq = 0.0
    for i, (x, y) in enumerate(points, 1):
        t = i * dt
        half = yaw_rate * t * 0.5
        if not all(map(math.isfinite, (x, y, half))):
            return 0.0
        # Half-angle form avoids cancellation near straight motion.
        chord = t * (math.sin(half) / half if half else 1.0)
        projection += chord * (x * math.cos(half) + y * math.sin(half))
        norm_sq += chord * chord
    if not math.isfinite(projection) or not math.isfinite(norm_sq) or norm_sq <= 0:
        return 0.0
    return min(speed_limit, max(0.0, projection / norm_sq))
