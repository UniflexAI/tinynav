"""The depth brake: how fast the robot may go on along the trajectory it drives, from the
depth frame alone.

The planner avoids what its grid holds; a person walking at the robot reaches the grid late
or not at all (scan_grid's near layer). This reads the frame itself: the depth points in the
obstacle band, at most BRAKE_REACH_M along the trajectory and within the body's half width
plus BRAKE_SIDE_M of it, give the gap (m) from the nose to the nearest of them along the
trajectory. The speed allowed is the one that stops in the gap less BRAKE_STOP_M at the
model's braking rate after BRAKE_LATENCY_S; something closing on the robot faster than the
robot drives at it (an oncoming person) has the gap less what it walks in BRAKE_LOOK_S.

The slow-down band (Caution) is wider: within BRAKE_CAUTION_SIDE_M of the trajectory, an
obstacle closing on the robot faster than it drives (by BRAKE_ONCOMING_MPS) holds the speed
to BRAKE_CAUTION_MPS for BRAKE_CAUTION_HOLD_S: the planner goes round a person walking at
the robot, so the person is beside its trajectory, not on it, and the brake alone left it
passing them at full speed. A wall alongside does not close faster than the robot drives.

planning_node publishes the lower of the two on /planning/brake_speed every depth frame,
+inf for no limit; cmd_vel_control caps its forward speed by it while it is fresh. It never
turns or steers: going round is the planner's.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

#: Within this (m) beyond the body's half width of the trajectory, a point is in the way:
#: under SCAN's own margin (planning_node.SCAN_MARGIN_M), so a door SCAN plans through
#: brakes nothing.
BRAKE_SIDE_M = 0.02
#: The trajectory is looked along this far (m) from the nose.
BRAKE_REACH_M = 3.0
#: The gap (m) left when stopped.
BRAKE_STOP_M = 0.30
#: From a depth frame to the chassis slowing (s): the frame's age, a planner cycle, a
#: controller tick and the chassis's own.
BRAKE_LATENCY_S = 0.3
#: How far ahead (s) an oncoming obstacle's own walk is taken off the gap.
BRAKE_LOOK_S = 1.0
#: The closing speed (m/s) beyond the robot's own that counts as oncoming, and how fast
#: its estimate follows (0..1, per frame).
BRAKE_ONCOMING_MPS = 0.3
BRAKE_CLOSING_GAIN = 0.5
#: A gap is the BRAKE_MIN_POINTS-th nearest point, so a few stray depth pixels stop nothing.
BRAKE_MIN_POINTS = 5
#: A gap estimate older than this (s), or a jump larger than this (m) between frames, starts
#: the closing speed over.
BRAKE_GAP_STALE_S = 0.5
BRAKE_GAP_JUMP_M = 0.8
#: The slow-down band: how far (m) beyond the body's half width of the trajectory, the speed
#: (m/s) it holds the robot to, and for how long (s) after it last saw something oncoming.
BRAKE_CAUTION_SIDE_M = 0.6
BRAKE_CAUTION_MPS = 0.4
BRAKE_CAUTION_HOLD_S = 1.0
#: The band's gap is the nearest of what is beside the trajectory, which jumps as a new
#: wall comes into it or the trajectory is replanned: a jump over this (m) between frames
#: starts its closing speed over (a person walking at the robot closes ~0.2 m a frame), and
#: only this many frames oncoming in a row slow the robot.
BRAKE_CAUTION_JUMP_M = 0.3
BRAKE_CAUTION_FRAMES = 3


def depth_points(depth, T, K, step, z_lo, z_hi):
    """World points (N, 3) of every `step`-th pixel of `depth` (z-depth, m; NaN/inf/<=0
    skipped), `T` camera to world (optical frame), whose height relative to the camera
    (world z) is in [z_lo, z_hi]."""
    d = np.asarray(depth, np.float32)[::step, ::step]
    vs, us = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    ok = np.isfinite(d) & (d > 0)
    z = d[ok].astype(np.float64)
    pc = np.stack([(us[ok] + 0.0 - K[0, 2]) * z / K[0, 0], (vs[ok] + 0.0 - K[1, 2]) * z / K[1, 1], z], 1)
    pw = pc @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
    rel = pw[:, 2] - T[2, 3]
    return pw[(rel >= z_lo) & (rel <= z_hi)]


@njit(cache=True, nogil=True)
def _along(points, a, seg, length, s0, near_m, lo, hi):
    """Each point's arc length along the polyline (segments a + t seg, starting s0) and its
    distance off it, at its nearest segment, where that is within `near_m` and the arc length
    in (lo, hi]; the rest are left out. Returns (arc lengths, distances off, how many)."""
    out = np.empty(points.shape[0])
    off = np.empty(points.shape[0])
    n = 0
    for i in range(points.shape[0]):
        px, py = points[i, 0], points[i, 1]
        best, best_s = 1e18, 0.0
        for j in range(a.shape[0]):
            t = ((px - a[j, 0]) * seg[j, 0] + (py - a[j, 1]) * seg[j, 1]) / (length[j] * length[j])
            t = min(max(t, 0.0), 1.0)
            dx = px - (a[j, 0] + t * seg[j, 0])
            dy = py - (a[j, 1] + t * seg[j, 1])
            d = dx * dx + dy * dy
            if d < best:
                best, best_s = d, s0[j] + t * length[j]
        if best <= near_m * near_m and lo < best_s <= hi:
            out[n] = best_s
            off[n] = math.sqrt(best)
            n += 1
    return out, off, n


def path_gaps(points_xy, path_xy, half_w, front_len, sides):
    """path_gap for each of `sides` (m beyond `half_w`), from one pass over the points."""
    none = tuple(math.inf for _ in sides)
    path = np.asarray(path_xy, float)
    seg = np.diff(path, axis=0)
    length = np.hypot(seg[:, 0], seg[:, 1])
    keep = length > 1e-6
    if not keep.any() or len(points_xy) < BRAKE_MIN_POINTS:
        return none
    a, seg, length = path[:-1][keep], seg[keep], length[keep]
    s0 = np.concatenate([[0.0], np.cumsum(length)[:-1]])
    reach = front_len + BRAKE_REACH_M
    on = s0 < reach
    near = half_w + max(sides)
    p = np.asarray(points_xy, float)
    p = np.ascontiguousarray(p[np.hypot(*(p - path[0]).T) <= reach + near])
    if len(p) < BRAKE_MIN_POINTS:
        return none
    s, off, n = _along(p, np.ascontiguousarray(a[on]), np.ascontiguousarray(seg[on]),
                       np.ascontiguousarray(length[on]), np.ascontiguousarray(s0[on]),
                       near, front_len, reach)
    s, off = s[:n], off[:n]
    gaps = []
    for side in sides:
        hit = s[off <= half_w + side]
        gaps.append(math.inf if len(hit) < BRAKE_MIN_POINTS else
                    float(np.partition(hit, BRAKE_MIN_POINTS - 1)[BRAKE_MIN_POINTS - 1] - front_len))
    return tuple(gaps)


def path_gap(points_xy, path_xy, half_w, front_len, side_m=BRAKE_SIDE_M):
    """The gap (m) along the polyline `path_xy` (from the control centre on) from the nose
    (`front_len` on) to the BRAKE_MIN_POINTS-th nearest point within `half_w` + `side_m`
    of it, looked along BRAKE_REACH_M from the nose; inf when fewer are."""
    return path_gaps(points_xy, path_xy, half_w, front_len, (side_m,))[0]


def stopping_speed(gap, decel):
    """The speed (m/s) that, after BRAKE_LATENCY_S, stops at `decel` (m/s^2) BRAKE_STOP_M
    short of `gap` (m)."""
    room = gap - BRAKE_STOP_M
    if room <= 0.0:
        return 0.0
    L = BRAKE_LATENCY_S
    return decel * (-L + math.sqrt(L * L + 2.0 * room / decel))


class Closing:
    """How fast a gap shrinks (m/s), over frames: a gap gone, stale or jumping starts it over."""

    def __init__(self, jump_m=BRAKE_GAP_JUMP_M):
        self.speed = 0.0
        self.jump_m = jump_m
        self._last = None          # (t, gap)

    def update(self, t, gap):
        if not math.isfinite(gap):
            self._last, self.speed = None, 0.0
            return self.speed
        last, self._last = self._last, (t, gap)
        if last is None or not 0.0 < t - last[0] <= BRAKE_GAP_STALE_S or abs(gap - last[1]) > self.jump_m:
            self.speed = 0.0
        else:
            rate = (last[1] - gap) / (t - last[0])
            self.speed += BRAKE_CLOSING_GAIN * (rate - self.speed)
        return self.speed


class Brake:
    """The gap on the trajectory over frames: its closing speed, and the speed allowed. One
    per planner; called from its frame thread only."""

    def __init__(self, decel):
        self.decel = decel
        self._closing = Closing()

    @property
    def closing(self):
        return self._closing.speed

    def update(self, t, gap, speed):
        """The speed allowed (m/s; inf for no limit) given this frame's `gap` (m, inf for
        none) at `t` (s), the robot driving at `speed` (m/s) along its trajectory."""
        closing = self._closing.update(t, gap)
        if not math.isfinite(gap):
            return math.inf
        oncoming = closing - max(speed, 0.0)
        own = oncoming * BRAKE_LOOK_S if oncoming > BRAKE_ONCOMING_MPS else 0.0
        return stopping_speed(gap - own, self.decel)


class Caution:
    """The slow-down band over frames: BRAKE_CAUTION_MPS while something in it came at the
    robot, BRAKE_CAUTION_FRAMES frames in a row, within BRAKE_CAUTION_HOLD_S; else no limit.
    Its `gap` is path_gap's with side_m=BRAKE_CAUTION_SIDE_M."""

    def __init__(self):
        self._closing = Closing(BRAKE_CAUTION_JUMP_M)
        self._until = -math.inf
        self._run = 0

    @property
    def closing(self):
        return self._closing.speed

    def update(self, t, gap, speed):
        oncoming = self._closing.update(t, gap) - max(speed, 0.0) > BRAKE_ONCOMING_MPS
        self._run = self._run + 1 if oncoming else 0
        if self._run >= BRAKE_CAUTION_FRAMES:
            self._until = t + BRAKE_CAUTION_HOLD_S
        return BRAKE_CAUTION_MPS if t < self._until else math.inf
