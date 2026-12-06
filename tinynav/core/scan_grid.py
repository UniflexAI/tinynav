"""The planner's occupancy grid as SCAN-Planner keeps it: one vote per voxel per frame.

A depth frame's rays are summarised per voxel they touched: how many ended in it (hits)
and how many passed through it (passes, its own end included, as SCAN's walk counts it).
Each touched voxel then casts one vote, and only touched voxels are visited:

  vote     hits >= passes and hits > 0 is a hit, +L_HIT; anything else is a pass, +L_MISS.
           Log-odds are clamped to [L_MIN, L_MAX]; occupied is known and L > L_OCC. So a
           fresh voxel takes two hit frames to occupy, and a saturated one three pass
           frames to clear -- one stray ray in a frame of hits cannot clear a wall.
  column   a voxel that was occupied and now votes pass has been seen through, so what
           stood in its column is gone: every occupied voxel of that column that no ray
           touched this frame becomes unknown, unless some voxel of the column voted hit.
           A person walking away leaves no ghost behind their legs.
  memory   an occupied voxel no ray has hit for OCC_FORGET_S becomes unknown, with the known
           free of its column (it reads unseen, not floor): the decay the grid had before
           it, so what stood beside or behind the camera -- people round a robot that
           stopped for them -- does not hold it there for good. A robot that waits beside a
           box has it for that long when it turns. The other backstop is travel: an occupied voxel no ray has hit while the camera
           travelled STATIC_KEEP_M becomes unknown, because odometry drift grows with
           distance.

  suspect  a column whose voxel above the floor slab turns occupied within SUSPECT_FREE_S of
           the column being seen free -- a ray down to its floor slab, nothing above hit that
           frame -- over SUSPECT_SEEN_S at least (a wall coming into view, or its face that
           depth noise sometimes sees past, is seen free a frame at a time) holds something that
           came in, a person most likely:
           columns() says so, and how long since its occupied voxels were hit, for the planner
           to go and look again at what blocks it. A suspect column within the blind reach
           update() is given -- nearer the camera than its lowest ray meets the band's bottom,
           so no turn of the robot brings its foot back into view -- is forgotten once none of
           its occupied voxels has been hit for SUSPECT_FORGET_S: someone who walked off from
           beside the robot leaves no ghost, someone still there is hit higher up every frame.

  near     a voxel within FAST_RANGE_M of the camera that FAST_MIN_HITS rays of one frame end
           in is occupied for FAST_HOLD_S, whatever its vote: a person walking at the robot
           lands in new voxels every frame and the two-frame rule would never occupy one (a
           box at 0.8 m/s toward the camera, never). A ray through it drops it at once.

  cast     ScanGrid.cast turns a depth frame into the rows above, in SCAN's order: a ray's
           hit is counted at its end voxel, then it is walked end to camera counting a
           pass in each voxel, and stops at a voxel an earlier ray already walked.

  dynamic  a voxel most of whose hits came from pixels of a class that moves (MOVER) or is
           moved (PARKABLE), plus the floor-slab hits under it. Its hits cast no hit vote,
           so nothing a person walks through reaches the static layer; the voxel is held
           DYNAMIC_TTL_S (LOST_HOLD_S) after its last hit. A ray through it, or the camera
           seeing past it, drops it at once; out of view, hidden or without depth it is held
           that long and no longer: what left the forward view is not answered for. When the
           hold lapses its whole column becomes unknown, not free, except what the static
           layer holds occupied: unknown_cells reads a column as seen if any voxel in it
           is, so clearing the voxel alone would let a reverse back into where a person
           was last seen. Hit in view for SETTLE_S it is something that has stopped and
           moves to the static layer, unless it is of a class that walks; a voxel that
           settled is remembered as such, and what a PARKABLE pixel hits there casts a
           static vote, so a parked bicycle is not held and forgotten again. A frame with
           no mask makes no new dynamic voxel; its hits on a voxel the layer holds count as
           dynamic hits, so a person seen in frames without a mask leaves no static ghost.

Fused output, in grid order and in the encoding build_obstacle_map and unknown_cells read:
+GRID_CAP occupied (static, or held by the dynamic layer), -GRID_CAP known and not
occupied, 0.0 unknown. The planner reads it per (x, y) column, so columns() reduces it
to that in the same pass and the 3D grid is built only when something asks for it.

Addressing: the grid is a ring buffer, so moving its origin touches only the slab that
comes in. A voxel at grid index g is stored at (g + off) % shape on each axis, off being
the origin's accumulated shift. Everything that takes or returns indices -- Touched.idx,
clear_under's mask, fused(), columns(), log_odds() -- speaks grid indices; the storage address
never leaves this module.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from tinynav.core.occupancy_layers import (HIT, LOST_HOLD_S, MOVER, PARKABLE, THROUGH,
                                           classify_visibility)

#: SCAN's occupancy probabilities: a hit, a pass, the floor and ceiling of a voxel, and
#: the level above which it is occupied.
P_HIT, P_MISS, P_MIN, P_MAX, P_OCC = 0.85, 0.30, 0.12, 0.98, 0.80


def _logit(p):
    return math.log(p / (1.0 - p))


L_HIT, L_MISS, L_MIN, L_MAX, L_OCC = (_logit(p) for p in (P_HIT, P_MISS, P_MIN, P_MAX, P_OCC))

#: The fused grid's magnitude: what the downstream thresholds were written against.
GRID_CAP = 0.2
#: How long (s) a dynamic voxel is held after it was last hit, out of view, hidden or
#: without depth: LOST_HOLD_S, the tracker's too.
DYNAMIC_TTL_S = LOST_HOLD_S
#: A dynamic voxel seen in every frame for this long (s) is something that has stopped
#: -- a chair pushed in and left -- and moves to the static layer.
SETTLE_S = 5.0
#: An occupied voxel no ray has hit while the camera travelled this far (m) is dropped
#: to unknown: a backstop for odometry drift, not a forgetting rate. Anything this far
#: behind has long rolled off the grid, so in practice it only drops what a robot
#: circling on the spot has not looked at.
STATIC_KEEP_M = 20.0
#: The near layer: how far from the camera (m), how many of one frame's rays must end in a
#: voxel, and how long (s) it then holds it occupied unless a ray goes through it. Rays are
#: every 4th pixel: at 312 px focal length a 5 cm voxel takes ~2 of them at 3 m.
FAST_RANGE_M = 3.0
FAST_MIN_HITS = 2
FAST_HOLD_S = 0.5
#: An occupied voxel no ray has hit for this long (s) becomes unknown: the grid before
#: ScanGrid decayed x0.99 a depth frame, which at 10.6 Hz took a cell from its cap 0.2 to
#: the 0.05 it was occupied above in 13 s.
OCC_FORGET_S = 13.0
#: A column seen free this recently (s) before something occupies it is suspect; a suspect
#: column in the blind reach is forgotten when its occupied voxels have gone this long (s)
#: without a hit.
SUSPECT_FREE_S = 10.0
SUSPECT_FORGET_S = 2.5
#: ...and only when it was seen free over SUSPECT_SEEN_S (s) or more with nothing above its
#: floor slab hit meanwhile: a wall coming into view, or its face that depth noise now and
#: then sees past, is seen free a frame at a time, and is not something that came in.
SUSPECT_SEEN_S = 1.0


class Touched(NamedTuple):
    """What one depth frame's rays did to the voxels they touched, one row per voxel.

    `idx` (N, 3) int32 are grid indices, each voxel once; `hits` and `passes` (N,) int32
    count the rays that ended in it and passed through it, the end voxel included;
    `movers` and `parkables` count the hits that came from pixels of those classes."""
    idx: np.ndarray
    hits: np.ndarray
    passes: np.ndarray
    movers: np.ndarray
    parkables: np.ndarray


@njit(cache=True, nogil=True)
def _count(ix, iy, iz, n, slot, idx, hits, passes, movers, parkables, is_hit, group):
    """Add one ray to voxel (ix, iy, iz), appending its row when this frame has none yet;
    returns the row count. `slot` is only trusted where the row it names holds the voxel,
    so it needs no clearing between frames."""
    s = slot[ix, iy, iz]
    if s >= n or idx[s, 0] != ix or idx[s, 1] != iy or idx[s, 2] != iz:
        s = n
        slot[ix, iy, iz] = s
        idx[s, 0] = ix
        idx[s, 1] = iy
        idx[s, 2] = iz
        hits[s] = 0
        passes[s] = 0
        movers[s] = 0
        parkables[s] = 0
        n += 1
    if is_hit:
        hits[s] += 1
        if group == MOVER:
            movers[s] += 1
        elif group == PARKABLE:
            parkables[s] += 1
    else:
        passes[s] += 1
    return n


@njit(cache=True, nogil=True)
def _cast(depth, groups, has_groups, T, fx, fy, cx, cy, origin, res, step, shape,
          end_stamp, trav_stamp, slot, frame, idx, hits, passes, movers, parkables):
    """SCAN's raycastProcess over one depth frame; fills the rows and returns how many.

    Work is in voxel units from `origin`. A ray runs from the camera to its point, clipped
    to the grid box; one that ends off the grid counts no hit, its clipped end voxel is
    its start. Each ray is walked from that end toward the camera (Amanatides-Woo, as
    SCAN's RayCaster) up to, not including, the camera's voxel, or where it leaves the
    grid: the camera may be over the grid's z band."""
    n = 0
    depth_height, depth_width = depth.shape
    lim = np.empty(3)
    c = np.empty(3)
    p = np.empty(3)
    q = np.empty(3)
    cur = np.empty(3, np.int64)
    cam = np.empty(3, np.int64)
    stp = np.empty(3, np.int64)
    t_max = np.empty(3)
    t_delta = np.empty(3)
    for k in range(3):
        lim[k] = shape[k]
        c[k] = (T[k, 3] - origin[k]) / res
        cam[k] = int(np.floor(c[k]))
    max_steps = shape[0] + shape[1] + shape[2] + 3
    for v in range(0, depth_height, step):
        for u in range(0, depth_width, step):
            d = depth[v, u]
            if (not np.isfinite(d)) or d <= 0:
                continue
            px = (u - cx) * d / fx
            py = (v - cy) * d / fy
            pz = d
            for k in range(3):
                p[k] = (T[k, 0] * px + T[k, 1] * py + T[k, 2] * pz + T[k, 3] - origin[k]) / res
            if not (np.isfinite(p[0]) and np.isfinite(p[1]) and np.isfinite(p[2])):
                continue
            # The stretch of the segment c -> p on the box [0, shape].
            t_lo, t_hi = 0.0, 1.0
            for k in range(3):
                dk = p[k] - c[k]
                if dk == 0.0:
                    if c[k] < 0.0 or c[k] > lim[k]:
                        t_lo, t_hi = 1.0, 0.0
                else:
                    a0, b0 = (0.0 - c[k]) / dk, (lim[k] - c[k]) / dk
                    t_lo, t_hi = max(t_lo, min(a0, b0)), min(t_hi, max(a0, b0))
            if t_lo > t_hi:
                continue
            end_in = True
            for k in range(3):
                f = np.floor(p[k])
                if f < 0.0 or f >= lim[k]:
                    end_in = False
            for k in range(3):
                if end_in:
                    q[k] = p[k]
                else:
                    # Nudged in so the end voxel is on the grid.
                    q[k] = min(max(c[k] + t_hi * (p[k] - c[k]), 0.0), lim[k] - 1e-6)
                cur[k] = int(np.floor(q[k]))
            if end_in:
                n = _count(cur[0], cur[1], cur[2], n, slot, idx, hits, passes, movers,
                           parkables, True, groups[v, u] if has_groups else 0)
                if end_stamp[cur[0], cur[1], cur[2]] == frame:
                    continue
                end_stamp[cur[0], cur[1], cur[2]] = frame
            for k in range(3):
                dk = c[k] - q[k]
                if dk > 0.0:
                    stp[k] = 1
                    t_delta[k] = 1.0 / dk
                    t_max[k] = (cur[k] + 1.0 - q[k]) / dk
                elif dk < 0.0:
                    stp[k] = -1
                    t_delta[k] = -1.0 / dk
                    t_max[k] = (q[k] - cur[k]) / -dk
                else:
                    stp[k] = 0
                    t_delta[k] = np.inf
                    t_max[k] = np.inf
            for _ in range(max_steps):
                if (cur[0] < 0 or cur[0] >= shape[0] or cur[1] < 0 or cur[1] >= shape[1]
                        or cur[2] < 0 or cur[2] >= shape[2]):
                    break
                if cur[0] == cam[0] and cur[1] == cam[1] and cur[2] == cam[2]:
                    break
                axis = 0
                if t_max[1] < t_max[axis]:
                    axis = 1
                if t_max[2] < t_max[axis]:
                    axis = 2
                if t_max[axis] >= 1.0:
                    break
                n = _count(cur[0], cur[1], cur[2], n, slot, idx, hits, passes, movers,
                           parkables, False, 0)
                if trav_stamp[cur[0], cur[1], cur[2]] == frame:
                    break
                trav_stamp[cur[0], cur[1], cur[2]] = frame
                cur[axis] += stp[axis]
                t_max[axis] += t_delta[axis]
    return n



@njit(cache=True, nogil=True)
def _cast_points(points, T, origin, res, shape, end_stamp, trav_stamp, slot, frame,
                 idx, hits, passes, movers, parkables):
    """SCAN's raycastProcess over one point cloud; fills the rows and returns how many.

    The lidar source's twin of `_cast`: one ray per point, from the sensor (`T[:3, 3]`)
    to the point (`T @ point`), no pixel classes. Work, clipping and the walk are
    `_cast`'s own."""
    n = 0
    lim = np.empty(3)
    c = np.empty(3)
    p = np.empty(3)
    q = np.empty(3)
    cur = np.empty(3, np.int64)
    cam = np.empty(3, np.int64)
    stp = np.empty(3, np.int64)
    t_max = np.empty(3)
    t_delta = np.empty(3)
    for k in range(3):
        lim[k] = shape[k]
        c[k] = (T[k, 3] - origin[k]) / res
        cam[k] = int(np.floor(c[k]))
    max_steps = shape[0] + shape[1] + shape[2] + 3
    for r in range(points.shape[0]):
        for k in range(3):
            p[k] = (T[k, 0] * points[r, 0] + T[k, 1] * points[r, 1]
                    + T[k, 2] * points[r, 2] + T[k, 3] - origin[k]) / res
        if not (np.isfinite(p[0]) and np.isfinite(p[1]) and np.isfinite(p[2])):
            continue
        # The stretch of the segment c -> p on the box [0, shape].
        t_lo, t_hi = 0.0, 1.0
        for k in range(3):
            dk = p[k] - c[k]
            if dk == 0.0:
                if c[k] < 0.0 or c[k] > lim[k]:
                    t_lo, t_hi = 1.0, 0.0
            else:
                a0, b0 = (0.0 - c[k]) / dk, (lim[k] - c[k]) / dk
                t_lo, t_hi = max(t_lo, min(a0, b0)), min(t_hi, max(a0, b0))
        if t_lo > t_hi:
            continue
        end_in = True
        for k in range(3):
            f = np.floor(p[k])
            if f < 0.0 or f >= lim[k]:
                end_in = False
        for k in range(3):
            if end_in:
                q[k] = p[k]
            else:
                # Nudged in so the end voxel is on the grid.
                q[k] = min(max(c[k] + t_hi * (p[k] - c[k]), 0.0), lim[k] - 1e-6)
            cur[k] = int(np.floor(q[k]))
        if end_in:
            n = _count(cur[0], cur[1], cur[2], n, slot, idx, hits, passes, movers,
                       parkables, True, 0)
            if end_stamp[cur[0], cur[1], cur[2]] == frame:
                continue
            end_stamp[cur[0], cur[1], cur[2]] = frame
        for k in range(3):
            dk = c[k] - q[k]
            if dk > 0.0:
                stp[k] = 1
                t_delta[k] = 1.0 / dk
                t_max[k] = (cur[k] + 1.0 - q[k]) / dk
            elif dk < 0.0:
                stp[k] = -1
                t_delta[k] = -1.0 / dk
                t_max[k] = (q[k] - cur[k]) / -dk
            else:
                stp[k] = 0
                t_delta[k] = np.inf
                t_max[k] = np.inf
        for _ in range(max_steps):
            if (cur[0] < 0 or cur[0] >= shape[0] or cur[1] < 0 or cur[1] >= shape[1]
                    or cur[2] < 0 or cur[2] >= shape[2]):
                break
            if cur[0] == cam[0] and cur[1] == cam[1] and cur[2] == cam[2]:
                break
            axis = 0
            if t_max[1] < t_max[axis]:
                axis = 1
            if t_max[2] < t_max[axis]:
                axis = 2
            if t_max[axis] >= 1.0:
                break
            n = _count(cur[0], cur[1], cur[2], n, slot, idx, hits, passes, movers,
                       parkables, False, 0)
            if trav_stamp[cur[0], cur[1], cur[2]] == frame:
                break
            trav_stamp[cur[0], cur[1], cur[2]] = frame
            cur[axis] += stp[axis]
            t_max[axis] += t_delta[axis]
    return n


@njit(cache=True, nogil=True)
def _detect(idx, hits, movers, parkables, floor_slab, have_mask, off, shape, col_dyn,
            dyn_class, frame, dyn, dyn_until, settled, known, L, now):
    """`dyn[i]` is whether touched row i is a dynamic hit: most of its hits came from a
    MOVER or PARKABLE pixel (not a PARKABLE one on a settled voxel that is still occupied),
    or it is a floor-slab hit in a column that has one. Without a mask, a hit on a voxel
    the dynamic layer holds stays a dynamic hit and nothing else becomes one. Records which
    class won in `dyn_class`."""
    for i in range(idx.shape[0]):
        if hits[i] == 0:
            continue
        sx = (idx[i, 0] + off[0]) % shape[0]
        sy = (idx[i, 1] + off[1]) % shape[1]
        sz = (idx[i, 2] + off[2]) % shape[2]
        if have_mask and (movers[i] + parkables[i]) * 2 > hits[i]:
            mover = movers[i] >= parkables[i]
            if mover or settled[sx, sy, sz] == 0 or known[sx, sy, sz] == 0 or L[sx, sy, sz] <= L_OCC:
                dyn[i] = True
                col_dyn[sx, sy] = frame
                dyn_class[sx, sy, sz] = MOVER if mover else PARKABLE
        elif not have_mask and dyn_until[sx, sy, sz] > now:
            dyn[i] = True
    if not have_mask:
        return
    for i in range(idx.shape[0]):
        if dyn[i] or hits[i] == 0 or not floor_slab[idx[i, 2]]:
            continue
        sx = (idx[i, 0] + off[0]) % shape[0]
        sy = (idx[i, 1] + off[1]) % shape[1]
        if col_dyn[sx, sy] == frame:
            sz = (idx[i, 2] + off[2]) % shape[2]
            dyn[i] = True
            dyn_class[sx, sy, sz] = MOVER


@njit(cache=True, nogil=True)
def _vote(idx, hits, passes, dyn, off, shape, vox_stamp, col_hit, col_vacate, L, known,
          hit_travel, hit_time, dyn_until, dyn_since, dyn_stamp, settled, frame, travel, now,
          vacated, born, fast_until, cam, res, slab, col_floor, col_obst, col_free_time, col_suspect,
          col_hit_time, col_free_since):
    """One vote per touched voxel, and the dynamic layer's refresh. A dynamic hit casts
    no hit vote (a pass vote when a ray went through) and holds the voxel for
    DYNAMIC_TTL_S; a ray through a live dynamic voxel no ray ended in drops it. Columns
    that lost an occupied voxel to a pass vote are listed in `vacated` (their storage
    addresses), voxels newly dynamic in `born` (theirs); returns how many of each. A voxel
    above the floor slab (`slab`, grid z order) turning occupied makes its column suspect
    (the module's docstring); `col_hit_time` is the column's last hit above the slab and
    `col_free_since` the start of the spell it has been seen free in since. A column whose floor slab a ray reached -- ended in, or went through on its way
    down to the floor under the grid -- and that no other hit landed in is seen free now."""
    nvac = 0
    nborn = 0
    for i in range(idx.shape[0]):
        h, p = hits[i], passes[i]
        if h == 0 and p == 0:
            continue
        sx = (idx[i, 0] + off[0]) % shape[0]
        sy = (idx[i, 1] + off[1]) % shape[1]
        sz = (idx[i, 2] + off[2]) % shape[2]
        was_occupied = known[sx, sy, sz] != 0 and L[sx, sy, sz] > L_OCC
        floor = slab[idx[i, 2]]
        if floor:
            col_floor[sx, sy] = frame
        if h > 0:
            hit_travel[sx, sy, sz] = travel
            hit_time[sx, sy, sz] = now
            if not floor:
                col_obst[sx, sy] = frame
                col_hit_time[sx, sy] = now
        if dyn[i]:
            if p > 0:
                L[sx, sy, sz] = min(max(L[sx, sy, sz] + L_MISS, L_MIN), L_MAX)
            if dyn_until[sx, sy, sz] <= now:
                dyn_since[sx, sy, sz] = now
            if dyn_until[sx, sy, sz] == 0.0:
                born[nborn, 0] = sx
                born[nborn, 1] = sy
                born[nborn, 2] = sz
                nborn += 1
            dyn_until[sx, sy, sz] = now + DYNAMIC_TTL_S
            dyn_stamp[sx, sy, sz] = frame
            col_hit[sx, sy] = frame
        else:
            if h > 0 and h >= p:
                v = L[sx, sy, sz] + L_HIT
                col_hit[sx, sy] = frame
                if h >= FAST_MIN_HITS:
                    dx = (idx[i, 0] + 0.5) * res - cam[0]
                    dy = (idx[i, 1] + 0.5) * res - cam[1]
                    dz = (idx[i, 2] + 0.5) * res - cam[2]
                    if dx * dx + dy * dy + dz * dz <= FAST_RANGE_M * FAST_RANGE_M:
                        fast_until[sx, sy, sz] = now + FAST_HOLD_S
            else:
                if h == 0:
                    fast_until[sx, sy, sz] = 0.0
                v = L[sx, sy, sz] + L_MISS
                if was_occupied and col_vacate[sx, sy] != frame:
                    col_vacate[sx, sy] = frame
                    vacated[nvac, 0] = sx
                    vacated[nvac, 1] = sy
                    nvac += 1
            L[sx, sy, sz] = min(max(v, L_MIN), L_MAX)
            if h == 0 and dyn_until[sx, sy, sz] > now:
                dyn_until[sx, sy, sz] = 0.0
                dyn_since[sx, sy, sz] = 0.0
        known[sx, sy, sz] = 1
        if L[sx, sy, sz] <= L_OCC:
            settled[sx, sy, sz] = 0
        elif (not was_occupied and not floor and now - col_free_time[sx, sy] <= SUSPECT_FREE_S
              and col_free_time[sx, sy] - col_free_since[sx, sy] >= SUSPECT_SEEN_S):
            col_suspect[sx, sy] = 1
        vox_stamp[sx, sy, sz] = frame
    for i in range(idx.shape[0]):
        if slab[idx[i, 2]]:
            sx = (idx[i, 0] + off[0]) % shape[0]
            sy = (idx[i, 1] + off[1]) % shape[1]
            if col_floor[sx, sy] == frame and col_obst[sx, sy] != frame and col_free_time[sx, sy] != now:
                if col_free_since[sx, sy] <= col_hit_time[sx, sy]:
                    col_free_since[sx, sy] = now          # a new spell: hit since it began, or none yet
                col_free_time[sx, sy] = now
    return nvac, nborn


@njit(cache=True, nogil=True)
def _drop_vacated(vacated, nvac, col_hit, vox_stamp, L, known, settled, frame):
    """Unknown for the occupied voxels no ray touched this frame, in each vacated column
    that no hit vote landed in."""
    for c in range(nvac):
        sx, sy = vacated[c, 0], vacated[c, 1]
        if col_hit[sx, sy] == frame:
            continue
        for sz in range(L.shape[2]):
            if known[sx, sy, sz] != 0 and L[sx, sy, sz] > L_OCC and vox_stamp[sx, sy, sz] != frame:
                known[sx, sy, sz] = 0
                settled[sx, sy, sz] = 0
                L[sx, sy, sz] = L_MIN


@njit(cache=True, nogil=True)
def _fused_at(L, known, hit_travel, dyn_until, settled, fast_until, sx, sy, sz, travel, now):
    """The fused value of the voxel at storage address (sx, sy, sz). Applies the travel
    backstop to it first: an occupied voxel no ray has hit for STATIC_KEEP_M of travel
    is made unknown in the stored state, and reads 0.0."""
    if dyn_until[sx, sy, sz] > now or fast_until[sx, sy, sz] > now:
        return GRID_CAP
    if known[sx, sy, sz] == 0:
        return 0.0
    if L[sx, sy, sz] <= L_OCC:
        return -GRID_CAP
    if travel - hit_travel[sx, sy, sz] > STATIC_KEEP_M:
        known[sx, sy, sz] = 0
        settled[sx, sy, sz] = 0
        L[sx, sy, sz] = L_MIN
        return 0.0
    return GRID_CAP


@njit(cache=True, nogil=True)
def _fuse(L, known, hit_travel, dyn_until, settled, fast_until, off, travel, now):
    """fused(): one pass over the whole grid, so the travel backstop visits every voxel."""
    nx, ny, nz = L.shape
    out = np.zeros((nx, ny, nz))
    for gx in range(nx):
        sx = (gx + off[0]) % nx
        for gy in range(ny):
            sy = (gy + off[1]) % ny
            for gz in range(nz):
                out[gx, gy, gz] = _fused_at(L, known, hit_travel, dyn_until, settled, fast_until,
                                            sx, sy, (gz + off[2]) % nz, travel, now)
    return out


@njit(cache=True, nogil=True)
def _columns(L, known, hit_travel, dyn_until, settled, fast_until, off, travel, now, z_lo, z_hi,
             occ_threshold, hit_time, col_suspect):
    """columns(): the same pass as _fuse, each voxel's value folded into its column's
    summary instead of stored."""
    nx, ny, nz = L.shape
    last = np.empty((nx, ny))
    suspect = np.empty((nx, ny), np.bool_)
    low = np.empty((nx, ny), np.int32)
    high = np.empty((nx, ny), np.int32)
    seen = np.empty((nx, ny), np.bool_)
    dyn = np.empty((nx, ny), np.bool_)
    zs = np.empty(nz, np.int64)
    for gz in range(nz):
        zs[gz] = (gz + off[2]) % nz
    for gx in range(nx):
        sx = (gx + off[0]) % nx
        for gy in range(ny):
            sy = (gy + off[1]) % ny
            lo, hi, s, d, h = z_hi, z_lo - 1, False, False, -np.inf
            for gz in range(nz):
                sz = zs[gz]
                if dyn_until[sx, sy, sz] > now:
                    d = True
                v = _fused_at(L, known, hit_travel, dyn_until, settled, fast_until, sx, sy, sz,
                              travel, now)
                if v != 0.0:
                    s = True
                if v > occ_threshold and z_lo <= gz < z_hi:
                    if lo == z_hi:
                        lo = gz
                    hi = gz
                    h = max(h, hit_time[sx, sy, sz])
            low[gx, gy], high[gx, gy], seen[gx, gy], dyn[gx, gy] = lo, hi, s, d
            last[gx, gy], suspect[gx, gy] = h, col_suspect[sx, sy] != 0
    return low, high, seen, dyn, last, suspect


@njit(cache=True, nogil=True)
def _forget(L, known, hit_time, settled, now, off, slab, col_suspect, cam, res, blind_m):
    """OCC_FORGET_S: an occupied voxel no ray has hit for that long becomes unknown, and so
    does the known free of its column: unknown_cells reads a column as seen if any voxel in
    it is, so a wall beside the body that the camera cannot see would otherwise read as seen
    floor. What else in the column is still occupied stays. A suspect column within `blind_m`
    (m, level) of the camera at `cam` (m from the grid's origin) loses every occupied voxel
    above the floor slab the same way once none of them has been hit for SUSPECT_FORGET_S; a
    column with none left is no longer suspect."""
    nx, ny, nz = L.shape
    for sx in range(nx):
        gx = (sx - off[0]) % nx
        for sy in range(ny):
            gy = (sy - off[1]) % ny
            newest = -1.0
            for sz in range(nz):
                if known[sx, sy, sz] != 0 and L[sx, sy, sz] > L_OCC and not slab[(sz - off[2]) % nz]:
                    newest = max(newest, hit_time[sx, sy, sz])
            if newest < 0.0:
                col_suspect[sx, sy] = 0
            drop = False
            if col_suspect[sx, sy] != 0 and now - newest > SUSPECT_FORGET_S:
                dx = (gx + 0.5) * res - cam[0]
                dy = (gy + 0.5) * res - cam[1]
                drop = dx * dx + dy * dy <= blind_m * blind_m
            gone = False
            for sz in range(nz):
                if known[sx, sy, sz] != 0 and L[sx, sy, sz] > L_OCC and (
                        now - hit_time[sx, sy, sz] > OCC_FORGET_S or (drop and not slab[(sz - off[2]) % nz])):
                    known[sx, sy, sz] = 0
                    settled[sx, sy, sz] = 0
                    L[sx, sy, sz] = L_MIN
                    gone = True
            if drop:
                col_suspect[sx, sy] = 0
            if gone:
                for sz in range(nz):
                    if known[sx, sy, sz] != 0 and L[sx, sy, sz] <= L_OCC:
                        known[sx, sy, sz] = 0
                        L[sx, sy, sz] = L_MIN


@njit(cache=True, nogil=True)
def _settle_and_expire(alive, n, L, known, settled, dyn_until, dyn_since, dyn_class, now):
    """The dynamic voxels listed in `alive[:n]` (storage addresses). One hit in view for
    SETTLE_S moves to the static layer, and is marked settled, unless it is a MOVER. A
    lapsed one becomes unknown, whatever the static layer held there, together with the
    unoccupied part of its column. Compacts the voxels still held to the front of `alive`
    and returns how many."""
    nz = L.shape[2]
    keep = 0
    for a in range(n):
        sx, sy, sz = alive[a, 0], alive[a, 1], alive[a, 2]
        until = dyn_until[sx, sy, sz]
        if until <= 0.0:
            continue
        if until > now:
            since = dyn_since[sx, sy, sz]
            if dyn_class[sx, sy, sz] != MOVER and since > 0.0 and now - since >= SETTLE_S:
                L[sx, sy, sz] = L_MAX
                known[sx, sy, sz] = 1
                settled[sx, sy, sz] = 1
                dyn_until[sx, sy, sz] = 0.0
                dyn_since[sx, sy, sz] = 0.0
            else:
                alive[keep] = alive[a]
                keep += 1
            continue
        dyn_until[sx, sy, sz] = 0.0
        dyn_since[sx, sy, sz] = 0.0
        known[sx, sy, sz] = 0
        settled[sx, sy, sz] = 0
        L[sx, sy, sz] = L_MIN
        for z in range(nz):
            if dyn_until[sx, sy, z] <= now and not (known[sx, sy, z] != 0 and L[sx, sy, z] > L_OCC):
                known[sx, sy, z] = 0
                L[sx, sy, z] = L_MIN
    return keep


@njit(cache=True, nogil=True)
def _clear_columns(mask_xy, off, L, known, settled, dyn_until, dyn_since, dyn_class, fast_until,
                   col_suspect):
    nx, ny, nz = L.shape
    for gx in range(nx):
        for gy in range(ny):
            if not mask_xy[gx, gy]:
                continue
            sx, sy = (gx + off[0]) % nx, (gy + off[1]) % ny
            col_suspect[sx, sy] = 0
            for sz in range(nz):
                L[sx, sy, sz] = L_MIN
                known[sx, sy, sz] = 1
                settled[sx, sy, sz] = 0
                dyn_until[sx, sy, sz] = 0.0
                dyn_since[sx, sy, sz] = 0.0
                dyn_class[sx, sy, sz] = 0
                fast_until[sx, sy, sz] = 0.0


class Columns(NamedTuple):
    """fused() reduced per (x, y) column, (nx, ny) each, in grid order.

    `low` / `high` (int32) are the lowest and highest grid z index in [z_lo, z_hi) whose
    fused value exceeds the occupancy threshold asked for, z_hi and z_lo - 1 where none
    does; `known` is whether any voxel of the column fuses non-zero (seen, or held by the
    dynamic layer); `dynamic` whether the dynamic layer holds any; `last_hit` (float, s) the
    newest hit of the voxels that count as occupied in the band, -inf where none does;
    `suspect` whether the column is suspect (the module's docstring)."""
    low: np.ndarray
    high: np.ndarray
    known: np.ndarray
    dynamic: np.ndarray
    last_hit: np.ndarray
    suspect: np.ndarray
    z_lo: int
    z_hi: int


class ScanGrid:
    """The static and dynamic layers on one ring-buffer grid. Not thread-safe: the
    planner's depth callback is its only caller. Times are depth-frame stamps in
    seconds, `travel` is the camera's distance travelled in metres."""

    def __init__(self, shape, resolution):
        self.shape = tuple(int(n) for n in shape)
        self.resolution = resolution
        self.off = np.zeros(3, np.int64)
        self.L = np.full(self.shape, L_MIN)             # L_MIN while unknown
        self.known = np.zeros(self.shape, np.uint8)
        self.hit_travel = np.zeros(self.shape)          # the camera's travel (m) at the last hit
        self.hit_time = np.zeros(self.shape)            # the frame stamp (s) of the last hit
        self.fast_until = np.zeros(self.shape)          # the near layer holds it until (s)
        self.dyn_until = np.zeros(self.shape)           # 0: not dynamic
        self.dyn_since = np.zeros(self.shape)           # 0: not seen continuously
        self.dyn_class = np.zeros(self.shape, np.uint8)
        self.settled = np.zeros(self.shape, np.uint8)   # 1: moved to the static layer from the dynamic one
        self.dyn_stamp = np.zeros(self.shape, np.int32)  # the frame a dynamic hit last refreshed it
        # Frame stamps stand in for per-frame clears: a voxel or column was touched this
        # frame iff its stamp equals self.frame.
        self.vox_stamp = np.zeros(self.shape, np.int32)
        self.col_hit = np.zeros(self.shape[:2], np.int32)
        self.col_vacate = np.zeros(self.shape[:2], np.int32)
        self.col_dyn = np.zeros(self.shape[:2], np.int32)
        self.col_floor = np.zeros(self.shape[:2], np.int32)
        self.col_obst = np.zeros(self.shape[:2], np.int32)
        self.col_free_time = np.full(self.shape[:2], -np.inf)    # last seen free (s)
        self.col_suspect = np.zeros(self.shape[:2], np.uint8)
        self.col_hit_time = np.full(self.shape[:2], -np.inf)     # last hit above the slab (s)
        self.col_free_since = np.full(self.shape[:2], -np.inf)   # the free spell's start (s)
        # Storage addresses of every voxel with dyn_until > 0, so a frame visits those and
        # not the grid. roll and clear_under zero dyn_until without editing it; update
        # drops what they left.
        self._alive = np.empty((0, 3), np.int32)
        self.frame = 0
        # cast's scratch, in grid order, not storage: a voxel was the end of a walked ray
        # or on a walked ray this cast iff its stamp equals _cast_frame, so none is cleared.
        # The row buffers hold one row per voxel, which no frame can exceed.
        self._cast_frame = 0
        self._end_stamp = np.zeros(self.shape, np.int32)
        self._trav_stamp = np.zeros(self.shape, np.int32)
        self._slot = np.zeros(self.shape, np.int32)
        cap = int(np.prod(self.shape))
        self._rows = (np.empty((cap, 3), np.int32),) + tuple(np.empty(cap, np.int32)
                                                              for _ in range(4))
        self.now = 0.0
        self.travel = 0.0
        self._reset_values = {'L': L_MIN, 'known': 0, 'hit_travel': 0.0, 'hit_time': 0.0, 'fast_until': 0.0, 'dyn_until': 0.0,
                              'dyn_since': 0.0, 'dyn_class': 0, 'settled': 0}

    def roll(self, shift_voxels):
        """Move the grid's origin by `shift_voxels` (3 ints, voxels): only what comes in
        is touched, and it is unknown. A shift of a whole axis or more resets that axis."""
        for axis, s in enumerate(int(s) for s in shift_voxels):
            n = self.shape[axis]
            self.off[axis] = (int(self.off[axis]) + s) % n
            if s == 0:
                continue
            new = range(max(n - s, 0), n) if s > 0 else range(0, min(-s, n))
            addr = (np.fromiter(new, np.int64) + self.off[axis]) % n
            sl = (slice(None),) * axis + (addr,)
            for name, value in self._reset_values.items():
                getattr(self, name)[sl] = value
            if axis < 2:
                self.col_free_time[sl] = -np.inf
                self.col_suspect[sl] = 0
                self.col_hit_time[sl] = -np.inf
                self.col_free_since[sl] = -np.inf

    def cast(self, depth, T, K, origin, step, groups=None):
        """The voxels one depth frame's rays touched, as `Touched`, for `update`.

        `depth` is z-depth in metres (NaN, inf and <= 0 are skipped), `T` camera to world
        (optical frame, z forward), `origin` the world position of grid index (0, 0, 0);
        every `step`-th pixel casts a ray. `groups` (uint8, depth's shape) labels pixels
        MOVER / PARKABLE, None for no labels; any other shape raises ValueError. A ray
        ends in the grid and hits, or ends past it and only clears the way across it; a
        non-finite pose or intrinsics touches nothing. A ray whose end voxel another ray
        already ended in is counted there but not walked again, and a walk stops where
        another has been: the way to the camera is already cleared."""
        if groups is not None and np.shape(groups) != np.shape(depth):
            raise ValueError(f"groups {np.shape(groups)} does not match depth {np.shape(depth)}")
        T = np.asarray(T, dtype=np.float64)
        used = (T[:3, :4], np.asarray(origin, dtype=np.float64),
                np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float64))
        if not all(np.isfinite(a).all() for a in used) or K[0, 0] == 0 or K[1, 1] == 0:
            # A non-finite pose or intrinsics has no rays; the kernel does no bounds checks.
            return Touched(*(a[:0].copy() for a in self._rows))
        self._cast_frame += 1
        has_groups = groups is not None
        n = _cast(np.ascontiguousarray(depth, dtype=np.float32),
                  np.ascontiguousarray(groups, dtype=np.uint8) if has_groups
                  else np.zeros((1, 1), np.uint8),
                  has_groups, T, float(K[0, 0]), float(K[1, 1]),
                  float(K[0, 2]), float(K[1, 2]), np.asarray(origin, dtype=np.float64),
                  float(self.resolution), int(step), np.array(self.shape, np.int64),
                  self._end_stamp, self._trav_stamp, self._slot, self._cast_frame, *self._rows)
        return Touched(*(a[:n].copy() for a in self._rows))

    def cast_points(self, points, T_points_to_world, origin):
        """The voxels one point cloud's rays touched, as `Touched`, for `update`: the lidar
        source's twin of `cast`. One ray per point, sensor to point, clipped and walked as
        `cast` walks its image rays; a cloud carries no pixel classes, so no row ever marks
        a mover or a parkable. `points` (N, 3) in the sensor frame,
        `T_points_to_world` that frame into the world `origin` lives in."""
        points = np.ascontiguousarray(points, dtype=np.float64)
        T = np.asarray(T_points_to_world, dtype=np.float64)
        if not (np.isfinite(T[:3, :4]).all() and np.isfinite(origin).all()
                and np.isfinite(points).all()):
            return Touched(*(a[:0].copy() for a in self._rows))
        self._cast_frame += 1
        n = _cast_points(points, T, np.asarray(origin, dtype=np.float64),
                         float(self.resolution), np.array(self.shape, np.int64),
                         self._end_stamp, self._trav_stamp, self._slot, self._cast_frame,
                         *self._rows)
        return Touched(*(a[:n].copy() for a in self._rows))

    def update(self, touched, depth, T, K, origin, now, floor_slab, have_mask=False,
               travel=0.0, blind_m=0.0):
        """Fold one frame's `touched` voxels in, then the dynamic layer.

        `depth` (z-depth, metres), `T` (camera to world) and `K` are the frame's, and
        `origin` the world position of grid index (0, 0, 0): the live dynamic voxels no ray
        touched are judged by the reading at the pixel they project to. `floor_slab` (nz,)
        bool marks the layers just above the floor; a hit there is dynamic when a dynamic
        voxel stands in its column. `have_mask` says the rows' movers / parkables are
        real: without it no voxel becomes dynamic, and a hit on one the layer holds stays
        a dynamic hit. `blind_m` (m) is the blind reach: a suspect column nearer the camera,
        level, is forgotten after SUSPECT_FORGET_S without a hit."""
        self.frame += 1
        self.now, self.travel = now, travel
        n = len(touched.idx)
        self._alive = self._alive[self.dyn_until[tuple(self._alive.T)] > 0.0]
        dyn = np.zeros(n, np.bool_)
        _detect(touched.idx, touched.hits, touched.movers, touched.parkables,
                np.ascontiguousarray(floor_slab, dtype=np.bool_), have_mask, self.off,
                self.shape, self.col_dyn, self.dyn_class, self.frame, dyn, self.dyn_until,
                self.settled, self.known, self.L, now)
        vacated = np.empty((n, 2), np.int32)
        born = np.empty((n, 3), np.int32)
        slab = np.ascontiguousarray(floor_slab, dtype=np.bool_)
        cam = np.asarray(T, np.float64)[:3, 3] - np.asarray(origin, np.float64)
        nvac, nborn = _vote(touched.idx, touched.hits, touched.passes, dyn, self.off,
                            self.shape, self.vox_stamp, self.col_hit, self.col_vacate,
                            self.L, self.known, self.hit_travel, self.hit_time, self.dyn_until,
                            self.dyn_since, self.dyn_stamp, self.settled, self.frame, travel,
                            now, vacated, born, self.fast_until, cam, float(self.resolution),
                            slab, self.col_floor, self.col_obst, self.col_free_time,
                            self.col_suspect, self.col_hit_time, self.col_free_since)
        _drop_vacated(vacated, nvac, self.col_hit, self.vox_stamp, self.L, self.known,
                      self.settled, self.frame)
        _forget(self.L, self.known, self.hit_time, self.settled, now, self.off, slab,
                self.col_suspect, cam, float(self.resolution), float(blind_m))
        self._judge_unseen(depth, T, K, origin)
        alive = np.concatenate([self._alive, born[:nborn]])
        self._alive = alive[:_settle_and_expire(alive, len(alive), self.L, self.known,
                                                self.settled, self.dyn_until,
                                                self.dyn_since, self.dyn_class, now)]

    def _judge_unseen(self, depth, T, K, origin):
        """The live dynamic voxels this frame's dynamic hits did not refresh, judged by the
        reading at the pixel they project to: past them is gone; out of view, hidden or no
        depth breaks the in-view run SETTLE_S counts. A reading on them neither refreshes
        nor breaks it -- next to the floor that reading is the floor."""
        if depth is None:
            return
        i = tuple(self._alive.T)
        held = self._alive[(self.dyn_until[i] > self.now) & (self.dyn_stamp[i] != self.frame)]
        if not len(held):
            return
        g = (held - self.off) % np.array(self.shape)
        vis = classify_visibility(origin + (g + 0.5) * self.resolution, depth, T,
                                  K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        i = tuple(held.T)
        self.dyn_until[i] = np.where(vis == THROUGH, 0.0, self.dyn_until[i])
        self.dyn_since[i] = np.where(vis == HIT, self.dyn_since[i], 0.0)

    def clear_under(self, mask_xy):
        """Known free, all the way up, in the columns `mask_xy` (grid x, y; bool) marks,
        and no dynamic voxel there: under the body nothing is, or moves. Not seen free for
        the suspect rule: the body's cells reach into what stands beside it."""
        _clear_columns(np.ascontiguousarray(mask_xy, dtype=np.bool_), self.off, self.L,
                       self.known, self.settled, self.dyn_until, self.dyn_since,
                       self.dyn_class, self.fast_until, self.col_suspect)

    def fused(self):
        """The grid the planner reads, float64 in grid order: +GRID_CAP occupied,
        -GRID_CAP known free, 0.0 unknown. Also applies the STATIC_KEEP_M backstop, at
        the travel of the last update."""
        return _fuse(self.L, self.known, self.hit_travel, self.dyn_until, self.settled,
                     self.fast_until, self.off, self.travel, self.now)

    def columns(self, z_lo, z_hi, occ_threshold):
        """fused() reduced per column, as Columns, without building the 3D grid: the band
        [z_lo, z_hi) of grid z indices the occupied extent is taken over, and the value
        (`occ_threshold`) a fused voxel must exceed to count as occupied in it. Applies the
        STATIC_KEEP_M backstop as fused() does."""
        z_lo, z_hi = int(z_lo), int(z_hi)
        return Columns(*_columns(self.L, self.known, self.hit_travel, self.dyn_until,
                                 self.settled, self.fast_until, self.off, self.travel, self.now,
                                 z_lo, z_hi, float(occ_threshold), self.hit_time,
                                 self.col_suspect), z_lo, z_hi)

    def log_odds(self):
        """The static layer's log-odds in grid order, NaN where unknown."""
        known = self._in_grid_order(self.known) != 0
        return np.where(known, self._in_grid_order(self.L), np.nan)

    def dynamic(self):
        """Voxels the dynamic layer holds, bool in grid order."""
        return self._in_grid_order(self.dyn_until) > self.now

    def _in_grid_order(self, a):
        return np.roll(a, tuple(-int(o) for o in self.off), axis=(0, 1, 2))
