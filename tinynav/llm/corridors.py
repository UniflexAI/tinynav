"""Local proposals and conservative, bounded escape from inflated dead ends."""

import math
from .footprint import valid_geometry


def candidates(pose, grid=None, geometry=None, known=None):
    """Bounded near/far proposals checked against the running planner geometry."""
    yaw = math.radians(pose["yaw_deg"])
    f, left = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
    out = []
    proposals = [
        ("forward", 0.6, 0),
        ("front_left", 0.45, 0.3),
        ("front_right", 0.45, -0.3),
        ("left", 0, 0.4),
        ("right", 0, -0.4),
    ]
    if valid_geometry(geometry):
        proposals += [("forward_medium", 1.2, 0), ("forward_far", 2.0, 0)]
    for name, forward, lateral in proposals:
        dx, dy = f[0] * forward + left[0] * lateral, f[1] * forward + left[1] * lateral
        x, y = pose["x"] + dx, pose["y"] + dy
        if grid is not None and not clear_corridor(
            pose["x"], pose["y"], x, y, grid, geometry=geometry, yaw_deg=pose["yaw_deg"]
        ):
            continue
        if forward > 0.6 and not known_corridor(
            pose, dict(x=x, y=y), grid, known, geometry
        ):
            continue
        out.append(
            {
                "id": name,
                "distance_m": round(math.hypot(forward, lateral), 3),
                "forward_m": forward,
                "left_m": lateral,
                "x": round(x, 3),
                "y": round(y, 3),
                "frame": pose.get("frame", "odom"),
            }
        )
    return out


def clear_corridor(x0, y0, x1, y1, grid, *, egress=False, geometry=None, yaw_deg=0.0):
    import numpy as np

    if geometry is not None and not egress:
        return valid_geometry(geometry) and _body_corridor(
            x0, y0, x1, y1, grid, geometry, yaw_deg
        )

    info = grid.info
    res = float(info.resolution)
    if (
        not math.isfinite(res)
        or res <= 0
        or info.width < 1
        or info.height < 1
        or len(grid.data) != info.width * info.height
    ):
        return False
    mask = np.asarray(grid.data, dtype=np.int8).reshape(
        info.height, info.width, order="F"
    )
    ox, oy = info.origin.position.x, info.origin.position.y
    radius = int(math.ceil(0.5 / res))
    occupied = np.argwhere(mask > 0) if egress else None
    previous_clearance = None
    last_count = 0
    for t in np.linspace(0, 1, max(2, int(math.hypot(x1 - x0, y1 - y0) / res) + 1)):
        i, j = (
            round((x0 + t * (x1 - x0) - ox) / res),
            round((y0 + t * (y1 - y0) - oy) / res),
        )
        if (
            i - radius < 0
            or j - radius < 0
            or i + radius >= info.height
            or j + radius >= info.width
        ):
            return False
        window = mask[i - radius : i + radius + 1, j - radius : j + radius + 1]
        if not egress:
            if np.any(window != 0):
                return False
            continue
        if np.any(window < 0) or mask[i, j] != 0:
            return False
        center = np.array(
            [(x0 + t * (x1 - x0) - ox) / res, (y0 + t * (y1 - y0) - oy) / res]
        )
        clearance = (
            float(np.linalg.norm(occupied - center, axis=1).min())
            if len(occupied)
            else float("inf")
        )
        if previous_clearance is not None and clearance + 1e-6 < previous_clearance:
            return False
        previous_clearance = clearance
        last_count = int(np.count_nonzero(window))
    return not egress or last_count == 0


def known_corridor(pose, point, grid, known, body):
    """Far goals need observed space beyond the short-step horizon."""
    if grid is None or known is None or not valid_geometry(body):
        return False
    if (
        known.header.frame_id != pose.get("frame")
        or grid.header.frame_id != known.header.frame_id
    ):
        return False
    a, b = grid.info, known.info
    if (
        a.width != b.width
        or a.height != b.height
        or abs(a.resolution - b.resolution) > 1e-6
        or abs(a.origin.position.x - b.origin.position.x) > 1e-6
        or abs(a.origin.position.y - b.origin.position.y) > 1e-6
    ):
        return False

    def stamp(message):
        t = getattr(message.header, "stamp", None)
        return t.sec * 10**9 + t.nanosec if t is not None else 0

    if abs(stamp(grid) - stamp(known)) > 200_000_000:
        return False
    dx, dy = point["x"] - pose["x"], point["y"] - pose["y"]
    distance = math.hypot(dx, dy)
    if distance <= 0.6:
        return True
    yaw = math.degrees(math.atan2(dy, dx))
    strip = dict(
        body,
        front_m=max(0.01, body["front_m"] - body["camera_forward_m"]),
        rear_m=0.01,
        camera_forward_m=0.0,
        camera_left_m=body["camera_left_m"],
    )
    return _body_corridor(
        pose["x"] + 0.6 * dx / distance,
        pose["y"] + 0.6 * dy / distance,
        point["x"],
        point["y"],
        known,
        strip,
        yaw,
    )


def _body_corridor(x0, y0, x1, y1, grid, body, yaw_deg):
    """Rotate about the control center, then sweep the oriented body to the goal.

    Unknown/outside cells fail closed. SAT checks include the entire grid cell,
    and the existing inflated obstacle map is retained without another 0.5 m pad.
    The SDK still checks the actual trajectory and can reject this proposal.
    """
    import numpy as np

    if not all(math.isfinite(v) for v in (x0, y0, x1, y1, yaw_deg)):
        return False
    info = grid.info
    res = float(info.resolution)
    if (
        not math.isfinite(res)
        or res <= 0
        or info.width < 1
        or info.height < 1
        or len(grid.data) != info.width * info.height
    ):
        return False
    q = getattr(info.origin, "orientation", None)
    if q is not None and (abs(q.x) + abs(q.y) + abs(q.z) > 1e-6 or abs(q.w - 1) > 1e-6):
        return False
    origin = np.array([info.origin.position.x, info.origin.position.y])
    if not np.all(np.isfinite(origin)):
        return False
    mask = np.asarray(grid.data, dtype=np.int16).reshape(
        info.height, info.width, order="F"
    )
    yaw = math.radians(yaw_deg)
    offset = np.array([body["camera_forward_m"], body["camera_left_m"]])

    def rotation(a):
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    start = np.array([x0, y0]) - rotation(yaw) @ offset
    target_yaw = yaw
    if math.hypot(x1 - x0, y1 - y0) > 1e-6:
        delta = np.array([x1, y1]) - start
        length = float(np.linalg.norm(delta))
        if length <= abs(offset[1]):
            return False
        # The goal is a camera position; align the control-center stroke rather
        # than assuming the camera itself is the turning pivot.
        target_yaw = math.atan2(delta[1], delta[0]) - math.asin(
            float(offset[1]) / length
        )
    turn = (target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
    end = np.array([x1, y1]) - rotation(target_yaw) @ offset
    # Sampling and cell boundaries have a margin in addition to map inflation.
    h = (body["front_m"] + body["rear_m"]) / 2 + body["margin_m"]
    w = body["half_width_m"] + body["margin_m"]
    shift = (body["front_m"] - body["rear_m"]) / 2
    cell = res / 2

    def free(control, a):
        c, s = math.cos(a), math.sin(a)
        center = control + shift * np.array([c, s])
        extent = np.array([h * abs(c) + w * abs(s), h * abs(s) + w * abs(c)])
        low = (center - extent - origin) / res
        high = (center + extent - origin) / res
        if np.any(low < 0) or high[0] >= info.height or high[1] >= info.width:
            return False
        lo = np.maximum(0, np.floor(low).astype(int) - 1)
        hi = np.minimum(np.array(mask.shape) - 1, np.floor(high).astype(int) + 1)
        indices = np.argwhere(mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1] != 0) + lo
        if not len(indices):
            return True
        rel = origin + (indices + 0.5) * res - center
        f = rel[:, 0] * c + rel[:, 1] * s
        lateral = -rel[:, 0] * s + rel[:, 1] * c
        hit = (np.abs(f) <= h + cell * (abs(c) + abs(s))) & (
            np.abs(lateral) <= w + cell * (abs(c) + abs(s))
        )
        hit &= (np.abs(rel[:, 0]) <= extent[0] + cell) & (
            np.abs(rel[:, 1]) <= extent[1] + cell
        )
        return not np.any(hit)

    radius = math.hypot(max(body["front_m"], body["rear_m"]) + body["margin_m"], w)
    rotation_steps = max(2, math.ceil(abs(turn) * radius / min(0.025, res / 2)) + 1)
    if not all(free(start, yaw + t * turn) for t in np.linspace(0, 1, rotation_steps)):
        return False
    steps = max(
        2, math.ceil(float(np.linalg.norm(end - start)) / min(0.025, res / 2)) + 1
    )
    return all(
        free(start + t * (end - start), target_yaw) for t in np.linspace(0, 1, steps)
    )


def retreat_candidates(observation, history, grid, trail=()):
    pose = observation.get("pose")
    if (
        not trail
        or not pose
        or grid is None
        or grid.header.frame_id != pose.get("frame")
        or any(
            not isinstance(observation.get(k), (float, int))
            or not 0 <= observation[k] < 1
            for k in ("pose_age_s", "grid_age_s")
        )
    ):
        return []
    yaw = math.radians(pose["yaw_deg"])
    out = []
    for entry in reversed(history):
        point = entry.get("start")
        if (
            entry.get("outcome") != "arrived"
            or not point
            or point.get("frame") != pose["frame"]
        ):
            continue
        dx, dy = point["x"] - pose["x"], point["y"] - pose["y"]
        distance = math.hypot(dx, dy)
        forward = dx * math.cos(yaw) + dy * math.sin(yaw)
        if not 0.35 <= distance <= 1.2 or forward >= -0.2:
            continue
        samples = max(2, math.ceil(distance / 0.05) + 1)
        if any(
            not any(
                p.get("frame") == pose["frame"]
                and math.hypot(pose["x"] + t * dx - p["x"], pose["y"] + t * dy - p["y"])
                <= 0.2
                for p in trail
            )
            for t in (i / (samples - 1) for i in range(samples))
        ):
            continue
        if not clear_corridor(
            pose["x"], pose["y"], point["x"], point["y"], grid, egress=True
        ):
            continue
        if any(math.hypot(point["x"] - c["x"], point["y"] - c["y"]) < 0.2 for c in out):
            continue
        out.append(
            {
                "id": "retreat_" + str(len(out) + 1),
                "x": point["x"],
                "y": point["y"],
                "frame": pose["frame"],
                "forward_m": round(forward, 3),
                "left_m": round(-dx * math.sin(yaw) + dy * math.cos(yaw), 3),
                "recovery": "verified_backtrack",
            }
        )
        if len(out) == 2:
            break
    return out
