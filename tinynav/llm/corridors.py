"""Local proposals and conservative, bounded escape from inflated dead ends."""

import math


def candidates(pose, grid=None):
    """Short local points, filtered by a conservative 0.5 m footprint corridor."""
    yaw = math.radians(pose["yaw_deg"])
    f, left = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
    out = []
    for name, forward, lateral in [
        ("forward", 0.6, 0),
        ("front_left", 0.45, 0.3),
        ("front_right", 0.45, -0.3),
        ("left", 0, 0.4),
        ("right", 0, -0.4),
    ]:
        dx, dy = f[0] * forward + left[0] * lateral, f[1] * forward + left[1] * lateral
        x, y = pose["x"] + dx, pose["y"] + dy
        if grid is not None and not clear_corridor(pose["x"], pose["y"], x, y, grid):
            continue
        out.append(
            {
                "id": name,
                "forward_m": forward,
                "left_m": lateral,
                "x": round(x, 3),
                "y": round(y, 3),
                "frame": pose.get("frame", "odom"),
            }
        )
    return out


def clear_corridor(x0, y0, x1, y1, grid, *, egress=False):
    import numpy as np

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
