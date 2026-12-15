"""Geometry advertised by the running planner, independent of observer imports."""

import math
import sys


def valid_geometry(value):
    if not isinstance(value, dict):
        return False
    keys = (
        "front_m",
        "rear_m",
        "half_width_m",
        "camera_forward_m",
        "camera_left_m",
        "margin_m",
    )
    if not all(
        isinstance(value.get(k), (int, float))
        and not isinstance(value[k], bool)
        and math.isfinite(value[k])
        for k in keys
    ):
        return False
    return (
        all(0 < value[k] <= 3 for k in keys[:3])
        and abs(value["camera_forward_m"]) <= 2
        and abs(value["camera_left_m"]) <= 2
        and 0.05 <= value["margin_m"] <= 0.5
    )


def planner_geometry(node):
    # Read the provider class's module: the observer may have a different SDK on
    # its import path. Pilot wraps that class without modifying its submodule.
    for cls in type(node).__mro__:
        config = getattr(sys.modules.get(cls.__module__), "ROBOT_CONFIG", None)
        if config is None:
            continue
        front, rear, width = config.footprint_from_control()
        offset = config.cam_offset_3d
        value = dict(
            front_m=float(front),
            rear_m=float(rear),
            half_width_m=float(width),
            camera_forward_m=float(offset[2]),
            camera_left_m=-float(offset[0]),
            margin_m=0.05,
        )
        return value if valid_geometry(value) else None
    return None


def known_space_message(node, obstacle_message):
    """Observed ray-carved cells, kept separate from the SDK's obstacle policy."""
    import array
    import copy
    import numpy as np

    voxels = getattr(node, "occupancy_grid", None)
    if (
        voxels is None
        or voxels.ndim != 3
        or voxels.shape[:2]
        != (obstacle_message.info.height, obstacle_message.info.width)
    ):
        return None
    seen = np.any(voxels < 0, axis=2)
    message = copy.deepcopy(obstacle_message)
    message.data = array.array(
        "b", np.where(seen, 0, -1).astype(np.int8).ravel(order="F").tobytes()
    )
    return message
