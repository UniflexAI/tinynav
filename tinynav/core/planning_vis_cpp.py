"""planning_vis_node in C++ (cpp/planning_vis): this hands it the robot's numbers from
robot_specs, the one source of them, and becomes it. Build it first:
`cd cpp/planning_vis && colcon build`.
"""
import os
import sys

from tinynav.core.robot_specs import (ROBOT_CONFIG, FOOTPRINT_SCALE_DIRECTIONS,
                                      FOOTPRINT_SCALE_IN_USE_TOPIC, FOOTPRINT_SCALE_RANGE)

BINARY = os.path.join(os.path.dirname(__file__), "..", "..", "cpp", "planning_vis", "install",
                      "planning_vis", "lib", "planning_vis", "planning_vis")


def argv():
    c = ROBOT_CONFIG
    return [BINARY,
            "--footprint", *map(repr, c.footprint_from_control()),
            "--cam-offset", *(repr(float(v)) for v in c.cam_offset_3d),
            "--scale", *(repr(float(v)) for v in c.footprint_scale),
            "--scale-range", *map(repr, FOOTPRINT_SCALE_RANGE),
            "--scale-topics", *(FOOTPRINT_SCALE_IN_USE_TOPIC.format(d) for d in FOOTPRINT_SCALE_DIRECTIONS),
            *sys.argv[1:]]


if __name__ == "__main__":
    args = argv()
    # argv[0] the launcher, so a process list still names the node by its script.
    os.execv(args[0], [os.path.abspath(__file__)] + args[1:])
