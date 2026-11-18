import json
import os
import sys
import numpy as np
from dataclasses import dataclass, field, replace


@dataclass
class ObstacleConfig:
    """Height band + occupancy filters used by planning_node.build_obstacle_map.

    z-band is relative to camera height (T[2, 3]). Taller robots need a wider
    band so hanging obstacles and low walls still count as collisions.

    The values here are this fork's, measured on its rigs, and they are NOT upstream's
    (which are -0.4/0.4, 0.1, 0.2, 2). They arrived as one global config inside
    planning_node -- `94e9871` tuned min_wall_span_m to 0.05 and `95ec80a` the
    occupancy threshold -- and moved here when upstream made the config per-robot.
    The move is upstream's structure with the fork's numbers. The band below is the
    default for every robot except b2, which the operator widened to -0.6/0.6 on
    2026-09-03 -- that is what this field is per-robot for, and it is a judgement about
    a rig rather than something a merge should have done on its own.
    """
    robot_z_bottom: float = -0.45
    robot_z_top: float = 0.2
    occ_threshold: float = 0.05
    min_wall_span_m: float = 0.05
    #: Only cells whose lowest occupied voxel sits within this of robot_z_bottom are
    #: span-filtered: walls span, stair risers and ground bumps do not. Cells starting
    #: above the band are floating obstacles and keep a single-voxel noise floor.
    ground_band_m: float = 0.3
    dilation_cells: int = 0


@dataclass
class RobotConfig:
    """Robot geometry + velocity limits. Body frame: +x forward, +y left, origin at
    the CONTROL CENTRE -- the point the chassis turns about, which is what planning
    drives and what cmd_vel commands. Every geometry field is measured from it: the
    camera offset by a spin fit about the yaw axis, the footprint bounds by a tape
    measure from the turning point.

    Shared between planning_node (trajectory sampling/collision footprint) and
    cmd_vel_control (final cmd_vel clamping) so both nodes read the same numbers
    for a given ROBOT_TYPE instead of keeping separate copies.
    """
    name: str
    #: Footprint bounds from the control centre; front != rear is the normal case.
    front_len: float
    rear_len: float
    half_width: float
    #: Where the camera sits in the body frame. There is deliberately no vertical
    #: term: a spin about the vertical axis cannot observe one, and the z-band that
    #: would use it is defined relative to camera height (ObstacleConfig).
    camera_fwd: float
    camera_left: float
    safety_radius: float = 0.1
    # Bounds used to clamp the final published cmd_vel. Placeholder values, same for every robot until
    # real per-platform min/max linear & angular speeds are measured.
    min_linear_vel: float = 0.1
    max_linear_vel: float = 1.0
    min_angular_vel: float = 0.1
    max_angular_vel: float = 0.75
    #: The slowest turn in place, where the gait needs more than min_angular_vel to
    #: take a step at all (`FREE_GAIT_FLOORS`); 0 is no floor beyond it.
    min_spin_vel: float = 0.0
    #: How fast cmd_vel_control may slow the robot down (m/s^2). Speeding up stays at
    #: its 0.6; braking does not have to, and at 0.6 a stop from 0.6 m/s takes a full
    #: second of travel toward whatever the planner stopped for. The default keeps that
    #: for a robot nobody has measured braking on.
    max_linear_decel: float = 0.6
    #: The local trajectory's limits (SCAN's, and the controller tracking it):
    #: its speed and acceleration (m/s, m/s^2), and the sideways speed (m/s) the controller
    #: may command to hold it. Measured on no robot yet: the operator's call, 2026-11-11.
    traj_max_vel: float = 0.6
    traj_max_acc: float = 0.6
    max_lateral_vel: float = 0.3
    #: SCAN's clearance (m) at the body's sides off the obstacles as they are, in place of
    #: the obstacle dilation and its margin; None plans on the dilated grid.
    scan_side_clearance: float | None = None
    #: planning_node's local_grid_m / local_grid_ahead_m defaults: the local grid's side
    #: (m), and how far ahead of the camera along its heading its centre sits (m).
    local_grid_m: float = 5.0
    local_grid_ahead_m: float = 0.0
    #: How many equal circles stand in for the footprint where a check is against
    #: points rather than a grid (the movers' forecasts): more is a tighter cover.
    body_circles: int = 2
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)

    @property
    def cam_offset_3d(self):
        """Offset [left, up, forward] from control center to camera in body frame."""
        return np.array([self.camera_left, 0.0, self.camera_fwd], dtype=np.float32)

    def footprint_from_control(self):
        """Returns (front_len, rear_len, half_w) relative to control center."""
        return self.front_len, self.rear_len, self.half_width

    def circles(self):
        """(forward offsets (n,), radius) of body_circles equal circles along the long
        axis whose union covers the footprint rectangle: each covers an equal length of
        it, the radius reaching that slice's corners."""
        n = self.body_circles
        seg = (self.front_len + self.rear_len) / n
        return -self.rear_len + seg * (np.arange(n) + 0.5), float(np.hypot(seg / 2.0, self.half_width))

    @property
    def arrival_radius(self):
        """Radius of the two arrival circles (arrival_distance): two half-widths."""
        return 2.0 * self.half_width

    @property
    def planned_arrival_radius(self):
        """The radius planning rolls its trajectories into: one and a half half-widths,
        tighter than arrival_radius, so a row has to head for the target, not graze the
        circle."""
        return 1.5 * self.half_width

    def arrival_distance(self, T_camera, target_xy):
        """XY distance from `target_xy` to the nearer of the two arrival circle
        centres, the camera and the control centre, for a camera pose."""
        camera = T_camera[:3, 3]
        control = camera - T_camera[:3, :3] @ self.cam_offset_3d
        target = np.asarray(target_xy, dtype=float)[:2]
        return min(float(np.linalg.norm(camera[:2] - target)),
                   float(np.linalg.norm(control[:2] - target)))


#: The quadrupeds' braking. A b2 executes a stop commanded as a step (cmd_vel_control's
#: reverse) at 2.0-2.4 m/s^2 and stays on its feet (rig 018 bags, 2026-10-27); this sits
#: well under that. go2 has not been measured: same value until it is (pilot's
#: tools/react/brake.py reads it off a bag).
QUADRUPED_DECEL = 1.5

GO2_CONFIG = RobotConfig(
    name='go2',
    front_len=0.25, rear_len=0.35, half_width=0.15,
    camera_fwd=0.30, camera_left=0.0,
    safety_radius=0.1,
    # Measured on looper 2026-09-29, in place: 0.19 rad/s does not yaw at all, 0.20 does.
    min_angular_vel=0.2,
    # Measured on 65 2026-10-16, in place, free gait: 1.0 rad/s drives 0.87 and 3.0
    # drives 2.87, so the chassis is not what bounds it. 2.0 swung the body into the
    # wall turning in place in tight spots; 1.0 is the operator's call. go2w and b2
    # take the same number unmeasured.
    max_angular_vel=1.0,
    max_linear_decel=QUADRUPED_DECEL,
)

# The wheeled base was not measured, so it keeps the default.
GO2W_CONFIG = replace(GO2_CONFIG, name='go2w', min_angular_vel=RobotConfig.min_angular_vel)

B2_CONFIG = RobotConfig(
    name='b2',
    # The body as it is, 1.1 x 0.45 m standing, so the nose and the corners -- what a
    # turn in place swings -- are where they really are. The hard margin round it is
    # the obstacle dilation below, not safety_radius: safety_radius also sets the
    # footprint lattice's pitch (x sqrt(2)), and a coarse lattice lets a thin obstacle
    # sit between two samples unseen.
    front_len=0.55, rear_len=0.55, half_width=0.225,
    camera_fwd=0.44, camera_left=0.0,
    safety_radius=0.05,
    max_linear_decel=QUADRUPED_DECEL,
    # The operator's call, 2026-10-13, as go2's: a 15-degree turn row reaches the chassis
    # as 0.1-0.26 rad/s, and b2 yawed 0.06 rad/s on those (122, round r11, 90s stuck).
    min_angular_vel=0.2,
    # As go2's, unmeasured on b2: the operator's call, 2026-10-16.
    max_angular_vel=1.0,
    # min_linear_vel stays the 0.1 default. 0.2 was run on 122 on 2026-09-04 and the
    # robot could barely move: cmd_vel_control DROPS a target below this rather than
    # raising it, so [0.1, 0.2) went from creeping to standing still -- every /cmd_vel
    # sample that drive was 0.000 or exactly 0.200. Raising it needs the planner's own
    # speed floor raised with it.
    # Taller than the default band covers: the operator's call, 2026-09-03. This is
    # the same band upstream ships for b2, adopted now that someone has judged it
    # rather than as a side effect of a merge.
    # dilation_cells: obstacles grown by 0.15 m, the margin kept clear of the body.
    obstacle=ObstacleConfig(robot_z_bottom=-0.6, robot_z_top=0.6, dilation_cells=3),
    # Two circles stand 0.13 m proud of the body's sides, wider than the 0.15 m the
    # obstacles are grown by: passing someone in a corridor did not fit (ir-sim popup1m).
    body_circles=4,
    # 3.5 m ahead of the camera and 2.0 m behind: turning about, the 1.1 m body needs
    # what is behind it on the grid, and 1.5 m behind was too little to start the turn.
    local_grid_m=5.5,
    local_grid_ahead_m=0.75,
    # The operator's call, 2026-11-12. On the dilated grid SCAN needed a 0.93 m passage, and
    # it stood and paced at a 0.63 m one on the rig; 0.08 m at the sides is 0.61 m.
    scan_side_clearance=0.08,
)

B2W_CONFIG = replace(B2_CONFIG, name='b2w', obstacle=ObstacleConfig(dilation_cells=3))

G1_CONFIG = RobotConfig(
    name='g1',
    front_len=0.15, rear_len=0.15, half_width=0.25,
    camera_fwd=0.10, camera_left=0.0,
    safety_radius=0.15,
    min_linear_vel=0.2, min_angular_vel=0.3,
)

#: This rig's measured camera offset, over the robot type's. `forward_m` / `left_m`
#: in metres, in the body frame above; any other key is the writer's own record.
CAMERA_OFFSET_PATH = '/tinynav/tinynav_db/calib/camera_offset.json'


def with_measured_camera(config, path=CAMERA_OFFSET_PATH):
    """`config` with the camera offset from `path`, or `config` itself when there is
    no file or it cannot be read. An unreadable one is said on stderr, because every
    process that plans imports this and none of them should fail to start over it."""
    try:
        with open(path) as f:
            text = f.read()
    except FileNotFoundError:
        return config
    try:
        doc = json.loads(text)
        return replace(config, camera_fwd=float(doc['forward_m']),
                       camera_left=float(doc['left_m']))
    except (KeyError, TypeError, ValueError) as e:
        print(f"robot_specs: ignoring {path}, not a camera offset ({e!r})", file=sys.stderr)
        return config


ROBOT_TYPE = os.environ.get("ROBOT_TYPE", "go2").strip().lower()
try:
    _TYPE_CONFIG = globals()[f"{ROBOT_TYPE.upper()}_CONFIG"]
except KeyError:
    raise ValueError(f"Unsupported ROBOT_TYPE: {ROBOT_TYPE!r}") from None


GAITS = ('classic', 'free')
#: The gait unitree_control walks in between pilot's switches (docker-compose.d/drivers.yml).
CHASSIS_GAIT = os.environ.get("CHASSIS_GAIT", "classic").strip().lower()
if CHASSIS_GAIT not in GAITS:
    raise ValueError(f"Unsupported CHASSIS_GAIT: {CHASSIS_GAIT!r}, expected one of {GAITS}")

#: In the free gait, the slowest walk and turn in place that take a step at all: the
#: thresholds as measured, no margin (pilot's docs/gotchas.md).
FREE_GAIT_FLOORS = {'go2': {'min_linear_vel': 0.25, 'min_spin_vel': 0.45}}


def robot_config(path=CAMERA_OFFSET_PATH, gait=CHASSIS_GAIT):
    """This ROBOT_TYPE's config in `gait`, with the rig's measurement read from disk now."""
    config = _TYPE_CONFIG
    if gait == 'free' and config.name in FREE_GAIT_FLOORS:
        config = replace(config, **FREE_GAIT_FLOORS[config.name])
    return with_measured_camera(config, path)


#: Read once, at import: a process picks up a new measurement at its next launch.
ROBOT_CONFIG = robot_config()
