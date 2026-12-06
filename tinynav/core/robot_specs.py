import json
import math
import os
import sys
import numpy as np
from dataclasses import dataclass, field, replace


@dataclass
class ObstacleConfig:
    """Height band + occupancy filters used by planning_node.build_obstacle_map.

    z-band is relative to camera height (T[2, 3]). Taller robots need a wider
    band so hanging obstacles and low walls still count as collisions.

    The values here are this fork's, measured on its rigs; min_wall_span_m is the
    exception -- upstream's 0.2, restored 2026-11-24 after the fork's 0.05 (one voxel)
    let the lidar raycast's z smear read sloped ground as walls. The rest arrived as
    one global config inside planning_node -- `95ec80a` tuned the occupancy threshold
    -- and moved here when upstream made the config per-robot.
    The move is upstream's structure with the fork's numbers. Since 2026-11-12 each
    model's bottom sits FLOOR_CLEARANCE_M above the floor at its standing camera height
    (the configs below say where each height comes from) -- a bottom set for go2's
    camera left taller bodies blind to anything under ~0.1 m -- and the top is the
    robot's highest point plus 0.05 m, so what it would pass under is not an obstacle.
    """
    robot_z_bottom: float = -0.45
    #: Every quadruped carries the same navcore box (130 x 130 x 55 mm) with the Looper
    #: in it, the lens 22.5 mm under the box's top in all three [CAD]; the highest
    #: point is 0.022-0.028 m over the lens (go2 0.028, as2 0.0225, b2 0.028 without
    #: the PRT0006 part one rig carries on top). 0.08 is that plus 0.05, for every
    #: quadruped (the operator's call, 2026-11-12; until then 0.2, and on b2 0.6, then
    #: 0.2 from 2026-11-13).
    robot_z_top: float = 0.08
    occ_threshold: float = 0.05
    #: The wall/bump span gate, near-ground cells only (floating cells keep the
    #: single-voxel floor below). Upstream's 0.2: a lidar surface smears across
    #: 2-3 voxels in z, and at 0.05 -- one voxel -- sloped ground read as walls.
    min_wall_span_m: float = 0.2
    #: Only cells whose lowest occupied voxel sits within this of robot_z_bottom are
    #: span-filtered: walls span, stair risers and ground bumps do not. Cells starting
    #: above the band are floating obstacles and keep a single-voxel noise floor.
    ground_band_m: float = 0.3
    dilation_cells: int = 0
    #: What tops out lower than this above the floor is floor (m): a step or a bump the
    #: robot walks over, not an obstacle. A cell's highest occupied voxel is measured
    #: from the floor (FLOOR_CLEARANCE_M under robot_z_bottom). 0 is off: the band and
    #: the span filter alone decide. A climb region keeps its own step rule.
    step_height_m: float = 0.0



def circles_over(front_len, rear_len, half_w, n):
    """(offsets (n, 2) [forward, left] in the body frame, radius) of `n` equal circles whose
    union covers the rectangle front_len / rear_len / half_w about the control centre: laid
    along its longer side, each covers an equal slice of it, the radius reaching that slice's
    corners, half the shorter side away from the circles' axis."""
    length, width = front_len + rear_len, 2.0 * half_w
    along = np.arange(n) + 0.5
    if length >= width:
        seg = length / n
        off = np.stack([-rear_len + seg * along, np.zeros(n)], axis=1)
        return off, float(np.hypot(seg / 2.0, half_w))
    seg = width / n
    off = np.stack([np.full(n, (front_len - rear_len) / 2.0), -half_w + seg * along], axis=1)
    return off, float(np.hypot(seg / 2.0, length / 2.0))

@dataclass
class RobotConfig:
    """Robot geometry + velocity limits. Body frame: +x forward, +y left, origin at
    the robot's ROOT FRAME ORIGIN -- the URDF's base_link (pelvis on g1), which sits
    midway between the hip joints and is what planning drives and the chassis turns
    about. Every geometry field is measured from it (sources per model below): the
    footprint is the STANDING outline, legs, wheels and the navcore/Looper mount
    included; the camera is the Looper's left lens, whose pose /slam/odometry_visual is.
    A rig's spin calibration (CAMERA_OFFSET_PATH) replaces the camera numbers with
    ones measured from its yaw centre.

    Shared between planning_node (trajectory sampling/collision footprint) and
    cmd_vel_control (final cmd_vel clamping) so both nodes read the same numbers
    for a given ROBOT_TYPE instead of keeping separate copies.
    """
    name: str
    #: Standing footprint bounds from the root frame origin; front != rear is normal.
    front_len: float
    rear_len: float
    half_width: float
    #: Where the camera (the Looper's left lens) sits in the body frame: metres ahead
    #: of and to the left of the root frame origin. There is deliberately no vertical
    #: term: a spin about the vertical axis cannot observe one, and the z-band that
    #: would use it is defined relative to camera height (ObstacleConfig).
    camera_fwd: float
    camera_left: float
    #: A margin (m) no check reads: the planner logs it and pilot's device router reports it.
    #: The planner's clearances are its own (planning_node's SCAN_MARGIN_M, _circle_margin()).
    safety_radius: float = 0.1
    #: The spacing of the footprint samples collision is checked at: every point of the
    #: footprint lies within this of one. 0 is safety_radius's; a wider margin sets it
    #: smaller, so an obstacle inside the body cannot sit between samples.
    lattice_radius: float = 0.0
    #: What collision checking multiplies front_len, rear_len and half_width by, one
    #: factor each (front, rear, width -- FOOTPRINT_SCALE_DIRECTIONS; collision_footprint),
    #: so a rig can be let through a passage its outline says it does not fit, on the
    #: side where it is tight. The fields themselves stay the body: the arrival radii
    #: are measured in it, and a smaller check must not move where a POI counts as
    #: reached. safety_radius is not scaled.
    #: Set per rig (with_measured_camera), within FOOTPRINT_SCALE_RANGE.
    footprint_scale: tuple = (1.0, 1.0, 1.0)
    # Bounds used to clamp the final published cmd_vel. Placeholder values, same for every robot until
    # real per-platform min/max linear & angular speeds are measured.
    min_linear_vel: float = 0.1
    max_linear_vel: float = 1.0
    min_angular_vel: float = 0.1
    max_angular_vel: float = 0.75
    #: The open-space forward speed with no capture-speed prior (m/s), at most
    #: max_linear_vel: what pilot's nav_node.driver caps a prior-less leg at
    #: (`robot.open_speed`). SCAN plans at traj_max_vel with no prior, which a model that
    #: raises this raises with it.
    open_linear_vel: float = 0.6
    #: How fast cmd_vel_control lets the commanded linear speed grow (m/s^2), and so
    #: what planning's controller model (controller_drive) ramps at. Per model: a
    #: humanoid pitches over on a ramp a quadruped takes in its stride. Slowing down is
    #: max_linear_decel.
    max_linear_acc: float = 0.6
    #: The slowest turn in place, where the gait needs more than min_angular_vel to
    #: take a step at all (`FREE_GAIT_FLOORS`); 0 is no floor beyond it.
    min_spin_vel: float = 0.0
    #: How fast cmd_vel_control may slow the robot down (m/s^2), apart from
    #: max_linear_acc: at 0.6 a stop from 0.6 m/s takes a full second of travel toward
    #: whatever the planner stopped for. The default keeps that for a robot nobody has
    #: measured braking on.
    max_linear_decel: float = 0.6
    #: The local trajectory's limits (SCAN's, and the controller tracking it):
    #: its speed and acceleration (m/s, m/s^2), and the sideways speed (m/s) the controller
    #: may command to hold it. Measured on no robot yet: the operator's call, 2026-11-11.
    #: A map's speed cap replaces the speed (planning_node.scan_speed).
    traj_max_vel: float = 0.6
    traj_max_acc: float = 0.6
    max_lateral_vel: float = 0.3
    #: How SCAN starts a trajectory from rest (planning_node._scan_start_state): along
    #: the body's heading. Planned from rest with no start direction, a B-spline to a
    #: local target its route bends away from swings out the other way first, and the
    #: controller turns the body to that swing before following the curve back (8038,
    #: 2026-11-27: 31 and 58 deg off the nose setting off). Refused along the heading (a
    #: wall in front), it is planned from rest as before. The rig's file may switch it.
    scan_start_along_heading: bool = True
    #: The speed (m/s) such a start sets off at: where commands under the gait's stepping
    #: floor take no step, that floor, so the trajectory does not spend its first second
    #: asking for speeds the body stands through; 0 ramps up from rest. The rig's file
    #: may set it.
    scan_start_speed: float = 0.0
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
    #: How fast pilot turns in place to a heading (rad/s): its lookat_turn -- an
    #: arrival's face, the turn server, the dock's alignment. 0.35 is what it ran for
    #: every model; lookat_turn's lead and pulse are tuned to it.
    face_turn_vel: float = 0.35
    #: How far before the heading that turn stops commanding (deg): the gait's carry
    #: once zero is commanded. 13 is a go2's (it carries 10-21 deg), what lookat_turn
    #: ran for every model.
    face_turn_lead_deg: float = 13.0
    #: Whether a residual under that lead is turned with a short burst (0.15 s): a
    #: quadruped's gait answers one with a few degrees, a humanoid's does not.
    face_turn_pulses: bool = True
    #: How far past the heading that turn aims (deg), away from the side it starts on.
    #: A base that stops short of its target -- a quadruped's last pulse lands a median
    #: 4.2 deg short (pilot 67be911e) -- ends around the heading this way; one that turns
    #: its residual steadily lands on whatever it aims at, so it aims at the heading.
    face_turn_overshoot_deg: float = 5.0
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)

    @property
    def cam_offset_3d(self):
        """The offset from the root frame origin to the camera, in the CAMERA's frame
        (x right, y down, z forward -- the convention every caller multiplies it by:
        `T_world_camera[:3, :3] @ cam_offset_3d`). Left is the camera's -x, so
        `camera_left` goes in negated, as pilot/geometry.camera_from_robot has it.
        (Until 2026-11-12 it went in un-negated; every model's camera_left was 0 then,
        so nothing read it the wrong way round.)"""
        return np.array([-self.camera_left, 0.0, self.camera_fwd], dtype=np.float32)

    def footprint_from_control(self):
        """Returns (front_len, rear_len, half_w) relative to control center: the body,
        whatever footprint_scale is. Collision checks read collision_footprint."""
        return self.front_len, self.rear_len, self.half_width

    def collision_footprint(self):
        """(front_len, rear_len, half_w) relative to control center that collision is
        checked over: the body's, each times its own footprint_scale factor. Everything
        that decides whether the robot fits reads this, and so does the outline drawn
        for the operator, so what is shown is what is checked."""
        front, rear, width = self.footprint_scale
        return self.front_len * front, self.rear_len * rear, self.half_width * width

    def circles(self):
        """circles_over the collision footprint, (offsets (n, 2) [forward, left], radius):
        footprint_scale shrinks them as it does the grid check."""
        return circles_over(*self.collision_footprint(), self.body_circles)

    @property
    def arrival_radius(self):
        """Radius of the two arrival circles (arrival_distance): two half-widths."""
        return 2.0 * self.half_width

    @property
    def sample_radius(self):
        """footprint_lattice's radius: lattice_radius, or safety_radius when unset."""
        return self.lattice_radius or self.safety_radius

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


# Where the numbers below come from (checked 2026-11-12; all distances from the root
# frame origin, standing):
#   [CAD]  the Looper mount assemblies, STEP files from the mechanical team: go2.stp,
#          b2_asm_xianggang_asm.stp, AS2.stp (a wheeled variant mounts like its legged
#          one). Read with OpenCascade; the root origin located as the centre of the
#          four hip/thigh motors, whose spacing matches the URDF's hip spacing (go2
#          0.386 m vs 0.387, b2 0.656 vs 0.657, as2 0.424 vs 0.424); the camera is the
#          insight9 module's left lens window (100 mm baseline).
#   [G1-URDF] nomad_description/nomad_29dof.urdf (insight7_joint on torso_link) and
#          nomad_g1b_full.glb, which agree.
#   [ROS]  github.com/unitreerobotics/unitree_ros @725b59b robots/<model>_description,
#          forward kinematics in the standing pose.
#   [SPEC] unitree.com/<model> product pages: standing L x W x H.
#   [DOC]  Unitree's developer docs, https://doc-cdn.unitree.com/<s>/<p>/en/<s>_<p>_en:
#          the StandUp body height -- go2 6_814 (0.33 m), go2-w 15_283 (0.44 m),
#          b2 9_136 (0.55 m).
#   [SDK2] github.com/unitreerobotics/unitree_sdk2 @aaf69cb.
#   [RLG]  github.com/unitreerobotics/unitree_rl_gym @276801e.
# A band bottom is the camera's standing height above the floor less
# FLOOR_CLEARANCE_M, negated: the origin's standing height plus the camera's height
# above the origin [CAD].

#: The quadrupeds' braking. A b2 executes a stop commanded as a step (cmd_vel_control's
#: reverse) at 2.0-2.4 m/s^2 and stays on its feet (rig 018 bags, 2026-10-27); this sits
#: well under that. go2 has not been measured: same value until it is (pilot's
#: tools/react/brake.py reads it off a bag).
QUADRUPED_DECEL = 1.5

GO2_CONFIG = RobotConfig(
    name='go2',
    # [CAD] 0.342 / 0.325 / 0.169; [ROS] 0.33-0.34 / 0.36 (rear knees) / 0.16;
    # [SPEC] 700 x 310 x 400 mm.
    front_len=0.34, rear_len=0.36, half_width=0.17,
    # [CAD] left lens 0.304 ahead, 0.050 left, 0.127 above the origin.
    camera_fwd=0.304, camera_left=0.050,
    safety_radius=0.1,
    # Measured on looper 2026-09-29, in place: 0.19 rad/s does not yaw at all, 0.20 does.
    min_angular_vel=0.2,
    # Measured on 65 2026-10-16, in place, free gait: 1.0 rad/s drives 0.87 and 3.0
    # drives 2.87, so the chassis is not what bounds it. 2.0 swung the body into the
    # wall turning in place in tight spots; 1.0 is the operator's call. go2w and b2
    # take the same number unmeasured.
    max_angular_vel=1.0,
    max_linear_decel=QUADRUPED_DECEL,
    # The band keeps the default -0.45: measured on 65, whose camera is 0.515 m up
    # (FLOOR_CLEARANCE_M). [DOC] 0.33 + [CAD] 0.127 would put it at 0.457 m (-0.39);
    # the rig's measurement wins over the documented StandUp height.
)

GO2W_CONFIG = replace(
    GO2_CONFIG, name='go2w',
    # [SPEC] 700 x 430 x 500 mm: the wheels stand out to 0.215 a side;
    # [ROS] go2w ~0.35 / 0.35-0.38.
    front_len=0.35, rear_len=0.37, half_width=0.215,
    # The camera mounts as on go2 [CAD].
    # The wheeled base's turn rates were not measured, so it keeps the default.
    min_angular_vel=RobotConfig.min_angular_vel,
    # [DOC 15_283] StandUp 0.44 m + [CAD] 0.127 = 0.567 m camera height -> -0.50.
    # go2's -0.45 left the bottom ~0.12 m above the floor on this base.
    obstacle=ObstacleConfig(robot_z_bottom=-0.50),
)

AS2_CONFIG = RobotConfig(
    name='as2',
    # [CAD] 0.354 / 0.359 / 0.228 (standing envelope with the mount);
    # [ROS] 0.335 / 0.39 / 0.19; [SPEC] 720 x 378 x 457 mm. The half-width is between
    # [CAD]'s envelope and [SPEC]'s width.
    front_len=0.36, rear_len=0.39, half_width=0.20,
    # [CAD] left lens 0.316 ahead, 0.050 left, 0.178 above the origin.
    camera_fwd=0.316, camera_left=0.050,
    safety_radius=0.2,
    # Origin ~0.32 m up ([CAD] envelope bottom 0.321; [SPEC] 0.457 less [ROS]'s shell
    # top 0.135) + [CAD] 0.178 = 0.50 m camera height -> -0.43. No documented height.
    obstacle=ObstacleConfig(robot_z_bottom=-0.43),
)

AS2W_CONFIG = replace(
    AS2_CONFIG, name='as2w',
    # [SPEC] 721 x 493 x 521 mm; [ROS] as2w ~0.337 / 0.37-0.39.
    front_len=0.34, rear_len=0.39, half_width=0.25,
    # The camera mounts as on as2 [CAD].
    # Origin ~0.39 m up ([SPEC] 0.521 less [ROS]'s shell top 0.135) + [CAD] 0.178 =
    # 0.57 m camera height -> -0.50. No documented height.
    obstacle=ObstacleConfig(robot_z_bottom=-0.50),
    # As go2's, unmeasured on this base: at the defaults the planner asked
    # 0.1-0.2 rad/s turns the chassis did not execute (031, 2026-11-24).
    min_angular_vel=0.2,
    max_angular_vel=1.0,
)

B2_CONFIG = RobotConfig(
    name='b2',
    # [CAD] 0.432 / 0.644 / 0.250 (the rear calves reach back of the body); [ROS]
    # 0.43 / 0.59 / 0.224; [SPEC] 1098 x 450 x 645 mm. The CAD's Piper arm (one rig's
    # payload) is not included.
    front_len=0.44, rear_len=0.65, half_width=0.25,
    # [CAD] left lens ~0.40 ahead, 0.050 left, 0.158 above the origin. That model draws
    # the camera without its lens windows: the glass centre, the left lens assumed at
    # the insight9's 0.05; +-0.01.
    camera_fwd=0.40, camera_left=0.050,
    # The operator's call, 2026-11-30: 0.05 let it run along walls; at 0.2 a forward row
    # through a narrow passage cost more than spinning in place. The samples stay as
    # dense as at 0.05.
    safety_radius=0.1, lattice_radius=0.05,
    max_linear_decel=QUADRUPED_DECEL,
    # The operator's call, 2026-10-13, as go2's: a 15-degree turn row reaches the chassis
    # as 0.1-0.26 rad/s, and b2 yawed 0.06 rad/s on those (122, round r11, 90s stuck).
    min_angular_vel=0.2,
    # The operator's call, 2026-11-23: at 1.0 a planned turn in place flew VIO off by
    # metres while the pose stream stayed under the VIO guard's speed limit.
    max_angular_vel=0.5,
    # min_linear_vel stays the 0.1 default. 0.2 was run on 122 on 2026-09-04 and the
    # robot could barely move: cmd_vel_control DROPS a target below this rather than
    # raising it, so [0.1, 0.2) went from creeping to standing still -- every /cmd_vel
    # sample that drive was 0.000 or exactly 0.200. Raising it needs the planner's own
    # speed floor raised with it.
    # [DOC 9_136] StandUp 0.55 m + [CAD] 0.158 = 0.708 m camera height -> -0.64; the
    # -0.6 it had left it ~0.11 m above the floor. The top is every quadruped's
    # (ObstacleConfig, 0.08): the operator's 0.6 (2026-09-03) took the charging
    # station's roof for an obstacle on 122 and became 0.2 on 2026-11-13; the body's
    # highest point plus 0.05 is lower still.
    obstacle=ObstacleConfig(robot_z_bottom=-0.64),
    # Two circles would stand ~0.12 m proud of the body's sides, and passing someone in a
    # corridor did not fit (ir-sim popup1m); four stand ~0.04 m proud.
    body_circles=4,
    # 3.5 m ahead of the camera and 2.0 m behind: turning about, the 1.1 m body needs
    # what is behind it on the grid, and 1.5 m behind was too little to start the turn.
    local_grid_m=5.5,
    local_grid_ahead_m=0.75,
    # The operator's call, 2026-11-12. On the dilated grid SCAN needed a 0.93 m passage, and
    # it stood and paced at a 0.63 m one on the rig; 0.08 m at the sides is 0.61 m.
    scan_side_clearance=0.08,
)

B2W_CONFIG = replace(
    B2_CONFIG, name='b2w',
    # [SPEC] 1098 x 550 x 758 mm: the wheels stand out to 0.275 a side.
    front_len=0.44, rear_len=0.67, half_width=0.275,
    # The camera mounts as on b2 [CAD].
    # Its standing height is not documented. [ROS] b2w in [SDK2]
    # example/b2w/b2w_stand_example.cpp's stand pose (0, 0.67, -1.3) puts the wheel
    # centre 0.557 m below the origin; + [SPEC]'s 225 mm wheel's radius = 0.670 m, and
    # + [CAD] 0.158 = 0.828 m camera height -> -0.76. The same pose gives b2 0.589 m
    # against its documented 0.55, so the real stand may be a few cm lower -- which
    # only puts the bottom under the floor, where the span filter drops the floor.
    obstacle=ObstacleConfig(robot_z_bottom=-0.76),
)

G1_CONFIG = RobotConfig(
    name='g1',
    # Arms down: [SPEC] 1320 x 450 x 200 mm (0.225 a side at the shoulders); feet at
    # [ROS] x -0.055..+0.125, +-0.154. Arms reaching forward ([G1-URDF]'s glb pose)
    # reach 0.37 ahead, which this does not cover.
    front_len=0.15, rear_len=0.15, half_width=0.25,
    # [G1-URDF] insight7_link, chained to the pelvis at zero waist: 0.064 ahead, 0.035
    # left (the module is 88 mm wide and centred: the left lens), 0.460 up, pitched
    # 10 deg down.
    camera_fwd=0.064, camera_left=0.035,
    safety_radius=0.15,
    # b2's: 3.5 m ahead of the camera and 2.0 m behind. The default 5 m centred on the
    # camera saw 2.3 m ahead, and a person walking at it reached the grid 1.7 m off at
    # 0.7 m/s (yishang-G1, 2026-11-30 17:55:15).
    local_grid_m=5.5,
    local_grid_ahead_m=0.75,
    min_linear_vel=0.2, min_angular_vel=0.3,
    # Half the default ramp speeding up, against falls (8038 has run 0.3 since
    # 2026-10-21); SCAN plans at the same acceleration, so it plans no ramp the
    # controller cannot follow. Braking keeps the default 0.6 (max_linear_decel).
    max_linear_acc=0.3, traj_max_acc=0.3,
    # Faster than the default 0.6 m/s and 0.75 rad/s (8038, 2026-11-24): SCAN plans at
    # the open speed.
    open_linear_vel=0.8, traj_max_vel=0.8, max_angular_vel=1.0,
    # Turns to a heading at 0.6 rad/s, not the default 0.35 (8038, 2026-11-24): a face
    # of 120-180 deg took 9-12 s.
    face_turn_vel=0.6,
    # It carries 4.5-9.5 deg once stopped, so a 13 deg lead left it ~6 deg short and
    # asked a second turn; and a 0.15 s burst turned it 0.0-0.7 deg, shaking on the
    # spot (8038, 2026-11-25). Leads by 7, no bursts.
    face_turn_lead_deg=7.0, face_turn_pulses=False,
    # Turning its residual steadily, it lands on its aim to within 1 deg, so a 5 deg aim
    # past the heading left it 5 deg past -- the drive that followed turned it back
    # (8038, 2026-11-27 09:33). Aims at the heading.
    face_turn_overshoot_deg=0.0,
    # Setting off from rest at its stepping floor (min_linear_vel), then up at
    # traj_max_acc: ramped from zero it was asked under 0.2 m/s for ~0.7 s and stood
    # through it, a 3 s pause after every turn before a leg (8038, 2026-11-27).
    scan_start_speed=0.2,
    # Pelvis 0.78 m up ([RLG] g1_config.py base_height_target; [ROS] FK 0.784 at the
    # default stance) + 0.460 = 1.24 m camera height -> -1.18. The default -0.45 left
    # g1 blind below ~0.79 m. The top: the head's top is 0.092 m over the lens
    # ([G1-URDF] glb, 1.344 m vs 1.252 m) + 0.05 -> 0.14.
    # step_height_m: what tops out under 0.20 m over the floor is floor a g1 steps over
    # (8038, 2026-11-24): the band's bottom alone left anything over ~0.12 m blocking.
    obstacle=ObstacleConfig(robot_z_bottom=-1.18, robot_z_top=0.14, step_height_m=0.20),
)

#: This rig's measured camera offset, over the robot type's. `forward_m` / `left_m`
#: in metres, in the body frame above; `up_m` the camera's height above the floor when
#: `floor_at` says it was measured from the floor; `z_bottom_m` / `z_top_m` the obstacle
#: band outright, for a rig whose camera is not the type's nominal height (they win over
#: the `floor_at` derivation); the footprint (FOOTPRINT_FIELDS); `footprint_scale`,
#: what collision checking shrinks that footprint by -- one number for all three
#: directions, or `{"front", "rear", "width"}`, a direction left out being 1.0
#: (RobotConfig.footprint_scale). The pilot plugin `footprint` writes the footprint
#: and the scale (pilot-nav.json's `robot.footprint`); any other key is the writer's
#: own record.
CAMERA_OFFSET_PATH = '/tinynav/tinynav_db/calib/camera_offset.json'
#: How far above the floor the obstacle band starts once the camera's height is
#: measured: what go2's -0.45 left on 65, whose camera is 0.515 m up (2026-11-04).
FLOOR_CLEARANCE_M = 0.065


#: The footprint fields a rig's file may set: all three, or none for the type's.
FOOTPRINT_FIELDS = ('front_len', 'rear_len', 'half_width')
#: The directions footprint_scale has a factor for, in its order: front_len's,
#: rear_len's and half_width's (both sides together).
FOOTPRINT_SCALE_DIRECTIONS = ('front', 'rear', 'width')
#: Where a map's factor arrives, one topic per direction (the pilot plugin `footprint`
#: publishes the loaded map's, gated by pilot-nav.json's `planner.footprint_scale`
#: capability; NaN is "this map sets none"), and where planning says the factor it
#: uses: the map's while fresh, else the rig's.
FOOTPRINT_SCALE_TOPIC = '/planning/footprint_scale/{}'
FOOTPRINT_SCALE_IN_USE_TOPIC = '/planning/footprint_scale_in_use/{}'
#: Latched: the body and the rig's footprint_scale planning read at start (rig_footprint).
FOOTPRINT_TOPIC = '/planning/footprint'
#: The factor a rig or a map may set in each direction: a scale is for a passage a
#: little narrower than the outline. A bigger body is FOOTPRINT_FIELDS' job.
FOOTPRINT_SCALE_RANGE = (0.5, 1.0)


def footprint_scale_in_range(value, source):
    """`value` as one footprint_scale factor, clamped to FOOTPRINT_SCALE_RANGE and said
    on stderr when it had to be (the planner logs the scale it ends up with). Not a
    finite number is a ValueError: no scale stands in for a typo."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"footprint_scale {value!r} from {source} is not a number")
    lo, hi = FOOTPRINT_SCALE_RANGE
    held = min(max(number, lo), hi)
    if held != number:
        print(f"robot_specs: footprint_scale {number} from {source} is outside "
              f"[{lo}, {hi}], using {held}", file=sys.stderr)
    return held


def footprint_scale_valid(value):
    """Whether a footprint_scale message is a factor: finite and inside
    FOOTPRINT_SCALE_RANGE. NaN is the sender's "this map sets none"; a value out of
    range is not clamped -- it is not a factor a map may ask for."""
    lo, hi = FOOTPRINT_SCALE_RANGE
    return value is not None and math.isfinite(value) and lo <= value <= hi


def rig_footprint(config):
    """`config`'s body (FOOTPRINT_FIELDS, metres) and footprint_scale, as FOOTPRINT_TOPIC
    carries them."""
    return {**{k: float(getattr(config, k)) for k in FOOTPRINT_FIELDS},
            'footprint_scale': [float(f) for f in config.footprint_scale]}


def footprint_scale_label(scale):
    """(front, rear, width) as the logs say it: "1/1/0.8"."""
    return '/'.join(f'{factor:g}' for factor in scale)


def footprint_scale_of(value, source):
    """A footprint_scale as written, as (front, rear, width), each factor in range
    (footprint_scale_in_range): one number is all three; a mapping names directions
    (FOOTPRINT_SCALE_DIRECTIONS), one left out being 1.0, and a name that is not a
    direction is a ValueError, as a typo should be."""
    if isinstance(value, dict):
        unknown = set(value) - set(FOOTPRINT_SCALE_DIRECTIONS)
        if unknown:
            raise ValueError(f"footprint_scale from {source} has no direction "
                             f"{sorted(unknown)}, only {FOOTPRINT_SCALE_DIRECTIONS}")
        return tuple(footprint_scale_in_range(value.get(d, 1.0), f"{source} {d}")
                     for d in FOOTPRINT_SCALE_DIRECTIONS)
    factor = footprint_scale_in_range(value, source)
    return (factor,) * len(FOOTPRINT_SCALE_DIRECTIONS)


def with_measured_camera(config, path=CAMERA_OFFSET_PATH):
    """`config` with what the rig's file at `path` sets, each part optional: the camera
    offset (`forward_m` / `left_m`, the looper plugin's), the obstacle band's bottom
    FLOOR_CLEARANCE_M above the floor when its height was measured (`floor_at` /
    `up_m`), the obstacle band outright (`z_bottom_m` / `z_top_m`, when the rig's
    camera is not the type's nominal height; they win over the `floor_at`
    derivation), the footprint (all of FOOTPRINT_FIELDS, written by hand) and the
    `footprint_scale` collision checking applies to it, SCAN's start from rest
    (`scan_start_along_heading`, `scan_start_speed`); the type's value for anything
    it does not set. `config` itself when there is no file or it cannot be read. An
    unreadable one is said on stderr, because every process that plans imports this
    and none of them should fail to start over it."""
    try:
        with open(path) as f:
            text = f.read()
    except FileNotFoundError:
        return config
    try:
        doc = json.loads(text)
        out = config
        if 'forward_m' in doc or 'left_m' in doc:
            out = replace(out, camera_fwd=float(doc['forward_m']),
                          camera_left=float(doc['left_m']))
        if any(k in doc for k in FOOTPRINT_FIELDS):
            out = replace(out, **{k: float(doc[k]) for k in FOOTPRINT_FIELDS})
        if 'footprint_scale' in doc:
            out = replace(out, footprint_scale=footprint_scale_of(
                doc['footprint_scale'], path))
        if 'scan_start_along_heading' in doc:
            on = doc['scan_start_along_heading']
            if not isinstance(on, bool):
                raise ValueError(f'scan_start_along_heading is not true or false: {on!r}')
            out = replace(out, scan_start_along_heading=on)
        if 'scan_start_speed' in doc:
            speed = float(doc['scan_start_speed'])
            if not 0.0 <= speed <= out.traj_max_vel:
                raise ValueError(f'scan_start_speed {speed!r} is not within 0..{out.traj_max_vel}')
            out = replace(out, scan_start_speed=speed)
        if 'z_bottom_m' in doc or 'z_top_m' in doc:
            out = replace(out, obstacle=replace(
                out.obstacle,
                robot_z_bottom=float(doc.get('z_bottom_m', out.obstacle.robot_z_bottom)),
                robot_z_top=float(doc.get('z_top_m', out.obstacle.robot_z_top))))
        elif 'floor_at' in doc:
            out = replace(out, obstacle=replace(
                out.obstacle, robot_z_bottom=-(float(doc['up_m']) - FLOOR_CLEARANCE_M)))
        return out
    except (KeyError, TypeError, ValueError) as e:
        print(f"robot_specs: ignoring {path}, not a camera offset ({e!r})", file=sys.stderr)
        return config


#: Every type this module carries; pilot's /device/robot-type route validates
#: against this list, so one place owns the set.
KNOWN_TYPES = ('go2', 'go2w', 'as2', 'as2w', 'b2', 'b2w', 'g1')

#: The operator's choice is file over env, like every other pilot setting.
SETTINGS_PATH = os.environ.get('PILOT_SETTINGS_PATH', '/looper/config/pilot_settings.json')


def _chosen_robot_type() -> str:
    env = os.environ.get("ROBOT_TYPE", "go2").strip().lower()
    try:
        with open(SETTINGS_PATH) as f:
            chosen = json.load(f).get("robot_type")
    except (OSError, ValueError):
        return env
    return chosen.strip().lower() if isinstance(chosen, str) and chosen.strip() else env


ROBOT_TYPE = _chosen_robot_type()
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
    """This ROBOT_TYPE's config in `gait`, with the rig's file read from disk now."""
    config = _TYPE_CONFIG
    if gait == 'free' and config.name in FREE_GAIT_FLOORS:
        config = replace(config, **FREE_GAIT_FLOORS[config.name])
    return with_measured_camera(config, path)


#: Read once, at import: a process picks up a new measurement at its next launch.
ROBOT_CONFIG = robot_config()
