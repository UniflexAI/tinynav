import os
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from tinynav.core.trajectory_timing import ReverseDeadband


@dataclass
class ObstacleConfig:
    """Height band + occupancy filters used by planning_node.build_obstacle_map.

    z-band is relative to camera height (T[2, 3]). Taller robots need a wider
    band so hanging obstacles and low walls still count as collisions.
    """
    robot_z_bottom: float = -0.4
    robot_z_top: float = 0.4
    occ_threshold: float = 0.1
    min_wall_span_m: float = 0.2
    dilation_cells: int = 2
    grid_z_layers: int = 10


@dataclass
class RobotConfig:
    """Robot geometry + velocity limits. Body frame: +x forward, +y left.

    Shared between planning_node (trajectory sampling/collision footprint) and
    cmd_vel_control (final cmd_vel clamping) so both nodes read the same numbers
    for a given ROBOT_TYPE instead of keeping separate copies.
    """
    name: str = 'go2'
    shape: str = 'square'
    length: float = 0.7
    width: float = 0.3
    radius: float = 0.3
    camera_x: float = 0.35
    camera_y: float = 0.0
    control_x: float = 0.0
    control_y: float = 0.0
    safety_radius: float = 0.1
    # Control limits also bound trajectory sampling unless a lower planning
    # limit reserves forward speed for tracking correction.
    min_linear_vel: float = 0.1
    max_linear_vel: float = 1.0
    min_angular_vel: float = 0.1
    max_angular_vel: float = 0.75
    max_reverse_vel: float = 0.30
    max_reverse_distance: Optional[float] = None
    reverse_deadband: Optional[ReverseDeadband] = None
    obstacle: ObstacleConfig = field(default_factory=ObstacleConfig)
    planning_max_linear_vel: Optional[float] = None

    @property
    def max_planned_forward_speed(self) -> float:
        if self.planning_max_linear_vel is None:
            return self.max_linear_vel
        return min(self.planning_max_linear_vel, self.max_linear_vel)

    @property
    def cam_offset_3d(self):
        """Offset [left, up, forward] from control center to camera in body frame."""
        return np.array([self.camera_y - self.control_y, 0.0, self.camera_x - self.control_x], dtype=np.float32)

    @property
    def half_size(self):
        if self.shape == 'circle':
            return (self.radius, self.radius)
        return (self.length / 2.0, self.width / 2.0)

    def footprint_from_control(self):
        """Returns (front_len, rear_len, half_w) relative to control center."""
        hl, hw = self.half_size
        return float(hl - self.control_x), float(hl + self.control_x), float(hw)


GO2_CONFIG = RobotConfig(
    name='go2', shape='square',
    length=0.4, width=0.3,
    camera_x=0.2, camera_y=0.0,
    control_x=0.0, control_y=0.0,
    safety_radius=0.2,
    obstacle=ObstacleConfig(robot_z_bottom=-0.4, robot_z_top=0.4),
)

GO2W_CONFIG = RobotConfig(
    name='go2w', shape='square',
    length=0.4, width=0.3,
    camera_x=0.2, camera_y=0.0,
    control_x=0.0, control_y=0.0,
    safety_radius=0.2,
    obstacle=ObstacleConfig(robot_z_bottom=-0.4, robot_z_top=0.4),
)

B2_CONFIG = RobotConfig(
    name='b2', shape='square',
    length=1.1, width=0.5,
    camera_x=0.3, camera_y=0.0,
    control_x=0.0, control_y=0.0,
    safety_radius=0.1,
    obstacle=ObstacleConfig(robot_z_bottom=-0.6, robot_z_top=0.6),
)

B2W_CONFIG = RobotConfig(
    name='b2w', shape='square',
    length=1.1, width=0.5,
    camera_x=0.3, camera_y=0.0,
    control_x=0.0, control_y=0.0,
    safety_radius=0.1,
    obstacle=ObstacleConfig(robot_z_bottom=-0.6, robot_z_top=0.6),
)

G1_CONFIG = RobotConfig(
    name='g1', shape='square',
    length=0.3, width=0.5,
    camera_x=0.1, camera_y=0.0,
    control_x=0.0, control_y=0.0,
    safety_radius=0.15,
    min_linear_vel=0.2, min_angular_vel=0.3,
    obstacle=ObstacleConfig(robot_z_bottom=-0.8, robot_z_top=0.6),
)

# Standing body dimensions from Unitree. The Insight7 mounting offset must be
# measured on the individual robot before using the profile for driving.
# Height of the Insight7 center optical window above the soles in the
# R1-Insight7 assembly URDF at zero joint angles.
R1_INSIGHT7_HEIGHT_M = 1.144
R1_GROUND_CLEARANCE_M = 0.05
R1_MAX_REVERSE_VEL = 0.50
R1_MAX_REVERSE_DISTANCE = 0.50
R1_DEFAULT_FIXED_REVERSE_PULSE_S = 1.0


def r1_reverse_deadband():
    start = os.environ.get("TINYNAV_R1_REVERSE_START_MPS")
    sustain = os.environ.get("TINYNAV_R1_REVERSE_SUSTAIN_MPS")
    stop_distance = os.environ.get("TINYNAV_R1_REVERSE_STOP_DISTANCE_M")
    max_pulse = os.environ.get("TINYNAV_R1_REVERSE_MAX_PULSE_S")
    if all(value is None for value in (start, sustain, stop_distance, max_pulse)):
        return None
    if sustain is None or stop_distance is None:
        raise ValueError("R1 reverse calibration needs both sustain speed and stop distance")
    start_speed = R1_MAX_REVERSE_VEL if start is None else float(start)
    sustain_speed = float(sustain)
    pulse_s = None if max_pulse is None else float(max_pulse)
    if pulse_s is None and start_speed == sustain_speed:
        pulse_s = R1_DEFAULT_FIXED_REVERSE_PULSE_S
    calibration = ReverseDeadband(
        start_speed, sustain_speed, float(stop_distance), pulse_s,
    )
    calibration.validate(R1_MAX_REVERSE_VEL, R1_MAX_REVERSE_DISTANCE)
    return calibration

R1_CONFIG = RobotConfig(
    name='r1', length=0.190, width=0.400, safety_radius=0.15,
    planning_max_linear_vel=0.80,
    max_reverse_vel=R1_MAX_REVERSE_VEL, max_reverse_distance=R1_MAX_REVERSE_DISTANCE,
    camera_x=float(os.environ.get('TINYNAV_R1_CAMERA_X', '0')),
    camera_y=float(os.environ.get('TINYNAV_R1_CAMERA_Y', '0')),
    obstacle=ObstacleConfig(
        robot_z_bottom=R1_GROUND_CLEARANCE_M - R1_INSIGHT7_HEIGHT_M,
        robot_z_top=0.25,
        grid_z_layers=50,
    ),
)

ROBOT_TYPE = os.environ.get("ROBOT_TYPE", "go2").strip().lower()
if ROBOT_TYPE == "r1":
    R1_CONFIG.reverse_deadband = r1_reverse_deadband()
try:
    ROBOT_CONFIG = globals()[f"{ROBOT_TYPE.upper()}_CONFIG"]
except KeyError:
    raise ValueError(f"Unsupported ROBOT_TYPE: {ROBOT_TYPE!r}") from None
