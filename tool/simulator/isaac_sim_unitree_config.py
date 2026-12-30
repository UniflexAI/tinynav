"""Configuration, stereo calibration, and kinematic controller state for Unitree robots in NVIDIA Isaac Sim.

Kept free of Isaac Sim / ROS 2 imports so CI can unit-test robot specs, camera
intrinsics, IMU frame transforms, and velocity clamping without an Isaac Sim runtime.
"""

from dataclasses import dataclass
import math
import os
import numpy as np

from tinynav.core.robot_specs import (
    B2_CONFIG,
    B2W_CONFIG,
    G1_CONFIG,
    GO2_CONFIG,
    GO2W_CONFIG,
    RobotConfig,
)


ROS2_TOPICS = {
    "infra1_image": "/camera/camera/infra1/image_rect_raw",
    "infra2_image": "/camera/camera/infra2/image_rect_raw",
    "infra1_info": "/camera/camera/infra1/camera_info",
    "infra2_info": "/camera/camera/infra2/camera_info",
    "imu": "/camera/camera/imu",
    "cmd_vel": "/cmd_vel",
    "service_command": "/service/command",
    "robot_status": "/robot_status",
    "battery": "/battery",
    "clock": "/clock",
}

DEFAULT_WORLD_USD_REL_PATH = "/Isaac/Environments/Simple_Warehouse/warehouse.usd"

# Robot body FLU (+x forward, +y left, +z up) -> optical camera frame (+x right, +y down, +z forward).
R_FLU_TO_OPTICAL = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class StereoCameraConfig:
    """RealSense D435i-compatible rectified stereo camera configuration for TinyNav."""

    width: int = 848
    height: int = 480
    fx: float = 424.0
    fy: float = 424.0
    cx: float = 424.0
    cy: float = 240.0
    baseline_m: float = 0.050
    fps: float = 30.0
    horizontal_aperture_mm: float = 20.955

    @property
    def focal_length_mm(self) -> float:
        """USD camera focal length (mm) matching pinhole fx and horizontal aperture."""
        return self.fx * self.horizontal_aperture_mm / float(self.width)

    @property
    def vertical_aperture_mm(self) -> float:
        return self.horizontal_aperture_mm * float(self.height) / float(self.width)

    def stereo_offsets_flu(self, camera_x: float, camera_y: float, camera_z: float):
        """Returns (left_xyz, right_xyz) in robot base FLU frame."""
        half_b = self.baseline_m * 0.5
        left = (float(camera_x), float(camera_y + half_b), float(camera_z))
        right = (float(camera_x), float(camera_y - half_b), float(camera_z))
        return left, right

    def camera_info_arrays(self, is_right: bool = False):
        """Returns (K, R, P, D) flat lists matching sensor_msgs/CameraInfo.

        TinyNav perception_node recovers stereo baseline as -P[3] / K[0] from
        /camera/camera/infra2/camera_info.
        """
        tx = -self.fx * self.baseline_m if is_right else 0.0
        k = [
            self.fx, 0.0, self.cx,
            0.0, self.fy, self.cy,
            0.0, 0.0, 1.0,
        ]
        r = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ]
        p = [
            self.fx, 0.0, self.cx, tx,
            0.0, self.fy, self.cy, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ]
        d = [0.0, 0.0, 0.0, 0.0, 0.0]
        return k, r, p, d


@dataclass(frozen=True)
class UnitreeIsaacSpec:
    """Per-model Isaac Sim asset paths and camera/stance geometry."""

    robot_type: str
    robot_config: RobotConfig
    usd_rel_path: str
    base_link_rel_path: str
    camera_mount_z: float
    stand_height: float
    sit_height: float
    is_quadruped: bool
    has_wheels: bool
    policy_supported: bool
    imu_rate_hz: float = 200.0


UNITREE_ISAAC_SPECS = {
    "go2": UnitreeIsaacSpec(
        robot_type="go2",
        robot_config=GO2_CONFIG,
        usd_rel_path="/Isaac/Robots/Unitree/Go2/go2.usd",
        base_link_rel_path="base",
        camera_mount_z=0.38,
        stand_height=0.36,
        sit_height=0.16,
        is_quadruped=True,
        has_wheels=False,
        policy_supported=True,
    ),
    "go2w": UnitreeIsaacSpec(
        robot_type="go2w",
        robot_config=GO2W_CONFIG,
        usd_rel_path="/Isaac/Robots/Unitree/Go2/go2.usd",
        base_link_rel_path="base",
        camera_mount_z=0.40,
        stand_height=0.38,
        sit_height=0.18,
        is_quadruped=True,
        has_wheels=True,
        policy_supported=False,
    ),
    "b2": UnitreeIsaacSpec(
        robot_type="b2",
        robot_config=B2_CONFIG,
        usd_rel_path="/Isaac/Robots/Unitree/B2/b2.usd",
        base_link_rel_path="base",
        camera_mount_z=0.56,
        stand_height=0.52,
        sit_height=0.26,
        is_quadruped=True,
        has_wheels=False,
        policy_supported=False,
    ),
    "b2w": UnitreeIsaacSpec(
        robot_type="b2w",
        robot_config=B2W_CONFIG,
        usd_rel_path="/Isaac/Robots/Unitree/B2/b2.usd",
        base_link_rel_path="base",
        camera_mount_z=0.58,
        stand_height=0.54,
        sit_height=0.28,
        is_quadruped=True,
        has_wheels=True,
        policy_supported=False,
    ),
    "g1": UnitreeIsaacSpec(
        robot_type="g1",
        robot_config=G1_CONFIG,
        usd_rel_path="/Isaac/Robots/Unitree/G1/g1.usd",
        base_link_rel_path="pelvis",
        camera_mount_z=1.25,
        stand_height=0.76,
        sit_height=0.48,
        is_quadruped=False,
        has_wheels=False,
        policy_supported=False,
    ),
}


def get_unitree_isaac_spec(robot_type: str | None = None) -> UnitreeIsaacSpec:
    name = (robot_type if robot_type is not None else os.environ.get("ROBOT_TYPE", "go2")).strip().lower()
    if name not in UNITREE_ISAAC_SPECS:
        supported = ", ".join(sorted(UNITREE_ISAAC_SPECS.keys()))
        raise ValueError(f"Unsupported Unitree ROBOT_TYPE {name!r}; expected one of: {supported}")
    return UNITREE_ISAAC_SPECS[name]


def flu_to_optical_imu(linear_accel_flu, angular_vel_flu):
    """Transforms IMU acceleration and angular velocity from body FLU to optical camera frame."""
    accel = R_FLU_TO_OPTICAL @ np.asarray(linear_accel_flu, dtype=np.float64).reshape(3)
    gyro = R_FLU_TO_OPTICAL @ np.asarray(angular_vel_flu, dtype=np.float64).reshape(3)
    return accel, gyro


class UnitreeSimControllerState:
    """Clamps /cmd_vel to RobotConfig bounds, enforces stale-command watchdog, and tracks stance."""

    def __init__(
        self,
        spec: UnitreeIsaacSpec,
        cmd_timeout_s: float = 0.5,
        max_linear_acc: float = 1.5,
        max_angular_acc: float = 2.5,
        start_standing: bool = True,
    ):
        self.spec = spec
        self.cmd_timeout_s = float(cmd_timeout_s)
        self.max_linear_acc = float(max_linear_acc)
        self.max_angular_acc = float(max_angular_acc)
        self.status = "standup" if start_standing else "sitting"
        self.battery_pct = 95.0 if spec.is_quadruped else None

        self._target_vx = 0.0
        self._target_vy = 0.0
        self._target_vyaw = 0.0
        self._current_vx = 0.0
        self._current_vy = 0.0
        self._current_vyaw = 0.0
        self._last_cmd_time: float | None = None

    @property
    def target_height(self) -> float:
        return self.spec.stand_height if self.status == "standup" else self.spec.sit_height

    def set_cmd_vel(self, vx: float, vy: float, vyaw: float, now_s: float) -> None:
        cfg = self.spec.robot_config
        self._target_vx = float(np.clip(vx, -cfg.max_linear_vel, cfg.max_linear_vel))
        self._target_vy = float(np.clip(vy, -cfg.max_linear_vel * 0.5, cfg.max_linear_vel * 0.5))
        self._target_vyaw = float(np.clip(vyaw, -cfg.max_angular_vel, cfg.max_angular_vel))
        self._last_cmd_time = float(now_s)

    def handle_service_command(self, command: str) -> str:
        parts = str(command or "").strip().lower().split()
        if len(parts) >= 2 and parts[0] == "play":
            if parts[1] == "sit":
                self.status = "sitting"
                self._target_vx = 0.0
                self._target_vy = 0.0
                self._target_vyaw = 0.0
            elif parts[1] == "stand":
                self.status = "standup"
        return self.status

    def step_velocity(self, dt: float, now_s: float) -> tuple[float, float, float]:
        dt = max(1e-4, float(dt))
        stale = self._last_cmd_time is None or (float(now_s) - self._last_cmd_time) > self.cmd_timeout_s
        if self.status != "standup" or stale:
            goal_vx, goal_vy, goal_vyaw = 0.0, 0.0, 0.0
        else:
            goal_vx, goal_vy, goal_vyaw = self._target_vx, self._target_vy, self._target_vyaw

        max_dv = self.max_linear_acc * dt
        max_dw = self.max_angular_acc * dt
        self._current_vx += float(np.clip(goal_vx - self._current_vx, -max_dv, max_dv))
        self._current_vy += float(np.clip(goal_vy - self._current_vy, -max_dv, max_dv))
        self._current_vyaw += float(np.clip(goal_vyaw - self._current_vyaw, -max_dw, max_dw))
        return self._current_vx, self._current_vy, self._current_vyaw

    def integrate_planar_pose(
        self,
        x: float,
        y: float,
        yaw: float,
        dt: float,
        now_s: float,
    ) -> tuple[float, float, float, float]:
        """Advances SE(2) pose + stance z height for kinematic simulation mode."""
        vx, vy, vyaw = self.step_velocity(dt, now_s)
        c = math.cos(yaw)
        s = math.sin(yaw)
        next_x = float(x + (vx * c - vy * s) * dt)
        next_y = float(y + (vx * s + vy * c) * dt)
        next_yaw = float(yaw + vyaw * dt)
        return next_x, next_y, next_yaw, self.target_height
