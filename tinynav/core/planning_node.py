import array
from dataclasses import asdict, replace
import json
import hashlib
import os
from threading import Lock
from time import perf_counter_ns
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointField
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from cv_bridge import CvBridge
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
from scipy.spatial.transform import Rotation as R
from numba import njit
import message_filters
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointCloud
from geometry_msgs.msg import PoseStamped, Point32, Twist, TwistStamped
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Header, String
from codetiming import Timer
import cv2
from tinynav.core.math_utils import rotvec_to_matrix, quat_to_matrix, matrix_to_quat, msg2np
from tinynav.core.robot_specs import ROBOT_CONFIG, ObstacleConfig
from tinynav.core.planner_config import go2_response_guard, planner_mode, route_guidance, shared_safety
from tinynav.core.navigation_safety import CALIBRATED_COMMAND_LEASE_S, NavigationGuard, NavigationLimits

# "library": sample + ESDF-score the trajectory library (default). "rl": the learned policy in
# tinynav/rl picks (v, w) and publishes it on /planning/rl_cmd for cmd_vel_control.
PLANNER = planner_mode()

# === Helper functions ===
@njit(cache=True)
def run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution, filter_ground = False):
    """
    A "C-style" version of run_raycasting that uses explicit loops instead of
    NumPy vector operations, designed for optimal Numba performance.
    Reference: https://numba.readthedocs.io/en/stable/user/performance-tips.html#loops
    """
    occupancy_grid = np.zeros(grid_shape)
    depth_height, depth_width = depth_image.shape

    grid_shape_x, grid_shape_y, grid_shape_z = grid_shape
    origin_x, origin_y, origin_z = origin

    cam_orig_x = T_cam_to_world[0, 3]
    cam_orig_y = T_cam_to_world[1, 3]
    cam_orig_z = T_cam_to_world[2, 3]

    start_voxel_x = int(np.floor((cam_orig_x - origin_x) / resolution))
    start_voxel_y = int(np.floor((cam_orig_y - origin_y) / resolution))
    start_voxel_z = int(np.floor((cam_orig_z - origin_z) / resolution))

    for v in range(0, depth_height, step):
        for u in range(0, depth_width, step):
            d = depth_image[v, u]
            if (not np.isfinite(d)) or d <= 0:
                continue

            # Project to camera coordinates
            px = (u - cx) * d / fx
            py = (v - cy) * d / fy
            pz = d
            is_ground = py > 0

            # Transform to world coordinates (manual matrix multiplication)
            pw_x = T_cam_to_world[0, 0] * px + T_cam_to_world[0, 1] * py + T_cam_to_world[0, 2] * pz + T_cam_to_world[0, 3]
            pw_y = T_cam_to_world[1, 0] * px + T_cam_to_world[1, 1] * py + T_cam_to_world[1, 2] * pz + T_cam_to_world[1, 3]
            pw_z = T_cam_to_world[2, 0] * px + T_cam_to_world[2, 1] * py + T_cam_to_world[2, 2] * pz + T_cam_to_world[2, 3]

            # Calculate end voxel
            end_voxel_x = int(np.floor((pw_x - origin_x) / resolution))
            end_voxel_y = int(np.floor((pw_y - origin_y) / resolution))
            end_voxel_z = int(np.floor((pw_z - origin_z) / resolution))

            # Bresenham's line algorithm (simplified)
            diff_x = end_voxel_x - start_voxel_x
            diff_y = end_voxel_y - start_voxel_y
            diff_z = end_voxel_z - start_voxel_z

            steps = max(abs(diff_x), abs(diff_y), abs(diff_z))
            if steps == 0:
                continue

            for i in range(steps + 1):
                t = i / steps
                interp_x = int(round(start_voxel_x + t * diff_x))
                interp_y = int(round(start_voxel_y + t * diff_y))
                interp_z = int(round(start_voxel_z + t * diff_z))

                if (0 <= interp_x < grid_shape_x and
                    0 <= interp_y < grid_shape_y and
                    0 <= interp_z < grid_shape_z):
                    occupancy_grid[interp_x, interp_y, interp_z] -= 0.05

            if (0 <= end_voxel_x < grid_shape_x and
                0 <= end_voxel_y < grid_shape_y and
                0 <= end_voxel_z < grid_shape_z):
                if filter_ground and is_ground:
                    pass
                else:
                    occupancy_grid[end_voxel_x, end_voxel_y, end_voxel_z] += 0.2

    # Explicit clipping loop
    for i in range(grid_shape_x):
        for j in range(grid_shape_y):
            for k in range(grid_shape_z):
                if occupancy_grid[i, j, k] < -0.1:
                    occupancy_grid[i, j, k] = -0.1
                elif occupancy_grid[i, j, k] > 0.1:
                    occupancy_grid[i, j, k] = 0.1

    return occupancy_grid


def build_obstacle_map(occupancy_grid, origin, resolution, robot_z, config=None):
    """Obstacle = cells where occupied voxels span >= min_wall_span_m in z.
    Walls have large z-span; stair risers / ground bumps have small span."""
    config = config or ObstacleConfig()
    h, w, z_dim = occupancy_grid.shape
    z_world = origin[2] + (np.arange(z_dim) + 0.5) * resolution
    z_rel = z_world - robot_z
    z_mask = (z_rel >= config.robot_z_bottom) & (z_rel <= config.robot_z_top)

    obstacle = np.zeros((h, w), dtype=bool)
    if np.any(z_mask):
        band_occ = occupancy_grid[:, :, z_mask] > config.occ_threshold
        has_occ = np.any(band_occ, axis=2)
        n_z = band_occ.shape[2]
        z_idx = np.arange(n_z, dtype=np.float32)
        occ_high = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], -1).max(axis=2)
        occ_low = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], n_z).min(axis=2)
        z_span = (occ_high - occ_low) * resolution
        obstacle = has_occ & (z_span >= config.min_wall_span_m)

    if config.dilation_cells > 0 and np.any(obstacle):
        obstacle = binary_dilation(obstacle, iterations=config.dilation_cells)
    return obstacle

@njit(cache=True)
def generate_trajectory_library_3d(
    num_samples=15, duration=3.0, dt=0.1,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1]),
    max_linear_vel=0.5, max_angular_vel=np.pi / 3,
):
    """Regular sampled lattice (forward-only)."""
    num_steps = int(duration / dt) + 1

    vx_max = max_linear_vel
    n_vx = max(3, int(num_samples / 2))
    vx_samples = np.linspace(0.0, vx_max, n_vx)
    omega_y_samples = np.linspace(-max_angular_vel, max_angular_vel, num_samples)

    num_samples = len(vx_samples) * len(omega_y_samples)

    trajectories = np.empty((num_samples, num_steps, 7))
    params = np.empty((num_samples, 2))

    k = -1
    for i_vx in range(len(vx_samples)):
        for i_omega in range(len(omega_y_samples)):
            k += 1
            vx = vx_samples[i_vx]
            omega_y = omega_y_samples[i_omega]
            p = init_p.copy()
            q = quat_to_matrix(init_q)
            traj = np.empty((num_steps, 7))
            for i in range(num_steps):
                dq = rotvec_to_matrix(np.array([0.0, omega_y * dt, 0.0]))
                q = q @ dq
                v_world = q @ np.array([0.0, 0.0, vx])
                p += v_world * dt
                traj[i, :3] = p
                traj[i, 3:] = matrix_to_quat(q)
            #hack
            for i in range(num_steps):
                traj[i, 2] = traj[0, 2]
            trajectories[k] = traj
            params[k, 0] = vx
            params[k, 1] = omega_y
    return trajectories, params


def generate_predefined_trajectory_vocabularies(
    duration=3.0, dt=0.1,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1]), reverse_speed=.3
):
    """
    Predefined trajectory vocabularies.
    """
    num_steps = int(duration / dt) + 1
    trajectories = []
    params = []

    # constant reverse trajectory
    # vx = -0.3 m/s, omega = 0
    p = init_p.copy()
    q = quat_to_matrix(init_q)
    traj = np.empty((num_steps, 7), dtype=np.float64)
    for i in range(num_steps):
        v_world = q @ np.array([0.0, 0.0, -reverse_speed])
        p += v_world * dt
        traj[i, :3] = p
        traj[i, 3:] = matrix_to_quat(q)
    for i in range(num_steps):
        traj[i, 2] = traj[0, 2]
    trajectories.append(traj)
    params.append(np.array([-reverse_speed, 0.0], dtype=np.float64))

    return np.asarray(trajectories), np.asarray(params)

@njit(cache=True)
def score_trajectories_by_ESDF(trajectories, ESDF_map, origin, resolution, safety_radius=0.1,
                                front_len=0.35, rear_len=0.35, half_w=0.15):
    """Score trajectories by minimum ESDF clearance across the robot footprint (center + 4 corners)."""
    scores = []
    occ_points = []
    ESDF_rows, ESDF_cols = ESDF_map.shape

    for t in range(len(trajectories)):
        traj = trajectories[t]
        min_dist_for_traj = float('inf')
        closest_step_for_traj = -1

        for i in range(len(traj)):
            x_world, y_world = traj[i, 0], traj[i, 1]
            qx, qy, qz, qw = traj[i, 3], traj[i, 4], traj[i, 5], traj[i, 6]

            # world XY forward from quaternion (body +Z forward)
            fwd_x = 2.0 * (qx * qz + qw * qy)
            fwd_y = 2.0 * (qy * qz - qw * qx)
            n = (fwd_x * fwd_x + fwd_y * fwd_y) ** 0.5
            if n > 1e-6:
                fwd_x /= n
                fwd_y /= n
            else:
                fwd_x, fwd_y = 1.0, 0.0
            left_x = -fwd_y
            left_y = fwd_x

            # center + 4 corners, unrolled for numba
            check_xs = (
                x_world,
                x_world + fwd_x * front_len + left_x * half_w,
                x_world + fwd_x * front_len - left_x * half_w,
                x_world - fwd_x * rear_len  + left_x * half_w,
                x_world - fwd_x * rear_len  - left_x * half_w,
            )
            check_ys = (
                y_world,
                y_world + fwd_y * front_len + left_y * half_w,
                y_world + fwd_y * front_len - left_y * half_w,
                y_world - fwd_y * rear_len  + left_y * half_w,
                y_world - fwd_y * rear_len  - left_y * half_w,
            )

            for k in range(5):
                x_img = int((check_xs[k] - origin[0]) / resolution)
                y_img = int((check_ys[k] - origin[1]) / resolution)
                if 0 <= x_img < ESDF_rows and 0 <= y_img < ESDF_cols:
                    dist = ESDF_map[x_img, y_img]
                    if dist < min_dist_for_traj:
                        min_dist_for_traj = dist
                        closest_step_for_traj = i

        if min_dist_for_traj < 1e-3:  # collision
            scores.append(float('inf'))
        elif min_dist_for_traj != float('inf'):
            if min_dist_for_traj > safety_radius:
                scores.append(0.0)
            else:
                max_steps = len(traj)
                decay_factor = (max_steps - closest_step_for_traj) / max_steps
                base_score = 1.0 / (min_dist_for_traj + 1e-3)
                scores.append(decay_factor * base_score)
        else:
            scores.append(0.0)
        occ_points.append(closest_step_for_traj)
    return scores, occ_points

def goal_heading_error(traj_end, target):
    """Absolute yaw error between a trajectory's end heading and the bearing to the target."""
    dx = target[0] - traj_end[0]
    dy = target[1] - traj_end[1]
    yaw1 = R.from_quat(traj_end[3:7]).as_euler("xyz")[2] + np.pi / 2
    yaw2 = np.arctan2(dy, dx)
    return abs(np.arctan2(np.sin(yaw2 - yaw1), np.cos(yaw2 - yaw1)))

def roll_occupancy_grid(occupancy_grid, old_origin, new_origin, resolution):
    shift_m = new_origin - old_origin
    shift_voxels = np.round(shift_m / resolution).astype(int)
    if np.all(shift_voxels == 0):
        return occupancy_grid, old_origin
    rolled = np.roll(occupancy_grid, shift=tuple(-shift_voxels), axis=(0, 1, 2))
    x, y, z = occupancy_grid.shape
    if shift_voxels[0] > 0:
        rolled[-shift_voxels[0]:, :, :] = 0
    elif shift_voxels[0] < 0:
        rolled[:-shift_voxels[0], :, :] = 0
    if shift_voxels[1] > 0:
        rolled[:, -shift_voxels[1]:, :] = 0
    elif shift_voxels[1] < 0:
        rolled[:, :-shift_voxels[1], :] = 0
    if shift_voxels[2] > 0:
        rolled[:, :, -shift_voxels[2]:] = 0
    elif shift_voxels[2] < 0:
        rolled[:, :, :-shift_voxels[2]] = 0
    updated_origin = old_origin + shift_voxels * resolution
    return rolled, updated_origin

def update_occupancy_grid(occupancy_grid, origin, depth, T, K, resolution, step):
    """Recenter the rolling grid on the camera, then fuse one depth frame. Returns (grid, origin)."""
    grid_shape = occupancy_grid.shape
    center = origin + np.array(grid_shape) * resolution / 2
    if np.linalg.norm(T[:3, 3] - center) > .1:
        new_origin = T[:3, 3] - np.array(grid_shape) * resolution / 2
        occupancy_grid, origin = roll_occupancy_grid(occupancy_grid, origin, new_origin, resolution)
    new_occ = run_raycasting_loopy(depth, T, grid_shape, K[0, 0], K[1, 1], K[0, 2], K[1, 2], origin, step, resolution)
    occupancy_grid = np.clip(occupancy_grid * 0.99 + new_occ, -0.2, 0.2)
    return occupancy_grid, origin


def generate_trajectories(init_p, init_q, max_forward=None, max_turn=None, max_reverse=.3):
    trajectories, params = generate_trajectory_library_3d(
        init_p=init_p, init_q=init_q,
        max_linear_vel=ROBOT_CONFIG.max_linear_vel if max_forward is None else max_forward,
        max_angular_vel=ROBOT_CONFIG.max_angular_vel if max_turn is None else max_turn,
    )
    vocab_trajs, vocab_params = generate_predefined_trajectory_vocabularies(
        init_p=init_p, init_q=init_q, reverse_speed=max_reverse)
    trajectories = np.concatenate([trajectories, vocab_trajs], axis=0)
    params = np.concatenate([params, vocab_params], axis=0)
    return trajectories, params


def library_commands(params):
    # The library rotates about optical +Y (down), opposite to body +Z yaw.
    return np.column_stack((params[:, 0], -params[:, 1]))


# === PlanningNode class ===
class PlanningNode(Node):
    def __init__(self):
        super().__init__('planning_node')
        self.get_logger().info(
            f"Robot: {ROBOT_CONFIG.name} ({ROBOT_CONFIG.shape} {ROBOT_CONFIG.length}x{ROBOT_CONFIG.width}m, "
            f"cam=({ROBOT_CONFIG.camera_x},{ROBOT_CONFIG.camera_y}), "
            f"ctrl=({ROBOT_CONFIG.control_x},{ROBOT_CONFIG.control_y}), "
            f"safety_r={ROBOT_CONFIG.safety_radius}m, "
            f"z_band=[{ROBOT_CONFIG.obstacle.robot_z_bottom}, {ROBOT_CONFIG.obstacle.robot_z_top}]m)"
        )
        self.bridge = CvBridge()
        self.navigation_limits = NavigationLimits.from_environment() if PLANNER != "ego" and shared_safety() else None
        self.response_profile = None
        if go2_response_guard(ROBOT_CONFIG.name):
            from pathlib import Path as FilePath
            from tinynav.rl import calibrated_guard
            self.response_profile = calibrated_guard.compile_profile(json.loads(
                FilePath(calibrated_guard.__file__).with_name("go2_response.json").read_text()))
        self.get_logger().info(f"Go2 measured response guard: {self.response_profile is not None}")
        self.live_odom = None
        self.drive_command = (0., 0.)
        self.nav_command_until = 0.
        self.last_nav_command = (0., 0.)
        if self.navigation_limits is not None:
            self.nav_cmd_pub = self.create_publisher(TwistStamped, '/planning/nav_cmd', 10)
            self.decision_pub = self.create_publisher(String, '/planning/decision', 10)
            self.get_logger().info(f"Shared navigation limits: {self.navigation_limits}")
        self.path_pub = self.create_publisher(Path, '/planning/trajectory_path', 10)
        self.height_map_pub = self.create_publisher(Image, "/planning/height_map", 10)
        self.obstacle_mask_pub = self.create_publisher(OccupancyGrid, '/planning/obstacle_mask', 10)
        self.footprint_pub = self.create_publisher(PointCloud, '/planning/footprint', 10)
        self.publish_diagnostic_clouds = os.environ.get("TINYNAV_PLANNING_DIAGNOSTIC_CLOUDS", "0") == "1"
        if self.publish_diagnostic_clouds:
            self.occupancy_cloud_pub = self.create_publisher(PointCloud2, '/planning/occupied_voxels', 10)
            self.occupancy_cloud_esdf_pub = self.create_publisher(PointCloud2, '/planning/occupied_voxels_with_esdf', 10)
        self.occupancy_grid_pub = self.create_publisher(OccupancyGrid, '/planning/occupancy_grid', 10)
        self.latest_pair_only = os.environ.get("TINYNAV_PLANNING_LATEST_PAIR_ONLY", "1") == "1"
        self.input_lock = Lock()
        self.pending_pair = None
        self.latest_pair_stamp = None
        self.dropped_synced_pairs = 0
        input_group = MutuallyExclusiveCallbackGroup() if self.latest_pair_only else None
        self.depth_sub = message_filters.Subscriber(
            self, Image, '/slam/depth', callback_group=input_group,
        )
        self.pose_sub = message_filters.Subscriber(
            self, Odometry, '/slam/odometry_visual', callback_group=input_group,
        )
        if self.navigation_limits is not None:
            self.pose_sub.registerCallback(self.live_pose_callback)
            self.create_subscription(Twist, '/cmd_vel', self.drive_command_callback, 10,
                                     callback_group=input_group)

        self.timing_pub = None
        if os.environ.get("TINYNAV_PLANNING_TIMING") == "1":
            self.timing_pub = self.create_publisher(String, '/planning/timing', 10)
            self.depth_arrivals, self.odom_arrivals = {}, {}
            # These callbacks must run before the synchronizer sees each message.
            self.depth_sub.registerCallback(self.record_input_arrival, self.depth_arrivals)
            self.pose_sub.registerCallback(self.record_input_arrival, self.odom_arrivals)
        self.get_logger().info(
            f"Planning timing: {self.timing_pub is not None}, diagnostic point clouds: {self.publish_diagnostic_clouds}, "
            f"latest synced pair only: {self.latest_pair_only}"
        )

        self.ts = message_filters.TimeSynchronizer([self.depth_sub, self.pose_sub], queue_size=10)
        if self.latest_pair_only:
            self.ts.registerCallback(self.queue_latest_pair)
            # Planning and other state-mutating callbacks stay in the default exclusive group.
            self.latest_pair_timer = self.create_timer(
                0.005, self.process_latest_pair, clock=Clock(clock_type=ClockType.STEADY_TIME),
            )
        else:
            self.ts.registerCallback(self.sync_callback)
        self.camerainfo_sub = self.create_subscription(CameraInfo, '/camera/camera/infra2/camera_info', self.info_callback, 10)

        self.grid_shape = (100, 100, 40)  # 10m x 10m x 4m, camera +-2m
        self.resolution = 0.1
        self.origin = np.array(self.grid_shape) * self.resolution / -2.
        self.step = 10
        self.occupancy_grid = np.zeros(self.grid_shape)
        self.K = None
        self.baseline = None
        self.last_T = None
        self.last_param = (0.0, 0.0) # acc and gyro
        self.obstacle_config = ROBOT_CONFIG.obstacle
        self.stamp = None
        self.current_pose = None  # Store the latest pose from odometry

        self.smoothed_velocity = 0.0

        # Reverse gate hysteresis: engage reverse at reverse_enter_threshold, stay
        # engaged until front_clearance climbs past the higher reverse_exit_threshold.
        # A single threshold flip-flopped forward/backward every cycle when
        # front_clearance jittered near the boundary.
        self.reverse_enter_threshold = 0.30
        self.reverse_exit_threshold = 0.45
        self.reverse_engaged = False

        self.create_subscription(Odometry, '/control/target_pose', self.target_pose_callback, 10)
        self.target_pose = None

        self.poi_change_sub = self.create_subscription(Odometry, "/mapping/poi_change", self.poi_change_callback, 10)

        self.rl = None
        self.ego = None
        if PLANNER == "ego":
            if os.environ.get("TINYNAV_EGO_SPARK") != "1" or ROBOT_CONFIG.name != "go2":
                raise ValueError("EGO prototype requires Spark Go2 simulation")
            from tf2_ros import Buffer, TransformListener
            from tinynav.core.ego_door import DoorAlignment
            from tinynav.core.ego_local_planner import EgoLocalPlanner
            from tinynav.core.ego_safety import edge_points

            self.ego = EgoLocalPlanner()
            self.ego_edge = edge_points()
            self.ego_door = DoorAlignment()
            self.ego_cached = None
            self.ego_goal = None
            self.ego_stamp = -float("inf")
            self.ego_fine_active = False
            self.obstacle_config = replace(self.obstacle_config,robot_z_bottom=self.obstacle_config.robot_z_bottom-.12)
            self.global_route = None
            self.route_tf_buffer = Buffer()
            self.route_tf_listener = TransformListener(self.route_tf_buffer,self)
            self.create_subscription(Path,'/mapping/global_plan',self.global_route_callback,10)
            self.ego_guard_pub = self.create_publisher(OccupancyGrid,'/planning/ego_guard_grid',10)
            self.ego_cmd_pub = self.create_publisher(TwistStamped,'/planning/ego_cmd',10)
            self.ego_door_cmd_pub = self.create_publisher(TwistStamped,'/planning/ego_door_cmd',10)
            self.get_logger().info("Spark EGO: 10 cm OCC, selective 5 cm alignment and bypass side memory")
        self.poi_trace = None
        if PLANNER == "rl" and os.environ.get("TINYNAV_POI_DIAGNOSTICS") == "1":
            self.poi_trace = self.create_publisher(String, "/planning/poi_diagnostics", 10)
            self.trace_route_stamp = None
            self.trace_target_stamp = None
        if PLANNER == "rl":
            from tinynav.rl.rl_planner import RLPlanner, TRTPolicy
            self.ppo_route_guidance = route_guidance()
            if self.ppo_route_guidance:
                from tf2_ros import Buffer, TransformListener
                from tinynav.rl.ppo_planner import PPOGeometry, RLPlanner
                self.global_route = None
                self.route_tf_buffer = Buffer()
                self.route_tf_listener = TransformListener(self.route_tf_buffer, self)
                self.create_subscription(Path, '/mapping/global_plan', self.global_route_callback, 10)
                defaults = PPOGeometry()
                geometry = PPOGeometry(**{
                    name: float(os.environ.get(f"TINYNAV_PPO_{name.upper()}_M", getattr(defaults, name)))
                    for name in ("front", "rear", "half_width", "control_x", "control_y")
                })
                if self.navigation_limits is not None:
                    geometry = PPOGeometry(**{name: getattr(self.navigation_limits, name)
                                             for name in ("front", "rear", "half_width", "control_x", "control_y")})
                self.get_logger().info(f"PPO guard geometry (m): {geometry}")
                self.rl = RLPlanner(TRTPolicy(), geometry)
            else:
                self.rl = RLPlanner(TRTPolicy())
            self.rl_cmd_pub = self.create_publisher(Twist, '/planning/rl_cmd', 10)
            self.rl_bev_pub = self.create_publisher(Image, '/planning/rl_bev', 10)
            self.get_logger().info("TINYNAV_PLANNER=rl: learned policy replaces the trajectory library")

    def live_pose_callback(self, msg):
        self.live_odom = msg

    def drive_command_callback(self, msg):
        self.drive_command = (float(msg.linear.x), float(msg.angular.z))

    def make_navigation_guard(self, esdf):
        msg = self.live_odom
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        rotation = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        yaw = float(np.arctan2(rotation[1, 2], rotation[0, 2]))
        center = (np.array([p.x, p.y, p.z]) - rotation @ ROBOT_CONFIG.cam_offset_3d)[:2]
        limits = self.navigation_limits
        center += limits.control_x * np.array([np.cos(yaw), np.sin(yaw)])
        center += limits.control_y * np.array([-np.sin(yaw), np.cos(yaw)])
        now = self.get_clock().now().nanoseconds / 1e9
        source = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        return NavigationGuard(limits, [*center, yaw], self.drive_command, esdf, self.origin,
                               self.resolution, delay=max(0., now - source) + limits.period, stamp=now)

    def publish_navigation_command(self, requested, guard, header, status, *, policy=None, guided=None):
        selection_start = perf_counter_ns()
        guard = self.make_navigation_guard(guard.esdf)
        calibrated = self.response_profile is not None and policy is not None
        if calibrated:
            from tinynav.rl.calibrated_guard import SELECTION_BUDGET_S, select
            guard.delay += SELECTION_BUDGET_S
            guard.pending_command = self.last_nav_command if guard.stamp < self.nav_command_until else guard.command
        command = guard.limits.executable([requested])[0]
        calibrated_room = None
        if calibrated:
            escape_band = guard.limits.margin <= guard.now < guard.limits.margin + .5 * guard.resolution
            if status in ("stuck", "recovery no motion", "recovery blocked", "recovery complete") or (
                    status == "clearance blocked" and not escape_band):
                command = np.zeros(2)
            else:
                v, w, calibrated_room = select(guard, self.target_pose[:2], self.rl.route_xy,
                                               command.tolist(), self.response_profile, self.rl.vel,
                                               route_speed=guided[0] if guided is not None else requested[0])
                command = np.array([v, w])
                status = "calibrated clearance retreat" if escape_band and v < 0 else "calibrated route selection"
            valid, room, paths = guard.evaluate([command])
            if calibrated_room is not None:
                room[0] = min(room[0], calibrated_room)
                valid[0] &= room[0] >= guard.limits.margin
        else:
            valid, room, paths = guard.evaluate([command])
            if not valid[0]:
                v, w, status = guard.select(command, self.target_pose[:2])
                command = np.array([v, w])
                valid, room, paths = guard.evaluate([command])
        selection_s = (perf_counter_ns() - selection_start) * 1e-9
        if calibrated and selection_s > SELECTION_BUDGET_S and np.any(command):
            command = np.zeros(2)
            valid, room, paths = guard.evaluate([command])
            status = "selection deadline exceeded"
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.twist.linear.x, msg.twist.angular.z = map(float, command)
        self.nav_cmd_pub.publish(msg)
        if calibrated:
            self.last_nav_command = tuple(command)
            self.nav_command_until = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9 + CALIBRATED_COMMAND_LEASE_S
        path = Path()
        path.header = header
        path.header.frame_id = "world"
        for x, y, yaw in paths[0, ::4]:
            forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
            right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
            rotation = np.stack((right, np.cross(forward, right), forward), axis=1)
            quaternion = R.from_matrix(rotation).as_quat()
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.position.z = float(self.live_odom.pose.pose.position.z)
            pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = map(float, quaternion)
            path.poses.append(pose)
        self.path_pub.publish(path)
        details = dict(limits=asdict(guard.limits), pose=guard.pose.tolist(),
                       observation_stamp_ns=header.stamp.sec * 10**9 + header.stamp.nanosec,
                       current_command=guard.command.tolist(), delay_s=guard.delay, selection_s=selection_s, stamp=guard.stamp,
                       observed_clearance_m=guard.now if np.isfinite(guard.now) else None,
                       checked_clearance_m=float(room[0]) if np.isfinite(room[0]) else None,
                       required_clearance_m=guard.minimum, requested=list(map(float, requested)),
                       command=command.tolist(), admissible=bool(valid[0]), status=status,
                       policy_action=policy, guided_command=guided)
        self.decision_pub.publish(String(data=json.dumps(details, separators=(",", ":"))))
        return tuple(command)

    def publish_poi_trace(self, event, **fields):
        self.poi_trace.publish(String(data=json.dumps(dict(
            event=event, node_time_ns=self.get_clock().now().nanoseconds, **fields))))

    @staticmethod
    def trace_stamp(header):
        return header.stamp.sec * 10**9 + header.stamp.nanosec

    def poi_change_callback(self, msg):
        self.target_pose = None
        if self.ego is not None:
            self.global_route = None
            self.ego.reset_side()
            self.ego_door.reset()
            self.ego_cached = None
            self.ego_goal = None
            self.ego_stamp = -float("inf")
        if getattr(self, "ppo_route_guidance", False):
            self.global_route = None
            self.rl.reset()

        if self.poi_trace is not None:
            p = msg.pose.pose.position
            self.publish_poi_trace("poi_change", stamp_ns=self.trace_stamp(msg.header),
                                   child_frame=msg.child_frame_id, position=[p.x, p.y, p.z])

    def global_route_callback(self, msg):
        self.global_route = np.asarray(
            [[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in msg.poses]
        ) if msg.header.frame_id == "map" and msg.poses else None

        if self.poi_trace is not None:
            self.trace_route_stamp = (self.global_route, self.trace_stamp(msg.header))
            self.publish_poi_trace("route_received", stamp_ns=self.trace_stamp(msg.header),
                                   points=len(msg.poses), frame=msg.header.frame_id)

    def route_in_world(self):
        from tf2_ros import TransformException
        if self.global_route is None:
            return None
        try:
            tf = self.route_tf_buffer.lookup_transform("world", "map", Time())
            transform = tf.transform
        except TransformException:
            return None
        q, t = transform.rotation, transform.translation
        rotation = quat_to_matrix(np.array([q.x, q.y, q.z, q.w]))
        route = self.global_route
        if self.poi_trace is not None and route is not None:
            metadata = self.trace_route_stamp
            self.trace_route_lookup = dict(
                stamp_ns=metadata[1] if metadata is not None and metadata[0] is route else None,
                sha256=hashlib.sha256(route.tobytes()).hexdigest(),
                points=len(route), endpoint_map=route[-1].tolist(),
                tf=dict(source=tf.child_frame_id, target=tf.header.frame_id, query_ns=0,
                        stamp_ns=self.trace_stamp(tf.header), translation=[t.x, t.y, t.z],
                        quaternion=[q.x, q.y, q.z, q.w]))
        return (route @ rotation.T + np.array([t.x, t.y, t.z]))[:, :2]

    def target_pose_callback(self, msg):
        self.target_pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z])
        if self.poi_trace is not None:
            self.trace_target_stamp = (self.target_pose, self.trace_stamp(msg.header))

    def info_callback(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            # P[0,3] = -fx * baseline
            fx = self.K[0, 0]
            Tx = msg.p[3] # From the right camera's projection matrix
            self.baseline = -Tx / fx
            self.get_logger().info(f"Camera intrinsics and baseline received. Baseline: {self.baseline:.4f}m")
            self.destroy_subscription(self.camerainfo_sub)

    def camera_to_robot_center(self, T):
        """World control-center position derived from camera pose T_cam->world."""
        center = T[:3, 3] - T[:3, :3] @ ROBOT_CONFIG.cam_offset_3d
        if self.navigation_limits is not None:
            yaw = np.arctan2(T[1, 2], T[0, 2])
            center[:2] += self.navigation_limits.control_x * np.array([np.cos(yaw), np.sin(yaw)])
            center[:2] += self.navigation_limits.control_y * np.array([-np.sin(yaw), np.cos(yaw)])
        return center

    def publish_footprint(self, T, stamp):
        """Publish robot footprint rectangle as a PointCloud for RViz."""
        forward = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        left    = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
        center  = self.camera_to_robot_center(T)
        fl, rl, hw = ROBOT_CONFIG.footprint_from_control()
        if self.navigation_limits is not None:
            fl, rl, hw = self.navigation_limits.front, self.navigation_limits.rear, self.navigation_limits.half_width
        corners = [
            center + forward * fl + left * hw,
            center + forward * fl - left * hw,
            center - forward * rl - left * hw,
            center - forward * rl + left * hw,
        ]
        points = []
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            for k in range(21):
                t = k / 20
                p = (1.0 - t) * a + t * b
                points.append(Point32(x=float(p[0]), y=float(p[1]), z=float(p[2])))
        msg = PointCloud()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.points = points
        self.footprint_pub.publish(msg)

    def _front_obstacle_dist(self, T, obstacle_mask, max_dist=0.5):
        """Distance from the robot's front face to the nearest obstacle in the forward corridor.
        Scans start at the front face so the returned value matches physical clearance."""
        center = self.camera_to_robot_center(T)
        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = (fwd[0] ** 2 + fwd[1] ** 2) ** 0.5
        fx, fy = (fwd[0] / n, fwd[1] / n) if n > 1e-6 else (1.0, 0.0)
        lx, ly = -fy, fx
        fl, _, hw = ROBOT_CONFIG.footprint_from_control()
        rows, cols = obstacle_mask.shape
        steps = int(max_dist / self.resolution) + 1
        for step in range(steps):
            d_from_face = step * self.resolution
            d_from_center = fl + d_from_face
            for w in (-hw, 0.0, hw):
                xi = int((center[0] + fx * d_from_center + lx * w - self.origin[0]) / self.resolution)
                yi = int((center[1] + fy * d_from_center + ly * w - self.origin[1]) / self.resolution)
                if 0 <= xi < rows and 0 <= yi < cols and obstacle_mask[xi, yi]:
                    return d_from_face
        return max_dist + 1.0

    def publish_obstacle_mask(self, mask, stamp):
        msg = OccupancyGrid()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.info.resolution = self.resolution
        msg.info.width = mask.shape[1]
        msg.info.height = mask.shape[0]
        msg.info.origin.position.x = self.origin[0]
        msg.info.origin.position.y = self.origin[1]
        msg.info.origin.position.z = self.origin[2] + self.grid_shape[2] * self.resolution / 2
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', np.where(mask, 100, 0).astype(np.int8).ravel(order="F").tobytes())
        self.obstacle_mask_pub.publish(msg)

    def publish_height_map(self, origin, esdf_map, header):
        height_normalized = np.clip(esdf_map / 2.0 * 255, 0, 255).astype(np.uint8)
        color_image = cv2.applyColorMap(height_normalized, cv2.COLORMAP_JET)
        img_msg = self.bridge.cv2_to_imgmsg(color_image, encoding="bgr8")
        img_msg.header = header
        self.height_map_pub.publish(img_msg)

    def publish_2d_occupancy_grid(self, ESDF_map, origin, resolution, stamp, z_offset=0.0):
        occupancy_grid_msg = OccupancyGrid()
        occupancy_grid_msg.header = Header()
        occupancy_grid_msg.header.stamp = stamp
        occupancy_grid_msg.header.frame_id = "world"
        occupancy_grid_msg.info.resolution = resolution
        occupancy_grid_msg.info.width = ESDF_map.shape[1]
        occupancy_grid_msg.info.height = ESDF_map.shape[0]
        occupancy_grid_msg.info.origin.position.x = origin[0]
        occupancy_grid_msg.info.origin.position.y = origin[1]
        occupancy_grid_msg.info.origin.position.z = origin[2] + z_offset
        occupancy_grid_msg.info.origin.orientation.w = 1.0
        flat_data = np.where(ESDF_map <= 0.00, 100, np.clip(((1-ESDF_map/0.5) * 120).astype(int), 0, 120)).astype(np.int8).ravel(order="F")
        occupancy_grid_msg.data = array.array('b', flat_data.tobytes())
        self.occupancy_grid_pub.publish(occupancy_grid_msg)

    def publish_3d_occupancy_cloud(self, grid3d, resolution=0.1, origin=(0, 0, 0)):
        occupied = np.argwhere(grid3d > 0.1)
        # vectorized operation to avoid for loop
        if len(occupied) == 0:
            points = []
        else:
            origin_np = np.array(origin)
            world_coords = origin_np + occupied * resolution
            points = world_coords.tolist()

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = "world"
        pc2_msg = pc2.create_cloud_xyz32(header, points)
        self.occupancy_cloud_pub.publish(pc2_msg)

    def publish_3d_occupancy_cloud_with_esdf(self, grid3d, ESDF_map, resolution=0.1, origin=(0, 0, 0), max_dist=1.0):
        X, Y, Z = grid3d.shape
        # ground
        gx, gy = np.meshgrid(np.arange(X), np.arange(Y), indexing='ij')
        ground = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx).ravel()+2], axis=-1)
        coords = ground * resolution + np.asarray(origin)
        # query ESDF
        ix, iy = ground[:, 0].astype(int), ground[:, 1].astype(int)
        valid = (0 <= ix) & (ix < ESDF_map.shape[0]) & (0 <= iy) & (iy < ESDF_map.shape[1])
        dist = np.full(len(ground), max_dist, dtype=np.float32)
        dist[valid] = np.clip(ESDF_map[ix[valid], iy[valid]], 0, max_dist)
        # map color
        v = np.uint8((1 - dist / max_dist) * 255)
        colors = cv2.applyColorMap(v.reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
        rgb = (colors[:, 2].astype(np.uint32) << 16) | (colors[:, 1].astype(np.uint32) << 8) | colors[:, 0].astype(np.uint32)
        # build point cloud
        dtype = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32), ('rgb', np.uint32)])
        points = np.zeros(coords.shape[0], dtype=dtype)
        points['x'], points['y'], points['z'] = coords[:, 0], coords[:, 1], coords[:, 2]
        points['rgb'] = rgb
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id="world")
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1),
        ]
        self.occupancy_cloud_esdf_pub.publish(pc2.create_cloud(header, fields, points))

    def update_velocity_estimate(self, T, stamp):
        if self.last_T is None:
            self.last_T = T.copy()
            self.smoothed_velocity = 0.0
            self.last_stamp = 0
            self.smoothed_velocity = 0.0
        velocity_estimated = np.linalg.norm(T[:3, 3] - self.last_T[:3, 3]) / (stamp - self.last_stamp)
        self.smoothed_velocity = 0.9 * self.smoothed_velocity + 0.1 * velocity_estimated

    def trajectory_cost(self, traj, param, score, target_pose, should_reverse):
        # predefined backward trajectory penalty
        is_backward_traj = param[0] < 0.0
        reverse_gate_penalty = 0.0
        if should_reverse and not is_backward_traj:
                reverse_gate_penalty = 1e9
        elif not should_reverse and is_backward_traj:
                reverse_gate_penalty = 1e9

        # regular trajectory penalty
        traj_end = np.array(traj[-1,:3])
        target_end = target_pose if target_pose is not None else traj_end
        dist = np.linalg.norm(traj_end - target_end)
        # heading error weighted like distance (1 rad ~ 1 m) far from the goal, faded out
        # linearly inside 2 m so bearing noise cannot dominate the distance term on arrival
        heading = goal_heading_error(traj[-1], target_end) * min(1.0, dist / 2.0)

        return (
            score * 2000
            + 1000 * dist
            + 100 * heading
            + 10 * abs(self.last_param[0] - param[0])
            + 10 * abs(self.last_param[1] - param[1])
            + reverse_gate_penalty
        )

    def publish_selected_path(self, trajectories, top_indices, header):
        path = Path()
        path.header = header
        path.header.frame_id = "world"

        for i in top_indices:
            for j in range(0, len(trajectories[i]), 10):
                x,y,z,qx,qy,qz,qw = trajectories[i][j]
                pose = PoseStamped()
                pose.header = header
                pose.pose.position.x = x
                pose.pose.position.y = y
                pose.pose.position.z = z
                pose.pose.orientation.x = qx
                pose.pose.orientation.y = qy
                pose.pose.orientation.z = qz
                pose.pose.orientation.w = qw
                path.poses.append(pose)
        self.path_pub.publish(path)

    def queue_latest_pair(self, depth_msg, odom_msg):
        ready_ns = perf_counter_ns()
        stamp = Time.from_msg(depth_msg.header.stamp).nanoseconds
        with self.input_lock:
            if self.latest_pair_stamp is not None and stamp <= self.latest_pair_stamp:
                self.dropped_synced_pairs += 1
                return
            if self.pending_pair is not None:
                self.dropped_synced_pairs += 1
            self.latest_pair_stamp = stamp
            self.pending_pair = (depth_msg, odom_msg, ready_ns)

    def process_latest_pair(self):
        with self.input_lock:
            pair, self.pending_pair = self.pending_pair, None
        if pair is not None:
            self.sync_callback(*pair)

    def record_input_arrival(self, msg, arrivals):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        arrival = (perf_counter_ns(), self.get_clock().now().nanoseconds)
        with self.input_lock:
            arrivals[stamp] = arrival
            if len(arrivals) > 64:
                del arrivals[next(iter(arrivals))]

    def publish_frame_timing(self, stamp_ns, start_ns, start_ros_ns, stages, pair_ready_ns):
        with self.input_lock:
            depth = self.depth_arrivals.pop(stamp_ns, None)
            odom = self.odom_arrivals.pop(stamp_ns, None)
            dropped = self.dropped_synced_pairs
        timing = {
            "stamp_ns": stamp_ns,
            "sync_begin_age_ms": (start_ros_ns - stamp_ns) / 1e6,
            "diagnostic_clouds": self.publish_diagnostic_clouds,
            "latest_pair_only": self.latest_pair_only,
            "latest_pair_wait_ms": (start_ns - pair_ready_ns) / 1e6,
            "dropped_synced_pairs": dropped,
            **{name: (end - begin) / 1e6 for name, (begin, end) in stages.items()},
        }
        for name, arrival in (("depth", depth), ("odom", odom)):
            timing[f"{name}_callback_age_ms"] = (arrival[1] - stamp_ns) / 1e6 if arrival else None
            timing[f"{name}_callback_to_sync_ms"] = (start_ns - arrival[0]) / 1e6 if arrival else None
            timing[f"{name}_callback_to_pair_ms"] = (pair_ready_ns - arrival[0]) / 1e6 if arrival else None
        if depth is not None and odom is not None:
            second_input = max(depth[0], odom[0])
            timing["second_input_to_sync_ms"] = (start_ns - second_input) / 1e6
            timing["second_input_to_pair_ms"] = (pair_ready_ns - second_input) / 1e6
        self.timing_pub.publish(String(data=json.dumps(timing, separators=(",", ":"))))

    @Timer(name="Planning Loop", text="\n\n[{name}] Elapsed time: {milliseconds:.0f} ms")
    def sync_callback(self, depth_msg, odom_msg, pair_ready_ns=None):
        if self.K is None:
            return
        start_ns = perf_counter_ns()
        if pair_ready_ns is None:
            pair_ready_ns = start_ns
        start_ros_ns = self.get_clock().now().nanoseconds if self.timing_pub is not None else None
        with Timer(name='preprocess', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
            stamp_ns = Time.from_msg(odom_msg.header.stamp).nanoseconds
            stamp = stamp_ns / 1e9
            T,_ = msg2np(odom_msg)
            self.update_velocity_estimate(T, stamp)

        prep_done = perf_counter_ns()
        with Timer(name='raycasting', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            self.occupancy_grid, self.origin = update_occupancy_grid(
                self.occupancy_grid, self.origin, depth, T, self.K, self.resolution, self.step)

            grid_done = perf_counter_ns()
            if self.publish_diagnostic_clouds:
                self.publish_3d_occupancy_cloud(self.occupancy_grid, self.resolution, self.origin)
            cloud_done = perf_counter_ns()

        with Timer(name='obstacle map', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            obstacle_mask = build_obstacle_map(
                self.occupancy_grid, self.origin, self.resolution,
                robot_z=T[2, 3], config=self.obstacle_config,
            )
            ESDF_map = distance_transform_edt(~obstacle_mask).astype(np.float32) * self.resolution

        mask_ready = perf_counter_ns()
        with Timer(name='vis', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            if self.publish_diagnostic_clouds:
                self.publish_3d_occupancy_cloud_with_esdf(self.occupancy_grid, ESDF_map, self.resolution, self.origin)
            esdf_cloud_done = perf_counter_ns()
            self.publish_height_map(T[:3,3], ESDF_map, depth_msg.header)
            self.publish_2d_occupancy_grid(ESDF_map, self.origin, self.resolution, depth_msg.header.stamp, z_offset=self.grid_shape[2]*self.resolution/2)
            diagnostics_2d_done = perf_counter_ns()
            self.publish_obstacle_mask(obstacle_mask, depth_msg.header.stamp)
            mask_published = perf_counter_ns()
            self.publish_footprint(T, depth_msg.header.stamp)

        if self.timing_pub is not None:
            self.publish_frame_timing(stamp_ns, start_ns, start_ros_ns, {
                "preprocess_ms": (start_ns, prep_done),
                "raycast_grid_ms": (prep_done, grid_done),
                "occupied_cloud_ms": (grid_done, cloud_done),
                "obstacle_mask_esdf_ms": (cloud_done, mask_ready),
                "esdf_cloud_ms": (mask_ready, esdf_cloud_done),
                "diagnostics_2d_ms": (esdf_cloud_done, diagnostics_2d_done),
                "mask_publish_ms": (diagnostics_2d_done, mask_published),
                "sync_to_mask_ready_ms": (start_ns, mask_ready),
                "sync_to_mask_publish_ms": (start_ns, mask_published),
                "sync_to_diagnostics_done_ms": (start_ns, perf_counter_ns()),
            }, pair_ready_ns)

        if self.ego is not None:
            self.ego_plan(T,stamp,odom_msg.header,depth)
            self.last_T,self.last_stamp=T,stamp
            return

        if self.rl is not None:
            self.last_T, self.last_stamp = T, stamp
            with Timer(name='rl policy', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
                self.rl_plan(T, stamp, ESDF_map, depth_msg.header)
            return

        with Timer(name='traj gen', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            init_p = self.camera_to_robot_center(T)
            init_q = np.array([odom_msg.pose.pose.orientation.x, odom_msg.pose.pose.orientation.y, odom_msg.pose.pose.orientation.z, odom_msg.pose.pose.orientation.w])
            guard = None
            if self.navigation_limits is not None:
                guard = self.make_navigation_guard(ESDF_map)
                live = self.live_odom.pose.pose
                init_p = np.array([*guard.pose[:2], live.position.z])
                init_q = np.array([live.orientation.x, live.orientation.y, live.orientation.z, live.orientation.w])
            trajectories, params = generate_trajectories(init_p, init_q,
                self.navigation_limits.max_forward if guard is not None else None,
                self.navigation_limits.max_turn if guard is not None else None,
                self.navigation_limits.max_reverse if guard is not None else .3)
            if guard is not None:
                v, w = params.T
                executable = ((v <= guard.limits.max_forward) & (v >= -guard.limits.max_reverse)
                              & (np.abs(w) <= guard.limits.max_turn)
                              & ((v <= 0) | (v >= ROBOT_CONFIG.min_linear_vel)))
                trajectories, params = trajectories[executable], params[executable]
            self.last_T = T
            self.last_stamp = stamp

        with Timer(name='traj score', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            front_len, rear_len, half_w = ROBOT_CONFIG.footprint_from_control()
            if guard is not None:
                front_len, rear_len, half_w = guard.limits.front, guard.limits.rear, guard.limits.half_width
            scores, occ_points = score_trajectories_by_ESDF(trajectories, ESDF_map, self.origin, self.resolution, ROBOT_CONFIG.safety_radius, front_len, rear_len, half_w)

        with Timer(name='pub', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            front_clearance = self._front_obstacle_dist(T, obstacle_mask)
            threshold = self.reverse_exit_threshold if self.reverse_engaged else self.reverse_enter_threshold
            should_reverse = front_clearance <= threshold
            self.reverse_engaged = should_reverse

            top_k = 1
            costs = np.array([self.trajectory_cost(trajectories[i], params[i], scores[i],
                              self.target_pose, should_reverse) for i in range(len(trajectories))])
            top_indices = np.argsort(costs, kind='stable')[:top_k]
            self.last_param = params[top_indices[0]]

            if self.target_pose is None:
                return

            if guard is not None:
                commands = library_commands(params)
                order = np.argsort(costs, kind='stable')
                selected = None
                for at in range(0, len(order), 8):
                    batch = order[at:at + 8]
                    valid, _, _ = guard.evaluate(commands[batch])
                    allowed = batch[valid & np.isfinite(costs[batch])]
                    if len(allowed):
                        selected = commands[allowed[0]]
                        break
                status = "dwa shared clearance"
                if selected is None:
                    v, w, status = guard.select((.10, 0.), self.target_pose[:2])
                    selected = (v, w)
                issued = self.publish_navigation_command(selected, guard, depth_msg.header, status)
                self.last_param = np.array([issued[0], -issued[1]])
                return

            if all(s == float('inf') for s in scores):
                self.get_logger().info('All trajectories in collision, stopping path.')
                return

            self.publish_selected_path(trajectories, top_indices, depth_msg.header)

    def destroy_node(self):
        if self.ego is not None:
            self.ego.close()
        return super().destroy_node()

    def ego_plan(self,T,stamp,header,depth):
        from tinynav.core.ego_safety import MAX_FORWARD, MAX_TURN

        center=self.camera_to_robot_center(T)
        yaw=float(np.arctan2(T[1,2],T[0,2]))
        direction=np.array([np.cos(yaw),np.sin(yaw)])
        speed=0.
        if self.last_T is not None and stamp>self.last_stamp:
            previous=self.camera_to_robot_center(self.last_T)
            speed=float((center[:2]-previous[:2])@direction/(stamp-self.last_stamp))

        coarse=build_obstacle_map(self.occupancy_grid,self.origin,self.resolution,T[2,3],
                                  replace(self.obstacle_config,dilation_cells=0))
        self.raw_obstacle_mask=coarse
        occupied,origin,resolution=coarse,self.origin[:2],self.resolution
        points=np.repeat(center[None,:2],2,axis=0)
        command=(0.,0.)
        alignment=None
        if self.target_pose is not None and np.linalg.norm(self.target_pose[:2]-center[:2])>.20:
            goal=self.target_pose[:2]
            route=self.route_in_world()
            if self.ego_goal is None or np.linalg.norm(goal-self.ego_goal)>.08:
                self.ego_cached=None
                self.ego_stamp=-float("inf")
                self.ego_goal=goal.copy()
            if stamp-self.ego_stamp>=.20:
                proposal=self.ego.plan(center[:2],yaw,speed,goal,route,coarse,self.origin,self.resolution)
                self.ego_stamp=stamp
                if len(proposal)>2 and np.linalg.norm(proposal[0]-center[:2])<.45:
                    self.ego_cached=(proposal,stamp)
                elif self.ego.memory_enabled:
                    self.ego_cached=None
            if self.ego_cached is not None:
                proposal,planned=self.ego_cached
                near=np.linalg.norm(proposal-center[:2],axis=1).argmin()
                if stamp-planned<=.55 and np.linalg.norm(proposal[near]-center[:2])<.35:
                    points=np.vstack((center[:2],proposal[near+1::2]))
            if len(points)>1:
                distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
                if distance[-1]>1e-4:
                    aim=points[min(np.searchsorted(distance,.46),len(points)-1)]-center[:2]
                    heading=float(np.arctan2(direction[0]*aim[1]-direction[1]*aim[0],direction@aim))
                    v=min(MAX_FORWARD,max(ROBOT_CONFIG.min_linear_vel,.85*distance[-1]))
                    command=(0. if abs(heading)>.60 else v*max(.45,np.cos(heading)),
                             float(np.clip(1.7*heading,-MAX_TURN,MAX_TURN)))

            alignment=self.ego_door.step(np.r_[center[:2],yaw],goal,route,self.ego.side,
                                         coarse,self.origin,depth,T,self.K,self.step,
                                         self.obstacle_config,self.ego_edge)
            if alignment is not None:
                command,points,occupied,origin=alignment
                resolution=self.ego_door.resolution
        else:
            self.ego_cached=None
            self.ego.reset_side()

        fine=alignment is not None
        if fine != self.ego_fine_active:
            self.get_logger().info(f"EGO guard OCC: {resolution:.2f} m")
            self.ego_fine_active=fine
        grid=OccupancyGrid()
        grid.header.stamp=header.stamp
        grid.header.frame_id="world"
        grid.info.resolution=resolution
        grid.info.width,grid.info.height=occupied.shape
        grid.info.origin.position.x,grid.info.origin.position.y=map(float,origin)
        grid.info.origin.orientation.w=1.
        grid.data=(occupied.T.ravel().astype(np.int8)*100).tolist()
        self.ego_guard_pub.publish(grid)

        path=Path()
        path.header=grid.header
        for x,y in points:
            point=PoseStamped()
            point.header=path.header
            point.pose.position.x,point.pose.position.y,point.pose.position.z=float(x),float(y),float(center[2])
            point.pose.orientation.w=1.
            path.poses.append(point)
        self.path_pub.publish(path)
        msg=TwistStamped()
        msg.header=grid.header
        msg.twist.linear.x,msg.twist.angular.z=map(float,command)
        publisher=self.ego_door_cmd_pub if fine else self.ego_cmd_pub
        publisher.publish(msg)

    def rl_plan(self, T, stamp, ESDF_map, header):
        diagnostic = self.poi_trace is not None
        if diagnostic:
            started_ns = self.get_clock().now().nanoseconds
            self.trace_route_lookup = None
        if self.target_pose is None:
            self.rl.reset()  # next goal starts with fresh memory; no command -> cmd_vel_control stops
            return
        if getattr(self, "ppo_route_guidance", False):
            self.rl.route_xy = self.route_in_world()
            if self.navigation_limits is not None:
                self.rl.navigation_guard_factory = lambda: self.make_navigation_guard(ESDF_map)
        target = self.target_pose
        target_metadata = self.trace_target_stamp if diagnostic else None
        issued = None
        v, w, poses, bev, status = self.rl.step(self.occupancy_grid, self.origin, T, stamp, target[:2], ESDF_map)
        if getattr(self, "ppo_route_guidance", False) and status == "stuck":
            self.get_logger().error(
                "PPO stuck: no measured motion after publishing nonzero commands; stopped until the next goal",
                throttle_duration_sec=5.0,
            )
        elif status == "clearance blocked":
            self.get_logger().warn(
                "PPO clearance blocked: zero command, checking again on the next obstacle map",
                throttle_duration_sec=1.0,
            )
        elif status == "recovery no motion":
            self.get_logger().warn(
                "PPO recovery had no measured translation or rotation",
                throttle_duration_sec=1.0,
            )
        elif status == "stuck":
            self.get_logger().error("RL planner stuck: commanded to move but no progress for 10s; stopped until the next goal",
                                    throttle_duration_sec=5.0)
        elif status != "ok":
            self.get_logger().warn(f"RL command unsafe within 1s, guard chose: {status}", throttle_duration_sec=1.0)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = v, w
        self.rl_cmd_pub.publish(cmd)

        if self.navigation_limits is not None:
            guard = self.make_navigation_guard(ESDF_map)
            issued = self.publish_navigation_command((v, w), guard, header, status,
                     policy=getattr(self.rl, "policy_action", np.zeros(2)).tolist(),
                     guided=list(getattr(self.rl, "guided_command", (v, w))))
            if hasattr(self.rl, "response"):
                self.rl.response.issued(issued)

        if diagnostic:
            self.publish_poi_trace(
                "frame", observation_stamp_ns=self.trace_stamp(header),
                planning_start_ns=started_ns, target_world=target.tolist(),
                target_stamp_ns=target_metadata[1] if target_metadata is not None and target_metadata[0] is target else None,
                route_lookup=self.trace_route_lookup,
                policy_command=getattr(self.rl, "policy_command", None),
                guided_command=getattr(self.rl, "guided_command", None),
                guard_output=getattr(self.rl, "guard_output", None),
                planner_output=list(map(float, (v, w))), issued_command=list(map(float, issued)) if issued is not None else None,
                status=status)

        # Same pose convention as the library path: control-center position, camera orientation.
        path = Path()
        path.header = header
        path.header.frame_id = "world"
        center = self.camera_to_robot_center(T)
        for x, y, th in poses[::10]:
            R_t = R.from_rotvec([0.0, 0.0, th - poses[0, 2]]).as_matrix() @ T[:3, :3]
            q = R.from_matrix(R_t).as_quat()
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = float(x), float(y), float(center[2])
            pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = map(float, q)
            path.poses.append(pose)
        if self.navigation_limits is None:
            self.path_pub.publish(path)

        # Debug view of the policy input: elevation colored, never-seen cells black, own trail red.
        img = cv2.applyColorMap(np.uint8(np.clip((bev[0] + 0.5) / 1.5, 0, 1) * 255), cv2.COLORMAP_VIRIDIS)
        img[bev[1] == 0] = 0
        img[bev[2] > 0] = (img[bev[2] > 0] * 0.4 + np.array([0, 0, 255]) * 0.6).astype(np.uint8)
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST)
        msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        msg.header = header
        self.rl_bev_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PlanningNode()

    executor = MultiThreadedExecutor(num_threads=2) if node.latest_pair_only else None
    try:
        rclpy.spin(node, executor=executor)
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
