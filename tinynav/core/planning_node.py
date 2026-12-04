import array
from collections import OrderedDict
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, CameraInfo, PointField
from nav_msgs.msg import Path, Odometry, OccupancyGrid
import cv2
from cv_bridge import CvBridge
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
from scipy.spatial.transform import Rotation as R
from numba import njit
import message_filters
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointCloud
from geometry_msgs.msg import PoseStamped, Point32
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Bool, Header
from builtin_interfaces.msg import Time as RosTime
from tinynav_msgs.msg import Trajectory, TrajectoryWaypoint
from codetiming import Timer
from tinynav.core.math_utils import rotvec_to_matrix, quat_to_matrix, matrix_to_quat, msg2np
from tinynav.core.raycasting import run_raycasting_loopy
from tinynav.core.planning_prediction import PreviousPlan
from tinynav.core.robot_specs import ROBOT_CONFIG, ObstacleConfig
from tinynav.core.trajectory_timing import (
    NANOSECONDS_PER_SECOND, SAMPLE_PERIOD_NS, reverse_speed_for_distance, stamp_ns,
)

TRAJECTORY_DT = SAMPLE_PERIOD_NS / NANOSECONDS_PER_SECOND
PLANNING_LATENCY_STEPS = 2  # 200 ms at a 100 ms sample period.
PLAN_MAX_LINEAR_ACCEL = 0.6
PLAN_MAX_ANGULAR_ACCEL = 0.8


@njit(cache=True)
def ramp_speeds(target, initial, steps, dt):
    speeds = np.empty((steps, 2))
    for i in range(steps):
        elapsed = (i + 1) * dt
        vx_delta = PLAN_MAX_LINEAR_ACCEL * elapsed
        yaw_delta = PLAN_MAX_ANGULAR_ACCEL * elapsed
        speeds[i, 0] = initial[0] + min(vx_delta, max(-vx_delta, target[0] - initial[0]))
        speeds[i, 1] = initial[1] + min(yaw_delta, max(-yaw_delta, target[1] - initial[1]))
    return speeds


@njit(cache=True)
def integrate_trajectory(init_p, init_q, speeds, dt):
    position = init_p.copy()
    rotation = quat_to_matrix(init_q)
    traj = np.empty((len(speeds), 7))
    for i in range(len(speeds)):
        vx, turn_rate = speeds[i]
        rotation = rotation @ rotvec_to_matrix(np.array([0.0, turn_rate * dt, 0.0]))
        position += (rotation @ np.array([0.0, 0.0, vx])) * dt
        traj[i, :3] = position
        traj[i, 3:] = matrix_to_quat(rotation)
    for i in range(len(traj)):
        traj[i, 2] = traj[0, 2]
    return traj


# === Helper functions ===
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
    num_samples=15, duration=3.0, dt=TRAJECTORY_DT,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1]),
    max_linear_vel=0.5, max_angular_vel=np.pi / 3, initial_velocity=None,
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
            target = np.array([vx, omega_y])
            initial = target if initial_velocity is None else initial_velocity
            trajectories[k] = integrate_trajectory(init_p, init_q, ramp_speeds(target, initial, num_steps, dt), dt)
            params[k] = target
    return trajectories, params


def generate_predefined_trajectory_vocabularies(
    duration=3.0, dt=TRAJECTORY_DT,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1]), initial_velocity=None,
    reverse_budget_s=None,
):
    """Straight reverse candidate with the same acceleration bounds."""
    target = np.array([-ROBOT_CONFIG.max_reverse_vel, 0.0])
    initial = candidate_initial_velocity(target, initial_velocity)
    speeds = candidate_speeds(target, initial, int(duration / dt) + 1, dt, reverse_budget_s)
    return integrate_trajectory(init_p, init_q, speeds, dt)[None, :, :], target[None, :]


def candidate_initial_velocity(target, initial):
    if initial is not None:
        return initial
    if target[0] < 0.0 and ROBOT_CONFIG.max_reverse_distance is not None:
        return np.zeros(2)
    return target


def candidate_speeds(target, initial, steps, dt, reverse_budget_s=None):
    speeds = ramp_speeds(target, initial, steps, dt)
    remaining = ROBOT_CONFIG.max_reverse_distance
    if remaining is None or target[0] >= 0.0:
        return speeds
    deadband = ROBOT_CONFIG.reverse_deadband
    pulse_s = None if deadband is None else deadband.fixed_pulse_s
    if pulse_s is not None:
        braking_steps = int(np.ceil(max(
            max(0.0, initial[0]) / PLAN_MAX_LINEAR_ACCEL,
            abs(initial[1]) / PLAN_MAX_ANGULAR_ACCEL,
        ) / dt))
        forward = speeds[:braking_steps]
        forward[:, 0] = np.maximum(0.0, forward[:, 0])
        speeds[braking_steps:] = 0.0
        time_budget = None if reverse_budget_s is None else reverse_budget_s - braking_steps * dt
        pulse_steps = deadband.fixed_pulse_steps(remaining, dt, time_budget)
        if braking_steps + pulse_steps < steps:
            speeds[braking_steps:braking_steps + pulse_steps, 0] = -deadband.start_speed
        return speeds

    previous = initial[0]
    step = PLAN_MAX_LINEAR_ACCEL * dt
    for index, speed in enumerate(speeds):
        if deadband is None:
            maximum = reverse_speed_for_distance(remaining, PLAN_MAX_LINEAR_ACCEL, dt)
            speed[0] = max(speed[0], -maximum, previous - step)
        elif previous <= 0.0 and speed[0] < 0.0:
            minimum, maximum = deadband.speed_bounds(previous, remaining, PLAN_MAX_LINEAR_ACCEL)
            if maximum + 1e-9 < minimum:
                speeds[index:] = 0.0
                break
            speed[0] = -min(maximum, max(minimum, min(-target[0], -previous + step)))
        elif speed[0] < 0.0:
            speed[0] = 0.0  # Finish braking forward before starting to reverse.
        remaining -= max(0.0, -speed[0]) * dt
        previous = speed[0]
    if deadband is not None and deadband.max_pulse_s is not None:
        moving = np.flatnonzero(speeds[:, 0] < 0.0)
        if moving.size:
            begin = moving[0]
            duration = deadband.max_pulse_s
            if reverse_budget_s is not None:
                duration = min(duration, max(0.0, reverse_budget_s - begin * dt))
            end = begin + int(duration / dt + 1e-9)
            speeds[end:, 0] = 0.0
    return speeds


@njit(cache=True)
def score_trajectories_by_ESDF(trajectories, ESDF_map, origin, resolution, safety_radius=0.1,
                                front_len=0.35, rear_len=0.35, half_w=0.15):
    """Score trajectories by minimum ESDF clearance across the robot footprint (center + 4 corners)."""
    scores = []
    occ_points = []
    ESDF_rows, ESDF_cols = ESDF_map.shape

    for t in range(len(trajectories)):
        traj = trajectories[t]
        min_dist_for_traj = np.inf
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
            scores.append(np.inf)
        elif min_dist_for_traj != np.inf:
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


def generate_trajectories(init_p, init_q, initial_velocity=None, reverse_budget_s=None):
    trajectories, params = generate_trajectory_library_3d(
        init_p=init_p, init_q=init_q,
        max_linear_vel=ROBOT_CONFIG.max_planned_forward_speed,
        max_angular_vel=ROBOT_CONFIG.max_angular_vel,
        initial_velocity=initial_velocity,
    )
    vocab_trajs, vocab_params = generate_predefined_trajectory_vocabularies(
        init_p=init_p, init_q=init_q, initial_velocity=initial_velocity, reverse_budget_s=reverse_budget_s,
    )
    trajectories = np.concatenate([trajectories, vocab_trajs], axis=0)
    params = np.concatenate([params, vocab_params], axis=0)
    return trajectories, params


# === PlanningNode class ===
class PlanningNode(Node):
    def __init__(self):
        super().__init__('planning_node')
        self.get_logger().info(
            f"Robot: {ROBOT_CONFIG.name} ({ROBOT_CONFIG.shape} {ROBOT_CONFIG.length}x{ROBOT_CONFIG.width}m, "
            f"cam=({ROBOT_CONFIG.camera_x},{ROBOT_CONFIG.camera_y}), "
            f"ctrl=({ROBOT_CONFIG.control_x},{ROBOT_CONFIG.control_y}), "
            f"safety_r={ROBOT_CONFIG.safety_radius}m, "
            f"max_forward={ROBOT_CONFIG.max_planned_forward_speed:.2f}m/s, "
            f"z_band=[{ROBOT_CONFIG.obstacle.robot_z_bottom}, {ROBOT_CONFIG.obstacle.robot_z_top}]m)"
        )
        if ROBOT_CONFIG.reverse_deadband is not None:
            self.get_logger().info(f"R1 reverse calibration: {ROBOT_CONFIG.reverse_deadband}")
        self.bridge = CvBridge()
        self.path_pub = self.create_publisher(Path, '/planning/trajectory_path', 10)
        self.trajectory_pub = self.create_publisher(Trajectory, '/planning/trajectory', 10)
        self.height_map_pub = self.create_publisher(Image, "/planning/height_map", 10)
        self.obstacle_mask_pub = self.create_publisher(OccupancyGrid, '/planning/obstacle_mask', 10)
        self.footprint_pub = self.create_publisher(PointCloud, '/planning/footprint', 10)
        self.occupancy_cloud_pub = self.create_publisher(PointCloud2, '/planning/occupied_voxels', 10)
        self.occupancy_cloud_esdf_pub = self.create_publisher(PointCloud2, '/planning/occupied_voxels_with_esdf', 10)
        self.occupancy_grid_pub = self.create_publisher(OccupancyGrid, '/planning/occupancy_grid', 10)
        self.depth_sub = message_filters.Subscriber(self, Image, '/slam/depth')
        self.pose_sub = message_filters.Subscriber(self, Odometry, '/slam/odometry_visual')

        self.ts = message_filters.TimeSynchronizer([self.depth_sub, self.pose_sub], queue_size=10)
        self.ts.registerCallback(self.sync_callback)
        self.camerainfo_sub = self.create_subscription(CameraInfo, '/camera/camera/infra2/camera_info', self.info_callback, 10)

        self.grid_shape = (100, 100, ROBOT_CONFIG.obstacle.grid_z_layers)
        self.resolution = 0.05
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
        self.reverse_deadline_ns = None

        self.create_subscription(Odometry, '/control/target_pose', self.target_pose_callback, 10)
        self.target_pose = None
        self.previous_plan = None
        self.sent_plans = OrderedDict()
        self.nav_active = False
        self.nav_paused = False
        nav_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, '/nav/active', self.nav_active_callback, nav_qos)
        self.create_subscription(Bool, '/nav/paused', self.nav_paused_callback, nav_qos)
        self.create_subscription(RosTime, '/planning/trajectory_active', self.trajectory_active_callback, 10)

        self.poi_change_sub = self.create_subscription(Odometry, "/mapping/poi_change", self.poi_change_callback, 10)

    def clear_plan_history(self):
        self.previous_plan = None
        self.sent_plans.clear()

    def trajectory_active_callback(self, stamp):
        if self.nav_active and not self.nav_paused:
            self.previous_plan = self.sent_plans.get(stamp_ns(stamp))

    def nav_active_callback(self, msg):
        self.nav_active = msg.data
        if not self.nav_active:
            self.reverse_deadline_ns = None
            self.clear_plan_history()

    def nav_paused_callback(self, msg):
        self.nav_paused = msg.data
        if self.nav_paused:
            self.clear_plan_history()

    def poi_change_callback(self, msg):
        self.target_pose = None
        self.clear_plan_history()

    def target_pose_callback(self, msg):
        self.target_pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z])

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
        return T[:3, 3] - T[:3, :3] @ ROBOT_CONFIG.cam_offset_3d

    def publish_footprint(self, T, stamp):
        """Publish robot footprint rectangle as a PointCloud for RViz."""
        forward = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        left    = T[:3, :3] @ np.array([1.0, 0.0, 0.0])
        center  = self.camera_to_robot_center(T)
        fl, rl, hw = ROBOT_CONFIG.footprint_from_control()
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

    def update_occupancy_grid(self, depth, T, fx, fy, cx, cy):
        center = self.origin + np.array(self.grid_shape) * self.resolution / 2
        robot_pos = T[:3, 3]
        delta = robot_pos - center
        if np.linalg.norm(delta) > .1:
            new_center = robot_pos
            new_origin = new_center - np.array(self.grid_shape) * self.resolution / 2
            self.occupancy_grid, self.origin = roll_occupancy_grid(self.occupancy_grid, self.origin, new_origin, self.resolution)
        new_occ = run_raycasting_loopy(depth, T, self.grid_shape, fx, fy, cx, cy, self.origin, self.step, self.resolution)
        self.occupancy_grid *= 0.99
        self.occupancy_grid += new_occ
        self.occupancy_grid = np.clip(self.occupancy_grid, -0.2, 0.2)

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

    def publish_selected_path(self, trajectory, speeds, header, prediction):
        path = Path()
        path.header.stamp = header.stamp
        path.header.frame_id = "world"
        start_ns = stamp_ns(header.stamp)

        timed = Trajectory()
        timed.header = path.header
        prefix_size = 0 if prediction is None else len(prediction[0]) - 1
        activation_ns = start_ns + prefix_size * SAMPLE_PERIOD_NS
        timed.activation_stamp.sec, timed.activation_stamp.nanosec = divmod(activation_ns, NANOSECONDS_PER_SECOND)
        rotations = R.from_quat(trajectory[prefix_size:, 3:7])
        axes = np.zeros((len(speeds), 3))
        axes[:, 2] = speeds[:, 0]
        linear_world = rotations.apply(axes)
        axes[:, 2] = 0.0
        axes[:, 1] = speeds[:, 1]
        angular_world = rotations.apply(axes)
        linear_world[:, 2] = 0.0
        if prediction is not None:
            _, previous_linear, previous_angular = prediction
            linear_world = np.vstack((previous_linear[:-1], linear_world))
            angular_world = np.vstack((previous_angular[:-1], angular_world))

        for j, ((x, y, z, qx, qy, qz, qw), linear, angular) in enumerate(
            zip(trajectory, linear_world, angular_world)
        ):
            offset_ns = j * SAMPLE_PERIOD_NS
            pose = PoseStamped()
            pose.header.frame_id = path.header.frame_id
            pose.header.stamp.sec, pose.header.stamp.nanosec = divmod(
                start_ns + offset_ns, NANOSECONDS_PER_SECOND
            )
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = z
            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            path.poses.append(pose)

            waypoint = TrajectoryWaypoint()
            waypoint.stamp = pose.header.stamp
            waypoint.pose = pose.pose
            waypoint.velocity.linear.x, waypoint.velocity.linear.y, waypoint.velocity.linear.z = map(float, linear)
            waypoint.velocity.angular.x, waypoint.velocity.angular.y, waypoint.velocity.angular.z = map(float, angular)
            timed.waypoints.append(waypoint)
        self.path_pub.publish(path)
        self.trajectory_pub.publish(timed)
        if self.nav_active and not self.nav_paused:
            self.sent_plans[start_ns] = PreviousPlan(start_ns, trajectory, linear_world, angular_world)
            if len(self.sent_plans) > 16:
                self.sent_plans.popitem(last=False)

    @Timer(name="Planning Loop", text="\n\n[{name}] Elapsed time: {milliseconds:.0f} ms")
    def sync_callback(self, depth_msg, odom_msg):
        if self.K is None:
            return
        with Timer(name='preprocess', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
            stamp = Time.from_msg(odom_msg.header.stamp).nanoseconds / 1e9
            T,_ = msg2np(odom_msg)
            self.update_velocity_estimate(T, stamp)
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]

        with Timer(name='raycasting', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            self.update_occupancy_grid(depth, T, fx, fy, cx, cy)

            self.publish_3d_occupancy_cloud(self.occupancy_grid, self.resolution, self.origin)

        with Timer(name='obstacle map', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            obstacle_mask = build_obstacle_map(
                self.occupancy_grid, self.origin, self.resolution,
                robot_z=T[2, 3], config=self.obstacle_config,
            )
            ESDF_map = distance_transform_edt(~obstacle_mask).astype(np.float32) * self.resolution

        with Timer(name='vis', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            self.publish_3d_occupancy_cloud_with_esdf(self.occupancy_grid, ESDF_map, self.resolution, self.origin)
            self.publish_height_map(T[:3,3], ESDF_map, depth_msg.header)
            self.publish_2d_occupancy_grid(ESDF_map, self.origin, self.resolution, depth_msg.header.stamp, z_offset=self.grid_shape[2]*self.resolution/2)
            self.publish_obstacle_mask(obstacle_mask, depth_msg.header.stamp)
            self.publish_footprint(T, depth_msg.header.stamp)

        with Timer(name='traj gen', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            front_clearance = self._front_obstacle_dist(T, obstacle_mask)
            threshold = self.reverse_exit_threshold if self.reverse_engaged else self.reverse_enter_threshold
            should_reverse = front_clearance <= threshold
            self.reverse_engaged = should_reverse
            if not should_reverse:
                self.reverse_deadline_ns = None
            center = self.camera_to_robot_center(T)
            orientation = odom_msg.pose.pose.orientation
            current_pose = np.r_[center, orientation.x, orientation.y, orientation.z, orientation.w]
            prefix = current_pose[None, :]
            prediction = None
            front_len, rear_len, half_w = ROBOT_CONFIG.footprint_from_control()
            if self.nav_active and not self.nav_paused and self.previous_plan is not None:
                prediction = self.previous_plan.predict(
                    current_pose, stamp_ns(depth_msg.header.stamp), PLANNING_LATENCY_STEPS
                )
                if prediction is not None:
                    prefix_scores, _ = score_trajectories_by_ESDF(
                        prediction[0][None, :, :], ESDF_map, self.origin, self.resolution,
                        ROBOT_CONFIG.safety_radius, front_len, rear_len, half_w,
                    )
                    if np.isfinite(prefix_scores[0]):
                        prefix = prediction[0]
                    else:
                        prediction = None
            start = prefix[-1]
            initial_velocity = None
            if prediction is not None:
                _, previous_linear, previous_angular = prediction
                rotation = R.from_quat(start[3:7])
                forward = rotation.apply([0.0, 0.0, 1.0])[:2]
                initial_velocity = np.array([
                    previous_linear[-1, :2] @ forward / (forward @ forward),
                    rotation.inv().apply(previous_angular[-1])[1],
                ])
            activation_ns = stamp_ns(depth_msg.header.stamp) + (len(prefix) - 1) * SAMPLE_PERIOD_NS
            reverse_budget_s = None
            if self.reverse_deadline_ns is not None:
                reverse_budget_s = (self.reverse_deadline_ns - activation_ns) / NANOSECONDS_PER_SECOND
            trajectories, params = generate_trajectories(start[:3], start[3:7], initial_velocity, reverse_budget_s)
            self.last_T = T
            self.last_stamp = stamp

        with Timer(name='traj score', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            scores, occ_points = score_trajectories_by_ESDF(trajectories, ESDF_map, self.origin, self.resolution, ROBOT_CONFIG.safety_radius, front_len, rear_len, half_w)

        with Timer(name='pub', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            costs = [
                self.trajectory_cost(traj, param, score, self.target_pose, should_reverse)
                for traj, param, score in zip(trajectories, params, scores)
            ]
            if prediction is not None:
                costs = np.asarray(costs) + self.previous_plan.continuity_cost(trajectories, activation_ns)
            best = int(np.argmin(costs))
            self.last_param = params[best]

            if self.target_pose is None or not np.isfinite(scores[best]):
                self.clear_plan_history()
                self.trajectory_pub.publish(Trajectory(header=Header(
                    stamp=depth_msg.header.stamp, frame_id="world"
                )))
                return

            initial = candidate_initial_velocity(params[best], initial_velocity)
            speeds = candidate_speeds(params[best], initial, len(trajectories[best]), TRAJECTORY_DT, reverse_budget_s)
            deadband = ROBOT_CONFIG.reverse_deadband
            if params[best, 0] < 0.0 and deadband is not None and deadband.max_pulse_s is not None:
                reverse_steps = np.flatnonzero(speeds[:, 0] < 0.0)
                if reverse_steps.size:
                    end_step = reverse_steps[-1] + 1
                    if self.nav_active and not self.nav_paused and should_reverse and self.reverse_deadline_ns is None:
                        self.reverse_deadline_ns = activation_ns + int(end_step) * SAMPLE_PERIOD_NS
                    # The last moving point is reached with a zero velocity
                    # reference, so interpolation cannot carry reverse past it.
                    speeds[end_step - 1, 0] = 0.0
                elif initial[0] < 0.0:
                    initial = np.array([0.0, initial[1]])
            timed_path = np.vstack((prefix, trajectories[best]))
            self.publish_selected_path(
                timed_path, np.vstack((initial, speeds)), depth_msg.header, prediction
            )


def main(args=None):
    rclpy.init(args=args)
    node = PlanningNode()

    try:
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()
    except KeyboardInterrupt:
        pass

if __name__ == '__main__':
    main()
