import array
from dataclasses import replace
from tinynav.core.planner_mode import use_ego
from tinynav.core.ego_tracking import auto_short_route, measure_spline, terminal_brake
from tinynav.core.ego_safety import command_clearance, edge_points, footprint_clearance

import rclpy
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
from geometry_msgs.msg import PoseStamped, Point32, TwistStamped
import sensor_msgs_py.point_cloud2 as pc2
from std_msgs.msg import Header
from codetiming import Timer
import cv2
from tinynav.core.math_utils import rotvec_to_matrix, quat_to_matrix, matrix_to_quat, msg2np
from tinynav.core.robot_specs import ROBOT_CONFIG, ObstacleConfig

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
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1])
):
    """
    Predefined trajectory vocabularies.
    """
    num_steps = int(duration / dt) + 1
    trajectories = []
    params = []

    # constant reverse trajectory
    # vx = -0.3 m/s, omega = 0
    reverse_speed = 0.3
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


def update_rolling_occupancy_grid(occupancy_grid, origin, depth, T, K, resolution, step):
    """Recenter the rolling grid on the camera, then fuse one depth frame. Returns (grid, origin)."""
    grid_shape = occupancy_grid.shape
    center = origin + np.array(grid_shape) * resolution / 2
    if np.linalg.norm(T[:3, 3] - center) > .1:
        new_origin = T[:3, 3] - np.array(grid_shape) * resolution / 2
        occupancy_grid, origin = roll_occupancy_grid(occupancy_grid, origin, new_origin, resolution)
    new_occ = run_raycasting_loopy(depth, T, grid_shape, K[0, 0], K[1, 1], K[0, 2], K[1, 2], origin, step, resolution)
    occupancy_grid = np.clip(occupancy_grid * 0.99 + new_occ, -0.2, 0.2)
    return occupancy_grid, origin


def generate_trajectories(init_p, init_q):
    trajectories, params = generate_trajectory_library_3d(
        init_p=init_p, init_q=init_q,
        max_linear_vel=ROBOT_CONFIG.max_linear_vel,
        max_angular_vel=ROBOT_CONFIG.max_angular_vel,
    )
    vocab_trajs, vocab_params = generate_predefined_trajectory_vocabularies(init_p=init_p, init_q=init_q)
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
            f"z_band=[{ROBOT_CONFIG.obstacle.robot_z_bottom}, {ROBOT_CONFIG.obstacle.robot_z_top}]m)"
        )
        self.bridge = CvBridge()
        self.path_pub = self.create_publisher(Path, '/planning/trajectory_path', 10)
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

        ego_enabled = use_ego()
        self.grid_shape = (100, 100, 40) if ego_enabled else (100, 100, 10)
        self.resolution = 0.10 if ego_enabled else 0.05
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

        self.ego = None
        self.short_prefix = False
        if ego_enabled:
            if ROBOT_CONFIG.name != "go2":
                raise ValueError("EGO trial requires ROBOT_TYPE=go2")
            from tf2_ros import Buffer, TransformListener
            from tinynav.core.ego_door import DoorAlignment
            from tinynav.core.ego_local_planner import EgoLocalPlanner

            self.ego = EgoLocalPlanner()
            self.obstacle_config = replace(self.obstacle_config, robot_z_bottom=self.obstacle_config.robot_z_bottom - .12)
            self.ego_edge = edge_points()
            self.ego_door = DoorAlignment()
            self.ego_cached = None
            self.ego_goal = None
            self.ego_stamp = -float("inf")
            self.ego_fine_active = False
            self.ego_finish_active = False
            self.global_route = None
            self.ego_target_stamp = None
            self.ego_route_stamp = None
            self.ego_poi_stamp = Time(clock_type=self.get_clock().clock_type)
            self.route_tf_buffer = Buffer()
            self.route_tf_listener = TransformListener(self.route_tf_buffer,self)
            self.create_subscription(Path,'/mapping/global_plan',self.global_route_callback,10)
            self.ego_guard_pub = self.create_publisher(OccupancyGrid,'/planning/ego_guard_grid',10)
            self.ego_cmd_pub = self.create_publisher(TwistStamped,'/planning/ego_cmd',10)
            self.ego_door_cmd_pub = self.create_publisher(TwistStamped,'/planning/ego_door_cmd',10)
            self.get_logger().info("EGO trial: 10 cm OCC, selective 5 cm alignment and bypass side memory")

    def global_route_callback(self, msg):
        stamp = Time.from_msg(msg.header.stamp, clock_type=self.get_clock().clock_type)
        if stamp <= self.ego_poi_stamp or (self.ego_route_stamp is not None and stamp < self.ego_route_stamp):
            return
        self.ego_route_stamp = stamp
        self.global_route = np.asarray(
            [[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in msg.poses]
        ) if msg.header.frame_id == "map" and msg.poses else None

    def route_in_world(self):
        from tf2_ros import TransformException
        if (self.global_route is None or self.ego_route_stamp != self.ego_target_stamp
                or (self.get_clock().now() - self.ego_route_stamp).nanoseconds > 1_250_000_000):
            return None
        try:
            tf = self.route_tf_buffer.lookup_transform("world", "map", self.ego_route_stamp)
            transform = tf.transform
        except TransformException:
            return None
        q, t = transform.rotation, transform.translation
        rotation = quat_to_matrix(np.array([q.x, q.y, q.z, q.w]))
        route = self.global_route
        return (route @ rotation.T + np.array([t.x, t.y, t.z]))[:, :2]

    def _ego_short_candidates(self, center, yaw, speed, path, occ, origin, res):
        nearest=np.linalg.norm(path-center,axis=1).argmin()
        line=np.vstack((center,path[nearest+1:]))
        dist=np.r_[0.,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
        obs=origin[:2]+(np.argwhere(occ)+.5)*res
        for horizon in (2.5,1.5,1.0,.75):
            horizon=min(horizon,float(dist[-1]))
            if horizon<=.35: continue
            sample=np.linspace(0,horizon,max(5,int(np.ceil(horizon/.33))+1))
            ref=np.column_stack([np.interp(sample,dist,line[:,i]) for i in range(2)])
            yield self.ego.solve(center, yaw, speed, ref, obs)

    def _ego_proposal(self,center,yaw,speed,goal,path,occ,origin,res):
        result=self.ego.plan(center,yaw,speed,goal,path,occ,origin,res)
        self.short_prefix=False
        if path is not None and len(path)>2 and len(result)>2:
            esdf=distance_transform_edt(~occ)*res
            edge=edge_points()
            chosen=measure_spline(result,center,yaw,path,esdf,origin,res,edge)
            if abs(chosen.get('turn_deg',0.))>=65. and chosen.get('advance_m',0.)<=-.08:
                for spline in self._ego_short_candidates(center, yaw, speed, path, occ, origin, res):
                    if len(spline)<3:
                        continue
                    dist=np.r_[0.,np.linalg.norm(np.diff(spline,axis=0),axis=1).cumsum()]
                    if dist[-1]<.40: continue
                    for budget in (dist[-1],.48):
                        arc=np.linspace(0,min(budget,dist[-1]),max(9,int(min(budget,dist[-1])/.025)+1))
                        short=np.column_stack([np.interp(arc,dist,spline[:,i]) for i in range(2)])
                        alt=measure_spline(short,center,yaw,path,esdf,origin,res,edge)
                        if alt.get('full_m',0.)<.10 or alt.get('advance_m',0.)<.22 or abs(alt.get('turn_deg',999.))>38.:
                            continue
                        heading=np.radians(alt['turn_deg'])
                        desired=(.16,float(np.clip(1.7*heading,-.65,.65)))
                        if command_clearance(np.r_[center,yaw],desired,(speed,0.),esdf,origin[:2],res,edge)<.10:
                            continue
                        self.ego.reset_side()
                        self.short_prefix=True
                        return short
        if len(result)>2 or path is None or len(path)<2:
            return result
        nearest=np.linalg.norm(path-center,axis=1).argmin()
        line=np.vstack((center,path[nearest+1:]))
        dist=np.r_[0.,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
        esdf=distance_transform_edt(~occ)*res
        for horizon in (2.5,1.5):
            if dist[-1]<=horizon:
                continue
            samples=np.linspace(0,horizon,max(5,int(np.ceil(horizon/.33))+1))
            ref=np.column_stack([np.interp(samples,dist,line[:,i]) for i in range(2)])
            spline=self.ego.solve(center,yaw,speed,ref,origin[:2]+(np.argwhere(occ)+.5)*res)
            if len(spline)<3:
                continue
            delta=np.diff(spline,axis=0)
            headings=np.arctan2(delta[:,1],delta[:,0])
            poses=np.column_stack((spline,np.r_[headings,headings[-1]]))
            clearance=float(footprint_clearance(poses,esdf,origin[:2],res,edge=edge_points()).min())
            if clearance>=.10:
                return spline
        return result

    def ego_plan(self,T,stamp,header,depth):
        from tinynav.core.ego_safety import MAX_FORWARD, MAX_TURN, terminal_approach

        center=self.camera_to_robot_center(T)
        yaw=float(np.arctan2(T[1,2],T[0,2]))
        direction=np.array([np.cos(yaw),np.sin(yaw)])
        speed=turn_speed=0.
        if self.last_T is not None and stamp>self.last_stamp:
            previous=self.camera_to_robot_center(self.last_T)
            speed=float((center[:2]-previous[:2])@direction/(stamp-self.last_stamp))
            prev_yaw=np.arctan2(self.last_T[1,2],self.last_T[0,2])
            turn_speed=float(np.angle(np.exp(1j*(yaw-prev_yaw)))/(stamp-self.last_stamp))

        coarse=build_obstacle_map(self.occupancy_grid,self.origin,self.resolution,T[2,3],
                                  replace(self.obstacle_config,dilation_cells=0))
        occupied,origin,resolution=coarse,self.origin[:2],self.resolution
        points=np.repeat(center[None,:2],2,axis=0)
        command=(0.,0.)
        alignment=None
        finishing=False
        route = self.route_in_world()
        if (self.ego.process is not None and route is not None and self.target_pose is not None
                and np.linalg.norm(self.target_pose[:2] - center[:2]) > .20):
            goal=self.target_pose[:2]
            if self.ego_goal is None or np.linalg.norm(goal-self.ego_goal)>.08:
                self.ego_cached=None
                self.ego_stamp=-float("inf")
                self.ego_goal=goal.copy()
                self.ego_finish_active=False
            if stamp-self.ego_stamp>=.20:
                proposal=self._ego_proposal(center[:2],yaw,speed,goal,route,coarse,self.origin,self.resolution)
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
            elif self.ego_finish_active or len(points)<=2:
                finish=terminal_approach(np.r_[center[:2],yaw],goal,(speed,turn_speed),
                                         coarse,self.origin,self.resolution,self.ego_edge)
                if finish is not None:
                    command,points=finish
                    finishing=True
        else:
            self.ego_cached=None
            self.ego.reset_side()

        if finishing and not self.ego_finish_active:
            self.get_logger().info("EGO terminal approach selected")
        self.ego_finish_active=finishing
        fine=alignment is not None
        if fine != self.ego_fine_active:
            self.get_logger().info(f"EGO guard OCC: {resolution:.2f} m")
            self.ego_fine_active=fine
        if self.short_prefix and route is not None:
            command = (min(command[0], .16), command[1])
        command, points = auto_short_route(self, center, yaw, (speed, turn_speed), occupied, origin,
                                           resolution, route, self.ego_edge, command, points, fine)
        command = terminal_brake(self, np.r_[center[:2], yaw], (speed, turn_speed), route, occupied,
                                 origin, resolution, command)
        grid=OccupancyGrid()
        grid.header.stamp=header.stamp
        grid.header.frame_id="world"
        grid.info.resolution=resolution
        grid.info.width,grid.info.height=occupied.shape
        grid.info.origin.position.x,grid.info.origin.position.y=map(float,origin)
        grid.info.origin.orientation.w=1.
        grid.data=(occupied.T.ravel().astype(np.int8)*100).tolist()
        self.ego_guard_pub.publish(grid)
        self.occupancy_grid_pub.publish(grid)
        self.obstacle_mask_pub.publish(grid)
        self.publish_footprint(T, header.stamp)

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

    def poi_change_callback(self, msg):
        self.target_pose = None
        if self.ego is not None:
            self.global_route = None
            self.ego_poi_stamp = Time.from_msg(msg.header.stamp, clock_type=self.get_clock().clock_type)
            self.ego_cached = None
            self.ego_goal = None
            self.ego_door.reset()
            self.ego.reset_side()
            self.auto_short = False
            self.short_prefix = False

    def target_pose_callback(self, msg):
        if self.ego is not None:
            stamp = Time.from_msg(msg.header.stamp, clock_type=self.get_clock().clock_type)
            if stamp <= self.ego_poi_stamp or (self.ego_target_stamp is not None and stamp < self.ego_target_stamp):
                return
            self.ego_target_stamp = stamp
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

            if self.ego is None:
                self.publish_3d_occupancy_cloud(self.occupancy_grid, self.resolution, self.origin)

        if self.ego is not None:
            self.ego_plan(T, stamp, depth_msg.header, depth)
            self.last_T, self.last_stamp = T, stamp
            return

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
            init_p = self.camera_to_robot_center(T)
            init_q = np.array([odom_msg.pose.pose.orientation.x, odom_msg.pose.pose.orientation.y, odom_msg.pose.pose.orientation.z, odom_msg.pose.pose.orientation.w])
            trajectories, params = generate_trajectories(init_p, init_q)
            self.last_T = T
            self.last_stamp = stamp

        with Timer(name='traj score', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            front_len, rear_len, half_w = ROBOT_CONFIG.footprint_from_control()
            scores, occ_points = score_trajectories_by_ESDF(trajectories, ESDF_map, self.origin, self.resolution, ROBOT_CONFIG.safety_radius, front_len, rear_len, half_w)

        with Timer(name='pub', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            front_clearance = self._front_obstacle_dist(T, obstacle_mask)
            threshold = self.reverse_exit_threshold if self.reverse_engaged else self.reverse_enter_threshold
            should_reverse = front_clearance <= threshold
            self.reverse_engaged = should_reverse

            top_k = 1
            top_indices = np.argsort(np.array([self.trajectory_cost(trajectories[i], params[i], scores[i], self.target_pose, should_reverse) for i in range(len(trajectories))]), kind='stable')[:top_k]
            self.last_param = params[top_indices[0]]

            if self.target_pose is None:
                return

            if all(s == float('inf') for s in scores):
                self.get_logger().info('All trajectories in collision, stopping path.')
                return

            self.publish_selected_path(trajectories, top_indices, depth_msg.header)

    def destroy_node(self):
        if self.ego is not None:
            self.ego.close()
        return super().destroy_node()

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
