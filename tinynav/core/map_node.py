import argparse
import asyncio
import heapq
import json
import logging
import os
import sys
import time

import cv2
import einops
import gtsam
import numpy as np
import rclpy
from codetiming import Timer
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from message_filters import Subscriber, TimeSynchronizer
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from tf2_ros import TransformBroadcaster

from tinynav.core.build_map_node import (
    OdomPoseRecorder,
    TinyNavDB,
    find_loop,
    pose_graph_estimate,
)
from tinynav.core.flexglue import FlexGlueTRT
from tinynav.core.math_utils import (
    estimate_pose,
    matrix_to_quat,
    msg2np,
    np2msg,
    np2tf,
    rerank_by_pnp_inliers,
)
from tinynav.core.models_trt import Dinov2TRT, LightGlueTRT, SuperPointTRT
from tinynav.core.vlad import compute_vlad

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Multi-hypothesis relocalization filter (TINYNAV_X_MODE=gmm; unset disables
# it). A PnP result is a measurement of the camera pose in the map frame; the
# VIO pose carries the motion between measurements. Up to TINYNAV_X_MAX_HYP
# hypotheses are tracked, each with its own covariance and weight:
#   init    the first TINYNAV_X_INIT_K measurements must contain a >=2-member
#           1 m cluster; each top cluster seeds one hypothesis (a single
#           measurement cannot be told right from wrong on its own)
#   update  every hypothesis predicts its pose with the VIO delta, gates the
#           measurement by a prior chi-square test against the predicted
#           covariance, and EKF-fuses it on acceptance
#   compete accepted hypotheses gain weight exp(-chi2/(2*threshold)); one
#           rejected while another accepts loses X_HYP_PENALTY; unanimous
#           rejection X_SPAWN_AFTER times seeds a challenger from the current
#           measurement; same-place hypotheses merge, weak ones are pruned.
# The best-weight hypothesis is published.
# ---------------------------------------------------------------------------
def _x_env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default

X_MIN_MATCH = _x_env_int("TINYNAV_X_MIN_MATCH", 50)
X_MIN_LANDMARK = _x_env_int("TINYNAV_X_MIN_LANDMARK", 20)
X_MIN_INLIER = _x_env_int("TINYNAV_X_MIN_INLIER", 15)
X_ON = os.environ.get("TINYNAV_X_MODE", "off") == "gmm"
X_CHI2_THRESHOLD = 22.5           # chi2.ppf(0.999, 6), dof 6
X_MAX_HYP = _x_env_int("TINYNAV_X_MAX_HYP", 3)
X_HYP_PENALTY = float(os.environ.get("TINYNAV_X_HYP_PENALTY", 0.25))
X_SPAWN_AFTER = _x_env_int("TINYNAV_X_SPAWN_AFTER", 3)   # unanimous rejects before spawning
X_MERGE_R = 1.0                   # hypothesis merge radius [m]
X_PRUNE_W = 0.05                  # relative-weight prune floor
X_Q_TIME = float(os.environ.get("TINYNAV_X_Q_TIME", 0.04))  # VIO drift [m/s] over update gaps
X_REOPEN_AFTER = _x_env_int("TINYNAV_X_REOPEN_AFTER", 6)    # unanimous rejects before reopening gates
# Calibration matrix mapping odometry-frame displacement vectors into the map
# frame (estimated once per map, from the mapping-session trajectories).
# Unset: hypotheses propagate by the full SE3 odometry delta (legacy form).
# The odometry orientation channel can be unreliable; consuming only its
# translation delta keeps the position prediction independent of it.
_x_vio_m_raw = os.environ.get("TINYNAV_X_VIO_M", "")
X_VIO_M = np.array([float(v) for v in _x_vio_m_raw.split(",")]).reshape(3, 3) if _x_vio_m_raw else None

def _log6(T):
    rvec, _ = cv2.Rodrigues(T[:3, :3].astype(np.float64))
    return np.concatenate([rvec.ravel(), np.asarray(T[:3, 3], dtype=np.float64)])

def _exp6(xi):
    T = np.eye(4)
    R, _ = cv2.Rodrigues(np.asarray(xi[:3], dtype=np.float64))
    T[:3, :3] = R
    T[:3, 3] = xi[3:]
    return T



def draw_image_match_origin(prev_image: np.ndarray, curr_image: np.ndarray, prev_keypoints: np.ndarray, curr_keypoints: np.ndarray, matches: np.ndarray):
    cv_matches = [cv2.DMatch(_queryIdx=matches[index, 0].item(), _trainIdx=matches[index, 1].item(), _imgIdx=0, _distance=0) for index in range(matches.shape[0])]
    # convert kpts_prev and kpts_curr to cv2.KeyPoint
    cv_kpts_prev = [cv2.KeyPoint(x=prev_keypoints[index, 0].item(), y=prev_keypoints[index, 1].item(), size=20) for index in range(prev_keypoints.shape[0])]
    cv_kpts_curr = [cv2.KeyPoint(x=curr_keypoints[index, 0].item(), y=curr_keypoints[index, 1].item(), size=20) for index in range(curr_keypoints.shape[0])]
    output_image = cv2.drawMatches(prev_image, cv_kpts_prev, curr_image, cv_kpts_curr, cv_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return output_image

def depth_to_cloud(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Convert depth image to point cloud.
    :param depth: (H, W) depth image.
    :param K: (3, 3) camera intrinsic matrix.
    :return: (N, 3) point cloud in camera coordinates.
    """
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth.flatten()

    x = (u.flatten() - K[0, 2]) * z / K[0, 0]
    y = (v.flatten() - K[1, 2]) * z / K[1, 1]

    points_3d = np.vstack((x, y, z)).T
    return points_3d[~np.isnan(points_3d).any(axis=1)]

def transform_point_cloud(point_cloud: np.ndarray, T: np.ndarray) -> np.ndarray:
    """
    Transform a point cloud with a transformation matrix.
    :param point_cloud: (N, 3) numpy array of points in the point cloud.
    :param T: (4, 4) transformation matrix.
    :return: (N, 3) transformed point cloud.
    """
    assert point_cloud.shape[1] == 3, "Point cloud must be of shape (N, 3)"
    assert T.shape == (4, 4), "Transformation matrix must be of shape (4, 4)"

    # Convert to homogeneous coordinates
    ones = np.ones((point_cloud.shape[0], 1))
    homogeneous_points = np.hstack((point_cloud, ones))
    # Apply transformation
    transformed_points = homogeneous_points @ T.T
    return transformed_points[:, :3]

def heuristic(start, goal, resolution):
    vec_start = np.array(start)
    vec_goal = np.array(goal)
    return np.linalg.norm((vec_start - vec_goal) * resolution) + 20 * np.abs(vec_start[2] - vec_goal[2]) * resolution

def reconstruct_path_sdf(parent:dict, current:tuple):
    path = []
    while current in parent:
        path.append(current)
        if current == parent[current]:
            break
        current = parent[current]
    return path[::-1]

def search_close_to_sdf_map(start_index:tuple, sdf_map:np.ndarray, occupancy_map:np.ndarray, stop_distance:np.ndarray):
    start_index = tuple(start_index.flatten()) if isinstance(start_index, np.ndarray) else start_index
    open_heap = [(sdf_map[start_index], start_index)]
    open_heap_set = set()
    open_heap_set.add(start_index)
    parent = {start_index: start_index}
    visited = set()
    while len(open_heap) > 0:
        current_sdf, current = heapq.heappop(open_heap)
        open_heap_set.remove(current)
        visited.add(current)
        if current_sdf < stop_distance:
            return reconstruct_path_sdf(parent, current)
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [0]:  # 2D-slice costmap: every z layer is a copy of the same plane;
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    neighbor = (current[0] + dx, current[1] + dy, current[2] + dz)
                    if (0 <= neighbor[0] < sdf_map.shape[0] and
                            0 <= neighbor[1] < sdf_map.shape[1] and
                            0 <= neighbor[2] < sdf_map.shape[2] and
                            neighbor not in open_heap_set and neighbor not in visited and occupancy_map[neighbor] != 2):
                        open_heap_set.add(neighbor)
                        heapq.heappush(open_heap, (sdf_map[neighbor], neighbor))
                        parent[neighbor] = current
    return []

def search_within_sdf_map( start:tuple, goal:tuple, sdf_map:np.ndarray, occupancy_map:np.ndarray, resolution: float):
    start = tuple(start.flatten()) if isinstance(start, np.ndarray) else start
    goal = tuple(goal.flatten()) if isinstance(goal, np.ndarray) else goal
    sdf_bins = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]

    def get_queue_index(sdf_value: float) -> int:
        for idx, threshold in enumerate(sdf_bins):
            if sdf_value < threshold:
                return idx
        return len(sdf_bins)

    open_heaps = [[] for _ in range(len(sdf_bins) + 1)]
    open_sets = [set() for _ in range(len(sdf_bins) + 1)]
    start_queue_idx = get_queue_index(float(sdf_map[start]))
    heapq.heappush(open_heaps[start_queue_idx], (heuristic(start, goal, resolution), start))
    open_sets[start_queue_idx].add(start)
    parent = {start: start}
    visited = set()

    while True:
        queue_idx = -1
        for i, q in enumerate(open_heaps):
            if len(q) > 0:
                queue_idx = i
                break
        if queue_idx == -1:
            break

        _current_cost, current = heapq.heappop(open_heaps[queue_idx])
        open_sets[queue_idx].remove(current)
        if current in visited:
            continue
        visited.add(current)
        if current == goal:
            return reconstruct_path_sdf(parent, current)
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [0]:  # 2D-slice costmap: every z layer is a copy of the same plane;
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    neighbor = (current[0] + dx, current[1] + dy, current[2] + dz)
                    if (0 <= neighbor[0] < sdf_map.shape[0] and
                            0 <= neighbor[1] < sdf_map.shape[1] and
                            0 <= neighbor[2] < sdf_map.shape[2]):
                        if neighbor in visited or occupancy_map[neighbor] == 2:
                            continue
                        neighbor_sdf = float(sdf_map[neighbor])
                        neighbor_queue_idx = get_queue_index(neighbor_sdf)
                        if neighbor in open_sets[neighbor_queue_idx]:
                            continue
                        open_sets[neighbor_queue_idx].add(neighbor)
                        heapq.heappush(
                            open_heaps[neighbor_queue_idx],
                            (heuristic(neighbor, goal, resolution), neighbor),
                        )
                        if neighbor not in parent:
                            parent[neighbor] = current
    return []

def select_relocalization_candidates(query_vlad: np.ndarray, map_vlad_descriptors: np.ndarray, vlad_timestamps: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    return [
        (int(vlad_timestamps[idx_in_map]), float(similarity))
        for idx_in_map, similarity in find_loop(
            query_vlad,
            map_vlad_descriptors,
            -1.0,
            top_k,
        )
    ]

def rank_relocalization_candidates(pnp_candidates: list, map_K: np.ndarray) -> tuple[bool, np.ndarray, float]:
    success, best_pose_in_camera, pose_cov_weight, _, _, _ = rerank_by_pnp_inliers(pnp_candidates, map_K)
    return success, best_pose_in_camera, pose_cov_weight

def select_fusion_constraints(constraints):
    return constraints[-100:]

def poi_reached(poi, pos):
    return np.linalg.norm(poi[:2] - pos[:2]) < 0.5 and abs(poi[2] - pos[2]) < 2.0

def select_target_position(paths, closest_idx, pos):
    max_speed = 0.5
    accumulated_distance = 0.0
    start_point = pos[:3]
    target_position = paths[-1]
    for i in range(closest_idx, len(paths) - 1):
        accumulated_distance += np.linalg.norm(paths[i][:2] - start_point[:2])
        if accumulated_distance > max_speed * 5:
            target_position = paths[i]
            break
        start_point = paths[i]
    return target_position

class MapNode(Node):
    def __init__(self, tinynav_db_path: str, tinynav_map_path: str, verbose_timer: bool = True, loop_closure: bool = True, feature_matcher: str = "lightglue"):
        """Initialization

        Args:
            tinynav_db_path (str): Directory to store output data.
            tinynav_map_path (str): Directory to load the pre-built map.
            verbose_timer (bool): Whether to use verbose timer output.
            loop_closure (bool): Whether to add navigation trajectory loop factors.
        """
        super().__init__('map_node')
        self.logger = logging.getLogger(__name__)
        self.timer_logger = self.logger.info if verbose_timer else self.logger.debug
        self.loop_closure = loop_closure
        self.super_point_extractor = SuperPointTRT()
        if feature_matcher not in ('lightglue', 'flexglue'):
            raise ValueError(f'Unknown feature matcher: {feature_matcher}')
        self.flex_glue_matcher = FlexGlueTRT() if feature_matcher == 'flexglue' else None
        self.light_glue_matcher = LightGlueTRT() if self.flex_glue_matcher is None else None
        self.dinov2_model = Dinov2TRT()
        self.tinynav_db_path = tinynav_db_path

        self.bridge = CvBridge()

        # subs
        self.depth_sub = Subscriber(self, Image, '/slam/keyframe_depth')
        self.keyframe_image_sub = Subscriber(self, Image, '/slam/keyframe_image')
        self.keyframe_odom_sub = Subscriber(self, Odometry, '/slam/keyframe_odom')
        self.continuous_odom_sub = self.create_subscription(Odometry, '/slam/odometry', self.continuous_odom_callback, 100)
        self.pois_sub = self.create_subscription(String, '/mapping/cmd_pois', self.pois_callback, 10)

        # pubs
        self.pose_graph_trajectory_pub = self.create_publisher(Path, "/mapping/pose_graph_trajectory", 10)
        self.relocation_pub = self.create_publisher(Odometry, '/map/relocalization', 10)
        self.current_pose_in_map_pub = self.create_publisher(Odometry, "/mapping/current_pose_in_map", 10)

        # Add stop signal subscription and data saved publisher
        self.localization_stop_sub = self.create_subscription(Bool, '/benchmark/stop', self.localization_stop_callback, 10)
        self.localization_data_saved_pub = self.create_publisher(Bool, '/benchmark/data_saved', 10)
        self.ts = TimeSynchronizer([self.keyframe_image_sub, self.keyframe_odom_sub, self.depth_sub], 10)
        self.ts.registerCallback(self.keyframe_callback)

        self.camera_info_sub = self.create_subscription(CameraInfo, '/camera/camera/infra2/camera_info', self.info_callback, 10)
        self.K = None
        self.baseline = None
        self.last_keyframe_image = None
        self.continuous_odom_recorder = OdomPoseRecorder(tinynav_db_path, "localization")

        self.odom = {}
        self.latest_odom_pose = None
        self.pose_graph_used_pose = {}
        isam_params = gtsam.ISAM2Params()
        isam_params.setFactorization("QR")
        isam_params.setRelinearizeThreshold(0.001)
        isam_params.relinearizeSkip = 1
        isam_params.setOptimizationParams(gtsam.ISAM2DoglegParams())
        self.isam = gtsam.ISAM2(isam_params)
        self.odometry_noise = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([1/30.0]*3 + [1/10.0]*3))
        self.loop_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Cauchy.Create(5.0), self.odometry_noise)
        self.last_keyframe_timestamp = None

        self.loop_similarity_threshold = 0.90
        self.loop_top_k = 1

        self.relocalization_loop_top_k = 3

        os.makedirs(f"{tinynav_db_path}/nav_temp", exist_ok=True)
        self.nav_temp_db = TinyNavDB(f"{tinynav_db_path}/nav_temp", is_scratch=True)
        self.load_map(tinynav_map_path)
        self.reset_map_state()

        self.poi_pub = self.create_publisher(Odometry, "/mapping/poi", 10)
        self.poi_change_pub = self.create_publisher(Odometry, "/mapping/poi_change", 10)
        self.nav_done_pub = self.create_publisher(Bool, '/mapping/nav_done', 10)
        self.nav_progress_pub = self.create_publisher(String, '/mapping/nav_progress', 10)

        self.current_pose_pub = self.create_publisher(Odometry, "/mapping/current_pose", 10)
        self.global_plan_pub = self.create_publisher(Path, '/mapping/global_plan', 10)
        self.target_pose_pub = self.create_publisher(Odometry, "/control/target_pose", 10)

        self.tf_broadcaster = TransformBroadcaster(self)

        self._save_completed = False
        self.nav_target_timer = self.create_timer(0.5, self.nav_target_timer_callback)

    def load_map(self, tinynav_map_path: str) -> None:
        self.map_poses = np.load(f"{tinynav_map_path}/poses.npy", allow_pickle=True).item()
        self.map_K = np.load(f"{tinynav_map_path}/intrinsics.npy")
        self.db = TinyNavDB(tinynav_map_path, is_scratch=False)
        self.vlad_timestamps = list(self.map_poses.keys())
        # A pure-lidar build (capabilities.json) has no embeddings by
        # construction: the index is absent, not corrupt. Empty structures keep
        # the loader honest -- candidate queries match nothing, which is the
        # truth for a map that localizes by lidar alone.
        lidar_only = False
        try:
            import json as _json
            with open(f"{tinynav_map_path}/capabilities.json") as _f:
                lidar_only = _json.load(_f).get("build") == "lidar"
        except (OSError, ValueError):
            pass
        if lidar_only:
            self.vlad_centres = np.zeros((0, 1), dtype=np.float32)
            self.map_vlad_descriptors = np.zeros((0, 1), dtype=np.float32)
            self.get_logger().info(
                "pure-lidar map: no visual relocalization index "
                f"(keyframes={len(self.vlad_timestamps)})")
        else:
            try:
                self.vlad_centres = self.db.metadata["vlad_centres"]
                self.map_vlad_descriptors = np.stack([
                    self.db.vlad_descriptors[timestamp]
                    for timestamp in self.vlad_timestamps
                ])
            except KeyError as exc:
                raise RuntimeError(
                    "This map does not contain a complete DINOv2 patch VLAD "
                    "relocalization index. Rebuild the map with this branch before "
                    f"running map_node. map_path={tinynav_map_path}, missing_key={exc}"
                ) from exc
            self.get_logger().info(
                "Using DINOv2 patch VLAD relocalization index: "
                f"vocab={self.vlad_centres.shape}, "
                f"descriptors={self.map_vlad_descriptors.shape}, "
                f"keyframes={len(self.vlad_timestamps)}"
            )
        self.occupancy_map = np.load(f"{tinynav_map_path}/occupancy_grid.npy")
        self.occupancy_map_meta = np.load(f"{tinynav_map_path}/occupancy_meta.npy")
        self.sdf_map = np.load(f"{tinynav_map_path}/sdf_map.npy")

        print(f"sdf_map.shape: {self.sdf_map.shape}")
        print(f"occupancy_map.shape: {self.occupancy_map.shape}")

    def reset_map_state(self) -> None:
        self.relocalization_poses = {}
        self.relocalization_pose_weights = {}
        self.failed_relocalizations = []

        self.T_from_map_to_odom = None

        # [X] multi-hypothesis reloc filter state (TINYNAV_X_MODE=gmm).
        # latest_odom_pose and each hypothesis pose are both camera-in-world,
        # so A @ inv(V) @ V_now propagates a map-frame estimate by VIO delta.
        self._x_buf = []             # init-phase measurements [(M, V), ...]
        self._X_INIT_K = _x_env_int("TINYNAV_X_INIT_K", 8)
        self._x_hyps = []            # [{A, V, Sigma, w, n_acc}, ...]
        self._x_all_reject = 0

        self.pois = {}
        self.poi_index = -1
        self._nav_completed = False
        self._leg_initial_length: float | None = None
        self._leg_start_time: float | None = None
        self._speed_estimate: float | None = None
        self.cached_nav_path_in_map = None
        self.cached_nav_path_poi_index = -1

    def pois_callback(self, msg: String):
        self.get_logger().info("Received POIs from planner: " + msg.data)
        try:
            self.pois = json.loads(msg.data)

            pois_dict = {}
            keys = sorted([int (key) for key in self.pois])
            for index, key in enumerate(keys):
                pois_dict[index] = np.array(self.pois[str(key)]["position"])
            self.pois = pois_dict

            if not self.pois:
                self.poi_index = -1
                self.cached_nav_path_in_map = None
                # Signal planning_node to clear target_pose so it stops publishing paths
                dummy_pose = np.eye(4)
                self.poi_change_pub.publish(np2msg(dummy_pose, self.get_clock().now().to_msg(), "world", "map"))
                self.get_logger().info("POIs cleared, navigation cancelled")
                return

            self.poi_index = min(0, len(self.pois) - 1)
            self._nav_completed = False
            self._leg_initial_length = None
            self._leg_start_time = None
            self._speed_estimate = None
            self.cached_nav_path_in_map = None
            self.cached_nav_path_poi_index = -1
            self.get_logger().info(f"Parsed POIs: {self.pois}")
        except json.JSONDecodeError as e:
            self.get_logger().error(f"Failed to parse POIs JSON: {e}")
            self.pois = {}

    def info_callback(self, msg:CameraInfo):
        if self.K is None:
            self.get_logger().info("Camera intrinsics received.")
            self.K = np.array(msg.k).reshape(3, 3)
            fx = self.K[0, 0]
            Tx = msg.p[3]
            self.baseline = -Tx / fx
            self.destroy_subscription(self.camera_info_sub)

    def continuous_odom_callback(self, odom_msg: Odometry):
        self.continuous_odom_recorder.record_odometry_msg(odom_msg)
        self.latest_odom_pose, _ = msg2np(odom_msg)

    def localization_stop_callback(self, msg: Bool):
        if msg.data:
            self.get_logger().info("Received benchmark stop signal, starting save process...")
            try:
                self.save_relocalization_poses()
                self.get_logger().info("Localization save completed successfully")

                # Publish save finished signal
                save_finished_msg = Bool()
                save_finished_msg.data = True
                self.localization_data_saved_pub.publish(save_finished_msg)
                self.get_logger().info("Published data save finished signal")

            except Exception:
                logger.exception("Error during localization save")
                # Still publish completion signal even if there was an error
                save_finished_msg = Bool()
                save_finished_msg.data = False
                self.localization_data_saved_pub.publish(save_finished_msg)

    def keyframe_callback(self, keyframe_image_msg:Image, keyframe_odom_msg:Odometry, depth_msg:Image):
        self.keyframe_mapping(keyframe_image_msg, keyframe_odom_msg, depth_msg)
        image = self.bridge.imgmsg_to_cv2(keyframe_image_msg, desired_encoding="mono8")

        success, _pose_in_world = self.keyframe_relocalization(keyframe_image_msg.header.stamp, image)
        if success:
            self.compute_transform_from_map_to_odom()


    def keyframe_mapping_with_timer(self, keyframe_image_msg:Image, keyframe_odom_msg:Odometry, depth_msg:Image):
        with Timer(name="Mapping Loop", text="\n\n[{name}] Elapsed time: {milliseconds:.0f} ms", logger=self.timer_logger):
            self.keyframe_mapping(keyframe_image_msg, keyframe_odom_msg, depth_msg)

    def keyframe_mapping(self, keyframe_image_msg:Image, keyframe_odom_msg:Odometry, depth_msg:Image):
        if self.K is None:
            return
        keyframe_image_timestamp = int(keyframe_image_msg.header.stamp.sec * 1e9) + int(keyframe_image_msg.header.stamp.nanosec)
        keyframe_odom_timestamp = int(keyframe_odom_msg.header.stamp.sec * 1e9) + int(keyframe_odom_msg.header.stamp.nanosec)
        depth_timestamp = int(depth_msg.header.stamp.sec * 1e9) + int(depth_msg.header.stamp.nanosec)
        assert keyframe_image_timestamp == keyframe_odom_timestamp
        assert keyframe_image_timestamp == depth_timestamp
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="32FC1")
        odom, _ = msg2np(keyframe_odom_msg)
        image = self.bridge.imgmsg_to_cv2(keyframe_image_msg, desired_encoding="mono8")
        rgb_image_place_holder = einops.repeat(image, "h w -> h w c", c = 3)

        self.nav_temp_db.set_entry(keyframe_image_timestamp, depth = depth, infra1_image = image, rgb_image = rgb_image_place_holder)
        embedding = self.get_embeddings(image)
        self.nav_temp_db.set_entry(keyframe_image_timestamp, embedding = embedding)
        features = asyncio.run(self.super_point_extractor.infer(image))
        if self.flex_glue_matcher is not None:
            features = self.flex_glue_matcher.add_features(features, image)
        self.nav_temp_db.set_entry(keyframe_image_timestamp, features = features)

        if self.isam.valueExists(keyframe_image_timestamp):
            return
        new_factors = gtsam.NonlinearFactorGraph()
        new_values = gtsam.Values()
        if len(self.odom) == 0 and self.last_keyframe_timestamp is None:
            self.odom[keyframe_odom_timestamp] = odom
            new_values.insert(keyframe_odom_timestamp, gtsam.Pose3(odom))
            new_factors.add(gtsam.NonlinearEqualityPose3(
                keyframe_odom_timestamp, gtsam.Pose3(odom)))
        else:
            last_keyframe_odom_pose = self.odom[self.last_keyframe_timestamp]
            T_prev_curr = np.linalg.inv(last_keyframe_odom_pose) @ odom
            initial_pose = self.pose_graph_used_pose[self.last_keyframe_timestamp] @ T_prev_curr
            new_values.insert(keyframe_image_timestamp, gtsam.Pose3(initial_pose))
            new_factors.add(gtsam.BetweenFactorPose3(
                self.last_keyframe_timestamp, keyframe_image_timestamp,
                gtsam.Pose3(T_prev_curr), self.odometry_noise))
            self.pose_graph_used_pose[keyframe_image_timestamp] = odom
            self.odom[keyframe_image_timestamp] = odom
            def find_loop_and_pose_graph(timestamp):
                    target_embedding = self.nav_temp_db.get_embedding(timestamp)
                    valid_timestamp = [t for t in self.pose_graph_used_pose if t + 10 * 1e9 < timestamp]
                    valid_embeddings = np.array([self.nav_temp_db.get_embedding(t) for t in valid_timestamp])

                    idx_to_timestamp = {i:t for i, t in enumerate(valid_timestamp)}
                    with Timer(name = "find loop", text="[{name}] Elapsed time: {milliseconds:.0f} ms", logger=self.timer_logger):
                        loop_list = find_loop(target_embedding, valid_embeddings, self.loop_similarity_threshold, self.loop_top_k)
                    with Timer(name = "Relative pose estimation", text="[{name}] Elapsed time: {milliseconds:.0f} ms", logger=self.timer_logger):
                        for idx, similarity in loop_list:
                            prev_timestamp = idx_to_timestamp[idx]
                            curr_timestamp = timestamp
                            _prev_depth, _, prev_features, _, _ = self.nav_temp_db.get_depth_embedding_features_images(prev_timestamp)
                            curr_depth, _, curr_features, _, _ = self.nav_temp_db.get_depth_embedding_features_images(curr_timestamp)
                            prev_matched_keypoints, curr_matched_keypoints, _matches = self.match_keypoints(prev_features, curr_features)
                            success, T_prev_curr, _, _, inliers = estimate_pose(prev_matched_keypoints, curr_matched_keypoints, curr_depth, self.K)
                            if success and len(inliers) >= 100:
                                new_factors.add(gtsam.BetweenFactorPose3(
                                    prev_timestamp, curr_timestamp,
                                    gtsam.Pose3(T_prev_curr), self.loop_noise))
                                #print(f"Added loop relative pose constraint: {curr_timestamp} -> {prev_timestamp}")
            if self.loop_closure:
                find_loop_and_pose_graph(keyframe_image_timestamp)
        self.isam.update(new_factors, new_values)
        if new_factors.size() > 1:
            for _ in range(4):
                self.isam.update()
        self.pose_graph_used_pose = pose_graph_estimate(self.isam)
        self.pose_graph_trajectory_publish(keyframe_image_timestamp)
        self.last_keyframe_timestamp = keyframe_odom_timestamp
        self.last_keyframe_image = image


    def get_embeddings(self, image: np.ndarray) -> np.ndarray:
        # shape: (1, 768)
        return asyncio.run(self.dinov2_model.infer(image))

    def get_vlad_descriptor(self, image: np.ndarray) -> np.ndarray:
        patch_tokens = asyncio.run(self.dinov2_model.infer_patch_tokens(image))
        return compute_vlad(patch_tokens, self.vlad_centres)

    def match_keypoints(self, feats0:dict, feats1:dict, image_shape: np.ndarray | None = None, image0=None, image1=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.flex_glue_matcher is not None:
            return self.flex_glue_matcher.match_keypoints(feats0, feats1, image0, image1)
        if image_shape is None:
            image_shape = np.array([848, 480], dtype=np.int64)
        match_result = asyncio.run(self.light_glue_matcher.infer(feats0["kpts"], feats1["kpts"], feats0['descps'], feats1['descps'], feats0['mask'], feats1['mask'], image_shape, image_shape))
        match_indices = match_result["match_indices"][0]
        valid_mask = match_indices != -1
        keypoints0 = feats0["kpts"][0][valid_mask]
        keypoints1 = feats1["kpts"][0][match_indices[valid_mask]]
        matches = []
        for i, index in enumerate(match_indices):
            if index != -1:
                matches.append([i, index])
        return keypoints0, keypoints1, np.array(matches, dtype=np.int64)

    def select_relocalization_candidates(self, query_vlad: np.ndarray) -> list[tuple[int, float]]:
        """(map keyframe timestamp, VLAD similarity) to try PnP against, best last.

        A hook so a subclass can drop candidates retrieval alone cannot tell apart —
        the whole-map top-k here is blind to where the robot actually is."""
        return [
            (int(self.vlad_timestamps[idx_in_map]), float(similarity))
            for idx_in_map, similarity in find_loop(
                query_vlad,
                self.map_vlad_descriptors,
                -1.0,
                self.relocalization_loop_top_k,
            )
        ]

    def rank_relocalization_candidates(self, pnp_candidates: list, candidate_timestamps: list[int]) -> tuple[bool, np.ndarray, float]:
        """Pick the pose among the surviving candidates. `candidate_timestamps` is
        parallel to `pnp_candidates` so an override can see where each one sits in the
        map (the batch call below only ever reports the winner).

        **`self.K` and not `self.map_K`.** PnP projects the map's 3D points into the
        image the 2D points came from, which is the live one -- `map_K` belongs to the
        camera that BUILT the map and is right only where the map's own depth is
        un-projected (`keypoint_with_depth_to_3d` above). The two were equal until the
        camera on this rig was REPLACED, so both calibrations are correct and describe
        different hardware: measured on 122 on 2026-09-03, live fx 301.61 / cx 268.37
        against the maps' 312.30 / 275.90. A 3.4% focal error reprojects a point 270px
        off-centre by ~9px, past solvePnPRansac's 8px default, so correct
        correspondences were being counted as outliers: 222 relocalizations failed for
        too few inliers on one drive."""
        success, best_pose_in_camera, pose_cov_weight, _, _, _ = rerank_by_pnp_inliers(pnp_candidates, self.K,
                                min_point_count=X_MIN_LANDMARK if X_ON else 80,
                                min_inlier_count=X_MIN_INLIER if X_ON else 50)
        return success, best_pose_in_camera, pose_cov_weight

    def pose_graph_trajectory_publish(self, timestamp):
        path_msg = Path()
        path_msg.header.stamp.sec = int(timestamp / 1e9)
        path_msg.header.stamp.nanosec = int(timestamp % 1e9)
        path_msg.header.frame_id = "world"
        for t, pose_in_world in self.pose_graph_used_pose.items():
            pose = PoseStamped()
            pose.header = path_msg.header
            t = pose_in_world[:3, 3]
            quat = matrix_to_quat(pose_in_world[:3, :3])
            pose.pose.position.x = t[0]
            pose.pose.position.y = t[1]
            pose.pose.position.z = t[2]
            pose.pose.orientation.x = quat[0]
            pose.pose.orientation.y = quat[1]
            pose.pose.orientation.z = quat[2]
            pose.pose.orientation.w = quat[3]
            path_msg.poses.append(pose)
        self.pose_graph_trajectory_pub.publish(path_msg)

    def relocalize_with_depth(self, keyframe: np.ndarray, keyframe_features: dict, K: np.ndarray | None) -> tuple[bool, np.ndarray, float]:
        if K is None:
            return False, np.eye(4), -np.inf

        query_vlad = self.get_vlad_descriptor(keyframe)
        candidates = self.select_relocalization_candidates(query_vlad)
        if len(candidates) == 0:
            print("VLAD: no relocalization candidates")
            return False, np.eye(4), -np.inf

        pnp_candidates = []
        pnp_timestamps = []
        for timestamp_in_map, _similarity in candidates:
            reference_keyframe_pose = self.map_poses[timestamp_in_map]
            reference_depth, _, reference_features, _, reference_image = self.db.get_depth_embedding_features_images(timestamp_in_map)
            image_args = {'image0': reference_image, 'image1': keyframe} if self.flex_glue_matcher is not None else {}
            reference_matched_keypoints, keyframe_matched_keypoints, matches = self.match_keypoints(reference_features, keyframe_features, **image_args)
            if len(matches) < X_MIN_MATCH:
                print(f"not enough matched features to relocalize, {len(matches)} < {X_MIN_MATCH}")
                continue

            point_3d_in_world, inliers = self.keypoint_with_depth_to_3d(reference_matched_keypoints, reference_depth, reference_keyframe_pose, self.map_K)
            point_3d_in_world_list = point_3d_in_world[inliers]
            point_2d_in_keyframe_list = keyframe_matched_keypoints[inliers]
            point_count = len(point_2d_in_keyframe_list)
            if point_count <= X_MIN_LANDMARK:
                print(f"not enough landmarks to relocalize, {point_count}")
                continue
            pnp_candidates.append((point_3d_in_world_list, point_2d_in_keyframe_list))
            pnp_timestamps.append(timestamp_in_map)

        success, best_pose_in_camera, pose_cov_weight = (
            self.rank_relocalization_candidates(pnp_candidates, pnp_timestamps)
        )
        if success:
            print(f"relocalization pose : {best_pose_in_camera}")
            return True, best_pose_in_camera, pose_cov_weight

        print("no valid PnP relocalization candidate found")
        return False, np.eye(4), -np.inf

    def keypoint_with_depth_to_3d(self, keypoints:np.ndarray, depth:np.ndarray, pose_from_camera_to_world:np.ndarray, K:np.ndarray):
        point_in_camera = []
        inliers = []
        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]
        for kp in keypoints:
            u = int(kp[0])
            v = int(kp[1])
            Z = depth[v, u]
            if Z > 0 and Z < 50:
                X = (u - cx) * Z / fx
                Y = (v - cy) * Z / fy
                inliers.append(True)
            else:
                X = 0
                Y = 0
                inliers.append(False)
            point_in_camera.append(np.array([X, Y, Z]))
        # shape: (N, 3)
        point_in_camera = np.array(point_in_camera)
        inliers = np.array(inliers)
        rotation = pose_from_camera_to_world[:3, :3]
        translation = pose_from_camera_to_world[:3,3]

        point_in_world = (rotation @ point_in_camera.T).T + translation
        return point_in_world, inliers

    @Timer(name="Relocalization loop", text="\n\n[{name}] Elapsed time: {milliseconds:.0f} ms")
    def keyframe_relocalization(self, timestamp, image:np.ndarray) -> tuple[bool, np.ndarray]:
        features = asyncio.run(self.super_point_extractor.infer(image))
        if self.flex_glue_matcher is not None:
            features = self.flex_glue_matcher.add_features(features, image)
        res, pose_in_camera, pose_cov_weight = self.relocalize_with_depth(image, features, self.K)
        if res:
            # publish the relocalization pose for debug
            pose_in_world = np.linalg.inv(pose_in_camera)
            timestamp_ns = int(timestamp.sec * 1e9) + int(timestamp.nanosec)
            if X_ON:
                pose_in_world = self._x_gmm(pose_in_world, timestamp_ns)
                if pose_in_world is None:      # guarded init not settled: hold
                    self.failed_relocalizations.append(timestamp)
                    return False, np.eye(4)
            self.relocation_pub.publish(np2msg(pose_in_world, timestamp, "world", "camera"))
            self.relocalization_poses[timestamp_ns] = pose_in_world
            self.relocalization_pose_weights[timestamp_ns] = pose_cov_weight
            return True, pose_in_world
        else:
            self.failed_relocalizations.append(timestamp)
            return False, np.eye(4)

    # -------- [X] multi-hypothesis relocalization filter (TINYNAV_X_MODE=gmm) --------

    @staticmethod
    def _xg_new_hyp(M, V, w=1.0, t=None):
        return {'A': M, 'V': V, 'Sigma': np.diag([0.01, 0.01, 0.01, 0.05, 0.05, 0.05]),
                'w': w, 'n_acc': 0, 't': t}

    def _xg_predict(self, h, V, t):
        if X_VIO_M is None:
            # legacy form: full SE3 odometry delta; exact for any constant
            # rigid offset between the odometry and map frames, but its
            # position prediction depends on the odometry orientation
            dV = np.linalg.inv(h['V']) @ V
            P = h['A'] @ dV
            dist = float(np.linalg.norm(dV[:3, 3]))
            ang = float(np.linalg.norm(_log6(dV)[:3]))
        else:
            # calibrated form: position advances by the odometry translation
            # delta mapped into the map frame, so the position prediction
            # never depends on the odometry orientation
            d_map = (V[:3, 3] - h['V'][:3, 3]) @ X_VIO_M.T
            P = h['A'].copy()
            P[:3, 3] = h['A'][:3, 3] + d_map
            P[:3, :3] = h['A'][:3, :3] @ (np.linalg.inv(h['V'][:3, :3]) @ V[:3, :3])
            dist = float(np.linalg.norm(d_map))
            dR = np.linalg.inv(h['V'][:3, :3]) @ V[:3, :3]
            ang = float(np.linalg.norm(cv2.Rodrigues(dR.astype(np.float64))[0]))
        q = np.diag([(0.05 * ang + 0.02) ** 2] * 3 + [(0.08 * dist + 0.03) ** 2] * 3)
        # the VIO delta carries drift that motion terms do not model: a hypothesis
        # long without an accepted update must widen, or correct measurements
        # start failing the gate and the filter deadlocks
        dt = 0.0 if h['t'] is None else max(0.0, (t - h['t']) / 1e9)
        q += np.diag([(0.01 * dt) ** 2] * 3 + [(X_Q_TIME * dt) ** 2] * 3)
        return P, h['Sigma'] + q, dist

    def _xg_chi(self, h, M, V, t):
        P, Sigp, dist = self._xg_predict(h, V, t)
        r = _log6(np.linalg.inv(P) @ M)
        Sm = np.diag([0.05 ** 2] * 3 + [(0.30 + 0.10 * dist) ** 2] * 3)
        return P, Sigp, float(r @ np.linalg.solve(Sigp + Sm, r)), r, Sm

    def _xg_merge_prune(self):
        i = 0
        while i < len(self._x_hyps):
            j = i + 1
            while j < len(self._x_hyps):
                if np.linalg.norm(self._x_hyps[i]['A'][:3, 3] - self._x_hyps[j]['A'][:3, 3]) < X_MERGE_R:
                    a, b = self._x_hyps[i], self._x_hyps[j]
                    keep, drop = (a, b) if a['n_acc'] * a['w'] >= b['n_acc'] * b['w'] else (b, a)
                    keep['w'] += drop['w']
                    # dicts hold numpy arrays: list.remove's == would raise
                    self._x_hyps = [h for h in self._x_hyps if h is not drop]
                    continue
                j += 1
            i += 1
        tot = sum(h['w'] for h in self._x_hyps) or 1.0
        self._x_hyps = [h for h in self._x_hyps if h['w'] / tot >= X_PRUNE_W or len(self._x_hyps) == 1]

    def _x_gmm(self, M: np.ndarray, t_ns: int):
        """Run a PnP measurement (camera c2w in map) through the hypothesis
        set — see the module comment for the init/update/compete rules.
        Returns the pose to publish, or None until init settles."""
        V = self.latest_odom_pose
        if V is None:
            return None
        if not self._x_hyps:
            buf = self._x_buf
            buf.append((M, V, t_ns))
            if len(buf) < self._X_INIT_K:
                return None
            pts = np.stack([m[:3, 3] for m, _, _ in buf])
            remaining = list(range(len(buf)))
            clusters = []
            while remaining and len(clusters) < X_MAX_HYP:
                best_c = []
                for s in remaining:
                    d = np.linalg.norm(pts[remaining] - pts[s], axis=1)
                    c = [remaining[i] for i in np.where(d < 1.0)[0]]
                    if len(c) > len(best_c):
                        best_c = c
                if len(best_c) < 2:
                    break
                clusters.append(best_c)
                remaining = [o for o in remaining if o not in set(best_c)]
            if not clusters:
                buf.pop(0)                      # no >=2-consistent cluster: slide
                return None
            self._x_hyps = [self._xg_new_hyp(buf[c[0]][0], buf[c[0]][1], w=float(len(c)), t=buf[c[0]][2]) for c in clusters]
            tot = sum(h['w'] for h in self._x_hyps)
            for h in self._x_hyps:
                h['w'] /= tot
            self._x_buf = []
            self._x_all_reject = 0
            print(f"[X] init {len(self._x_hyps)} hyps w={[round(h['w'], 2) for h in self._x_hyps]}")
            return self._x_hyps[0]['A']

        results = [self._xg_chi(h, M, V, t_ns) for h in self._x_hyps]
        chis = [res[2] for res in results]
        acc = [i for i, c in enumerate(chis) if c <= X_CHI2_THRESHOLD]
        if acc:
            self._x_all_reject = 0
            for i, h in enumerate(self._x_hyps):
                if i in acc:
                    P, Sigp, chi, r, Sm = results[i]
                    kk = np.diag(Sigp) / np.diag(Sigp + Sm)      # diagonal Kalman gain
                    h['A'] = P @ _exp6(kk * r)
                    h['Sigma'] = np.diag(np.diag(Sigp) * (1 - kk))
                    h['V'] = V
                    h['t'] = t_ns
                    h['n_acc'] += 1
                    h['w'] *= np.exp(-chi / (2.0 * X_CHI2_THRESHOLD))
                else:
                    h['w'] *= X_HYP_PENALTY
        else:
            self._x_all_reject += 1
            if self._x_all_reject >= X_SPAWN_AFTER:
                w_spawn = max(h['w'] for h in self._x_hyps)
                if len(self._x_hyps) >= X_MAX_HYP:
                    self._x_hyps.pop(int(np.argmin([h['w'] for h in self._x_hyps])))
                self._x_hyps.append(self._xg_new_hyp(M, V, w=w_spawn, t=t_ns))
                print(f"[X] unanimous reject x{X_SPAWN_AFTER} -> spawn new hyp (w={w_spawn:.3f})")
                self._x_all_reject = 0
            elif self._x_all_reject >= X_REOPEN_AFTER:
                # fuse: nothing accepts for a long stretch - reset the covariances
                # so the gates reopen on the next plausible measurement
                for h in self._x_hyps:
                    h['Sigma'] = np.diag([0.01, 0.01, 0.01, 0.05, 0.05, 0.05])
                print(f"[X] unanimous reject x{X_REOPEN_AFTER} -> reopen gates")
        best_i = int(np.argmax([h['w'] for h in self._x_hyps]))
        best_acc = best_i in acc
        self._xg_merge_prune()
        best = max(self._x_hyps, key=lambda h: h['w'])
        tot = sum(h['w'] for h in self._x_hyps) or 1.0
        if len(self._x_hyps) > 1 or not best_acc:
            print(f"[X] n={len(self._x_hyps)} w={[round(h['w'] / tot, 2) for h in self._x_hyps]} "
                  f"best_acc={best_acc} n_acc={best['n_acc']}")
        P_best, _, _ = self._xg_predict(best, V, t_ns)
        return best['A'] if best_acc else P_best

    def save_relocalization_poses(self):
        if self._save_completed:
            self.get_logger().info("Relocalization data already saved, skipping duplicate save")
            return

        print("saving localization data...")
        self.continuous_odom_recorder.save_to_disk()

        if len(self.relocalization_poses) == 0:
            self.get_logger().warning("No relocalization poses found - not saving")
            return

        np.save(f"{self.tinynav_db_path}/relocalization_poses.npy", self.relocalization_poses, allow_pickle=True)
        np.save(f"{self.tinynav_db_path}/relocalization_pose_weights.npy", self.relocalization_pose_weights, allow_pickle=True)
        np.save(f"{self.tinynav_db_path}/failed_relocalizations.npy", self.failed_relocalizations, allow_pickle=True)
        np.save(f"{self.tinynav_db_path}/poses.npy", self.pose_graph_used_pose, allow_pickle=True)

        logger.info(f"Saved {len(self.relocalization_poses)} relocalization poses to {self.tinynav_db_path}")
        logger.info(f"Failed relocalizations count: {len(self.failed_relocalizations)}")

        self._save_completed = True

    def destroy_node(self):
        try:
            self.save_relocalization_poses()
            self.nav_temp_db.close()
            self.db.close()
            super().destroy_node()
        except Exception:
            logger.debug("Node cleanup failed; resources may already be freed", exc_info=True)


    def compute_transform_from_map_to_odom(self):
        """Fit the latest map-to-odometry observations with robust batch optimization."""
        observations = []
        for timestamp, pose in self.relocalization_poses.items():
            if timestamp in self.pose_graph_used_pose:
                observation = self.pose_graph_used_pose[timestamp] @ np.linalg.inv(pose)
                observations.append((observation, self.relocalization_pose_weights[timestamp]))
        observations = select_fusion_constraints(observations)
        if not observations:
            return

        graph = gtsam.NonlinearFactorGraph()
        for pose, weight in observations:
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("Relocalization weight must be positive and finite")
            gaussian = gtsam.noiseModel.Isotropic.Sigma(6, 1.0 / (10.0 * weight))
            robust = gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Cauchy.Create(5.0), gaussian
            )
            graph.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(pose), robust))

        initial_pose = np.eye(4) if self.T_from_map_to_odom is None else self.T_from_map_to_odom
        initial = gtsam.Values()
        initial.insert(0, gtsam.Pose3(initial_pose))
        self.T_from_map_to_odom = (
            gtsam.LevenbergMarquardtOptimizer(graph, initial).optimize().atPose3(0).matrix()
        )

    def _publish_global_plan(self, paths_in_map: np.ndarray):
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "map"
        for x, y, z in paths_in_map:
            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = z
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)
        self.global_plan_pub.publish(path_msg)

    def publish_nav_progress(self, percent, path_remaining_m, path_total_m, estimated_remaining_s):
        self.nav_progress_pub.publish(String(data=json.dumps({
            "poi_index": self.poi_index,
            "percent": percent,
            "path_remaining_m": path_remaining_m,
            "path_total_m": path_total_m,
            "estimated_remaining_s": estimated_remaining_s,
        })))

    def update_leg_progress(self, remaining_length):
        now = time.time()
        if self._leg_initial_length is None:
            self._leg_initial_length = remaining_length
            self._leg_start_time = now

        covered = self._leg_initial_length - remaining_length
        elapsed = now - self._leg_start_time
        if covered > 0.1 and elapsed > 1.0:
            self._speed_estimate = covered / elapsed

        initial = self._leg_initial_length
        percent = max(0.0, min(100.0, covered / initial * 100.0)) if initial > 0 else 0.0
        estimated_remaining_s = remaining_length / self._speed_estimate if self._speed_estimate else -1.0
        return percent, estimated_remaining_s

    def nav_target_timer_callback(self):
        if (
            self.poi_index < 0
            or self.poi_index >= len(self.pois)
            or self.T_from_map_to_odom is None
            or self.latest_odom_pose is None
        ):
            self.get_logger().info(
                f"[nav_timer] skip: poi_index={self.poi_index}, "
                f"n_pois={len(self.pois)}, "
                f"T={'set' if self.T_from_map_to_odom is not None else 'None'}, "
                f"odom={'set' if self.latest_odom_pose is not None else 'None'}"
            )
            return

        pose_in_map = np.linalg.inv(self.T_from_map_to_odom) @ self.latest_odom_pose
        self.current_pose_in_map_pub.publish(np2msg(pose_in_map, self.get_clock().now().to_msg(), "world", "map"))

        poi = self.pois[self.poi_index]
        pos = pose_in_map[:3, 3]

        if poi_reached(poi, pos):
            if self._leg_initial_length is not None:
                self.publish_nav_progress(100.0, 0.0, round(self._leg_initial_length, 2), 0.0)
            self.poi_index += 1
            self._leg_initial_length = None
            self._leg_start_time = None
            self._speed_estimate = None
            self.cached_nav_path_in_map = None
            self.cached_nav_path_poi_index = -1
            self.poi_change_pub.publish(np2msg(np.eye(4), self.get_clock().now().to_msg(), "world", "map"))
            if self.poi_index >= len(self.pois) and not self._nav_completed:
                self._nav_completed = True
                self.get_logger().info("All POIs have been visited, nav done")
                self.nav_done_pub.publish(Bool(data=True))
            return

        needs_replan = (
            self.cached_nav_path_in_map is None
            or self.cached_nav_path_poi_index != self.poi_index
        )
        if not needs_replan:
            paths = self.cached_nav_path_in_map
            closest_idx = int(np.argmin(np.linalg.norm(paths[:, :2] - pos[:2], axis=1)))
            if np.linalg.norm(paths[closest_idx, :2] - pos[:2]) > 0.5:
                needs_replan = True

        if needs_replan:
            paths = self.generate_nav_path_in_map(pose_in_map=pose_in_map, target_poi=poi)
            if paths is not None:
                self.cached_nav_path_in_map = paths
                self.cached_nav_path_poi_index = self.poi_index
            else:
                self.cached_nav_path_in_map = None
                self.cached_nav_path_poi_index = -1
                return

        paths = self.cached_nav_path_in_map
        self._publish_global_plan(paths)
        closest_idx = int(np.argmin(np.linalg.norm(paths[:, :2] - pos[:2], axis=1)))

        remaining_length = sum(
            np.linalg.norm(paths[i + 1] - paths[i])
            for i in range(closest_idx, len(paths) - 1)
        ) if closest_idx < len(paths) - 1 else 0.0

        percent, estimated_remaining_s = self.update_leg_progress(remaining_length)

        self.publish_nav_progress(round(percent, 1), round(remaining_length, 2),
                                  round(self._leg_initial_length, 2), round(estimated_remaining_s, 1))

        target_position = select_target_position(paths, closest_idx, pos)

        T = self.latest_odom_pose @ np.linalg.inv(pose_in_map)
        target_position_in_odom = T[:3, :3] @ target_position + T[:3, 3]
        dummy_pose = np.eye(4)
        dummy_pose[:3, 3] = target_position_in_odom
        self.target_pose_pub.publish(np2msg(dummy_pose, self.get_clock().now().to_msg(), "world", "camera"))
        self.tf_broadcaster.sendTransform(np2tf(T, self.get_clock().now().to_msg(), "world", "map"))

    def generate_nav_path_in_map(self, pose_in_map: np.ndarray, target_poi: np.ndarray) -> np.ndarray:
        dummy_poi_pose = np.eye(4)
        dummy_poi_pose[:3, 3] = target_poi
        self.poi_pub.publish(np2msg(dummy_poi_pose, self.get_clock().now().to_msg(), "world", "map"))
        occupancy_map_origin = self.occupancy_map_meta[:3]
        resolution = self.occupancy_map_meta[3]
        start_idx = np.array([
            int((pose_in_map[0, 3] - occupancy_map_origin[0]) / resolution),
            int((pose_in_map[1, 3] - occupancy_map_origin[1]) / resolution),
            int((pose_in_map[2, 3] - occupancy_map_origin[2]) / resolution)
        ], dtype=np.int32)
        poi_goal_idx = np.array([
            int((target_poi[0] - occupancy_map_origin[0]) / resolution),
            int((target_poi[1] - occupancy_map_origin[1]) / resolution),
            int((target_poi[2] - occupancy_map_origin[2]) / resolution)
        ], dtype=np.int32)

        # POI z comes from where the editor clicked and often sits below the
        # grid floor (z=-1.66 on a floor at -1.45): the costmap is 2D-slice
        # semantics, so clamp the z cell instead of silently dropping a goal
        # whose (x, y) is perfectly fine.
        start_idx[2] = int(np.clip(start_idx[2], 0, self.occupancy_map.shape[2] - 1))
        poi_goal_idx[2] = int(np.clip(poi_goal_idx[2], 0, self.occupancy_map.shape[2] - 1))

        oob = (
            start_idx[0] < 0
            or start_idx[0] >= self.occupancy_map.shape[0]
            or start_idx[1] < 0
            or start_idx[1] >= self.occupancy_map.shape[1]
            or start_idx[2] < 0
            or start_idx[2] >= self.occupancy_map.shape[2]
            or poi_goal_idx[0] < 0
            or poi_goal_idx[0] >= self.occupancy_map.shape[0]
            or poi_goal_idx[1] < 0
            or poi_goal_idx[1] >= self.occupancy_map.shape[1]
            or poi_goal_idx[2] < 0
            or poi_goal_idx[2] >= self.occupancy_map.shape[2]
        )
        if oob:
            self.get_logger().warning(
                f"[navpath] bounds: start_idx={tuple(start_idx)} goal_idx={tuple(poi_goal_idx)} "
                f"pose={np.round(pose_in_map[:3, 3], 2).tolist()} poi={np.round(target_poi, 2).tolist()} "
                f"origin={np.round(occupancy_map_origin, 2).tolist()} shape={self.occupancy_map.shape}"
            )
            return None
        sdf_start_path = search_close_to_sdf_map(start_idx, self.sdf_map, self.occupancy_map, 0.2)
        sdf_goal_path = search_close_to_sdf_map(poi_goal_idx, self.sdf_map, self.occupancy_map, 0.2)
        if not sdf_start_path or not sdf_goal_path:
            self.get_logger().warning(
                f"[navpath] close search empty: start={tuple(start_idx)} len={len(sdf_start_path)} "
                f"goal={tuple(poi_goal_idx)} len={len(sdf_goal_path)} "
                f"sdf[start]={float(self.sdf_map[tuple(start_idx)]):.2f} sdf[goal]={float(self.sdf_map[tuple(poi_goal_idx)]):.2f} "
                f"occ[start]={int(self.occupancy_map[tuple(start_idx)])} occ[goal]={int(self.occupancy_map[tuple(poi_goal_idx)])}"
            )
            return None
        sdf_start_sdf = sdf_start_path[-1]
        sdf_goal_sdf = sdf_goal_path[-1]
        path_sdf = search_within_sdf_map(sdf_start_sdf, sdf_goal_sdf, self.sdf_map, self.occupancy_map, resolution)
        if len(path_sdf) == 0:
            self.get_logger().warning(
                f"[navpath] within search empty: start={tuple(sdf_start_sdf)} goal={tuple(sdf_goal_sdf)}"
            )
            return None
        path = sdf_start_path + path_sdf + sdf_goal_path[::-1]
        self.get_logger().info(
            f"[navpath] ok: close_start={len(sdf_start_path)} within={len(path_sdf)} "
            f"close_goal={len(sdf_goal_path)} total={len(path)}"
        )
        converted_path = np.array(path) * resolution + occupancy_map_origin
        return converted_path

def main(args=None):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(filename)s:%(lineno)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    rclpy.init(args=args)
    parser = argparse.ArgumentParser()
    parser.add_argument("--tinynav_db_path", type=str, default="tinynav_temp")
    parser.add_argument("--tinynav_map_path", type=str, required=True)
    parser.add_argument("--feature_matcher", choices=("lightglue", "flexglue"), default="lightglue")
    parser.add_argument("--verbose_timer", action="store_true", default=True, help="Enable verbose timer output")
    parser.add_argument("--no_verbose_timer", dest="verbose_timer", action="store_false", help="Disable verbose timer output")
    parser.add_argument(
        "--loop-closure", action=argparse.BooleanOptionalAction, default=True,
        help="Enable loop closure within the navigation trajectory.",
    )
    parsed_args, _unknown_args = parser.parse_known_args(sys.argv[1:])
    node = MapNode(tinynav_db_path=parsed_args.tinynav_db_path,
                   tinynav_map_path=parsed_args.tinynav_map_path,
                   verbose_timer=parsed_args.verbose_timer,
                   loop_closure=parsed_args.loop_closure,
                   feature_matcher=parsed_args.feature_matcher)

    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
