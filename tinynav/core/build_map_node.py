import asyncio
import glob
import logging
import os
import shelve
import shutil
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from math import inf
from typing import Literal

import cv2
import einops
import gtsam
import numpy as np
import rclpy
import tyro
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import Odometry, Path
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosgraph_msgs.msg import Clock
from rosidl_runtime_py.utilities import get_message
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2
from std_msgs.msg import Bool, ColorRGBA, Float32, Header
from tabulate import tabulate
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster
from tqdm import tqdm
from visualization_msgs.msg import Marker, MarkerArray

from tinynav.core.atomic_write import fsync_tree
from tinynav.core.flexglue import FlexGlueTRT
from tinynav.core.math_utils import (
    depth_to_cloud,
    estimate_pose,
    matrix_to_quat,
    msg2np,
    tf2np,
)
from tinynav.core.models_trt import Dinov2TRT, LightGlueTRT, SigLIPTRT, SuperPointTRT
from tinynav.core.planning_node import run_raycasting_loopy
from tinynav.core.semantic_retrieval import normalize_embedding
from tinynav.core.vlad import compute_vlad, train_vocabulary_streaming
from tool.video_db import VideoDB

logger = logging.getLogger(__name__)


#: Depth is stored in whole millimetres; 0 means no depth, as `disparity_to_depth` writes it.
DEPTH_SCALE = np.float32(1000.0)
_DEPTH_MAX_MM = np.iinfo(np.uint16).max
#: The uint16 millimetres are stored lz4-compressed under this tag: losslessly, about 0.56x of
#: the plain uint16 on Go2 maps (386 vs 688 KB a 640x544 keyframe, decode +0.2 ms on Orin).
#: A packed entry is a dict, so code that predates it fails where it uses the depth rather than
#: reading mm as m.
DEPTH_LZ4 = 'u16mm-lz4'


def _lz4_frame():
    """lz4.frame, imported where a depth is packed or unpacked, so a reader without it still opens
    a map whose depths are not packed. A missing lz4 is an error, never a silent other format."""
    try:
        import lz4.frame
    except ImportError as e:
        raise ImportError(f"map depths are stored lz4-compressed ({DEPTH_LZ4!r}) but the lz4 module is "
                          "missing: install tinynav's dependencies (pip install lz4)") from e
    return lz4.frame


@dataclass(frozen=True)
class BuildMapArgs:
    bag_file: str = "tinynav_db"
    map_save_path: str = "tinynav_db"
    play_rate: float = 1.0
    verbose_timer: bool = True
    # Minimum growth in keyframe count before full TF and trajectory publication.
    # Mirrors COLMAP IncrementalPipeline::ba_global_frames_ratio (default 1.1).
    global_frames_ratio: float = 1.1
    feature_matcher: Literal["lightglue", "flexglue"] = "lightglue"
    # With flexglue: store each keyframe's description compactly (flexglue.COMPACT_KEY)
    # rather than in full; loop closures then match on the compact form.
    flexglue_compact: bool = False
    # Keep the RGB video (rgb_images_db). Nothing a map is navigated with reads it; the colmap/NeRF
    # export, bundle adjustment and clean_keyframes do. Off unless TINYNAV_MAP_SAVE_RGB=1, for a
    # rig whose launcher passes no flag but keeps its maps' RGB.
    save_rgb: bool = os.environ.get("TINYNAV_MAP_SAVE_RGB", "0") == "1"


#: The intrinsics the build reads (the Looper bridge republishes the left camera's here).
CAMERA_INFO_TOPIC = '/camera/camera/infra2/camera_info'


class MapBuildError(RuntimeError):
    """What the replay gathered cannot make a map; the message says why. The process then
    exits 2 with that message as its last ERROR line, and saves no map (the replay's
    stores and videos stay where they were written)."""


def check_buildable(K, keyframes: int) -> None:
    """Raise `MapBuildError` when there is nothing to save: no intrinsics, or no keyframe."""
    if K is None:
        raise MapBuildError(
            f"no camera intrinsics: no CameraInfo reached {CAMERA_INFO_TOPIC} "
            "(does the bag record the camera's camera_info?) -- no map was saved")
    if keyframes == 0:
        raise MapBuildError(
            "0 keyframes: no keyframe image, odometry, depth and colour frame lined up "
            "(does the bag record the colour stream?) -- no map was saved")


def check_global_frames_ratio(num_frames: int, prev_num_frames: int, frames_ratio: float) -> bool:
    """Return whether to publish the global map, using COLMAP's frames-ratio rule.

    Adapted from COLMAP ``IncrementalPipeline::CheckRunGlobalRefinement`` (frames branch only):
    ``NumRegFrames() >= ba_global_frames_ratio * ba_prev_num_reg_frames``.

    Here ``num_frames`` is the current keyframe count and ``prev_num_frames`` is the count at the
    last publication. Set ``frames_ratio`` to 1.0 to publish on every keyframe.
    """
    return num_frames >= frames_ratio * prev_num_frames


@dataclass
class StageStats:
    count: int = 0
    total_s: float = 0.0
    min_s: float = inf
    max_s: float = 0.0

    def record(self, duration_s: float) -> None:
        self.count += 1
        self.total_s += duration_s
        self.min_s = min(self.min_s, duration_s)
        self.max_s = max(self.max_s, duration_s)


class StageTimer:
    def __init__(self, verbose_logger: Callable[[str], None] | None = None):
        self._stats: dict[str, StageStats] = {}
        self.verbose_logger = verbose_logger

    def record(self, name: str, duration_s: float) -> None:
        if name not in self._stats:
            self._stats[name] = StageStats()
        self._stats[name].record(duration_s)
        if self.verbose_logger is not None:
            self.verbose_logger(f"[{name}] Elapsed time: {duration_s * 1000:.0f} ms")

    @contextmanager
    def timed(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, time.perf_counter() - t0)

    def log_summary(self, log_fn: Callable[[str], None]) -> None:
        if not self._stats:
            log_fn("No stage timing data collected.")
            return

        grand_total = sum(s.total_s for s in self._stats.values())
        rows = []
        for name, stats in sorted(self._stats.items(), key=lambda item: -item[1].total_s):
            mean_s = stats.total_s / stats.count if stats.count else 0.0
            min_ms = stats.min_s * 1000 if stats.count else 0.0
            pct = (100.0 * stats.total_s / grand_total) if grand_total > 0 else 0.0
            rows.append([
                name,
                stats.count,
                round(stats.total_s, 3),
                round(mean_s * 1000, 1),
                round(min_ms, 1),
                round(stats.max_s * 1000, 1),
                round(pct, 1),
            ])

        table = tabulate(
            rows,
            headers=["stage", "count", "total_s", "mean_ms", "min_ms", "max_ms", "pct"],
            tablefmt="simple",
        )
        note = "pct is each stage total_s / sum of all stage totals (non-overlapping leaf stages)"
        log_fn(
            f"=== Build map stage timing ===\n{table}\n"
            f"Grand total: {round(grand_total, 3)} s ({note})"
        )


def z_value_to_color(z, z_min, z_max):
    color = ColorRGBA(r=0.0, g=0.0, b=0.0, a=1.0)
    normalized_z = (z - z_min) / (z_max - z_min)
    if normalized_z < 0.25:
        color.g = normalized_z * 4.0
        color.b = 1.0
    elif normalized_z < 0.5:
        color.g = 1.0
        color.b = 1.0 - (normalized_z - 0.25) * 4.0
    elif normalized_z < 0.75:
        color.r = (normalized_z - 0.5) * 4.0
        color.g = 1.0
    else:
        color.r = 1.0
        color.g = 1.0 - (normalized_z - 0.75) * 4.0
    return color

def merge_local_into_global(global_grid:np.ndarray, global_origin:np.ndarray, local_grid:np.ndarray, local_origin:np.ndarray, resolution:float) -> tuple[np.ndarray, np.ndarray]:
    """
    Merge a local grid into a global grid.
    """
    resolution_half = np.array([resolution / 2.0, resolution / 2.0, resolution / 2.0], dtype=np.float32)
    local_origin_offset = ((local_origin - global_origin + resolution_half) / resolution).astype(np.int32)
    global_grid[local_origin_offset[0]:local_origin_offset[0] + local_grid.shape[0],
                local_origin_offset[1]:local_origin_offset[1] + local_grid.shape[1],
                local_origin_offset[2]:local_origin_offset[2] + local_grid.shape[2]] += local_grid

    return global_grid, global_origin

def pose_graph_estimate(isam):
    values = isam.calculateEstimate()
    return {int(key): values.atPose3(key).matrix() for key in sorted(values.keys())}


def refine_pose_graph(isam, max_iterations=50):
    previous = pose_graph_estimate(isam)
    for _ in range(max_iterations):
        isam.update()
        current = pose_graph_estimate(isam)
        change = max((np.linalg.norm(gtsam.Pose3.Logmap(
            gtsam.Pose3(previous[t]).between(gtsam.Pose3(current[t]))))
            for t in current), default=0.0)
        previous = current
        if change < 1e-7:
            break
    return previous


def find_loop(target_embedding:np.ndarray, embeddings:np.ndarray, loop_similarity_threshold:float, loop_top_k:int) -> list[tuple[int, float]]:
    if len(embeddings) == 0:
        return []
    similarity_array = einops.einsum(target_embedding, embeddings, "d, n d -> n")
    top_k_indices = np.argsort(similarity_array, axis = 0)
    loop_list = []
    for idx in top_k_indices:
        if similarity_array[idx] > loop_similarity_threshold:
            loop_list.append((idx, similarity_array[idx]))
    return loop_list[-loop_top_k:]

def generate_occupancy_map(poses, db, K, baseline, resolution = 0.1, step = 100, stage_timer: StageTimer | None = None):
    """
        Generate a occupancy grid map from the depth images.
        The occupancy grid map is a 3D grid with the following values:
            0 : Unknown
            1 : Free
            2 : Occupied
    """
    raycast_shape = (100, 100, 20)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    odom_pose_min_position = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
    odom_pose_max_position = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
    for odom_pose in poses.values():
        odom_translation = odom_pose[:3, 3]
        odom_pose_min_position = np.minimum(odom_pose_min_position, odom_translation)
        odom_pose_max_position = np.maximum(odom_pose_max_position, odom_translation)
    odom_pose_min_position = np.floor(odom_pose_min_position / resolution) * resolution
    odom_pose_max_position = np.ceil(odom_pose_max_position / resolution) * resolution
    global_grid_shape = np.ceil(
        (odom_pose_max_position - odom_pose_min_position) / resolution + np.array(raycast_shape)
    ).astype(np.int32)
    print(f"global_grid_shape : {global_grid_shape}")
    global_origin = odom_pose_min_position - 0.5 * np.array(raycast_shape) * resolution
    global_grid = np.zeros(global_grid_shape, dtype=np.float32)

    odom_positions = []

    def _raycast_all_poses():
        nonlocal global_grid, global_origin
        for timestamp, odom_pose in tqdm(poses.items()):
            depth, _, _, _, _ = db.get_depth_embedding_features_images(timestamp)
            odom_translation = odom_pose[:3, 3]
            local_origin = np.floor(odom_translation / resolution) * resolution - 0.5 * np.array(raycast_shape) * resolution
            local_grid = run_raycasting_loopy(depth, odom_pose, raycast_shape, fx, fy, cx, cy, local_origin, step, resolution, filter_ground = True)
            global_grid, global_origin = merge_local_into_global(global_grid, global_origin, local_grid, local_origin, resolution)
            odom_positions.append(odom_pose[:3, 3])

    if stage_timer is not None:
        with stage_timer.timed("occupancy_raycast"):
            _raycast_all_poses()
    else:
        _raycast_all_poses()

    voxels = int(np.prod(global_grid_shape))
    print(
        "[generate_occupancy_map] SDF stage params: "
        f"resolution={resolution}, step={step}, "
        f"num_poses={len(odom_positions)}, global_grid_shape={tuple(global_grid_shape.tolist())}, "
        f"global_origin={global_origin.tolist()}, voxels={voxels}"
    )

    # Distance to the nearest odom seed. A full-grid EDT gives the same answer but
    # allocates ~72 bytes per voxel (int32 feature transform + float64 temporaries),
    # which is what OOMs a large site: 145M voxels needs ~10GB. The seeds are a few
    # thousand points, so query them with a KD-tree, a slab of voxels at a time.
    def _compute_sdf():
        if len(odom_positions) == 0:
            return np.full(global_grid_shape, np.inf, dtype=np.float32)
        odom_positions_np = np.asarray(odom_positions, dtype=np.float32)
        seed_indices = np.rint((odom_positions_np - global_origin) / resolution).astype(np.int32)
        seed_indices = np.clip(seed_indices, 0, global_grid_shape - 1)
        # Seeds snapped to voxel centres, in the same index-space metric the EDT used.
        tree = cKDTree(np.unique(seed_indices, axis=0).astype(np.float64) * resolution)

        nx, ny, nz = (int(n) for n in global_grid_shape)
        sdf = np.empty((nx, ny, nz), dtype=np.float32)
        ys = np.arange(ny, dtype=np.float32) * resolution
        zs = np.arange(nz, dtype=np.float32) * resolution
        # ~1M query points per slab: measured, the whole stage then costs ~6 bytes per voxel,
        # against ~72 for the EDT, and runs no slower.
        slab = max(1, int(1_000_000 // max(1, ny * nz)))
        for x0 in range(0, nx, slab):
            xs = np.arange(x0, min(x0 + slab, nx), dtype=np.float32) * resolution
            points = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1).reshape(-1, 3)
            distances, _ = tree.query(points, workers=-1)
            sdf[x0:x0 + len(xs)] = distances.reshape(len(xs), ny, nz).astype(np.float32)
        return sdf

    if stage_timer is not None:
        with stage_timer.timed("occupancy_sdf"):
            sdf_map = _compute_sdf()
    else:
        sdf_map = _compute_sdf()

    # 0 is the unknown.
    grid_type = np.zeros_like(global_grid, dtype=np.uint8)

    grid_type[global_grid > 0] = 2  # Occupied
    grid_type[global_grid < 0] = 1  # Free
    del global_grid  # nothing below reads it, and it is 4 bytes per voxel

    x_y_plane = np.max(grid_type, axis=2)
    x_y_plane_image = np.zeros_like(x_y_plane, dtype=np.float32)
    x_y_plane_image[x_y_plane == 2] = 1.0
    x_y_plane_image[x_y_plane == 1] = 0.5
    x_y_plane_image = (x_y_plane_image * 255).astype(np.uint8)
    return grid_type, global_origin, x_y_plane_image, sdf_map

def shelf_files(path: str) -> list:
    """The files of the shelf at `path`: dbm backends use either one file or a set of sidecars."""
    return [path + suffix for suffix in ("", ".db", ".dat", ".dir", ".bak", ".pag")
            if os.path.isfile(path + suffix)]


class IntKeyShelf:
    def __init__(self, filename, *, defer_create=False, flag='c'):
        self._pending_path = filename if defer_create else None
        self.db = shelve.Shelf({}) if defer_create else shelve.open(filename, flag=flag)

    def __getitem__(self, key: int):
        return self.db[str(key)]

    def __setitem__(self, key: int, value):
        if self._pending_path is not None:
            self.db = shelve.open(self._pending_path)
            self._pending_path = None
        self.db[str(key)] = value

    def __delitem__(self, key: int):
        del self.db[str(key)]

    def __contains__(self, key: int):
        return str(key) in self.db

    def keys(self):
        return [int(k) for k in self.db]

    def close(self):
        self.db.close()


class DepthShelf(IntKeyShelf):
    """The depths shelf. Stores what `TinyNavDB.pack_depth` makes of a depth and reads any
    entry -- packed, plain uint16 mm or a legacy float32 -- back as float32 metres, so whoever
    reads `TinyNavDB.depths` directly gets metres too."""

    def __getitem__(self, key: int):
        return TinyNavDB.decode_depth(super().__getitem__(key))

    def __setitem__(self, key: int, value):
        super().__setitem__(key, TinyNavDB.pack_depth(value))


class OdomPoseRecorder:
    """
    Utility class to record continuous odometry data to disk.
    Saves timestamp-pose pairs for later timestamp-based queries.
    """

    def __init__(self, save_path: str, prefix: str = "poses"):
        self.save_path = save_path
        self.prefix = prefix
        self.file_save_path = os.path.join(save_path, f"{prefix}_continuous_odom.npy")
        self.poses: dict[int, np.ndarray] = {}  # timestamp_ns -> 4x4 pose matrix

        os.makedirs(save_path, exist_ok=True)

    def record_odometry_msg(self, odom_msg: Odometry) -> None:
        timestamp_ns = int(odom_msg.header.stamp.sec * 1e9) + int(
            odom_msg.header.stamp.nanosec
        )
        pose_matrix = msg2np(odom_msg)
        self.poses[timestamp_ns] = pose_matrix

    def save_to_disk(self) -> None:
        if not self.poses:
            logger.warning(f"No continuous odom poses to save for {self.prefix}")
            return

        logger.info(f"{self.prefix}: Saved {len(self.poses)} continuous odom poses")
        # Create a copy of the dict for saving to avoid any typing issues
        poses_to_save = dict(self.poses)
        np.save(self.file_save_path, poses_to_save, allow_pickle=True)  # type: ignore

        logger.info(f"Saved {len(self.poses)} poses to {self.file_save_path}")

    def load_from_disk(self) -> bool:
        if not os.path.exists(self.file_save_path):
            logger.warning(f"Pose file not found: {self.file_save_path}")
            return False

        try:
            self.poses = np.load(self.file_save_path, allow_pickle=True).item()
            logger.info(
                f"[PoseRecorder] Loaded {len(self.poses)} poses from {self.file_save_path}"
            )
            return True
        except Exception:
            logger.exception(f"Failed to load poses from {self.file_save_path}")
            return False

    def clear(self) -> None:
        self.poses.clear()


class TinyNavDB:
    """Keyframe storage. Depth is exposed in metres and descriptors retain their dtype."""

    def __init__(self, map_save_path:str, is_scratch:bool = True, save_rgb:bool = True):
        if is_scratch:
            _lz4_frame()  # a writer packs every depth: fail before opening anything, not at its first keyframe
        self.map_save_path = map_save_path
        self.is_scratch = is_scratch
        mode = "write" if is_scratch else "read"
        self.infra1_video_db = VideoDB(
            dir_path=f"{map_save_path}/infra1_images_db",
            mode=mode,
            fps=30,
        )
        # A writer that keeps no RGB has no rgb_video_db; a reader always has one (empty when the map has none).
        self.rgb_video_db = None
        if save_rgb or not is_scratch:
            self.rgb_video_db = VideoDB(
                dir_path=f"{map_save_path}/rgb_images_db",
                mode=mode,
                fps=30,
            )
        else:
            shutil.rmtree(f"{map_save_path}/rgb_images_db", ignore_errors=True)
        if is_scratch:
            for db_file in glob.glob(f"{map_save_path}/*.db"):
                os.remove(db_file)
        self.features = IntKeyShelf(f"{map_save_path}/features")
        self.embeddings = IntKeyShelf(f"{map_save_path}/embeddings")
        self.semantic_embeddings = IntKeyShelf(f"{map_save_path}/semantic_embeddings")
        self.vlad_descriptors = IntKeyShelf(f"{map_save_path}/vlad_descriptors")
        self.patch_tokens = IntKeyShelf(f"{map_save_path}/patch_tokens",
                                        defer_create=not is_scratch and not self._patch_token_files())
        self.depths = DepthShelf(f"{map_save_path}/depths")
        self.metadata = shelve.open(f"{map_save_path}/metadata")

    @staticmethod
    def encode_depth(depth: np.ndarray) -> np.ndarray:
        """Metres (float) to uint16 millimetres, half of float32's size. Non-finite, <= 0
        and out-of-range depths become 0. Exact for depth already on a mm grid (Looper's)."""
        mm = np.rint(np.asarray(depth, dtype=np.float64) * float(DEPTH_SCALE))
        mm = np.where(np.isfinite(mm) & (mm > 0) & (mm <= _DEPTH_MAX_MM), mm, 0)
        return mm.astype(np.uint16)

    @staticmethod
    def is_packed_depth(stored) -> bool:
        return isinstance(stored, dict) and stored.get('codec') == DEPTH_LZ4

    @staticmethod
    def pack_depth(depth) -> dict:
        """A depth as the shelf stores it: `encode_depth`'s uint16 mm, lz4-compressed. Takes
        metres, uint16 mm, or an entry that is packed already."""
        if TinyNavDB.is_packed_depth(depth):
            return depth
        mm = np.asarray(depth)
        if mm.dtype != np.uint16:
            mm = TinyNavDB.encode_depth(mm)
        return {'codec': DEPTH_LZ4, 'shape': mm.shape, 'data': _lz4_frame().compress(np.ascontiguousarray(mm))}

    @staticmethod
    def unpack_depth(stored):
        """A packed entry back to uint16 millimetres; anything else as it is."""
        if TinyNavDB.is_packed_depth(stored):
            return np.frombuffer(_lz4_frame().decompress(stored['data']), np.uint16).reshape(stored['shape'])
        return stored

    @staticmethod
    def decode_depth(stored: np.ndarray) -> np.ndarray:
        """A stored depth back to float32 metres: packed and plain uint16 mm are converted,
        float32 metres (a legacy entry, or one decoded already) pass through, and so does an
        entry this codec does not know."""
        stored = TinyNavDB.unpack_depth(stored)
        if isinstance(stored, dict):
            return stored
        stored = np.asarray(stored)
        if stored.dtype == np.uint16:
            # The division looper_bridge_node does, so its depth comes back bit-identical.
            return stored.astype(np.float32) / DEPTH_SCALE
        return stored

    def set_entry(self, key:int,   depth:np.ndarray = None, embedding:np.ndarray = None, semantic_embedding:np.ndarray = None, features:dict | None = None, vlad_descriptor:np.ndarray = None, patch_tokens:np.ndarray = None, infra1_image:np.ndarray = None, rgb_image:np.ndarray = None):
        if infra1_image is not None:
            self.infra1_video_db.write(key, infra1_image)
        if rgb_image is not None and self.rgb_video_db is not None:
            self.rgb_video_db.write(key, rgb_image)
        if depth is not None:
            self.depths[key] = depth
        if embedding is not None:
            self.embeddings[key] = embedding
        if semantic_embedding is not None:
            self.semantic_embeddings[key] = semantic_embedding
        if features is not None:
            self.features[key] = features
        if vlad_descriptor is not None:
            self.vlad_descriptors[key] = vlad_descriptor
        if patch_tokens is not None:
            self.patch_tokens[key] = patch_tokens

    def get_depth_embedding_features_images(self, key:int):
        key_int = int(key)
        def rgb_loader():
            if self.is_scratch or self.rgb_video_db is None:
                return None
            return self.rgb_video_db.read(key_int)

        def infra1_loader():
            if self.is_scratch:
                return None
            return self.infra1_video_db.read(key_int)

        return self.depths[key], self.embeddings[key], self.features[key], rgb_loader, infra1_loader

    def get_embedding(self, key:int):
        return self.embeddings[key]

    def set_semantic_embedding(self, key:int, embedding:np.ndarray):
        self.semantic_embeddings[key] = embedding

    def get_semantic_embedding(self, key:int):
        return self.semantic_embeddings[key]

    def has_semantic_embedding(self, key:int) -> bool:
        return key in self.semantic_embeddings

    def set_vlad_centres(self, centres: np.ndarray):
        self.metadata["vlad_centres"] = centres

    def _patch_token_files(self):
        return shelf_files(os.path.join(self.map_save_path, "patch_tokens"))

    def discard_patch_tokens(self) -> int:
        """Close the token shelf and remove its files. Return the bytes freed."""
        self.patch_tokens.close()
        freed = 0
        for path in self._patch_token_files():
            freed += os.path.getsize(path)
            os.remove(path)
        self.patch_tokens = IntKeyShelf(f"{self.map_save_path}/patch_tokens", defer_create=True)
        return freed

    def close(self):
        self.features.close()
        self.embeddings.close()
        self.semantic_embeddings.close()
        self.vlad_descriptors.close()
        self.patch_tokens.close()
        self.depths.close()
        self.metadata.close()
        self.infra1_video_db.close()
        if self.rgb_video_db is not None:
            self.rgb_video_db.close()


class BagPlayer(Node):
    def __init__(
        self,
        bag_uri: str,
        storage_id: str = "sqlite3",
        serialization_format: str = "cdr",
        play_rate: float = 1.0,
    ):
        super().__init__("rosbag_player")
        if play_rate <= 0.0:
            raise ValueError(f"play_rate must be > 0, got {play_rate}")

        self._storage_options = StorageOptions(uri=bag_uri, storage_id="sqlite3",)
        self._converter_options = ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr",)

        self._reader = SequentialReader()
        self._reader.open(self._storage_options, self._converter_options)

        self.start_timestamp_ns = None
        self.end_timestamp_ns = None
        self.play_rate = play_rate
        self._playback_start_timestamp_ns = None
        self._playback_start_wall_time_s = None

        topic_infos = self._reader.get_all_topics_and_types()
        if len(topic_infos) == 0:
            raise ValueError(f"Bag {bag_uri} has no topics")

        self.start_timestamp_ns, self.end_timestamp_ns = self._scan_bag_time_range(
            bag_uri,
            storage_id,
            serialization_format,
        )

        # topic -> (publisher, msg_type)
        self._topic_publishers = {}

        # Build publishers for all topics in the bag
        for topic_info in topic_infos:
            msg_type = get_message(topic_info.type)
            pub = self.create_publisher(msg_type, topic_info.name, 10)
            self._topic_publishers[topic_info.name] = (pub, msg_type)

        self.get_logger().info("Bag topics and message types:")
        for topic_info in sorted(topic_infos, key=lambda t: t.name):
            self.get_logger().info(f"  {topic_info.name} -> {topic_info.type}")

        # /clock publisher (for use_sim_time)
        self._clock_pub = self.create_publisher(Clock, "/clock", 10)
        self._mapping_percent_pub = self.create_publisher(Float32, "/mapping/percent", 10)

        self.get_logger().info(f"BagPlayer opened bag: {bag_uri}, play_rate={play_rate}")

    def _scan_bag_time_range(self, bag_uri: str, storage_id: str, serialization_format: str) -> tuple[int, int]:
        # We have not found a rosbag2_py API that exposes the bag time range directly,
        # so for now we scan the bag once to get the first and last message timestamps.
        scan_reader = SequentialReader()
        scan_reader.open(
            StorageOptions(uri=bag_uri, storage_id=storage_id),
            ConverterOptions(
                input_serialization_format=serialization_format,
                output_serialization_format=serialization_format,
            ),
        )

        first_timestamp_ns = None
        last_timestamp_ns = None
        while scan_reader.has_next():
            _, _, timestamp_ns = scan_reader.read_next()
            timestamp_ns = int(timestamp_ns)
            if first_timestamp_ns is None:
                first_timestamp_ns = timestamp_ns
            last_timestamp_ns = timestamp_ns

        if first_timestamp_ns is None or last_timestamp_ns is None:
            raise ValueError(f"Bag {bag_uri} has no messages")

        return first_timestamp_ns, last_timestamp_ns

    _PERCENT_LOG_INTERVAL_S = 2.0  # throttle progress logging

    def _publish_percent(self, percent: float) -> None:
        msg = Float32()
        msg.data = float(percent)
        self._mapping_percent_pub.publish(msg)
        # Emit a throttled log line so the parent process can read progress
        # from stdout without needing a separate bridge node.
        # Always emit 100% (completion signal) regardless of throttle.
        now = self.get_clock().now()
        elapsed = ((now - self._last_percent_log_time).nanoseconds / 1e9
                   if hasattr(self, '_last_percent_log_time') else float('inf'))
        if percent >= 100.0 or elapsed >= self._PERCENT_LOG_INTERVAL_S:
            self.get_logger().info(f"MAPPING_PERCENT:{percent:.1f}")
            self._last_percent_log_time = now

    def _publish_percent_from_timestamp(self, timestamp_ns: int) -> None:
        percent = 100.0 * (timestamp_ns - self.start_timestamp_ns) / (self.end_timestamp_ns - self.start_timestamp_ns)
        self._publish_percent(percent)

    def _pace_to_timestamp(self, timestamp_ns: int) -> None:
        if self._playback_start_timestamp_ns is None:
            self._playback_start_timestamp_ns = timestamp_ns
            self._playback_start_wall_time_s = time.monotonic()
            return

        elapsed_bag_s = (timestamp_ns - self._playback_start_timestamp_ns) * 1e-9
        target_wall_time_s = self._playback_start_wall_time_s + elapsed_bag_s / self.play_rate
        sleep_s = target_wall_time_s - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)

    def play_next(self) -> bool:
        """
        Publish the next message from the bag.
        Returns False when there are no more messages.
        """
        if not self._reader.has_next():
            return False

        topic, serialized_msg, timestamp_ns = self._reader.read_next()
        timestamp_ns = int(timestamp_ns)
        self._pace_to_timestamp(timestamp_ns)
        self._publish_percent_from_timestamp(timestamp_ns)

        # Find publisher + msg type for this topic
        pub_and_type = self._topic_publishers.get(topic)
        if pub_and_type is None:
            # No publisher (should not really happen, but don't crash playback)
            self.get_logger().warn(f"No publisher for topic '{topic}'")
            return True

        pub, msg_type = pub_and_type

        # Deserialize and publish actual message
        msg = deserialize_message(serialized_msg, msg_type)
        pub.publish(msg)

        # Publish /clock with the same timestamp (for use_sim_time)
        if self._clock_pub is not None:
            clock_msg = Clock()
            clock_msg.clock.sec = int(timestamp_ns // 1_000_000_000)
            clock_msg.clock.nanosec = int(timestamp_ns % 1_000_000_000)
            self._clock_pub.publish(clock_msg)

        return True

class BuildMapNode(Node):
    def __init__(
        self,
        map_save_path: str,
        verbose_timer: bool = True,
        global_frames_ratio: float = 1.1,
        feature_matcher: str = "lightglue",
        flexglue_compact: bool = False,
        save_rgb: bool = False,
    ):
        super().__init__('build_map_node')
        if global_frames_ratio < 1.0:
            raise ValueError(f"global_frames_ratio must be >= 1.0, got {global_frames_ratio}")
        self.verbose_timer = verbose_timer
        self.global_frames_ratio = global_frames_ratio
        # Keyframe count at the last global refinement (COLMAP: ba_prev_num_reg_frames).
        self._global_prev_num_frames = 0
        self.logger = logging.getLogger(__name__)
        self.stage_timer = StageTimer(
            verbose_logger=self.logger.info if verbose_timer else None,
        )
        self.super_point_extractor = SuperPointTRT()
        if feature_matcher not in ('lightglue', 'flexglue'):
            raise ValueError(f'Unknown feature matcher: {feature_matcher}')
        self.flex_glue_matcher = FlexGlueTRT() if feature_matcher == 'flexglue' else None
        if flexglue_compact:
            if self.flex_glue_matcher is None:
                raise ValueError('flexglue_compact needs feature_matcher flexglue')
            _ = self.flex_glue_matcher.basis  # an unusable basis fails here, not at the first keyframe
        self.flexglue_compact = flexglue_compact
        self.light_glue_matcher = LightGlueTRT() if self.flex_glue_matcher is None else None
        self.dinov2_model = Dinov2TRT()
        self.semantic_embedder = SigLIPTRT()

        self.bridge = CvBridge()

        self.tf_broadcaster = TransformBroadcaster(self)

        self.camera_info_sub = self.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, self.info_callback, 10)
        self.depth_sub = Subscriber(self, Image, '/slam/keyframe_depth')
        self.keyframe_image_sub = Subscriber(self, Image, '/slam/keyframe_image')
        self.keyframe_odom_sub = Subscriber(self, Odometry, '/slam/keyframe_odom')
        self.rgb_image_sub = Subscriber(self, Image, '/camera/camera/color/image_raw')
        self.continuous_odom_sub = self.create_subscription(Odometry, '/slam/odometry', self.continuous_odom_callback, 100)

        self.marker_pub = self.create_publisher(MarkerArray, '/mapping/pointcloud_markers', 10)
        self.local_map_pub = self.create_publisher(PointCloud2, "/mapping/local_map", 10)
        self.pose_graph_trajectory_pub = self.create_publisher(Path, "/mapping/pose_graph_trajectory", 10)
        self.project_3d_to_2d_pub = self.create_publisher(Image, "/mapping/project_3d_to_2d", 10)
        self.matches_image_pub = self.create_publisher(Image, "/mapping/keyframe_matches_images", 10)
        self.loop_matches_image_pub = self.create_publisher(Image, "/mapping/loop_matches_images", 10)
        self.global_map_marker_pub = self.create_publisher(MarkerArray, "/mapping/global_map_marker", 10)

        # Add stop signal subscription and save finished publisher
        self.mapping_stop_sub = self.create_subscription(Bool, '/benchmark/stop', self.mapping_stop_callback, 10)
        self.mapping_save_finished_pub = self.create_publisher(Bool, '/benchmark/data_saved', 10)
        # Keep sync queue bounded to reduce memory spikes/OOM risk on Jetson during map building.
        self.ts = ApproximateTimeSynchronizer([self.keyframe_image_sub, self.keyframe_odom_sub, self.depth_sub, self.rgb_image_sub], 200, 0.02)
        self.ts.registerCallback(self.keyframe_callback)

        self.K = None
        self.baseline = None
        self.odom = {}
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
        self.continuous_odom_recorder = OdomPoseRecorder(map_save_path, "mapping")

        os.makedirs(f"{map_save_path}", exist_ok=True)
        self.db = TinyNavDB(map_save_path, save_rgb=save_rgb)

        self.marker_id = 0

        self.loop_similarity_threshold = 0.90
        self.loop_top_k = 1

        self.map_save_path = map_save_path
        self._save_completed = False
        #: "Map build failed: ..." is said: once, whoever asks to save again.
        self._failure_said = False
        self.tf_sub = Subscriber(self, TFMessage, "/tf")
        self.tf_sub.registerCallback(self.tf_callback)
        self.tf_static_sub = Subscriber(self, TFMessage, "/tf_static")
        self.tf_static_sub.registerCallback(self.tf_callback)
        self.T_rgb_to_infra1 = None
        self.rgb_camera_info_sub = Subscriber(self, CameraInfo, "/camera/camera/color/camera_info")
        self.rgb_camera_info_sub.registerCallback(self.rgb_camera_info_callback)
        self.rgb_camera_K = None

    def tf_callback(self, msg:TFMessage):
        T_infra1_to_link = None
        T_infra1_optical_to_infra1 = None
        T_rgb_to_link = None
        T_rgb_optical_to_rgb = None
        tf_messages: dict[int, dict[str, np.ndarray]] = {}
        for t in msg.transforms:
            frame_id, child_frame_id, T = tf2np(t)
            timestamp_ns = int(t.header.stamp.sec * 1e9) + int(t.header.stamp.nanosec)
            if timestamp_ns not in tf_messages:
                tf_messages[timestamp_ns] = {}
            tf_messages[timestamp_ns][f"{frame_id}->{child_frame_id}"] = T
            if frame_id == "camera_link" and child_frame_id == "camera_infra1_frame":
                T_infra1_to_link = T
            if frame_id == "camera_infra1_frame" and child_frame_id == "camera_infra1_optical_frame":
                T_infra1_optical_to_infra1 = T
            if frame_id == "camera_color_frame" and child_frame_id == "camera_color_optical_frame":
                T_rgb_optical_to_rgb = T
            if frame_id == "camera_link" and child_frame_id == "camera_color_frame":
                T_rgb_to_link = T
            # Looper bags use cam_left/cam_rgb directly as camera frames.
            # In this code path, TF matrix is interpreted as child -> frame.
            if frame_id == "cam_left" and child_frame_id == "cam_rgb":
                self.T_rgb_to_infra1 = T

        if T_infra1_optical_to_infra1 is not None and T_rgb_optical_to_rgb is not None and T_infra1_to_link is not None and T_rgb_to_link is not None:
            self.T_rgb_to_infra1 = np.linalg.inv(T_infra1_optical_to_infra1) @ np.linalg.inv(T_infra1_to_link) @ T_rgb_to_link @ T_rgb_optical_to_rgb
        if tf_messages and self.T_rgb_to_infra1 is not None:
            np.save(f"{self.map_save_path}/tf_messages.npy", tf_messages, allow_pickle=True)
            if self.tf_sub is not None:
                self.destroy_subscription(self.tf_sub.sub)
                self.tf_sub = None
            if self.tf_static_sub is not None:
                self.destroy_subscription(self.tf_static_sub.sub)
                self.tf_static_sub = None
            self.get_logger().info("Saved tf_messages.npy and unsubscribed from /tf and /tf_static")

    def rgb_camera_info_callback(self, msg:CameraInfo):
        if self.rgb_camera_K is None:
            self.rgb_camera_K = np.array(msg.k).reshape(3, 3)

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

    def mapping_stop_callback(self, msg: Bool):
        if msg.data:
            self.get_logger().info("Received benchmark stop signal, starting save process...")
            try:
                self.save_mapping()
                self.get_logger().info("Mapping save completed successfully")

                # Publish save finished signal
                save_finished_msg = Bool()
                save_finished_msg.data = True
                self.mapping_save_finished_pub.publish(save_finished_msg)
                self.get_logger().info("Published data save finished signal")

            except Exception as e:
                # The [ERROR] line is what pilot's build record reads a reason from; the traceback follows.
                self.get_logger().error(f"Error during mapping save: {e}")
                logger.exception("Error during mapping save")
                # Still publish completion signal even if there was an error
                save_finished_msg = Bool()
                save_finished_msg.data = False
                self.mapping_save_finished_pub.publish(save_finished_msg)

    def keyframe_callback(self, keyframe_image_msg:Image, keyframe_odom_msg:Odometry, depth_msg:Image, rgb_image_msg:Image):
        with self.stage_timer.timed("mapping_loop"):
            if self.K is None:
                return
            self.process(keyframe_image_msg, keyframe_odom_msg, depth_msg, rgb_image_msg)

    def process(self, keyframe_image_msg:Image, keyframe_odom_msg:Odometry, depth_msg:Image, rgb_image_msg:Image):
        with self.stage_timer.timed("msg_decode"):
            keyframe_image_timestamp = int(keyframe_image_msg.header.stamp.sec * 1e9) + int(keyframe_image_msg.header.stamp.nanosec)
            keyframe_odom_timestamp = int(keyframe_odom_msg.header.stamp.sec * 1e9) + int(keyframe_odom_msg.header.stamp.nanosec)
            keyframe_depth_timestamp = int(depth_msg.header.stamp.sec * 1e9) + int(depth_msg.header.stamp.nanosec)
            if keyframe_image_timestamp != keyframe_odom_timestamp or keyframe_image_timestamp != keyframe_depth_timestamp:
                self.get_logger().error(f"Keyframe timestamp mismatch: {keyframe_image_timestamp} != {keyframe_odom_timestamp} != {keyframe_depth_timestamp}")

            if self.isam.valueExists(keyframe_image_timestamp):
                return
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="32FC1")
            odom, _ = msg2np(keyframe_odom_msg)
            infra1_image = self.bridge.imgmsg_to_cv2(keyframe_image_msg, desired_encoding="mono8")
            rgb_image = self.bridge.imgmsg_to_cv2(rgb_image_msg, desired_encoding="bgr8")

        with self.stage_timer.timed("save_image_and_depth"):
            self.db.set_entry(keyframe_image_timestamp, depth = depth, infra1_image = infra1_image, rgb_image = rgb_image)

        with self.stage_timer.timed("get_dinov2_descriptors"):
            embedding, patch_tokens = asyncio.run(self.dinov2_model.infer_global_and_patch_tokens(infra1_image))
            embedding = embedding / np.linalg.norm(embedding)
            self.db.set_entry(keyframe_image_timestamp, embedding = embedding, patch_tokens = patch_tokens)
        with self.stage_timer.timed("get_semantic_embedding"):
            semantic_embedding = normalize_embedding(asyncio.run(self.semantic_embedder.encode_image(rgb_image)))
            self.db.set_semantic_embedding(keyframe_image_timestamp, semantic_embedding)
        with self.stage_timer.timed("super_point_extractor"):
            features = asyncio.run(self.super_point_extractor.infer(infra1_image))
            if self.flex_glue_matcher is not None:
                features = self.flex_glue_matcher.add_features(features, infra1_image, compact=self.flexglue_compact)
            self.db.set_entry(keyframe_image_timestamp, features = features)

        new_factors = gtsam.NonlinearFactorGraph()
        new_values = gtsam.Values()
        if len(self.odom) == 0 and self.last_keyframe_timestamp is None:
            self.odom[keyframe_image_timestamp] = odom
            new_values.insert(keyframe_image_timestamp, gtsam.Pose3(odom))
            new_factors.add(gtsam.NonlinearEqualityPose3(
                keyframe_image_timestamp, gtsam.Pose3(odom)))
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
            self.detect_loop_closure(keyframe_image_timestamp, new_factors)

        with self.stage_timer.timed("isam_update"):
            self.isam.update(new_factors, new_values)
            if new_factors.size() > 1:
                for _ in range(4):
                    self.isam.update()
            self.pose_graph_used_pose = pose_graph_estimate(self.isam)

        refined = self.maybe_run_global_refinement()

        with self.stage_timer.timed("publish_local_pointcloud"):
            cloud = depth_to_cloud(depth, self.K, 30, 3)
            self.publish_local_map(cloud, 'camera_'+str(keyframe_image_timestamp))

        if refined:
            with self.stage_timer.timed("pose_graph_trajectory_publish"):
                self.pose_graph_trajectory_publish(keyframe_image_timestamp)
        self.last_keyframe_timestamp = keyframe_image_timestamp

    def get_embeddings(self, image: np.ndarray) -> np.ndarray:
        # shape: (1, 768)
        return asyncio.run(self.dinov2_model.infer(image))

    def detect_loop_closure(self, timestamp: int, new_factors: gtsam.NonlinearFactorGraph) -> None:
        target_embedding = self.db.get_embedding(timestamp)
        valid_timestamp = [t for t in self.pose_graph_used_pose if t + 10 * 1e9 < timestamp]
        valid_embeddings = np.array([self.db.get_embedding(t) for t in valid_timestamp])
        idx_to_timestamp = {i: t for i, t in enumerate(valid_timestamp)}

        with self.stage_timer.timed("find_loop"):
            loop_list = find_loop(target_embedding, valid_embeddings, self.loop_similarity_threshold, self.loop_top_k)
        with self.stage_timer.timed("relative_pose_estimation"):
            for idx, _similarity in loop_list:
                prev_timestamp = idx_to_timestamp[idx]
                curr_timestamp = timestamp
                _prev_depth, _, prev_features, _, _ = self.db.get_depth_embedding_features_images(prev_timestamp)
                curr_depth, _, curr_features, _, _ = self.db.get_depth_embedding_features_images(curr_timestamp)
                prev_matched_keypoints, curr_matched_keypoints, _matches = self.match_keypoints(prev_features, curr_features)
                success, T_prev_curr, _, _, inliers = estimate_pose(prev_matched_keypoints, curr_matched_keypoints, curr_depth, self.K)
                if success and len(inliers) >= 100:
                    new_factors.add(gtsam.BetweenFactorPose3(
                        prev_timestamp, curr_timestamp,
                        gtsam.Pose3(T_prev_curr), self.loop_noise))
                    print(f"Added loop relative pose constraint: {curr_timestamp} -> {prev_timestamp}")

    def maybe_run_global_refinement(self) -> bool:
        """Publish global TF at the configured map-growth interval.

        iSAM2 is updated on every keyframe; the existing frames-ratio policy
        controls expensive full TF and trajectory publication.
        """
        num_frames = len(self.pose_graph_used_pose)
        if not check_global_frames_ratio(num_frames, self._global_prev_num_frames, self.global_frames_ratio):
            return False

        with self.stage_timer.timed("tf_publish"):
            self.publish_all_transforms()
        self._global_prev_num_frames = num_frames
        return True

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

    def save_mapping(self):
        if self._save_completed:
            self.get_logger().info("Mapping data already saved, skipping duplicate save")
            return

        try:
            check_buildable(self.K, len(self.pose_graph_used_pose))
        except MapBuildError as e:
            if not self._failure_said:      # the last ERROR line pilot reads as the reason
                self._failure_said = True
                self.get_logger().error(f"Map build failed: {e}")
            raise
        self.get_logger().info("Saving mapping data...")

        # Save continuous poses
        self.continuous_odom_recorder.save_to_disk()

        with self.stage_timer.timed("final_pose_graph"):
            self.pose_graph_used_pose = refine_pose_graph(self.isam)

        with self.stage_timer.timed("tf_publish"):
            self.publish_all_transforms()
        self._global_prev_num_frames = len(self.pose_graph_used_pose)
        if self.pose_graph_used_pose:
            final_timestamp = max(self.pose_graph_used_pose.keys())
            with self.stage_timer.timed("pose_graph_trajectory_publish_final"):
                self.pose_graph_trajectory_publish(final_timestamp)

        np.save(f"{self.map_save_path}/poses.npy", self.pose_graph_used_pose, allow_pickle = True)

        np.save(f"{self.map_save_path}/intrinsics.npy", self.K)
        np.save(f"{self.map_save_path}/baseline.npy", self.baseline)
        print(f"T_rgb_to_infra1: {self.T_rgb_to_infra1}")
        np.save(f"{self.map_save_path}/T_rgb_to_infra1.npy", self.T_rgb_to_infra1, allow_pickle = True)
        np.save(f"{self.map_save_path}/rgb_camera_intrinsics.npy", self.rgb_camera_K, allow_pickle = True)

        with self.stage_timer.timed("vlad_save"):
            timestamps = list(self.pose_graph_used_pose.keys())
            vlad_train_rng = np.random.default_rng(42)

            def vlad_batch_iterator():
                order = vlad_train_rng.permutation(timestamps)
                for timestamp in order:
                    yield self.db.patch_tokens[int(timestamp)]

            vlad_centres = train_vocabulary_streaming(vlad_batch_iterator)
            self.db.set_vlad_centres(vlad_centres)
            for timestamp in timestamps:
                patch_tokens = self.db.patch_tokens[timestamp]
                self.db.set_entry(timestamp, vlad_descriptor=compute_vlad(patch_tokens, vlad_centres))

        # Flush and close writable DB first, then reopen DB for occupancy generation.
        self.db.close()
        occupancy_db = TinyNavDB(self.map_save_path, is_scratch=False)

        # Generate occupancy map
        occupancy_resolution = 0.1
        occupancy_step = 10
        occupancy_grid, occupancy_origin, occupancy_2d_image, sdf_map = generate_occupancy_map(
            self.pose_graph_used_pose,
            occupancy_db,
            self.K,
            self.baseline,
            occupancy_resolution,
            occupancy_step,
            stage_timer=self.stage_timer,
        )
        freed = occupancy_db.discard_patch_tokens()
        occupancy_db.close()
        self.get_logger().info(f"patch_tokens dropped: {freed / 2**20:.0f} MB")
        with self.stage_timer.timed("occupancy_save_files"):
            occupancy_meta = np.array([occupancy_origin[0], occupancy_origin[1], occupancy_origin[2], occupancy_resolution], dtype=np.float32)
            np.save(f"{self.map_save_path}/occupancy_grid.npy", occupancy_grid)
            np.save(f"{self.map_save_path}/occupancy_meta.npy", occupancy_meta)
            np.save(f"{self.map_save_path}/sdf_map.npy", sdf_map)
            cv2.imwrite(f"{self.map_save_path}/occupancy_2d_image.png", occupancy_2d_image)
        with self.stage_timer.timed("fsync"):
            fsync_tree(self.map_save_path)

        self._save_completed = True
        self.get_logger().info("Full mapping data saved successfully")
        self.stage_timer.log_summary(self.get_logger().info)

    def pointcloud_to_marker_array(self, points, frame_id='camera',colors=None):
        marker_array = MarkerArray()
        
        # Create point cloud Marker
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "pointcloud"
        marker.id = self.marker_id
        self.marker_id = self.marker_id + 1

        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        
        # Set Marker properties
        marker.scale.x = 0.03  # Point width
        marker.scale.y = 0.03  # Point height
        marker.scale.z = 0.0   # For POINTS type, z is not used
        
        # Set orientation (unit quaternion)
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0
        
        # Set position
        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.0
        
        # Set points
        marker.points = []
        for point in points:
            p = Point()
            p.x = float(point[0])
            p.y = float(point[1])
            p.z = float(point[2])
            if (p.y > 0):
                marker.points.append(p)
                c = z_value_to_color(float(point[1]), -3, 1)
                marker.colors.append(c)
        
        # Set lifetime (0 means never expire)
        marker.lifetime.sec = 0
        marker.frame_locked = True
        
        marker_array.markers.append(marker) 
        
        return marker_array

    def publish_local_map(self, point_cloud, frame_id):
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = frame_id
        marker_array = self.pointcloud_to_marker_array(point_cloud.tolist(), frame_id)
        self.marker_pub.publish(marker_array)

    def publish_all_transforms(self):
        """Publish all pose TF transforms"""
        if not self.pose_graph_used_pose:
            return
            
        transforms = []        
        for timestamp, pose_in_world in self.pose_graph_used_pose.items():
            transform = TransformStamped()
            
            # Set header
            transform.header.stamp = self.get_clock().now().to_msg()
            transform.header.frame_id = 'world'
            transform.child_frame_id = 'camera_' + str(timestamp)
            
            # Set position
            t = pose_in_world[:3, 3]
            transform.transform.translation.x = t[0]
            transform.transform.translation.y = t[1]
            transform.transform.translation.z = t[2]
            qx,qy,qz,qw =  R.from_matrix(pose_in_world[:3, :3]).as_quat()
            transform.transform.rotation.x = qx
            transform.transform.rotation.y = qy
            transform.transform.rotation.z = qz
            transform.transform.rotation.w = qw

            transforms.append(transform)
        
        # Publish all TF transforms
        self.tf_broadcaster.sendTransform(transforms)
        

    def destroy_node(self):
        """Save what is not saved yet, then destroy the node whatever happened. A map
        that cannot be built was said by save_mapping; any other error goes on up."""
        try:
            self.save_mapping()
        except MapBuildError:
            pass
        finally:
            with suppress(Exception):       # its resources may already be freed
                super().destroy_node()

class ImageTransportsNode(Node):
    def __init__(self):
        super().__init__('image_transports_node')
        # Simple compressed → raw image transport for color images.
        self.image_sub = self.create_subscription(
            CompressedImage,
            '/camera/camera/color/image_rect_raw/compressed',
            self.image_callback,
            10,
        )
        self.image_pub = self.create_publisher(Image, '/camera/camera/color/image_raw', 10)
        self.bridge = CvBridge()

    def image_callback(self, msg: CompressedImage):
        image = self.bridge.compressed_imgmsg_to_cv2(msg)
        image_msg = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
        image_msg.header.stamp = msg.header.stamp
        image_msg.header.frame_id = msg.header.frame_id
        self.image_pub.publish(image_msg)

if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(filename)s:%(lineno)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    rclpy.init()

    parsed_args = tyro.cli(BuildMapArgs, use_underscores=True)

    exec_ = SingleThreadedExecutor()
    player_node = BagPlayer(parsed_args.bag_file, play_rate=parsed_args.play_rate)
    map_node = BuildMapNode(
        parsed_args.map_save_path,
        verbose_timer=parsed_args.verbose_timer,
        global_frames_ratio=parsed_args.global_frames_ratio,
        feature_matcher=parsed_args.feature_matcher,
        flexglue_compact=parsed_args.flexglue_compact,
        save_rgb=parsed_args.save_rgb,
    )
    image_transports_node = ImageTransportsNode()
    exec_.add_node(player_node)
    exec_.add_node(map_node)
    exec_.add_node(image_transports_node)
    while rclpy.ok() and player_node.play_next():
        exec_.spin_once(timeout_sec=0.001)
    player_node._publish_percent(100.0)
    try:
        map_node.save_mapping()
    except MapBuildError:                   # said by save_mapping
        sys.exit(2)
