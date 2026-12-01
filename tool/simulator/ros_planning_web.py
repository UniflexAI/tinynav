#!/usr/bin/env python3
"""ROS-backed planning simulator web server.

Web UI edits the scene. This process publishes synthetic /slam/depth,
/slam/odometry(_visual), /control/target_pose, then mirrors outputs from the
real planning_node + simulator_control loop.
"""

from __future__ import annotations

import base64
import copy
import json
import math
import os
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
from pydantic import BaseModel
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, Image, PointCloud
from std_msgs.msg import Bool, String

from tinynav.core.nav_target import select_target_position
from tinynav.core.robot_specs import GO2_CONFIG
from tinynav.core import robot_specs as robot_specs_mod
from tool.simulator.local_astar import GridRoute
from tool.simulator.spline_tracking import SplineTracker, occupancy_clear
from tool.simulator.map_volume import MapVolume
from tool.simulator.planning_scene import (
    SimObject,
    cam_size,
    footprint_polygon_xy,
    image_u8_payload,
    make_camera_pose_from_config,
    render_depth,
    robot_hits_objects,
)

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "offline_planning_web"
REPO_ROOT = ROOT.parents[1]


def _default_tinynav_db_path() -> Path:
    env = os.environ.get("TINYNAV_DB_PATH")
    if env:
        return Path(env).expanduser()
    repo_db = REPO_ROOT / "tinynav_db"
    if (repo_db / "maps").is_dir():
        return repo_db
    return Path("/tinynav/tinynav_db")


MAPS_ROOT = _default_tinynav_db_path() / "maps"
CAMERA_DEFAULTS = {
    "width": 160,
    "image_height": 100,
    "fx": 80.0,
    "fy": 50.0,
    "max_range": 8.0,
    "mount_height": 0.45,
}
ROBOT_PRESETS = {
    name.removesuffix("_CONFIG").lower(): asdict(getattr(robot_specs_mod, name))
    for name in dir(robot_specs_mod)
    if name.endswith("_CONFIG") and name != "ROBOT_CONFIG"
}


def l_corridor_objects() -> list[dict[str, Any]]:
    """L-shaped corridor used as the default web-sim planning scene."""
    return [
        {"name": "lower_horizontal_wall", "kind": "box", "center": [1.8, -0.85, 0.65], "size": [5.6, 0.3, 1.3]},
        {"name": "upper_horizontal_wall_before_turn", "kind": "box", "center": [1.15, 0.85, 0.65], "size": [4.3, 0.3, 1.3]},
        {"name": "inside_corner_block", "kind": "box", "center": [3.45, 0.85, 0.65], "size": [0.3, 0.3, 1.3]},
        {"name": "left_vertical_wall_after_turn", "kind": "box", "center": [3.15, 2.8, 0.65], "size": [0.3, 3.6, 1.3]},
        {"name": "right_vertical_wall", "kind": "box", "center": [4.85, 2.55, 0.65], "size": [0.3, 5.1, 1.3]},
        {"name": "entry_left_stub", "kind": "box", "center": [-1.05, 0.85, 0.65], "size": [0.8, 0.3, 1.3]},
        {"name": "entry_right_stub", "kind": "box", "center": [-1.05, -0.85, 0.65], "size": [0.8, 0.3, 1.3]},
        {"name": "far_end_cap", "kind": "box", "center": [4.0, 5.25, 0.65], "size": [2.0, 0.3, 1.3]},
    ]


def _robot_dict(name: str | None = None) -> dict[str, Any]:
    key = (name or GO2_CONFIG.name).strip().lower()
    return copy.deepcopy(ROBOT_PRESETS.get(key, asdict(GO2_CONFIG)))


def default_config(robot_name: str | None = None) -> dict[str, Any]:
    robot = _robot_dict(robot_name)
    return {
        "name": "Wide obstacle",
        "dwa": {"esdf": 1.0, "dist": 1.0, "heading": 1.0},
        "robot": robot,
        "obstacle": copy.deepcopy(robot.get("obstacle") or {}),
        "camera": copy.deepcopy(CAMERA_DEFAULTS),
        "start": {"xy": [0.0, 0.0], "yaw_deg": 0.0},
        "target": [6.8, 0.0, 0.0],
        "map_path": None,
        "map_name": None,
        "objects": [
            {"name": "wide_block", "kind": "box", "center": [3.0, 0., .65], "size": [.60, 1.4, 1.3]},
            {"name": "left_wall", "kind": "box", "center": [3.5, 2.6, .65], "size": [8., .20, 1.3]},
            {"name": "right_wall", "kind": "box", "center": [3.5, -2.6, .65], "size": [8., .20, 1.3]},
        ],
    }


def odom_from_T(T: np.ndarray, stamp, frame_id: str = "world", child_frame_id: str = "camera") -> Odometry:
    quat = R.from_matrix(T[:3, :3]).as_quat()
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.child_frame_id = child_frame_id
    msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = map(float, T[:3, 3])
    msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = map(float, quat)
    return msg


def grid_payload(msg: OccupancyGrid, data_u8: np.ndarray) -> dict[str, Any]:
    return {
        "width": int(data_u8.shape[1]),
        "height": int(data_u8.shape[0]),
        "data": data_u8.ravel().tolist(),
        "origin": [float(msg.info.origin.position.x), float(msg.info.origin.position.y)],
        "resolution": float(msg.info.resolution),
    }


def rgb_payload(image: np.ndarray) -> dict[str, Any]:
    rgb = np.ascontiguousarray(image, dtype=np.uint8)
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("failed to encode map background PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return {"width": int(w), "height": int(h), "mime": "image/png", "data_url": data_url}


_MAP_CACHE: dict[str, MapVolume] = {}


def load_map_volume(map_path: str | None) -> MapVolume | None:
    if not map_path:
        return None
    path = str(Path(map_path).expanduser().resolve())
    cached = _MAP_CACHE.get(path)
    if cached is not None:
        return cached
    volume = MapVolume.load(path)
    _MAP_CACHE[path] = volume
    return volume


def resolve_map_path(map_name: str | None = None, map_path: str | None = None) -> str:
    if map_name:
        candidate = (MAPS_ROOT / map_name).resolve()
        if MAPS_ROOT.resolve() not in candidate.parents and candidate != MAPS_ROOT.resolve():
            raise ValueError(f"Invalid map name: {map_name!r}")
        if not candidate.is_dir():
            raise FileNotFoundError(f"Map folder not found: {candidate}")
        return str(candidate)
    if map_path:
        return str(Path(map_path).expanduser().resolve())
    raise ValueError("map_name or map_path is required")


def list_map_catalog() -> list[dict[str, Any]]:
    root = MAPS_ROOT
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        if not (child / "occupancy_grid.npy").is_file():
            continue
        entries.append({"name": child.name, "path": str(child.resolve())})
    return entries


def map_config_for_path(map_path: str, start_xy: list[float] | None = None, yaw_deg: float = 0.0) -> dict[str, Any]:
    volume = load_map_volume(map_path)
    if volume is None:
        raise FileNotFoundError(f"Could not load map at {map_path}")
    robot_name = None
    camera = copy.deepcopy(CAMERA_DEFAULTS)
    if SIM_NODE is not None:
        robot_name = SIM_NODE.config.get("robot", {}).get("name")
        camera = copy.deepcopy(SIM_NODE.config.get("camera") or camera)
    config = default_config(robot_name)
    config["camera"] = camera
    if start_xy is None:
        start_xy = list(volume.default_start_xy())
    z = float(volume.origin[2])
    config.update({
        "name": Path(map_path).name,
        "map_path": volume.map_path,
        "map_name": Path(map_path).name,
        "start": {"xy": [float(start_xy[0]), float(start_xy[1])], "yaw_deg": float(yaw_deg)},
        "target": [float(start_xy[0]) + 2.0, float(start_xy[1]), z],
        "objects": [],
    })
    config["camera"]["ground_z"] = z
    return config


class RosPlanningSimNode(Node):
    def __init__(self):
        super().__init__("tinynav_ros_planning_sim")
        self.bridge = CvBridge()
        self.lock = threading.RLock()
        self.config = default_config()
        self.map_volume: MapVolume | None = None
        self.map_info: dict[str, Any] | None = None
        self.map_background: dict[str, Any] | None = None
        self._apply_map_from_config(self.config)
        self.control_xy = list(self.config["start"]["xy"])
        self.yaw_deg = float(self.config["start"]["yaw_deg"])
        self.last_update = time.monotonic()
        self.last_depth = np.zeros((100, 160), dtype=np.float32)
        self.last_cmd = Twist()
        self.last_path: list[list[float]] = []
        self.last_footprint: list[list[float]] = []
        self.last_obstacle_mask: dict[str, Any] | None = None
        self.last_esdf_grid: dict[str, Any] | None = None
        self.collision = False
        self.geom_footprint: list[list[float]] = []
        self.running = True
        self.motion_enabled = False
        self.route_search = GridRoute() if os.environ.get("TINYNAV_SIM_LOCAL_ASTAR") == "1" else None
        self.spline = SplineTracker() if os.environ.get("TINYNAV_SIM_SPLINE") == "1" else None
        self.local_target = None
        self.last_dwa_debug = None

        self.depth_pub = self.create_publisher(Image, "/slam/depth", 10)
        self.odom_visual_pub = self.create_publisher(Odometry, "/slam/odometry_visual", 10)
        self.odom_pub = self.create_publisher(Odometry, "/slam/odometry", 10)
        self.target_pub = self.create_publisher(Odometry, "/control/target_pose", 10)
        self.spline_cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10) if self.spline else None
        self.camera_info_pub = self.create_publisher(CameraInfo, "/camera/camera/infra2/camera_info", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.nav_active_pub = self.create_publisher(Bool, "/nav/active", latched)
        self.nav_paused_pub = self.create_publisher(Bool, "/nav/paused", latched)

        self.create_subscription(Twist, "/cmd_vel", self.cmd_callback, 10)
        self.create_subscription(String, "/planning/dwa_cost_debug", self.dwa_debug_callback, 1)
        self.create_subscription(RosPath, "/planning/trajectory_path", self.path_callback, 10)
        self.create_subscription(PointCloud, "/planning/footprint", self.footprint_callback, 10)
        self.create_subscription(OccupancyGrid, "/planning/obstacle_mask", self.obstacle_callback, 10)
        self.create_subscription(OccupancyGrid, "/planning/occupancy_grid", self.esdf_callback, 10)
        self.create_timer(1.0 / 8.0, self.tick)

    def _apply_map_from_config(self, config: dict[str, Any]) -> None:
        map_path = config.get("map_path")
        if not map_path:
            self.map_volume = None
            self.map_info = None
            self.map_background = None
            return
        try:
            volume = load_map_volume(str(map_path))
        except (FileNotFoundError, ValueError, OSError) as exc:
            self.get_logger().error(f"Map load failed: {exc}")
            self.map_volume = None
            self.map_info = None
            self.map_background = None
            return
        self.map_volume = volume
        self.map_info = volume.info().as_dict()
        self.map_background = rgb_payload(volume.background_rgb())
        config["map_path"] = volume.map_path
        cam = config.setdefault("camera", {})
        cam["ground_z"] = float(volume.origin[2])

    def set_config(self, config: dict[str, Any], reset: bool = False) -> None:
        with self.lock:
            prev_map = self.config.get("map_path")
            self.config = copy.deepcopy(config)
            robot = self.config.get("robot")
            if not isinstance(robot, dict):
                robot = _robot_dict()
                self.config["robot"] = robot
            self.config["obstacle"] = copy.deepcopy(robot.get("obstacle") or {})
            if self.config.get("map_path") != prev_map:
                self._apply_map_from_config(self.config)
            if reset:
                self.motion_enabled = False
                if self.route_search is not None:
                    self.route_search = GridRoute()
                if self.spline is not None:
                    self.spline = SplineTracker()
                self.local_target = None
                self.control_xy = list(self.config.get("start", {}).get("xy", [0.0, 0.0]))
                self.yaw_deg = float(self.config.get("start", {}).get("yaw_deg", 0.0))
                self.last_cmd = Twist()
                self.last_path = []
                self.last_dwa_debug = None
                self.last_footprint = []
                self.last_obstacle_mask = None
                self.last_esdf_grid = None
                self.collision = False
                self.geom_footprint = []

    def dwa_debug_callback(self, msg: String) -> None:
        with self.lock:
            self.last_dwa_debug = json.loads(msg.data)

    def cmd_callback(self, msg: Twist) -> None:
        with self.lock:
            self.last_cmd = msg

    def path_callback(self, msg: RosPath) -> None:
        with self.lock:
            self.last_path = [[float(p.pose.position.x), float(p.pose.position.y)] for p in msg.poses]

    def footprint_callback(self, msg: PointCloud) -> None:
        with self.lock:
            pts = msg.points
            # PlanningNode publishes 21 samples/edge; keep corners for UI.
            idxs = [0, 21, 42, 63, 0] if len(pts) >= 64 else range(len(pts))
            self.last_footprint = [[float(pts[i].x), float(pts[i].y)] for i in idxs]

    def obstacle_callback(self, msg: OccupancyGrid) -> None:
        data = np.asarray(msg.data, dtype=np.int16).reshape((msg.info.width, msg.info.height), order="F")
        with self.lock:
            self.last_obstacle_mask = grid_payload(msg, np.where(data > 0, 255, 0).astype(np.uint8))

    def esdf_callback(self, msg: OccupancyGrid) -> None:
        data = np.asarray(msg.data, dtype=np.int16).reshape((msg.info.width, msg.info.height), order="F")
        clearance = np.round((1.0 - np.clip(data, 0, 120).astype(np.float32) / 120.0) * 255.0).astype(np.uint8)
        with self.lock:
            self.last_esdf_grid = grid_payload(msg, clearance)

    def publish_camera_info(self, stamp, config: dict[str, Any]) -> None:
        cam = config["camera"]
        width, height = cam_size(cam)
        fx, fy = float(cam["fx"]), float(cam["fy"])
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        msg = CameraInfo()
        msg.header.stamp = stamp
        msg.header.frame_id = "camera"
        msg.width, msg.height = width, height
        msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, -0.06 * fx, 0.0, 0.0, 1.0, 0.0]
        self.camera_info_pub.publish(msg)

    def publish_target(self, stamp, config: dict[str, Any]) -> None:
        target = config.get("target", [4.0, 0.0, 0.0])
        if self.route_search is not None:
            if not self.motion_enabled:
                return
            goal = np.array([*target[:2], target[2] if len(target) > 2 else 0.0], dtype=float)
            pos = np.array([*config["start"]["xy"], goal[2]])
            route = self.route_search.update(self.last_obstacle_mask, pos, goal)
            if route is None:
                route = np.linspace([*self.config["start"]["xy"], goal[2]], goal, 69)
                closest = int(np.argmin(np.linalg.norm(route[:, :2] - pos[:2], axis=1)))
                target = select_target_position(route, closest, pos)
            else:
                closest = int(np.argmin(np.linalg.norm(route[:, :2] - pos[:2], axis=1)))
                target = route[min(closest + 14, len(route) - 1)]
        if self.spline is not None:
            mask = self.last_obstacle_mask
            if mask is None:
                return
            clear = occupancy_clear(mask)
            pos = np.array(config["start"]["xy"])
            goal = np.asarray(config["target"][:2])
            detour = self.route_search.display
            if detour:
                points = np.asarray(detour)
            elif self.spline.source is not None and len(self.spline.source) == 2:
                points = self.spline.source
            else:
                points = np.array([pos, goal])
            if detour and clear(np.linspace(points[-1],goal,120)):
                points = np.vstack((points,goal))
            self.spline.prepare(points,clear)
            yaw = math.radians(config["start"]["yaw_deg"])
            command = Twist()
            v,w = self.spline.command(pos,yaw,.125)
            horizon = .20+v/self.spline.decel
            times = np.linspace(0,horizon,12)
            theta = yaw + w*times
            if abs(w) > 1e-4:
                delta = np.column_stack((np.sin(theta)-math.sin(yaw),math.cos(yaw)-np.cos(theta))) * (v/w)
            else:
                delta = times[:,None]*v*np.array([math.cos(yaw),math.sin(yaw)])
            if not clear(pos+delta):
                v,w = 0.,0.
                self.spline.v = 0.
            command.linear.x, command.angular.z = v,w
            self.cmd_callback(command)
            self.spline_cmd_pub.publish(command)
            self.local_target = [float(x) for x in target]
            return
        self.local_target = [float(v) for v in target]
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.child_frame_id = "target"
        msg.pose.pose.position.x = float(target[0])
        msg.pose.pose.position.y = float(target[1])
        msg.pose.pose.position.z = float(target[2] if len(target) > 2 else 0.0)
        msg.pose.pose.orientation.w = 1.0
        self.target_pub.publish(msg)

    def integrate_cmd(self, dt: float) -> None:
        if self.collision:
            self.last_cmd = Twist()
            return
        yaw = math.radians(self.yaw_deg)
        self.control_xy[0] += math.cos(yaw) * self.last_cmd.linear.x * dt
        self.control_xy[1] += math.sin(yaw) * self.last_cmd.linear.x * dt
        self.yaw_deg = (self.yaw_deg + math.degrees(self.last_cmd.angular.z * dt) + 180.0) % 360.0 - 180.0

    def tick(self) -> None:
        with self.lock:
            if not self.running:
                return
            now = time.monotonic()
            dt = max(1e-3, min(0.2, now - self.last_update))
            self.last_update = now
            prev_xy = [float(self.control_xy[0]), float(self.control_xy[1])]
            prev_yaw = float(self.yaw_deg)
            if self.motion_enabled:
                self.integrate_cmd(dt)
            config = copy.deepcopy(self.config)
            robot = config.get("robot") or _robot_dict()
            objects = [SimObject(**obj) for obj in config.get("objects", [])]
            if robot_hits_objects(self.control_xy, self.yaw_deg, robot, objects):
                self.collision = True
                self.control_xy = prev_xy
                self.yaw_deg = prev_yaw
                self.last_cmd = Twist()
            config.setdefault("start", {})["xy"] = [float(self.control_xy[0]), float(self.control_xy[1])]
            config["start"]["yaw_deg"] = float(self.yaw_deg)
            yaw_deg = float(self.yaw_deg)
            map_volume = self.map_volume
            geom = footprint_polygon_xy(self.control_xy, math.radians(yaw_deg), robot)
            self.geom_footprint = geom.tolist() + [geom[0].tolist()]

        T_cam = make_camera_pose_from_config(config["start"]["xy"], yaw_deg, config["robot"], config["camera"])
        depth = render_depth(objects, T_cam, config["camera"], map_volume=map_volume)
        with self.lock:
            self.last_depth = depth

        stamp = self.get_clock().now().to_msg()
        depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding="32FC1")
        depth_msg.header.stamp = stamp
        depth_msg.header.frame_id = "camera"
        odom_msg = odom_from_T(T_cam, stamp)
        self.depth_pub.publish(depth_msg)
        self.odom_visual_pub.publish(odom_msg)
        self.odom_pub.publish(odom_msg)
        self.publish_camera_info(stamp, config)
        self.publish_target(stamp, config)
        self.nav_active_pub.publish(Bool(data=True))
        self.nav_paused_pub.publish(Bool(data=False))

    def frame(self) -> dict[str, Any]:
        with self.lock:
            xy = [float(self.control_xy[0]), float(self.control_xy[1])]
            footprint = copy.deepcopy(self.geom_footprint) or copy.deepcopy(self.last_footprint)
            return {
                "robot_xy": xy,
                "robot_yaw_deg": float(self.yaw_deg),
                "robot_footprint_xy": footprint,
                "selected_trajectory_xy": copy.deepcopy(self.last_path),
                "selected_param": [float(self.last_cmd.linear.x), float(self.last_cmd.angular.z)],
                "collision": bool(self.collision),
                "local_target": self.local_target,
                "spline": self.spline.points.tolist() if self.spline is not None and self.spline.points is not None else [],
                "spline_degree": self.spline.degree if self.spline else None,
                "astar_route": self.route_search.display if self.route_search else [],
                "astar_searches": copy.deepcopy(self.route_search.searches) if self.route_search else [],
                "dwa_debug": copy.deepcopy(self.last_dwa_debug),
                "depth_u8": image_u8_payload(self.last_depth, 0.0, float(self.config["camera"]["max_range"])),
                "obstacle_u8": self.last_obstacle_mask,
                "esdf_u8": self.last_esdf_grid,
                "next_start": {"xy": xy, "yaw_deg": float(self.yaw_deg)},
            }


class RunRequest(BaseModel):
    config: dict[str, Any]
    reset: bool | None = None


class LoadMapRequest(BaseModel):
    map_name: str | None = None
    map_path: str | None = None
    start_xy: list[float] | None = None
    yaw_deg: float = 0.0


app = FastAPI(title="TinyNav ROS Planning Simulator")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
SIM_NODE: RosPlanningSimNode | None = None
EXECUTOR: MultiThreadedExecutor | None = None
PROCS: list[subprocess.Popen] = []
CHILD_SCRIPTS = (
    "tinynav/core/planning_node.py",
    "tinynav/platforms/simulator_control.py",
)
_LAST_PLANNING_RESET = 0.0
_PLANNING_RESET_COOLDOWN_S = 1.0


def _require_sim() -> RosPlanningSimNode:
    if SIM_NODE is None:
        raise HTTPException(status_code=503, detail="ROS simulator is not ready")
    return SIM_NODE


def start_ros() -> None:
    global SIM_NODE, EXECUTOR
    if SIM_NODE is not None:
        return
    rclpy.init(args=None)
    SIM_NODE = RosPlanningSimNode()
    EXECUTOR = MultiThreadedExecutor(num_threads=4)
    EXECUTOR.add_node(SIM_NODE)
    threading.Thread(target=EXECUTOR.spin, daemon=True).start()


def _active_robot_type() -> str:
    if SIM_NODE is None:
        return "go2"
    return str(SIM_NODE.config.get("robot", {}).get("name", "go2")).strip().lower()


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(key, "1")
    env["ROBOT_TYPE"] = _active_robot_type()
    env["TINYNAV_SIM_DWA_DEBUG"] = "1"
    env.setdefault("TINYNAV_SIM_OCC_DILATION_M", "0.20")
    weights = SIM_NODE.config.get("dwa", {}) if SIM_NODE is not None else {}
    for term in ("esdf", "dist", "heading"):
        env[f"TINYNAV_SIM_DWA_{term.upper()}"] = str(weights.get(term, 1.0))
    return env


def _prune_procs() -> None:
    alive = []
    for proc in PROCS:
        if proc.poll() is None:
            alive.append(proc)
    PROCS[:] = alive


def _stop_script(script: str, grace_s: float = 1.0) -> None:
    _prune_procs()
    victims = [p for p in PROCS if script in " ".join(p.args)]
    for proc in victims:
        proc.terminate()
    deadline = time.monotonic() + grace_s
    for proc in victims:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=1.0)
    _prune_procs()


def _spawn_if_needed(script: str) -> None:
    _prune_procs()
    if any(script in " ".join(p.args) for p in PROCS):
        return
    PROCS.append(subprocess.Popen(["uv", "run", "python", script], cwd=str(REPO_ROOT), env=_child_env()))


def ensure_ros_loop(reset_planning: bool = False, force: bool = False) -> int:
    """Start planning/control children. Optionally restart planning to clear occupancy."""
    global _LAST_PLANNING_RESET
    if reset_planning:
        now = time.monotonic()
        if force or (now - _LAST_PLANNING_RESET) >= _PLANNING_RESET_COOLDOWN_S:
            _stop_script("tinynav/core/planning_node.py")
            _LAST_PLANNING_RESET = now
    for script in CHILD_SCRIPTS[:1] if os.environ.get("TINYNAV_SIM_SPLINE") == "1" else CHILD_SCRIPTS:
        _spawn_if_needed(script)
    return sum(1 for p in PROCS if p.poll() is None)


def stop_children() -> None:
    _prune_procs()
    for proc in list(PROCS):
        proc.terminate()
    for proc in list(PROCS):
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=1.0)
    PROCS.clear()


@app.on_event("startup")
def startup() -> None:
    start_ros()


@app.on_event("shutdown")
def shutdown() -> None:
    stop_children()
    if EXECUTOR is not None:
        EXECUTOR.shutdown()
    if SIM_NODE is not None:
        SIM_NODE.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/default-config")
def get_default_config() -> dict[str, Any]:
    return default_config()


@app.get("/api/map-catalog")
def map_catalog() -> dict[str, Any]:
    root = MAPS_ROOT
    maps = list_map_catalog()
    return {
        "maps_root": str(root.resolve() if root.exists() else root),
        "maps_root_exists": root.is_dir(),
        "maps": maps,
    }


@app.post("/api/load-map")
def load_map(request: LoadMapRequest) -> dict[str, Any]:
    try:
        resolved = resolve_map_path(request.map_name, request.map_path)
        config = map_config_for_path(resolved, request.start_xy, request.yaw_deg)
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if SIM_NODE is not None:
        SIM_NODE.set_config(config, reset=True)
    volume = load_map_volume(config["map_path"])
    return {
        "config": config,
        "map_info": volume.info().as_dict() if volume else None,
        "map_background": rgb_payload(volume.background_rgb()) if volume else None,
    }


@app.get("/api/map-info")
def map_info(map_path: str) -> dict[str, Any]:
    try:
        volume = load_map_volume(map_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if volume is None:
        raise HTTPException(status_code=400, detail="map_path is required")
    return {
        "map_info": volume.info().as_dict(),
        "map_background": rgb_payload(volume.background_rgb()),
    }


@app.get("/api/robot-presets")
def get_robot_presets() -> dict[str, Any]:
    return {"presets": [{"name": name, "robot": copy.deepcopy(robot)} for name, robot in ROBOT_PRESETS.items()]}


@app.post("/api/update-config")
def update_config(request: RunRequest) -> dict[str, Any]:
    node = _require_sim()
    if not isinstance(request.config, dict):
        raise HTTPException(status_code=400, detail="config must be an object")
    try:
        weights = {key: float(request.config.get("dwa", {}).get(key, 1.0))
                   for key in ("esdf", "dist", "heading")}
        if not all(.05 <= value <= 10 for value in weights.values()):
            raise ValueError
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail="DWA multipliers must be in [0.05, 10]") from exc
    weights_changed = weights != node.config.get("dwa", {})
    request.config["dwa"] = weights
    reset = bool(request.reset)
    prev_robot = node.config.get("robot", {}).get("name")
    node.set_config(copy.deepcopy(request.config), reset=reset)
    robot_changed = prev_robot != node.config.get("robot", {}).get("name")
    if robot_changed:
        _stop_script("tinynav/platforms/simulator_control.py")
    if reset or robot_changed or weights_changed:
        ensure_ros_loop(reset_planning=True, force=robot_changed or weights_changed)
    return {"ok": True, "robot_changed": robot_changed}


@app.post("/api/start-ros-loop")
def start_ros_loop() -> dict[str, Any]:
    return {"ok": True, "process_count": ensure_ros_loop(reset_planning=True, force=True)}


@app.post("/api/motion/{enabled}")
def motion(enabled: bool) -> dict[str, bool]:
    node = _require_sim()
    with node.lock:
        node.motion_enabled = enabled
        node.last_cmd = Twist()
    return {"motion_enabled": enabled}


@app.get("/api/sim-state")
def sim_state() -> dict[str, Any]:
    return {"frame": _require_sim().frame()}


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("TINYNAV_PLANNING_WEB_PORT", "8766")))


if __name__ == "__main__":
    main()
