"""Shared planning inputs for simulators using metric depth and camera poses."""

from typing import Any

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool

from tool.simulator.planning_scene import cam_size


def odom_from_T(T: np.ndarray, stamp, frame_id: str = "world", child_frame_id: str = "camera") -> Odometry:
    quat = R.from_matrix(T[:3, :3]).as_quat()
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.child_frame_id = child_frame_id
    msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = map(float, T[:3, 3])
    (
        msg.pose.pose.orientation.x,
        msg.pose.pose.orientation.y,
        msg.pose.pose.orientation.z,
        msg.pose.pose.orientation.w,
    ) = map(float, quat)
    return msg


class PlanningInputs:
    def __init__(self, node):
        self.depth_pub = node.create_publisher(Image, "/slam/depth", 10)
        self.odom_visual_pub = node.create_publisher(Odometry, "/slam/odometry_visual", 10)
        self.odom_pub = node.create_publisher(Odometry, "/slam/odometry", 10)
        self.target_pub = node.create_publisher(Odometry, "/control/target_pose", 10)
        self.camera_info_pub = node.create_publisher(CameraInfo, "/camera/camera/infra2/camera_info", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.nav_active_pub = node.create_publisher(Bool, "/nav/active", latched)
        self.nav_paused_pub = node.create_publisher(Bool, "/nav/paused", latched)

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
        msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        # Right projection for a horizontal 6 cm baseline: Tx = -fx * B.
        msg.p = [fx, 0.0, cx, -0.06 * fx, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.camera_info_pub.publish(msg)

    def publish_target(self, stamp, config: dict[str, Any]) -> None:
        target = config.get("target", [4.0, 0.0, 0.0])
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.child_frame_id = "target"
        msg.pose.pose.position.x = float(target[0])
        msg.pose.pose.position.y = float(target[1])
        msg.pose.pose.position.z = float(target[2] if len(target) > 2 else 0.0)
        msg.pose.pose.orientation.w = 1.0
        self.target_pub.publish(msg)

    def publish(self, stamp, config, T_cam, depth, *, active=True):
        # The planner pairs depth and odometry by exact stamp. Pack the
        # float image directly so Kit does not need a matching cv_bridge ABI.
        depth_msg = Image()
        depth_msg.height, depth_msg.width = depth.shape
        depth_msg.encoding = "32FC1"
        depth_msg.step = 4 * depth_msg.width
        depth_msg.data = depth.astype("<f4", copy=False).tobytes()
        depth_msg.header.stamp = stamp
        depth_msg.header.frame_id = "camera"
        odom_msg = odom_from_T(T_cam, stamp)
        self.publish_camera_info(stamp, config)
        self.depth_pub.publish(depth_msg)
        self.odom_visual_pub.publish(odom_msg)
        self.odom_pub.publish(odom_msg)
        self.publish_target(stamp, config)
        self.nav_active_pub.publish(Bool(data=active))
        self.nav_paused_pub.publish(Bool(data=False))
