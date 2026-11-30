"""Independent simulation IMU/rotation clearance; oracle map fixes are opt-in tests."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import Int64, String


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--volume-module", required=True)
    parser.add_argument("--fault-file", required=True)
    parser.add_argument("--host-scene-root", default="")
    parser.add_argument("--max-seconds", type=float, default=300.0)
    args = parser.parse_args()
    if not 0 < int(__import__("os").environ.get("ROS_DOMAIN_ID", "0")) < 233:
        raise SystemExit("Use an explicitly isolated simulation ROS domain")
    sys.path.insert(0, args.volume_module)
    from volume import CollisionVolume

    assets = json.loads(Path(args.assets).read_text())
    collision = assets["collision"]
    prefix = args.host_scene_root
    if prefix and collision.startswith(prefix):
        collision = "/scene" + collision[len(prefix) :]
    grid = CollisionVolume(collision, **assets.get("footprint", {}))
    rclpy.init()
    node = rclpy.create_node("office_recovery_independent_sensors")
    imu_pub = node.create_publisher(Imu, "/localization/imu", 10)
    clearance_pub = node.create_publisher(String, "/localization/rotation_clearance", 1)
    fix_pub = node.create_publisher(Odometry, "/map/relocalization", 10)
    accepted_pub = node.create_publisher(Odometry, "/map/relocalization_fix", 10)
    epoch_pub = node.create_publisher(Int64, "/localization/map_epoch", 10)
    current = {}
    last = [None, None]
    recovery = {}
    node.create_subscription(
        PoseStamped, "/camera/camera/vio_image", lambda m: current.update(raw=m), 1
    )

    def status(msg):
        try:
            recovery.update(json.loads(msg.data))
        except ValueError:
            pass

    node.create_subscription(String, "/localization/recovery/status", status, 1)

    def tick():
        try:
            state = json.loads((Path(args.runtime) / "state.json").read_text())
            cfg = (
                json.loads(Path(args.fault_file).read_text())
                if Path(args.fault_file).exists()
                else {}
            )
        except (OSError, ValueError):
            return
        now = time.monotonic()
        yaw = math.radians(state["yaw_deg"])
        imu = Imu()
        imu.header.stamp = node.get_clock().now().to_msg()
        imu.header.frame_id = "base_link"
        imu.orientation.z = math.sin(yaw / 2)
        imu.orientation.w = math.cos(yaw / 2)
        imu.orientation_covariance[0] = 0.001
        if last[0] is not None:
            delta = math.atan2(math.sin(yaw - last[1]), math.cos(yaw - last[1]))
            imu.angular_velocity.z = delta / max(0.001, now - last[0])
        last[:] = [now, yaw]
        imu_pub.publish(imu)
        x, y, z = state["position"]
        limits = []
        for sign in (1, -1):
            safe = 0.0
            for degrees in range(0, 34, 2):
                if not grid.free(x, y, z, yaw + sign * math.radians(degrees)):
                    break
                safe = float(degrees)
            limits.append(safe)
        certificate = {
            "frame": "base_link",
            "source": "simulation_collision_volume",
            "level": True,
            "stamp_ns": node.get_clock().now().nanoseconds,
            "left_deg": limits[0],
            "right_deg": limits[1],
        }
        clearance_pub.publish(String(data=json.dumps(certificate)))
        if cfg.get("publish_map_fix") and "raw" in current:
            raw = current["raw"]
            fix = Odometry()
            fix.header = raw.header
            fix.header.frame_id = "world"
            fix.pose.pose = raw.pose
            fix_pub.publish(fix)
            accepted_pub.publish(fix)
            if cfg.get("publish_epoch_ack"):
                epoch_pub.publish(Int64(data=node.get_clock().now().nanoseconds))

    node.create_timer(0.05, tick)
    end = time.monotonic() + args.max_seconds if args.max_seconds>0 else float("inf")
    try:
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
