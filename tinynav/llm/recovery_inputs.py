"""ROS measurements for recovery; independent IMU and body-clearance contracts."""

import json
import math
import os
import time


def pose_dict(message):
    p, q = message.pose.pose.position, message.pose.pose.orientation
    return {
        "x": p.x,
        "y": p.y,
        "z": p.z,
        "yaw_deg": math.degrees(
            math.atan2(2 * (q.y * q.z - q.w * q.x), 2 * (q.x * q.z + q.w * q.y))
        ),
        "frame": message.header.frame_id,
    }


def stamp_ns(message):
    return message.header.stamp.sec * 10**9 + message.header.stamp.nanosec


class RecoveryInputs:
    def __init__(
        self, ros, recovery, fix_topic="/map/relocalization", map_epoch_topic=None
    ):
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, LaserScan
        from std_msgs.msg import String, Int64

        self.ros, self.recovery = ros, recovery
        self.health = recovery.health
        self.map_ack_ns = 0
        if map_epoch_topic:
            from pilot_interfaces.msg import MapEpoch
            from rclpy.qos import QoSProfile, DurabilityPolicy

            ros.create_subscription(
                MapEpoch,
                map_epoch_topic,
                lambda m: self.map_epoch(m.epoch_ns),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
        else:
            ros.create_subscription(
                Int64, "/localization/map_epoch", lambda m: self.map_epoch(m.data), 10
            )
        self.status_pub = ros.create_publisher(
            String, "/localization/recovery/status", 1
        )
        ros.create_subscription(Odometry, "/slam/odometry_visual", self.pose, 10)
        ros.create_subscription(Odometry, fix_topic, self.fix, 10)
        ros.create_subscription(Imu, "/localization/imu", self.imu, 20)
        ros.create_subscription(Imu, "/imu/data", self.imu, 20)
        ros.create_subscription(String, "/localization/quality", self.quality, 10)
        ros.create_subscription(
            String, "/localization/rotation_clearance", self.clearance, 10
        )
        ros.create_subscription(LaserScan, "/scan", self.scan, 1)
        self.timer = ros.create_timer(0.05, self.tick)

    def map_epoch(self, stamp):
        self.map_ack_ns = stamp

    def tick(self):
        from std_msgs.msg import String

        self.health.tick(time.monotonic())
        self.status_pub.publish(
            String(data=json.dumps(self.recovery.fields(), allow_nan=False))
        )

    def pose(self, message):
        covariance = message.pose.covariance
        variance = max(covariance[0], covariance[7])
        std = math.sqrt(variance) if math.isfinite(variance) and variance > 0 else None
        self.health.pose(pose_dict(message), stamp_ns(message), time.monotonic(), std)

    def imu(self, message):
        if message.header.frame_id not in ("base_link", "base_imu"):
            return
        if (
            not 0
            <= self.ros.get_clock().now().nanoseconds - stamp_ns(message)
            <= 250_000_000
        ):
            return
        q = message.orientation
        norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
        level = (
            0.9 <= norm <= 1.1
            and message.orientation_covariance[0] >= 0
            and (1 - 2 * (q.x * q.x + q.y * q.y)) > math.cos(math.radians(8))
        )
        self.health.imu(message.angular_velocity.z, time.monotonic(), level)

    def quality(self, message):
        try:
            value = json.loads(message.data)
            stamp = value.get("stamp_ns")
            if (
                isinstance(stamp, int)
                and 0 <= self.ros.get_clock().now().nanoseconds - stamp < 500_000_000
            ):
                self.health.estimator(value, time.monotonic())
        except (ValueError, TypeError):
            return

    def clearance(self, message):
        try:
            value = json.loads(message.data)
            stamp = value.get("stamp_ns")
            if (
                value.get("source") == "simulation_collision_volume"
                and os.environ.get("TINYNAV_RECOVERY_SIMULATION") != "1"
            ):
                return
            if (
                isinstance(stamp, int)
                and 0 <= self.ros.get_clock().now().nanoseconds - stamp < 250_000_000
            ):
                self.recovery.note_clearance(value, time.monotonic())
        except (ValueError, TypeError):
            return

    def scan(self, message):
        if message.header.frame_id != "base_link" or abs(
            message.angle_max - message.angle_min
        ) < math.radians(350):
            return
        if (
            not 0
            <= self.ros.get_clock().now().nanoseconds - stamp_ns(message)
            < 250_000_000
        ):
            return
        if (
            len(message.ranges) < 180
            or not math.isfinite(message.range_max)
            or message.range_max < 0.7
            or not math.isfinite(message.angle_increment)
            or abs(message.angle_increment) < 1e-6
            or abs(
                abs(message.angle_increment) * (len(message.ranges) - 1)
                - abs(message.angle_max - message.angle_min)
            )
            > 0.1
        ):
            return
        if all(
            (math.isinf(v) and v > 0) or (math.isfinite(v) and v > 0.7)
            for v in message.ranges
        ):
            self.recovery.note_clearance(
                {
                    "frame": "base_link",
                    "source": "range_scan",
                    "level": self.health.level,
                    "left_deg": 30.0,
                    "right_deg": 30.0,
                },
                time.monotonic(),
            )

    def fix(self, message):
        now = time.monotonic()
        if not self.health.fields(now)["stable"]:
            return
        stamp = stamp_ns(message)
        if getattr(self.recovery, "needs_map", False) and (
            self.map_ack_ns < self.recovery.alignment.boundary_ns
            or stamp <= self.map_ack_ns
        ):
            return
        with self.health.lock:
            samples = list(self.health.samples)
        if not samples:
            return
        sample = min(samples, key=lambda s: abs(s["stamp_ns"] - stamp))
        if abs(sample["stamp_ns"] - stamp) > 200_000_000 or now - sample["at"] > 2:
            return
        with self.recovery.lock:
            self.recovery.alignment.offer(
                pose_dict(message), sample, stamp, now, self.health.epoch
            )
