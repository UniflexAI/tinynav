import argparse
import logging
import os
import time
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool
from tinynav.core.control import ControllerConfig, PathTrackerController, pose_to_matrix
from tinynav.core.robot_specs import ROBOT_CONFIG

# Module-level logger for cases where self.get_logger() is not available
logger = logging.getLogger(__name__)


def _msg_pose_to_matrix(pose) -> np.ndarray:
    position = pose.position
    rot = pose.orientation
    return pose_to_matrix(
        position.x,
        position.y,
        position.z,
        rot.x,
        rot.y,
        rot.z,
        rot.w,
    )


def _header_stamp_to_seconds(header) -> float:
    return float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9


class CmdVelControlNode(Node):
    def __init__(self, controller_mode: str | None = None):
        super().__init__('cmd_vel_control_node')
        self.robot = ROBOT_CONFIG
        self.logger = self.get_logger()  # Use ROS2 logger
        default_mode = controller_mode or os.environ.get('TINYNAV_CONTROLLER', 'pid').strip().lower()
        self.declare_parameter('controller_mode', default_mode)
        resolved_mode = str(self.get_parameter('controller_mode').value).strip().lower()

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_sub = self.create_subscription(Odometry, '/slam/odometry', self.pose_callback, 10)
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)
        self.last_path_time = 0.0
        self.pose = None
        self.path = None

        # === Control loop (ported from planning_node_compare style) ===
        # Planner input is typically 7-10 Hz; over-driving cmd publish rate amplifies jitter.
        self.cmd_rate_hz = 12.0
        # Use minima; actual stale thresholds are scaled by observed planner period.
        self.path_stale_slow_s = 0.35
        self.path_stale_stop_s = 0.8
        self.path_stale_slow_factor = 3.5
        self.path_stale_stop_factor = 5.0
        self.max_linear_acc = 0.6   # m/s^2
        self.max_angular_acc = 0.8  # rad/s^2
        self.max_angular_speed = self.robot.max_angular_vel  # rad/s
        self.max_forward_speed = self.robot.max_linear_vel  # m/s
        self.planner_dt = 0.1       # trajectory dt in planning_node
        # planning_node publishes path with for j in range(..., step=10), so points are ~1.0 s apart.
        self.path_pose_stride = 10
        self.path_period_ema = 0.12
        self.path_filter_tau = 0.30
        self.lookahead_steps = 1
        # Static-friction compensation: very small vx often cannot move the robot.
        self.min_effective_linear_speed = self.robot.min_linear_vel
        self.min_effective_angular_speed = self.robot.min_angular_vel
        self.linear_engage_threshold = 0.04
        self.fixed_reverse_speed = 0.3
        # Hack: if path first segment points far away from robot heading,
        # rotate in place instead of publishing near-zero cmd_vel.
        self.force_turn_heading_threshold = np.deg2rad(80.0)

        self.controller = PathTrackerController(
            ControllerConfig(
                mode=resolved_mode,
                max_forward_speed=self.max_forward_speed,
                max_angular_speed=self.max_angular_speed,
                max_linear_acc=self.max_linear_acc,
                max_angular_acc=self.max_angular_acc,
                min_effective_linear_speed=self.min_effective_linear_speed,
                min_effective_angular_speed=self.min_effective_angular_speed,
                fixed_reverse_speed=self.fixed_reverse_speed,
                force_turn_heading_threshold=float(self.force_turn_heading_threshold),
                planner_dt=self.planner_dt,
                path_pose_stride=self.path_pose_stride,
                lookahead_steps=self.lookahead_steps,
            )
        )
        self.logger.info(f"CmdVelControlNode initialized with controller_mode={resolved_mode!r}")

        self.latest_cmd = Twist()
        self.prev_cmd = Twist()
        self.last_cmd_pub_time = time.monotonic()
        self.last_path_update_time = None
        self._paused = False
        self._nav_active = False
        _latched_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, '/nav/paused', self._on_paused, _latched_qos)
        self.create_subscription(Bool, '/nav/active', self._on_nav_active, _latched_qos)
        self.cmd_timer = self.create_timer(1.0 / self.cmd_rate_hz, self.cmd_timer_callback)

    def _on_paused(self, msg: Bool):
        self._paused = msg.data
        if not self._paused:
            # Reset prev_cmd and controller integrators so resume starts cleanly from zero
            self.prev_cmd = Twist()
            self.controller.reset()

    def _on_nav_active(self, msg: Bool):
        was_active = self._nav_active
        self._nav_active = bool(msg.data)
        if was_active and not self._nav_active:
            self.latest_cmd = Twist()
            self.prev_cmd = Twist()
            self.last_path_update_time = None
            self.controller.reset()
            # Send one stop when navigation is deactivated, then stay silent so
            # manual teleop can own /cmd_vel without being overwritten by zeros.
            self.cmd_pub.publish(Twist())

    def pose_callback(self, msg):
        self.pose = msg
        T_cam = _msg_pose_to_matrix(msg.pose.pose)
        stamp_s = _header_stamp_to_seconds(msg.header)
        self.controller.update_odometry(T_cam, stamp_s=stamp_s)

    def _clamp_step(self, target: float, current: float, max_delta: float) -> float:
        return float(np.clip(target - current, -max_delta, max_delta) + current)

    def cmd_timer_callback(self):
        now = time.monotonic()
        dt = max(1e-3, now - self.last_cmd_pub_time)
        self.last_cmd_pub_time = now

        if not self._nav_active:
            return

        if self._paused:
            self.cmd_pub.publish(Twist())
            self.prev_cmd = Twist()
            self.controller.reset()
            return

        # Stale-path protection: slow down, then stop if planner has not refreshed.
        age = float('inf') if self.last_path_update_time is None else (now - self.last_path_update_time)
        stale_slow_s = max(self.path_stale_slow_s, self.path_period_ema * self.path_stale_slow_factor)
        stale_stop_s = max(self.path_stale_stop_s, self.path_period_ema * self.path_stale_stop_factor)

        if self.controller.config.mode != 'open_loop' and age <= stale_stop_s:
            vx, vyaw = self.controller.compute_command(now_s=now)
            self.latest_cmd.linear.x = float(vx)
            self.latest_cmd.linear.y = 0.0
            self.latest_cmd.angular.z = float(vyaw)

        target_cmd = Twist()
        target_cmd.linear.x = self.latest_cmd.linear.x
        target_cmd.angular.z = self.latest_cmd.angular.z
        if age > stale_stop_s:
            target_cmd.linear.x = 0.0
            target_cmd.angular.z = 0.0
            self.controller.reset()
        elif age > stale_slow_s:
            target_cmd.linear.x *= 0.3
            target_cmd.angular.z *= 0.5

        out = Twist()
        out.linear.y = 0.0

        # Reverse is a predefined planner vocabulary: straight back at fixed speed.
        # Do not smooth or re-lock it here; just pass it through while stale/paused guards still work.
        if target_cmd.linear.x < 0.0:
            out.linear.x = target_cmd.linear.x
            out.angular.z = 0.0
            self.cmd_pub.publish(out)
            self.prev_cmd = out
            return

        # Forward/turning commands still get acceleration limiting and robot minimum-speed locks.
        max_dv = self.max_linear_acc * dt
        # If we just left reverse mode, do not let acceleration limiting leak another reverse command.
        prev_linear_x = 0.0 if self.prev_cmd.linear.x < 0.0 else self.prev_cmd.linear.x
        out.linear.x = self._clamp_step(target_cmd.linear.x, prev_linear_x, max_dv)
        # Do not acceleration-limit yaw. The planner/control layer already decides the turn rate,
        # and forced rotate-in-place should take effect immediately.
        out.angular.z = float(np.clip(target_cmd.angular.z, -self.max_angular_speed, self.max_angular_speed))

        # Linear x: robot cannot execute tiny non-zero speeds reliably.
        # When engaging forward motion, snap to +min; when stopping/decaying, snap to 0.
        if 0.0 < out.linear.x < self.min_effective_linear_speed:
            out.linear.x = self.min_effective_linear_speed if target_cmd.linear.x >= self.min_effective_linear_speed else 0.0
        elif abs(out.linear.x) < self.min_effective_linear_speed:
            out.linear.x = 0.0

        # Angular z: same idea; tiny requested turns snap to executable min, decays snap to 0.
        if 0.0 < abs(out.angular.z) < self.min_effective_angular_speed:
            if abs(target_cmd.angular.z) >= self.min_effective_angular_speed:
                out.angular.z = float(np.sign(target_cmd.angular.z) * self.min_effective_angular_speed)
            else:
                out.angular.z = 0.0

        self.cmd_pub.publish(out)
        self.prev_cmd = out

    def path_callback(self, msg):
        if not self._nav_active:
            return
        if msg is None or self.pose is None:
            return
        if len(msg.poses) < 2:
            return
        self.path = msg

        ros_now = self.get_clock().now().to_msg()
        self.last_path_time = ros_now.sec + ros_now.nanosec * 1e-9
        now_mono = time.monotonic()
        if self.last_path_update_time is not None:
            period = np.clip(now_mono - self.last_path_update_time, 0.05, 0.5)
            self.path_period_ema = 0.85 * self.path_period_ema + 0.15 * float(period)
        self.last_path_update_time = now_mono

        cam_poses = [_msg_pose_to_matrix(ps.pose) for ps in self.path.poses]
        self.controller.update_path(cam_poses)
        vx, vyaw = self.controller.compute_command(now_s=now_mono)

        self.latest_cmd.linear.x = float(vx)
        self.latest_cmd.linear.y = 0.0
        self.latest_cmd.angular.z = float(vyaw)
        age = 0.0 if self.last_path_update_time is None else (time.monotonic() - self.last_path_update_time)
        self.logger.debug(
            f"cmd mode={self.controller.config.mode} vx={self.latest_cmd.linear.x:.3f} "
            f"vyaw={self.latest_cmd.angular.z:.3f} path_age={age:.2f}s path_dt_ema={self.path_period_ema:.2f}s"
        )

    def destroy_node(self):
        self.logger.info("Destroying cmd_vel_control connection.")
        super().destroy_node()


def main(args=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--controller', choices=['open_loop', 'pid', 'mpc'], default=None)
    known_args, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(filename)s:%(lineno)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    node = CmdVelControlNode(controller_mode=known_args.controller)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
