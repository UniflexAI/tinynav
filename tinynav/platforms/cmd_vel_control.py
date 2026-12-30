import logging
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Bool

from tinynav.core.path_tracker import (
    OdometryState,
    PathTracker,
    T_ROBOT_TO_CAMERA,
    TrackerConfig,
    stamp_to_ns,
)
from tinynav.core.robot_specs import ROBOT_CONFIG

# Module-level logger for cases where self.get_logger() is not available
logger = logging.getLogger(__name__)


def _pose_msg_to_matrix(pose_msg) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    position = pose_msg.position
    rot = pose_msg.orientation
    quat = [rot.x, rot.y, rot.z, rot.w]
    T[:3, :3] = R.from_quat(quat).as_matrix()
    T[:3, 3] = np.array([position.x, position.y, position.z], dtype=np.float64)
    return T


class CmdVelControlNode(Node):
    def __init__(self):
        super().__init__('cmd_vel_control_node')
        self.robot = ROBOT_CONFIG
        self.logger = self.get_logger()  # Use ROS2 logger
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_sub = self.create_subscription(Odometry, '/slam/odometry', self.pose_callback, 10)
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)
        self.T_robot_to_camera = T_ROBOT_TO_CAMERA.copy()
        self.last_path_time = 0.0
        self.pose = None
        self.odom_state: OdometryState | None = None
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
        self.force_turn_heading_threshold = float(np.deg2rad(80.0))

        # === Opt-in closed-loop controller parameters (default: legacy) ===
        self.declare_parameter('controller_mode', 'legacy')
        self.declare_parameter('enable_latency_compensation', True)
        self.declare_parameter('max_latency_s', 0.25)
        self.declare_parameter('enable_engage_floor', True)
        self.declare_parameter('preserve_stale_curvature', True)
        self.declare_parameter('preserve_accel_curvature', True)
        self.declare_parameter('suppress_stale_after_pause', True)
        self.declare_parameter('mpc_horizon', 10)
        self.declare_parameter('mpc_max_solve_ms', 8.0)
        self.declare_parameter('pid_kp_lat', 1.8)
        self.declare_parameter('pid_ki_lat', 0.12)
        self.declare_parameter('pid_kd_lat', 0.22)
        self.declare_parameter('pid_kp_yaw', 2.0)
        self.declare_parameter('pid_ki_yaw', 0.08)
        self.declare_parameter('pid_kd_yaw', 0.12)
        self.declare_parameter('pid_kp_v', 1.0)
        self.declare_parameter('pid_ki_v', 0.12)
        self.declare_parameter('pid_kd_v', 0.04)

        mode = str(self.get_parameter('controller_mode').value).strip().lower()
        if mode not in ('legacy', 'pid', 'mpc'):
            self.logger.warning(f"Unknown controller_mode={mode!r}; falling back to 'legacy'.")
            mode = 'legacy'
        self.controller_mode = mode

        tracker_cfg = TrackerConfig.from_robot_config(
            self.robot,
            mode=self.controller_mode,
            max_linear_acc=self.max_linear_acc,
            max_angular_acc=self.max_angular_acc,
            linear_engage_threshold=self.linear_engage_threshold,
            fixed_reverse_speed=self.fixed_reverse_speed,
            force_turn_heading_threshold=self.force_turn_heading_threshold,
            planner_dt=self.planner_dt,
            path_pose_stride=self.path_pose_stride,
            lookahead_steps=self.lookahead_steps,
            path_stale_slow_s=self.path_stale_slow_s,
            path_stale_stop_s=self.path_stale_stop_s,
            path_stale_slow_factor=self.path_stale_slow_factor,
            path_stale_stop_factor=self.path_stale_stop_factor,
            enable_latency_compensation=bool(self.get_parameter('enable_latency_compensation').value),
            max_latency_s=float(self.get_parameter('max_latency_s').value),
            enable_engage_floor=bool(self.get_parameter('enable_engage_floor').value),
            preserve_stale_curvature=bool(self.get_parameter('preserve_stale_curvature').value),
            preserve_accel_curvature=bool(self.get_parameter('preserve_accel_curvature').value),
            suppress_stale_after_pause=bool(self.get_parameter('suppress_stale_after_pause').value),
            mpc_horizon=int(self.get_parameter('mpc_horizon').value),
            mpc_max_solve_ms=float(self.get_parameter('mpc_max_solve_ms').value),
            pid_kp_lat=float(self.get_parameter('pid_kp_lat').value),
            pid_ki_lat=float(self.get_parameter('pid_ki_lat').value),
            pid_kd_lat=float(self.get_parameter('pid_kd_lat').value),
            pid_kp_yaw=float(self.get_parameter('pid_kp_yaw').value),
            pid_ki_yaw=float(self.get_parameter('pid_ki_yaw').value),
            pid_kd_yaw=float(self.get_parameter('pid_kd_yaw').value),
            pid_kp_v=float(self.get_parameter('pid_kp_v').value),
            pid_ki_v=float(self.get_parameter('pid_ki_v').value),
            pid_kd_v=float(self.get_parameter('pid_kd_v').value),
        )
        self.tracker = PathTracker(config=tracker_cfg, T_robot_to_camera=self.T_robot_to_camera)
        self.logger.info(f"CmdVelControlNode started with controller_mode={self.controller_mode!r}")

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
            # Reset prev_cmd so resume starts from zero cleanly
            self.prev_cmd = Twist()
            self.tracker.output_stage.on_resume()

    def _on_nav_active(self, msg: Bool):
        was_active = self._nav_active
        self._nav_active = bool(msg.data)
        if was_active and not self._nav_active:
            self.latest_cmd = Twist()
            self.prev_cmd = Twist()
            self.last_path_update_time = None
            self.tracker.reset()
            # Send one stop when navigation is deactivated, then stay silent so
            # manual teleop can own /cmd_vel without being overwritten by zeros.
            self.cmd_pub.publish(Twist())

    def pose_callback(self, msg):
        self.pose = msg
        T_cam = _pose_msg_to_matrix(msg.pose.pose)
        stamp = msg.header.stamp
        stamp_ns = stamp_to_ns(stamp.sec, stamp.nanosec) if (stamp.sec or stamp.nanosec) else None
        self.odom_state = self.tracker.update_odometry_from_matrix(T_cam, stamp_ns=stamp_ns)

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
            self.tracker.output_stage.reset()
            return

        age = float('inf') if self.last_path_update_time is None else (now - self.last_path_update_time)

        if self.controller_mode == 'legacy':
            out_vx, out_vyaw = self.tracker.output_stage.apply(
                target_vx=self.latest_cmd.linear.x,
                target_vyaw=self.latest_cmd.angular.z,
                dt=dt,
                path_age_s=age,
                path_period_ema=self.path_period_ema,
                paused=False,
            )
        else:
            ros_now = self.get_clock().now().to_msg()
            now_ns = stamp_to_ns(ros_now.sec, ros_now.nanosec)
            cmd = self.tracker.step_output(
                odom=self.odom_state,
                dt=dt,
                path_age_s=age,
                path_period_ema=self.path_period_ema,
                paused=False,
                now_ns=now_ns,
            )
            out_vx, out_vyaw = cmd.vx, cmd.vyaw
            self.latest_cmd.linear.x = float(out_vx)
            self.latest_cmd.angular.z = float(out_vyaw)

        out = Twist()
        out.linear.x = float(out_vx)
        out.linear.y = 0.0
        out.angular.z = float(out_vyaw)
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

        poses_cam = [_pose_msg_to_matrix(ps.pose) for ps in self.path.poses]
        stamps_ns = [stamp_to_ns(ps.header.stamp.sec, ps.header.stamp.nanosec) for ps in self.path.poses]
        self.tracker.set_path(poses_cam, stamps_ns=stamps_ns)

        if self.controller_mode == 'legacy':
            cmd = self.tracker.compute_command(odom=self.odom_state, dt=1.0 / self.cmd_rate_hz)
            self.latest_cmd.linear.x = float(cmd.vx)
            self.latest_cmd.linear.y = float(cmd.vy)
            self.latest_cmd.angular.z = float(cmd.vyaw)
        age = 0.0 if self.last_path_update_time is None else (time.monotonic() - self.last_path_update_time)
        self.logger.debug(
            f"cmd mode={self.controller_mode} vx={self.latest_cmd.linear.x:.3f} "
            f"vyaw={self.latest_cmd.angular.z:.3f} path_age={age:.2f}s "
            f"path_dt_ema={self.path_period_ema:.2f}s"
        )

    def destroy_node(self):
        self.logger.info("Destroying cmd_vel_control connection.")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(filename)s:%(lineno)s - %(message)s",
    )
    node = CmdVelControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
