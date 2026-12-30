import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation as R
import numpy as np
import logging
import time
from tinynav.core.robot_specs import ROBOT_CONFIG
from tinynav.platforms.pid_tracker import PathReference, PidTracker, TrackerConfig

# Module-level logger for cases where self.get_logger() is not available
logger = logging.getLogger(__name__)


def pose_to_matrix(pose):
    T = np.eye(4)
    position = pose.position
    rot = pose.orientation
    quat = [rot.x, rot.y, rot.z, rot.w]
    T[:3, :3] = R.from_quat(quat).as_matrix()
    T[:3, 3] = np.array([position.x, position.y, position.z]).ravel()
    return T


def stamp_to_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def relative_transform(a, b):
    """Pose of frame b expressed in frame a, without inverting a world pose.

    Subtracting the two translations before rotating keeps the result invariant
    to the world origin; inverting a pose far from the origin left a ~1e-16 m
    residual that flipped zero-translation turns into reverse commands.
    """
    T = np.eye(4)
    T[:3, :3] = a[:3, :3].T @ b[:3, :3]
    T[:3, 3] = a[:3, :3].T @ (b[:3, 3] - a[:3, 3])
    return T


def odom_to_control_center(msg, cam_offset):
    """Control-centre (x, y, yaw) from a camera odometry message.

    Mirrors ``PlanningNode.camera_to_robot_center``: the camera offset is given
    in camera axes (left, up, forward).  Forward is camera +Z, which is also
    the robot heading used by the path poses.
    """
    T_cam = pose_to_matrix(msg.pose.pose)
    R_cam = T_cam[:3, :3]
    centre = T_cam[:3, 3] - R_cam @ cam_offset
    yaw = float(np.arctan2(R_cam[1, 2], R_cam[0, 2]))
    return float(centre[0]), float(centre[1]), yaw


def path_pose_to_robot_pose(pose_stamped, T_robot_to_camera):
    """Robot-frame pose matrix and (x, y, yaw) of one planner path pose."""
    T = pose_to_matrix(pose_stamped.pose) @ T_robot_to_camera
    yaw = float(np.arctan2(T[1, 0], T[0, 0]))
    return T, (float(T[0, 3]), float(T[1, 3]), yaw)


class CmdVelControlNode(Node):
    def __init__(self):
        super().__init__('cmd_vel_control_node')
        self.robot = ROBOT_CONFIG
        self.logger = self.get_logger()  # Use ROS2 logger
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_sub = self.create_subscription(Odometry, '/slam/odometry', self.pose_callback, 10)
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)
        self.T_robot_to_camera = np.array([
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1]]
        )
        self.cam_offset = np.asarray(ROBOT_CONFIG.cam_offset_3d, dtype=float)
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

        # Closed-loop PID tracking.  tracking_mode='legacy' restores the
        # open-loop first-segment behaviour; all other values use the PID
        # tracker whenever a usable path and fresh odometry are available.
        self.declare_parameter('tracking_mode', 'pid')
        self.declare_parameter('lookahead_min', 0.45)
        self.declare_parameter('lookahead_time', 0.9)
        self.declare_parameter('lookahead_max', 1.4)
        self.declare_parameter('angular_ki', 0.55)
        self.declare_parameter('angular_kd', 0.10)
        self.declare_parameter('speed_kp', 0.55)
        self.declare_parameter('speed_ki', 1.20)
        self.declare_parameter('odom_timeout', 0.5)
        self.tracking_mode = str(self.get_parameter('tracking_mode').value).strip().lower()
        self.odom_timeout_s = float(self.get_parameter('odom_timeout').value)
        tracker_cfg = TrackerConfig(
            lookahead_min=float(self.get_parameter('lookahead_min').value),
            lookahead_time=float(self.get_parameter('lookahead_time').value),
            lookahead_max=float(self.get_parameter('lookahead_max').value),
            angular_ki=float(self.get_parameter('angular_ki').value),
            angular_kd=float(self.get_parameter('angular_kd').value),
            speed_kp=float(self.get_parameter('speed_kp').value),
            speed_ki=float(self.get_parameter('speed_ki').value),
        )
        self.tracker = PidTracker(
            tracker_cfg,
            min_speed=self.min_effective_linear_speed,
            max_speed=self.max_forward_speed,
            max_turn_rate=self.max_angular_speed,
            min_turn_rate=self.min_effective_angular_speed,
        )
        self.path_ref = None
        self.pose_time = None
        self._odom_xy = None
        self._odom_yaw = 0.0
        self._odom_speed = 0.0
        self._odom_prev = None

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
        if self._paused:
            self.tracker.reset()
        if not self._paused:
            # Reset prev_cmd so resume starts from zero cleanly
            self.prev_cmd = Twist()

    def _on_nav_active(self, msg: Bool):
        was_active = self._nav_active
        self._nav_active = bool(msg.data)
        if was_active and not self._nav_active:
            self.latest_cmd = Twist()
            self.prev_cmd = Twist()
            self.last_path_update_time = None
            self.path_ref = None
            self.tracker.reset()
            # Send one stop when navigation is deactivated, then stay silent so
            # manual teleop can own /cmd_vel without being overwritten by zeros.
            self.cmd_pub.publish(Twist())

    def _clamp_step(self, target: float, current: float, max_delta: float) -> float:
        return float(np.clip(target - current, -max_delta, max_delta) + current)

    def pose_callback(self, msg):
        self.pose = msg
        now = time.monotonic()
        try:
            x, y, yaw = odom_to_control_center(msg, self.cam_offset)
        except (ValueError, FloatingPointError):
            return
        if not np.isfinite([x, y, yaw]).all():
            return
        prev = self._odom_prev
        if prev is not None:
            dto = now - prev[2]
            if 0.002 <= dto <= 0.5:
                # Measured forward speed of the control centre, low-pass filtered.
                raw = ((x - prev[0]) * np.cos(prev[3]) + (y - prev[1]) * np.sin(prev[3])) / dto
                alpha = 1.0 - float(np.exp(-dto / 0.15))
                self._odom_speed += alpha * (float(raw) - self._odom_speed)
            else:
                self._odom_speed = 0.0
        self._odom_prev = (x, y, now, yaw)
        self._odom_xy = (x, y)
        self._odom_yaw = yaw
        self.pose_time = now

    def _tracked_target(self, now):
        """Closed-loop (vx, wz) for this tick, or None to use latest_cmd."""
        ref = self.path_ref
        if ref is None:
            return None
        if ref.reverse:
            return -self.fixed_reverse_speed, 0.0
        if ref.is_rotation_only:
            # Pure in-place rotation carries no geometric reference; the
            # legacy first-segment command still handles it.
            return None
        if self.pose_time is None or self._odom_xy is None:
            return 0.0, 0.0
        if now - self.pose_time > self.odom_timeout_s:
            # Never drive on stale odometry.
            self.tracker.reset()
            return 0.0, 0.0
        out = self.tracker.step(
            (self._odom_xy[0], self._odom_xy[1], self._odom_yaw),
            self._odom_speed,
            now,
            ref,
        )
        if not out.valid:
            return None
        return out.vx, out.wz

    def _pose_pair_dt(self, first, second, step_idx):
        """Time between two path poses, invariant to the timestamp epoch."""
        nominal = self.planner_dt * self.path_pose_stride * max(1, step_idx)
        try:
            dt_stamp = (stamp_to_ns(second.header.stamp) - stamp_to_ns(first.header.stamp)) * 1e-9
        except (AttributeError, TypeError, ValueError):
            return float(nominal)
        # Identical stamps (what planning_node publishes today) or sub-milli-
        # second gaps fall back to the nominal spacing; a one millisecond shift
        # of the whole epoch no longer changes the chosen spacing.
        if 0.001 <= dt_stamp <= 5.0:
            return float(dt_stamp)
        return float(nominal)

    def cmd_timer_callback(self):
        now = time.monotonic()
        dt = max(1e-3, now - self.last_cmd_pub_time)
        self.last_cmd_pub_time = now

        if not self._nav_active:
            return

        if self._paused:
            self.cmd_pub.publish(Twist())
            self.prev_cmd = Twist()
            return

        # Stale-path protection: slow down, then stop if planner has not refreshed.
        age = float('inf') if self.last_path_update_time is None else (now - self.last_path_update_time)
        stale_slow_s = max(self.path_stale_slow_s, self.path_period_ema * self.path_stale_slow_factor)
        stale_stop_s = max(self.path_stale_stop_s, self.path_period_ema * self.path_stale_stop_factor)
        target_cmd = Twist()
        target_cmd.linear.x = self.latest_cmd.linear.x
        target_cmd.angular.z = self.latest_cmd.angular.z
        if self.tracking_mode != 'legacy' and age <= stale_stop_s:
            tracked = self._tracked_target(now)
            if tracked is not None:
                target_cmd.linear.x = float(tracked[0])
                target_cmd.angular.z = float(tracked[1])
        if age > stale_stop_s:
            target_cmd.linear.x = 0.0
            target_cmd.angular.z = 0.0
            self.tracker.reset()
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

        # Robot-frame path samples (control centre + heading) for the tracker.
        try:
            samples = [path_pose_to_robot_pose(ps, self.T_robot_to_camera)[1] for ps in msg.poses]
            self.path_ref = PathReference(
                samples,
                self.planner_dt * self.path_pose_stride,
                self.max_angular_speed,
                planner_dt=self.planner_dt,
            )
        except (ValueError, IndexError, TypeError):
            self.path_ref = None

        T1, _ = path_pose_to_robot_pose(msg.poses[0], self.T_robot_to_camera)
        step_idx = int(min(self.lookahead_steps, len(msg.poses) - 1))
        T2, _ = path_pose_to_robot_pose(msg.poses[step_idx], self.T_robot_to_camera)
        T_robot_2_to_1 = relative_transform(T1, T2)
        p = T_robot_2_to_1[:3, 3]
        heading_err = float(np.arctan2(p[1], p[0]))
        # dt must match actual spacing between published Path poses, not raw trajectory dt.
        dt = self._pose_pair_dt(msg.poses[0], msg.poses[step_idx], step_idx)
        linear_velocity_vec = p / dt
        r = R.from_matrix(T_robot_2_to_1[:3, :3])
        angular_velocity_vec = r.as_rotvec() / dt

        raw_vx = float(linear_velocity_vec[0])
        if raw_vx < 0.0:
            vx = -self.fixed_reverse_speed
        else:
            vx = float(np.clip(raw_vx, 0.0, self.max_forward_speed))
        vy = 0.0
        vyaw = np.clip(angular_velocity_vec[2], -self.max_angular_speed, self.max_angular_speed)
        is_backward_segment = raw_vx < 0.0
        if is_backward_segment:
            vyaw = 0.0

        # Hack: if path first segment points >80 deg away from robot heading,
        # force an in-place turn. Skip explicit backward segments because reverse
        # naturally has heading_err close to +/-pi.
        if (not is_backward_segment) and abs(heading_err) > self.force_turn_heading_threshold:
            vx = 0.0
            vyaw = float(np.clip(heading_err, -self.max_angular_speed, self.max_angular_speed))
        # Minimal rotate-first gate: apply only for forward motion.
        elif vx > 0.0 and abs(heading_err) > 0.45:
            vx = 0.0
            vyaw = float(np.clip(1.6 * heading_err, -0.6, 0.6))

        vyaw = float(np.clip(vyaw, -self.max_angular_speed, self.max_angular_speed))

        # Store the latest target command directly. Smoothing is intentionally kept
        # only in cmd_timer_callback via acceleration limiting, so planner/control
        # behavior stays easy to reason about during tuning.
        self.latest_cmd.linear.x = float(vx)
        self.latest_cmd.linear.y = float(vy)
        self.latest_cmd.angular.z = float(vyaw)
        age = 0.0 if self.last_path_update_time is None else (time.monotonic() - self.last_path_update_time)
        self.logger.debug(
            f"cmd vx={self.latest_cmd.linear.x:.3f} vyaw={self.latest_cmd.angular.z:.3f} "
            f"path_age={age:.2f}s path_dt_ema={self.path_period_ema:.2f}s lookahead={step_idx}"
        )

    def destroy_node(self):
        self.logger.info("Destroying cmd_vel_control connection.")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(filename)s:%(lineno)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    node = CmdVelControlNode()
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
