import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from builtin_interfaces.msg import Time as RosTime
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation as R
import numpy as np
import json
import logging
import os
import time
from tinynav.core.robot_specs import ROBOT_CONFIG
from tinynav.core.trajectory_timing import REVERSE_REACTION_TIME_S, lookahead_segment, stamp_ns
from tinynav.platforms.trajectory_pid import ReverseDistanceLimit, TrajectoryPID

# Module-level logger for cases where self.get_logger() is not available
logger = logging.getLogger(__name__)

#: This rig's learned yaw bias, `rad_per_m` (left positive), carried from one nav goal's
#: process to the next.
YAW_BIAS_PATH = '/tinynav/tinynav_db/calib/yaw_bias.json'


def read_yaw_bias(path):
    """The bias saved at `path`, 0 when there is none or it cannot be read."""
    try:
        with open(path) as f:
            return float(json.load(f)['rad_per_m'])
    except FileNotFoundError:
        return 0.0
    except (KeyError, TypeError, ValueError) as e:
        logger.warning(f'ignoring {path}, not a yaw bias ({e!r})')
        return 0.0


def write_yaw_bias(path, rad_per_m):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump({'rad_per_m': rad_per_m}, f)
    os.replace(path + '.tmp', path)

class CmdVelControlNode(Node):
    def __init__(self):
        super().__init__('cmd_vel_control_node')
        self.robot = ROBOT_CONFIG
        self.logger = self.get_logger()  # Use ROS2 logger
        # The trajectory tracker follows the planner's timed Trajectory at 20 Hz, on the
        # R1 by default; it publishes on a preview topic, not /cmd_vel. Every other model
        # follows the Path.
        self.declare_parameter('trajectory_pid', self.robot.name == 'r1')
        self.trajectory_pid = None
        if self.get_parameter('trajectory_pid').value:
            from tinynav_msgs.msg import Trajectory

            self.trajectory_pid = TrajectoryPID(self.robot.camera_fwd, self.robot.camera_left)
            self.create_subscription(Trajectory, '/planning/trajectory', self.trajectory_callback, 10)
            self.trajectory_active_pub = self.create_publisher(RosTime, '/planning/trajectory_active', 10)
            self.cmd_pub = self.create_publisher(Twist, '/tinynav/pid_preview/cmd_vel', 10)
        else:
            self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)
            self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_sub = self.create_subscription(Odometry, '/slam/odometry', self.pose_callback, 10)
        self.last_pose_update_time = None
        self.T_robot_to_camera = np.array([
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1]]
        )
        self.last_path_time = 0.0
        self.pose = None
        self.path = None

        # === Control loop (ported from planning_node_compare style) ===
        # Planner input is typically 7-10 Hz; over-driving cmd publish rate amplifies jitter.
        self.cmd_rate_hz = 20.0 if self.trajectory_pid is not None else 12.0
        # Use minima; actual stale thresholds are scaled by observed planner period.
        self.path_stale_slow_s = 0.35
        self.path_stale_stop_s = 0.8
        self.path_stale_slow_factor = 3.5
        self.path_stale_stop_factor = 5.0
        self.max_linear_acc = self.robot.max_linear_acc  # m/s^2, per model (RobotConfig)
        self.max_angular_acc = 0.8  # rad/s^2
        self.max_angular_speed = self.robot.max_angular_vel  # rad/s
        self.max_forward_speed = self.robot.max_linear_vel  # m/s
        self.path_period_ema = 0.12
        self.path_filter_tau = 0.30
        # Static-friction compensation: very small vx often cannot move the robot.
        self.min_effective_linear_speed = self.robot.min_linear_vel
        self.min_effective_angular_speed = self.robot.min_angular_vel
        # A turn in place has a floor of its own: some gaits step only above it.
        self.min_effective_spin_speed = max(self.robot.min_angular_vel, self.robot.min_spin_vel)
        # How small a REQUEST means the planner is stopping rather than driving -- not
        # the same quantity as the speed the chassis can execute. See `_snap`.
        self.linear_engage_threshold = 0.04
        # Below the planner's smallest turn (0.107 rad/s), so every turn it asks for
        # is raised to what the chassis executes rather than read as a stop.
        self.angular_engage_threshold = 0.05
        self.max_reverse_speed = self.robot.max_reverse_vel
        # A model with max_reverse_distance stops a reverse at it, measured on odometry.
        self.reverse_limit = None
        if self.robot.max_reverse_distance is not None:
            self.reverse_limit = ReverseDistanceLimit(
                self.robot.max_reverse_distance, self.robot.camera_fwd, self.robot.camera_left,
                self.robot.reverse_deadband)
        if self.robot.reverse_deadband is not None:
            calibration = self.robot.reverse_deadband
            self.logger.info(
                f"reverse distance guard: start={calibration.start_speed}, "
                f"sustain={calibration.sustain_speed}, stop_reserve={calibration.pulse_stop_reserve:.3f}m")
        # How far back the differenced path has to point before it reads as reverse.
        # A turn-in-place rollout barely translates, so the sign of `raw_vx` there is
        # noise -- and answering it took the robot backwards at full speed with the
        # planner asking for no such thing: 37 of 38 reverses on 122 2026-09-18, and
        # 9 more in one leg it never got through. The reverse vocabulary drives 0.15 and 0.3,
        # so anything between separates them; this sits well clear of both.
        self.reverse_min_vx = 0.05
        # Hack: if path first segment points far away from robot heading,
        # rotate in place instead of publishing near-zero cmd_vel.
        self.force_turn_heading_threshold = np.deg2rad(80.0)
        # The chassis's own yaw while it is told to walk straight, learned from odometry
        # (rad per metre, left positive) and taken off every forward command after the
        # floors: a turn the planner asks for still goes through `_snap`, the correction
        # does not, since it is smaller than any floor. Odometry, not the path, is the
        # reference: a relocalization moves the path and would be learned as a bias.
        #: Metres of straight walking the learned bias converges over.
        self.yaw_bias_metres = 2.0
        self._yaw_bias = read_yaw_bias(YAW_BIAS_PATH)
        self._bias_said = time.monotonic()
        self._bias_heading = None
        self._bias_settle = 0.0
        # Driving a turn: the integral of (asked - turned) from odometry is added to it,
        # reset whenever the turn ends or changes side. pilot's docs/gotchas.md has the AS2W case.
        self.turn_rate_tau_s = 0.5
        self.turn_rate_max_correction = 0.2  # rad/s
        self._turn_i = 0.0
        self._turn_wz = 0.0
        self._turn_heading = None
        self._turn_at = None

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
        if self.trajectory_pid is not None and self._paused:
            self.trajectory_pid.clear()
            self.last_path_update_time = None
        if not self._paused:
            # Reset prev_cmd so resume starts from zero cleanly
            self.prev_cmd = Twist()

    def _on_nav_active(self, msg: Bool):
        was_active = self._nav_active
        self._nav_active = bool(msg.data)
        if was_active and not self._nav_active:
            if self.trajectory_pid is not None:
                self.trajectory_pid.clear()
            if self.reverse_limit is not None:
                self.reverse_limit.reset()
            self.latest_cmd = Twist()
            self.prev_cmd = Twist()
            self.last_path_update_time = None
            # Send one stop when navigation is deactivated, then stay silent so
            # manual teleop can own /cmd_vel without being overwritten by zeros.
            self.cmd_pub.publish(Twist())

    def pose_callback(self, msg):
        if self.reverse_limit is not None:
            if msg.header.frame_id != "world" or msg.child_frame_id != "camera":
                return
            try:
                self.reverse_limit.observe(msg, self.prev_cmd.linear.x)
            except ValueError:
                return
        if (self.trajectory_pid is None or self.pose is None
                or stamp_ns(msg.header.stamp) != stamp_ns(self.pose.header.stamp)):
            self.last_pose_update_time = time.monotonic()
        self.pose = msg

    def _note_path_update(self):
        now = time.monotonic()
        if self.last_path_update_time is not None:
            period = np.clip(now - self.last_path_update_time, 0.05, 0.5)
            self.path_period_ema = 0.85 * self.path_period_ema + 0.15 * float(period)
        self.last_path_update_time = now

    def trajectory_callback(self, msg):
        if not self._nav_active or self._paused:
            return
        if self.trajectory_pid.queue_trajectory(msg) and not msg.waypoints:
            self.last_path_update_time = None

    @staticmethod
    def _snap(limited: float, requested: float, min_exec: float, engage: float) -> float:
        """The chassis cannot execute speeds below `min_exec`, so an acceleration-limited
        value inside that band is either a ramp still climbing (snap up) or the tail of a
        stop (snap to 0). The planner's own `requested` says which, judged against
        `engage` -- how small a request means stopping. Using `min_exec` for both makes
        every request inside the band read as a stop, which is what silenced the linear
        axis when min_linear_vel was raised to 0.2.
        """
        if abs(limited) >= min_exec:
            return limited
        if abs(requested) >= engage:
            return float(np.sign(requested) * min_exec)
        return 0.0

    def _clamp_step(self, target: float, current: float, max_delta: float) -> float:
        return float(np.clip(target - current, -max_delta, max_delta) + current)

    def _heading(self) -> float:
        """The robot's heading in odom: the camera's +z (forward) on the ground plane."""
        q = self.pose.pose.pose.orientation
        fwd = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()[:, 2]
        return float(np.arctan2(fwd[1], fwd[0]))

    def _learn_yaw_bias(self, prev, now, dt, straight, turn):
        """One tick of the bias: while told straight, it moves by the yaw odometry saw
        over `yaw_bias_metres`. A turn's tail (`turn` rad/s, stopping at max_angular_acc)
        and a heading jump faster than the chassis can turn are not walking."""
        if not straight:
            self._bias_settle = max(self._bias_settle, now + abs(turn) / self.max_angular_acc)
            return
        self._bias_heading = self._heading()
        if prev is None or now < self._bias_settle:
            return
        d = float(np.arctan2(np.sin(self._bias_heading - prev), np.cos(self._bias_heading - prev)))
        if abs(d) <= self.max_angular_speed * dt:
            self._yaw_bias += d / self.yaw_bias_metres
            if now - self._bias_said >= 5.0:
                self._bias_said = now
                self.logger.info(f'yaw bias {np.degrees(self._yaw_bias):+.2f} deg/m')
                write_yaw_bias(YAW_BIAS_PATH, self._yaw_bias)

    def _hold_turn_rate(self, now, dt, vx, wz):
        """The correction to add to a forward turn of `wz` so the chassis turns at it."""
        heading = None if self.pose is None else self._heading()
        prev, self._turn_heading = self._turn_heading, heading
        last, self._turn_at = self._turn_at, now
        # A tick skipped (paused, reversing, nav off) ends the turn too.
        same_turn = (vx > 0.0 and wz != 0.0 and np.sign(wz) == np.sign(self._turn_wz)
                     and last is not None and now - last <= 2.0 * dt)
        self._turn_wz = wz if vx > 0.0 else 0.0
        if not same_turn or heading is None:
            self._turn_i = 0.0
            return 0.0
        if prev is not None:
            d = float(np.arctan2(np.sin(heading - prev), np.cos(heading - prev)))
            if abs(d) <= self.max_angular_speed * dt:     # not an odometry jump
                self._turn_i = float(np.clip(self._turn_i + (wz - d / dt) * dt / self.turn_rate_tau_s,
                                             -self.turn_rate_max_correction,
                                             self.turn_rate_max_correction))
        return self._turn_i

    def cmd_timer_callback(self):
        now = time.monotonic()
        dt = max(1e-3, now - self.last_cmd_pub_time)
        self.last_cmd_pub_time = now
        # Only a tick that walked straight leaves a heading for the next to difference.
        prev_heading, self._bias_heading = self._bias_heading, None

        if not self._nav_active:
            return

        if self._paused:
            self.cmd_pub.publish(Twist())
            self.prev_cmd = Twist()
            return

        activated = None
        pose_fresh = self.last_pose_update_time is not None and now - self.last_pose_update_time <= 0.2
        if self.trajectory_pid is not None and pose_fresh:
            activated = self.trajectory_pid.activate_due(self.pose)
            if activated is not None:
                self._note_path_update()
                now = time.monotonic()

        # Stale-path protection: slow down, then stop if planner has not refreshed.
        age = float('inf') if self.last_path_update_time is None else (now - self.last_path_update_time)
        stale_slow_s = max(self.path_stale_slow_s, self.path_period_ema * self.path_stale_slow_factor)
        stale_stop_s = max(self.path_stale_stop_s, self.path_period_ema * self.path_stale_stop_factor)
        target_cmd = Twist()
        if self.trajectory_pid is None:
            target_cmd.linear.x = self.latest_cmd.linear.x
            target_cmd.angular.z = self.latest_cmd.angular.z
        else:
            command = None
            if age <= stale_stop_s and pose_fresh:
                command = self.trajectory_pid.command(self.pose, min(dt, 0.2))
            if command is None:
                self.trajectory_pid.reset()
                self.prev_cmd = Twist()
                self.cmd_pub.publish(self.prev_cmd)
                return
            if activated is not None:
                self.trajectory_active_pub.publish(activated)
            vx, vyaw = command
            target_cmd.linear.x = float(np.clip(vx, -self.max_reverse_speed, self.max_forward_speed))
            target_cmd.angular.z = vyaw
        if age > stale_stop_s:
            target_cmd.linear.x = 0.0
            target_cmd.angular.z = 0.0
        elif age > stale_slow_s:
            target_cmd.linear.x *= 0.3
            target_cmd.angular.z *= 0.5

        out = Twist()
        out.linear.y = 0.0

        if self.trajectory_pid is not None:
            slew_dt = min(dt, 0.2)
            out.linear.x = self._clamp_step(
                target_cmd.linear.x, self.prev_cmd.linear.x, self.max_linear_acc * slew_dt)
            if self.reverse_limit is not None:
                if self.robot.reverse_deadband is not None and out.linear.x < 0.0:
                    if target_cmd.linear.x >= 0.0 or self.prev_cmd.linear.x > 0.0:
                        out.linear.x = 0.0
                out.linear.x = self.reverse_limit.limit(
                    out.linear.x, self.max_linear_acc, REVERSE_REACTION_TIME_S,
                    previous_vx=self.prev_cmd.linear.x, fresh_path=age <= stale_slow_s)
            yaw_target = float(np.clip(target_cmd.angular.z, -self.max_angular_speed, self.max_angular_speed))
            out.angular.z = self._clamp_step(
                yaw_target, self.prev_cmd.angular.z, self.max_angular_acc * slew_dt)
            self.cmd_pub.publish(out)
            self.prev_cmd = out
            return

        # Reverse is a predefined planner vocabulary: straight back at fixed speed.
        # Do not smooth or re-lock it here; just pass it through while stale/paused guards still work.
        if target_cmd.linear.x < 0.0:
            out.linear.x = target_cmd.linear.x
            if self.reverse_limit is not None:
                if not pose_fresh:
                    out.linear.x = 0.0
                out.linear.x = self.reverse_limit.limit(
                    out.linear.x, self.max_linear_acc, REVERSE_REACTION_TIME_S,
                    previous_vx=self.prev_cmd.linear.x, fresh_path=age <= stale_slow_s)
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

        out.linear.x = self._snap(out.linear.x, target_cmd.linear.x,
                                  self.min_effective_linear_speed,
                                  self.linear_engage_threshold)
        spin_floor = (self.min_effective_spin_speed if out.linear.x == 0.0
                      else self.min_effective_angular_speed)
        out.angular.z = self._snap(out.angular.z, target_cmd.angular.z, spin_floor,
                                   self.angular_engage_threshold)
        if self.pose is not None:
            self._learn_yaw_bias(prev_heading, now, dt,
                                 out.linear.x > 0.0 and out.angular.z == 0.0, out.angular.z)
        turn_fix = self._hold_turn_rate(now, dt, out.linear.x, out.angular.z)
        if out.linear.x > 0.0:
            out.angular.z = float(np.clip(out.angular.z - self._yaw_bias * out.linear.x + turn_fix,
                                          -self.max_angular_speed, self.max_angular_speed))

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
        self._note_path_update()

        def msg2np(msg):
            T = np.eye(4)
            position = msg.pose.position
            rot = msg.pose.orientation
            quat = [rot.x, rot.y, rot.z, rot.w]
            T[:3, :3] = R.from_quat(quat).as_matrix()
            T[:3, 3] = np.array([position.x, position.y, position.z]).ravel()
            return T
        
        T1 = msg2np(self.path.poses[0])
        # The pose about a second ahead, by the waypoints' own stamps.
        step_idx, dt = lookahead_segment(self.path.poses)
        T2 = msg2np(self.path.poses[step_idx])
        T_robot_1 = T1 @ self.T_robot_to_camera
        T_robot_2 = T2 @ self.T_robot_to_camera
        T_robot_2_to_1 = np.linalg.inv(T_robot_1) @ T_robot_2
        p = T_robot_2_to_1[:3, 3]
        heading_err = float(np.arctan2(p[1], p[0]))
        linear_velocity_vec = p / dt
        r = R.from_matrix(T_robot_2_to_1[:3, :3])
        angular_velocity_vec = r.as_rotvec() / dt

        raw_vx = float(linear_velocity_vec[0])
        is_backward_segment = raw_vx < -self.reverse_min_vx
        if is_backward_segment:
            # The planned speed, capped: the planner slows a reverse that is in
            # collision (planning_node.REVERSE_CAREFUL_SPEED).
            vx = -max(self.robot.min_reverse_vel, min(self.max_reverse_speed, -raw_vx))
        else:
            vx = float(np.clip(raw_vx, 0.0, self.max_forward_speed))
        vy = 0.0
        vyaw = np.clip(angular_velocity_vec[2], -self.max_angular_speed, self.max_angular_speed)
        if is_backward_segment:
            vyaw = 0.0

        # A turn-in-place rollout does not translate, so its heading_err is the bearing
        # of float noise; steering by it overrides the planner's turn with a full-rate
        # spin of either sign. Below reverse_min_vx the segment has no bearing.
        has_bearing = float(np.hypot(linear_velocity_vec[0], linear_velocity_vec[1])) >= self.reverse_min_vx

        # Hack: if path first segment points >80 deg away from robot heading,
        # force an in-place turn. Skip explicit backward segments because reverse
        # naturally has heading_err close to +/-pi.
        if has_bearing and (not is_backward_segment) and abs(heading_err) > self.force_turn_heading_threshold:
            vx = 0.0
            vyaw = float(np.clip(heading_err, -self.max_angular_speed, self.max_angular_speed))
        # Minimal rotate-first gate: apply only for forward motion.
        elif has_bearing and vx > 0.0 and abs(heading_err) > 0.45:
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
        # Sent now rather than on the next tick (up to 1/cmd_rate_hz later); the timer
        # restarts so it only fills in while the planner is late.
        self.cmd_timer.reset()
        self.cmd_timer_callback()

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
