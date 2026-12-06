import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Path
from nav_msgs.msg import Odometry, OccupancyGrid
from std_msgs.msg import Bool
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation as R
import numpy as np
import logging
import time
from tinynav.core.robot_specs import ROBOT_CONFIG
from tinynav.core.planner_config import go2_response_guard, planner_mode, shared_safety
from tinynav.core.navigation_safety import CALIBRATED_COMMAND_LEASE_S, NavigationLimits, executable_speed

# Must match planning_node: with "rl" the planner publishes (v, w) on /planning/rl_cmd and this
# node executes it directly instead of tracking /planning/trajectory_path.
PLANNER = planner_mode()

# Module-level logger for cases where self.get_logger() is not available
logger = logging.getLogger(__name__)

class CmdVelControlNode(Node):
    def __init__(self):
        super().__init__('cmd_vel_control_node')
        self.robot = ROBOT_CONFIG
        self.nav_command_deadline = 0.
        self.calibrated = go2_response_guard(self.robot.name)
        self.logger = self.get_logger()  # Use ROS2 logger
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_sub = self.create_subscription(Odometry, '/slam/odometry', self.pose_callback, 10)
        self.navigation_limits = NavigationLimits.from_environment() if PLANNER != "ego" and shared_safety() else None
        if PLANNER == "ego":
            from tinynav.core.ego_safety import edge_points
            self.ego_grid=None
            self.ego_stamp=None
            self.ego_precision=False
            self.ego_received=0.
            self.ego_pose_received=0.
            self.ego_edge=edge_points()
            self.create_subscription(OccupancyGrid,'/planning/ego_guard_grid',self.ego_grid_callback,10)
            self.create_subscription(TwistStamped,'/planning/ego_cmd',self.ego_command_callback,10)
            self.create_subscription(TwistStamped,'/planning/ego_door_cmd',self.ego_door_callback,10)
        elif self.navigation_limits is not None:
            self.create_subscription(TwistStamped, '/planning/nav_cmd', self.nav_cmd_callback, 10)
        elif PLANNER == "rl":
            self.create_subscription(Twist, '/planning/rl_cmd', self.rl_cmd_callback, 10)
        else:
            self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)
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
        if self.navigation_limits is not None:
            self.max_forward_speed = self.navigation_limits.max_forward
            self.max_angular_speed = self.navigation_limits.max_turn
            self.max_linear_acc = self.navigation_limits.linear_acceleration
        if PLANNER == "ego":
            from tinynav.core.ego_safety import LINEAR_ACC, MAX_FORWARD, MAX_TURN
            self.max_forward_speed=MAX_FORWARD
            self.max_angular_speed=MAX_TURN
            self.max_linear_acc=LINEAR_ACC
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
        if self.navigation_limits is not None:
            self.fixed_reverse_speed = self.navigation_limits.max_reverse
        # Hack: if path first segment points far away from robot heading,
        # rotate in place instead of publishing near-zero cmd_vel.
        self.force_turn_heading_threshold = np.deg2rad(80.0)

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

    def _on_nav_active(self, msg: Bool):
        was_active = self._nav_active
        self._nav_active = bool(msg.data)
        if was_active and not self._nav_active:
            self.latest_cmd = Twist()
            self.prev_cmd = Twist()
            self.last_path_update_time = None
            # Send one stop when navigation is deactivated, then stay silent so
            # manual teleop can own /cmd_vel without being overwritten by zeros.
            self.cmd_pub.publish(Twist())

    def pose_callback(self, msg):
        self.pose = msg
        if PLANNER == "ego":
            self.ego_pose_received=time.monotonic()

    @staticmethod
    def ego_header_stamp(msg):
        stamp=msg.header.stamp
        return stamp.sec*10**9+stamp.nanosec

    def ego_grid_callback(self,msg):
        from scipy.ndimage import distance_transform_edt

        width,height=msg.info.width,msg.info.height
        resolution=msg.info.resolution
        if not width or not height or not .049<=resolution<=.101:
            self.ego_grid=None
            return
        occupied=np.asarray(msg.data).reshape(height,width).T>0
        xy=msg.info.origin.position
        esdf=(distance_transform_edt(~occupied)*resolution if occupied.any()
              else np.full(occupied.shape,10.))
        self.ego_grid=self.ego_header_stamp(msg),esdf,(xy.x,xy.y),resolution

    def ego_command_callback(self,msg,precision=False):
        stamp=self.ego_header_stamp(msg)
        if not self._nav_active or (self.ego_stamp is not None and stamp<self.ego_stamp):
            return
        self.ego_stamp=stamp
        self.ego_precision=precision
        self.ego_received=time.monotonic()
        self.rl_cmd_callback(msg.twist)

    def ego_door_callback(self,msg):
        self.ego_command_callback(msg,precision=True)

    def ego_guard(self,out,now):
        from tinynav.core.ego_safety import MIN_CLEARANCE, command_clearance

        if self.pose is None or self.ego_grid is None or now-self.ego_received>.4 or now-self.ego_pose_received>.4:
            return Twist()
        stamp,esdf,origin,resolution=self.ego_grid
        if stamp!=self.ego_stamp:
            return Twist()
        position,orientation=self.pose.pose.pose.position,self.pose.pose.pose.orientation
        rotation=R.from_quat([orientation.x,orientation.y,orientation.z,orientation.w]).as_matrix()
        center=np.array([position.x,position.y,position.z])-rotation@self.robot.cam_offset_3d
        heading=np.arctan2(rotation[1,2],rotation[0,2])
        clearance=command_clearance(np.r_[center[:2],heading],(out.linear.x,out.angular.z),
                                    (self.prev_cmd.linear.x,self.prev_cmd.angular.z),
                                    esdf,origin,resolution,self.ego_edge)
        return out if np.isfinite(clearance) and clearance>=MIN_CLEARANCE else Twist()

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
            return

        # Stale-path protection: slow down, then stop if planner has not refreshed.
        age = float('inf') if self.last_path_update_time is None else (now - self.last_path_update_time)
        stale_slow_s = max(self.path_stale_slow_s, self.path_period_ema * self.path_stale_slow_factor)
        stale_stop_s = max(self.path_stale_stop_s, self.path_period_ema * self.path_stale_stop_factor)
        target_cmd = Twist()
        target_cmd.linear.x = self.latest_cmd.linear.x
        target_cmd.angular.z = self.latest_cmd.angular.z
        if age > stale_stop_s or (self.calibrated and now >= self.nav_command_deadline):
            target_cmd.linear.x = 0.0
            target_cmd.angular.z = 0.0
        elif age > stale_slow_s:
            target_cmd.linear.x *= 0.3
            target_cmd.angular.z *= 0.5

        out = Twist()
        out.linear.y = 0.0

        # Reverse is a predefined planner vocabulary: straight back at fixed speed.
        # Do not smooth or re-lock it here; just pass it through while stale/paused guards still work.
        if target_cmd.linear.x < 0.0 and self.navigation_limits is None:
            out.linear.x = target_cmd.linear.x
            out.angular.z = target_cmd.angular.z if PLANNER == "rl" else 0.0  # the policy may reverse while turning
            self.cmd_pub.publish(out)
            self.prev_cmd = out
            return

        # Forward/turning commands still get acceleration limiting and robot minimum-speed locks.
        max_dv = self.max_linear_acc * dt
        # If we just left reverse mode, do not let acceleration limiting leak another reverse command.
        prev_linear_x = self.prev_cmd.linear.x
        if self.navigation_limits is None and prev_linear_x < 0.0:
            prev_linear_x = 0.0
        out.linear.x = self._clamp_step(target_cmd.linear.x, prev_linear_x, max_dv)
        if self.navigation_limits is not None:
            out.linear.x = float(executable_speed(prev_linear_x, target_cmd.linear.x, dt, self.navigation_limits))
        # Do not acceleration-limit yaw. The planner/control layer already decides the turn rate,
        # and forced rotate-in-place should take effect immediately.
        out.angular.z = float(np.clip(target_cmd.angular.z, -self.max_angular_speed, self.max_angular_speed))

        # Linear x: robot cannot execute tiny non-zero speeds reliably.
        # When engaging forward motion, snap to +min; when stopping/decaying, snap to 0.
        if 0.0 < out.linear.x < self.min_effective_linear_speed:
            out.linear.x = self.min_effective_linear_speed if target_cmd.linear.x >= self.min_effective_linear_speed else 0.0
        elif (out.linear.x >= 0.0 or self.navigation_limits is None) and abs(out.linear.x) < self.min_effective_linear_speed:
            out.linear.x = 0.0

        # Angular z: same idea; tiny requested turns snap to executable min, decays snap to 0.
        if not (PLANNER == "ego" and self.ego_precision) and 0.0 < abs(out.angular.z) < self.min_effective_angular_speed:
            if abs(target_cmd.angular.z) >= self.min_effective_angular_speed:
                out.angular.z = float(np.sign(target_cmd.angular.z) * self.min_effective_angular_speed)
            else:
                out.angular.z = 0.0

        if PLANNER == "ego":
            out=self.ego_guard(out,now)
        self.cmd_pub.publish(out)
        self.prev_cmd = out

    def _mark_planner_update(self):
        now_mono = time.monotonic()
        if self.last_path_update_time is not None:
            period = np.clip(now_mono - self.last_path_update_time, 0.05, 0.5)
            self.path_period_ema = 0.85 * self.path_period_ema + 0.15 * float(period)
        self.last_path_update_time = now_mono

    def rl_cmd_callback(self, msg):
        """TINYNAV_PLANNER=rl: take the policy's (v, w) as is; the timer keeps the pause, stale-command,
        acceleration and minimum-speed guards."""
        if not self._nav_active:
            return
        self._mark_planner_update()
        self.latest_cmd.linear.x = float(np.clip(msg.linear.x, -self.fixed_reverse_speed, self.max_forward_speed))
        self.latest_cmd.angular.z = float(np.clip(msg.angular.z, -self.max_angular_speed, self.max_angular_speed))

    def nav_cmd_callback(self, msg):
        age = self.get_clock().now().nanoseconds / 1e9 - (msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9)
        if self.calibrated:
            self.nav_command_deadline = time.monotonic() + CALIBRATED_COMMAND_LEASE_S - max(0., age)
        if age > self.path_stale_stop_s:
            self.latest_cmd = Twist()
            return
        self.rl_cmd_callback(msg.twist)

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
        self._mark_planner_update()

        def msg2np(msg):
            T = np.eye(4)
            position = msg.pose.position
            rot = msg.pose.orientation
            quat = [rot.x, rot.y, rot.z, rot.w]
            T[:3, :3] = R.from_quat(quat).as_matrix()
            T[:3, 3] = np.array([position.x, position.y, position.z]).ravel()
            return T
        
        T1 = msg2np(self.path.poses[0])
        step_idx = int(min(self.lookahead_steps, len(self.path.poses) - 1))
        T2 = msg2np(self.path.poses[step_idx])
        T_robot_1 = T1 @ self.T_robot_to_camera
        T_robot_2 = T2 @ self.T_robot_to_camera
        T_robot_2_to_1 = np.linalg.inv(T_robot_1) @ T_robot_2
        p = T_robot_2_to_1[:3, 3]
        heading_err = float(np.arctan2(p[1], p[0]))
        # dt must match actual spacing between published Path poses, not raw trajectory dt.
        dt = self.planner_dt * self.path_pose_stride * max(1, step_idx)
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
