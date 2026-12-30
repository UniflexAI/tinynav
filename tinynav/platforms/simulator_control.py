
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from tinynav.core.robot_specs import ROBOT_CONFIG


class DistancePID:
    """Trim straight-line travel from successive planner origins, in metres."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.pending = None
        self.error = self.integral = self.rate = 0.0

    def update(self, stamp_ns, origin, forward, speed, limit):
        previous = self.previous
        self.previous = (stamp_ns, origin, forward, speed)
        if previous is None:
            return speed

        stamp, start, axis, requested = previous
        dt = (stamp_ns - stamp) * 1e-9
        delta = origin - start
        travel = float(delta @ axis)
        expected = requested * dt
        # Never carry a correction through a gap, turn, stall or large jump.
        margin = 0.05  # metres of along-track slack for one observation
        if (not 0.02 <= dt <= 0.5 or axis @ forward < 0.9998
                or np.linalg.norm(delta - travel * axis) > 0.03
                or abs(travel) < 1e-5
                or not -margin <= travel <= 1.25 * limit * dt + margin):
            self.reset()
            return speed

        # One noisy origin can shorten one step and lengthen the next.
        # Withhold trim for that tick and check the combined displacement once.
        if self.pending is not None:
            old_dt, old_expected, old_travel = self.pending
            dt += old_dt
            expected += old_expected
            travel += old_travel
        if dt > 0.5 or not 0.25 * expected <= travel <= 1.25 * limit * dt:
            if self.pending is None:
                self.pending = dt, expected, travel
            else:
                self.reset()
            return speed
        self.pending = None

        miss = expected - travel
        self.error = float(np.clip(self.error + miss, -0.08, 0.08))
        self.rate += dt / (0.2 + dt) * (miss / dt - self.rate)
        candidate = self.integral + dt * self.error
        trim = 1.8 * self.error + 0.8 * candidate + 0.25 * self.rate
        bound = min(0.15, 0.25 * speed)
        actual = float(np.clip(trim, -bound, min(bound, limit - speed)))
        if (trim - actual) * self.error <= 0.0:
            self.integral = candidate
        return speed + actual


class SimulatorControlNode(Node):
    def __init__(self):
        super().__init__('simulator_control_node')
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)

        enabled = self.declare_parameter('use_distance_pid', False).value
        self.distance_pid = DistancePID() if enabled else None
        self.last_path = None
        self.T_robot_to_camera = np.array([
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1]]
        )
        self.planner_dt = 0.1
        self.path_pose_stride = 10
        self.lookahead_steps = 1
        self.max_forward_speed = ROBOT_CONFIG.max_linear_vel
        self.max_angular_speed = ROBOT_CONFIG.max_angular_vel

    @staticmethod
    def valid_segment(msg):
        if msg is None or len(msg.poses) < 2:
            return False
        for item in msg.poses[:2]:
            p, q = item.pose.position, item.pose.orientation
            if not np.isfinite([p.x, p.y, p.z, q.x, q.y, q.z, q.w]).all():
                return False
            if np.linalg.norm([q.x, q.y, q.z, q.w]) < 1e-8:
                return False
        return True

    def path_callback(self, msg):
        self.last_path = msg
        if self.distance_pid is not None and not self.valid_segment(msg):
            self.distance_pid.reset()
            self.cmd_pub.publish(Twist())
            return
        if self.last_path is None:
            return
        if len(self.last_path.poses) < 2:
            self.get_logger().warn("Index out of bounds for path poses, cannot publish planned velocity.")
            return

        def msg2np(pose_stamped):
            T = np.eye(4)
            position = pose_stamped.pose.position
            quat = pose_stamped.pose.orientation
            T[:3, :3] = R.from_quat([quat.x, quat.y, quat.z, quat.w]).as_matrix()
            T[:3, 3] = np.array([position.x, position.y, position.z]).ravel()
            return T

        step_idx = int(min(self.lookahead_steps, len(self.last_path.poses) - 1))
        T1 = msg2np(self.last_path.poses[0]) @ self.T_robot_to_camera
        T2 = msg2np(self.last_path.poses[step_idx]) @ self.T_robot_to_camera
        T_robot_2_to_1 = np.linalg.inv(T1) @ T2
        dt = self.planner_dt * self.path_pose_stride * max(1, step_idx)
        p = T_robot_2_to_1[:3, 3]
        linear_velocity_vec = p / dt
        angular_velocity_vec = R.from_matrix(T_robot_2_to_1[:3, :3]).as_rotvec() / dt

        cmd = Twist()
        cmd.linear.x = float(np.clip(linear_velocity_vec[0], -self.max_forward_speed, self.max_forward_speed))
        cmd.angular.z = float(np.clip(angular_velocity_vec[2], -self.max_angular_speed, self.max_angular_speed))

        if self.distance_pid is not None:
            forward = T1[:3, 0]
            if (msg.header.frame_id == "world" and 1e-5 < linear_velocity_vec[0] <= self.max_forward_speed + 1e-6
                    and abs(forward[2]) < 0.01 and abs(linear_velocity_vec[1]) < 1e-5
                    and np.linalg.norm(angular_velocity_vec) < 1e-5):
                # The planner advances one tick before it stores pose zero.
                origin = T1[:3, 3] - forward * cmd.linear.x * self.planner_dt
                stamp = msg.header.stamp
                cmd.linear.x = self.distance_pid.update(
                    stamp.sec * 1_000_000_000 + stamp.nanosec, origin, forward,
                    cmd.linear.x, self.max_forward_speed)
            else:
                self.distance_pid.reset()

        print(f"cmd: {cmd}")
        self.cmd_pub.publish(cmd)




def main(args=None):
    rclpy.init(args=args)
    node = SimulatorControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
