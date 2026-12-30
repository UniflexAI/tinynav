
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from tinynav.core.robot_specs import ROBOT_CONFIG


class _YawPID:
    """Track the heading swept during one uninterrupted turn."""

    def __init__(self, max_rate):
        self.max_rate = max_rate
        self.reset()

    def reset(self, previous=None):
        self.previous = previous
        self.heading_error = self.integral = self.rate_error = 0.0
        self.engaged = False

    def update(self, stamp_ns, frame, orientation, rate):
        if abs(rate) < 1e-6 or not frame:
            self.reset()
            return rate

        sample = (stamp_ns, frame, orientation, rate)
        if self.previous is None:
            self.previous = sample
            return rate

        last_ns, last_frame, last_orientation, last_rate = self.previous
        dt = (stamp_ns - last_ns) * 1e-9
        if frame != last_frame or not 0.01 <= dt <= 0.35 or rate * last_rate <= 0.0:
            self.reset(sample if dt > 0 else None)
            return rate
        delta = R.from_matrix(last_orientation.T @ orientation).as_rotvec()[2]
        if abs(delta) > 2 * self.max_rate * dt:
            self.reset()
            return rate
        self.previous = sample

        kp, ki, kd = 2.4, 1.2, 0.10
        trim = min(0.15, 0.35 * abs(rate))
        # The measured increment belongs to the previous command interval.
        step = last_rate * dt - delta
        self.heading_error += step
        self.rate_error += (step - self.rate_error * dt) / (0.1 + dt)
        # Ignore small pose jitter until 0.01 rad of drift, then stay engaged
        # for the rest of this turn so the integral can hold a steady trim.
        if not self.engaged and abs(self.heading_error) < 0.01:
            return rate
        self.engaged = True
        self.heading_error = float(np.clip(self.heading_error, -trim / kp, trim / kp))
        candidate = self.integral + ki * self.heading_error * dt
        raw = rate + kp * self.heading_error + candidate + kd * self.rate_error
        out = float(np.clip(raw, max(-self.max_rate, rate - trim), min(self.max_rate, rate + trim)))
        # Integrate only if unsaturated or moving back out of saturation.
        if (raw - out) * self.heading_error <= 0.0:
            self.integral = candidate
        return out


class SimulatorControlNode(Node):
    def __init__(self):
        super().__init__('simulator_control_node')
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)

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
        enabled = self.declare_parameter('use_yaw_pid', False).value
        self.yaw_pid = _YawPID(self.max_angular_speed) if enabled else None

    def path_callback(self, msg):
        self.last_path = msg
        if msg is None or len(msg.poses) < 2:
            if self.yaw_pid is not None:
                self.yaw_pid.reset()
            if msg is not None:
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
        if self.yaw_pid is not None:
            # The planner rotates once before recording pose zero. Undo that step
            # to recover the measured orientation at the path's sensor stamp.
            measured = T1[:3, :3] @ R.from_rotvec(-angular_velocity_vec * self.planner_dt).as_matrix()
            stamp = msg.header.stamp
            cmd.angular.z = self.yaw_pid.update(
                stamp.sec * 1_000_000_000 + stamp.nanosec, msg.header.frame_id, measured, cmd.angular.z
            )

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
