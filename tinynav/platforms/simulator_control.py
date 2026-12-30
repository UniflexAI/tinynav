
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from tinynav.core.robot_specs import ROBOT_CONFIG
from tinynav.platforms.simulator_brake import PERIOD, SimulatorBrake


class SimulatorControlNode(Node):
    def __init__(self):
        super().__init__('simulator_control_node')
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        enabled = self.declare_parameter('sim_brake_mpc', False).value
        self.brake = SimulatorBrake() if enabled else None
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 1 if enabled else 10)
        if enabled:
            self.steady = Clock(clock_type=ClockType.STEADY_TIME)
            self.create_timer(PERIOD, self.brake_callback, clock=self.steady)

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

    def brake_callback(self):
        command = self.brake.step(self.steady.now().nanoseconds * 1e-9)
        if command is not None:
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = command
            self.cmd_pub.publish(cmd)

    def stop_pending(self):
        if self.brake.cancel():
            self.cmd_pub.publish(Twist())

    def path_callback(self, msg):
        self.last_path = msg
        if msg is None or len(msg.poses) < 2:
            if self.brake is not None:
                self.stop_pending()
            elif msg is not None:
                self.get_logger().warn("Index out of bounds for path poses, cannot publish planned velocity.")
            return

        def msg2np(pose_stamped):
            T = np.eye(4)
            position = pose_stamped.pose.position
            quat = pose_stamped.pose.orientation
            q = [quat.x, quat.y, quat.z, quat.w]
            T[:3, 3] = [position.x, position.y, position.z]
            if self.brake is not None and not np.isfinite([*T[:3, 3], np.linalg.norm(q)]).all():
                raise ValueError("Non-finite path pose")
            T[:3, :3] = R.from_quat(q).as_matrix()
            return T

        step_idx = int(min(self.lookahead_steps, len(self.last_path.poses) - 1))
        try:
            T1 = msg2np(self.last_path.poses[0]) @ self.T_robot_to_camera
            T2 = msg2np(self.last_path.poses[step_idx]) @ self.T_robot_to_camera
            T_robot_2_to_1 = np.linalg.inv(T1) @ T2
            dt = self.planner_dt * self.path_pose_stride * max(1, step_idx)
            p = T_robot_2_to_1[:3, 3]
            linear_velocity_vec = p / dt
            angular_velocity_vec = R.from_matrix(T_robot_2_to_1[:3, :3]).as_rotvec() / dt
        except (ValueError, np.linalg.LinAlgError):
            if self.brake is None:
                raise
            self.stop_pending()
            return

        if self.brake is not None and not np.isfinite([linear_velocity_vec, angular_velocity_vec]).all():
            self.stop_pending()
            return

        cmd = Twist()
        cmd.linear.x = float(np.clip(linear_velocity_vec[0], -self.max_forward_speed, self.max_forward_speed))
        cmd.angular.z = float(np.clip(angular_velocity_vec[2], -self.max_angular_speed, self.max_angular_speed))

        if self.brake is not None:
            self.brake.reset(self.steady.now().nanoseconds * 1e-9, cmd.linear.x, cmd.angular.z)
        else:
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
