"""ROS 2 trajectory-to-/cmd_vel and stance controller for Unitree robots in NVIDIA Isaac Sim."""

import argparse
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import String

from tinynav.core.robot_specs import ROBOT_CONFIG
from tool.simulator.isaac_sim_unitree_config import ROS2_TOPICS, get_unitree_isaac_spec


class IsaacSimUnitreeControlNode(Node):
    """Converts TinyNav /planning/trajectory_path into /cmd_vel commands for Isaac Sim Unitree robots."""

    def __init__(self, robot_type: str | None = None, auto_stand: bool = True):
        super().__init__("isaac_sim_unitree_control_node")
        self.spec = get_unitree_isaac_spec(robot_type)
        self.robot = self.spec.robot_config if robot_type else ROBOT_CONFIG

        self.cmd_pub = self.create_publisher(Twist, ROS2_TOPICS["cmd_vel"], 10)
        self.service_pub = self.create_publisher(String, ROS2_TOPICS["service_command"], 10)
        self.create_subscription(Path, "/planning/trajectory_path", self.path_callback, 10)
        self.create_subscription(String, ROS2_TOPICS["robot_status"], self._status_callback, 10)

        self.T_robot_to_camera = np.array(
            [
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.planner_dt = 0.1
        self.path_pose_stride = 10
        self.lookahead_steps = 1
        self.robot_status = "standup"

        if auto_stand:
            self.service_pub.publish(String(data="play stand"))

    def _status_callback(self, msg: String):
        self.robot_status = str(msg.data or "").strip().lower()

    def path_callback(self, msg: Path):
        if self.robot_status != "standup":
            self.cmd_pub.publish(Twist())
            return
        if msg is None or len(msg.poses) < 2:
            self.get_logger().warn("Path has fewer than 2 poses; publishing zero velocity.")
            self.cmd_pub.publish(Twist())
            return

        def pose_to_matrix(pose_stamped):
            T = np.eye(4, dtype=np.float64)
            pos = pose_stamped.pose.position
            q = pose_stamped.pose.orientation
            T[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [pos.x, pos.y, pos.z]
            return T

        step_idx = int(min(self.lookahead_steps, len(msg.poses) - 1))
        T1 = pose_to_matrix(msg.poses[0]) @ self.T_robot_to_camera
        T2 = pose_to_matrix(msg.poses[step_idx]) @ self.T_robot_to_camera
        T_rel = np.linalg.inv(T1) @ T2

        dt = self.planner_dt * self.path_pose_stride * max(1, step_idx)
        lin_vel = T_rel[:3, 3] / dt
        ang_vel = R.from_matrix(T_rel[:3, :3]).as_rotvec() / dt

        cmd = Twist()
        cmd.linear.x = float(np.clip(lin_vel[0], -self.robot.max_linear_vel, self.robot.max_linear_vel))
        cmd.linear.y = float(np.clip(lin_vel[1], -self.robot.max_linear_vel * 0.5, self.robot.max_linear_vel * 0.5))
        cmd.angular.z = float(np.clip(ang_vel[2], -self.robot.max_angular_vel, self.robot.max_angular_vel))
        self.cmd_pub.publish(cmd)


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-type", default=None, help="Unitree model: go2, go2w, b2, b2w, g1")
    parser.add_argument("--no-auto-stand", action="store_true", help="Do not send initial 'play stand' command on startup")
    parsed_args, ros_args = parser.parse_known_args(args=args)

    rclpy.init(args=ros_args)
    node = IsaacSimUnitreeControlNode(
        robot_type=parsed_args.robot_type,
        auto_stand=not parsed_args.no_auto_stand,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
