from bisect import bisect_right

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiConfig
from lerobot.robots.lekiwi.lekiwi import LeKiwi
import math
from scipy.spatial.transform import Rotation as R
import numpy as np
from tinynav.core.trajectory_timing import NANOSECONDS_PER_SECOND, stamp_ns, waypoint_times_ns

class LeKiwiControlNode(Node):
    def __init__(self):
        super().__init__('lekiwi_control')

        self.get_logger().info("Configuring LeKiwi.")
        self.robot_config = LeKiwiConfig()
        self.robot = LeKiwi(self.robot_config)
        self.robot.connect()
        
        self.cmd_pub = self.create_publisher(Twist, '/lekiwi_control/cmd_vel', 10)
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)

        self.last_path = None

    def _send_lekiwi_cmd(self, msg):
        data = {
            "x.vel": 0,
            "y.vel": 0,
            "theta.vel": 0,
        }

        data["x.vel"] = msg.linear.x 
        data["theta.vel"] = msg.angular.z * 180 / math.pi
        _action_sent = self.robot.send_action(data)
        self.get_logger().info(f"Speed: {msg.linear.x}m/s, Angular: {msg.angular.z}rad/s")

    def path_callback(self, msg):
        self.last_path = msg
        # Publish the planned velocity
        ## calculate diff between current time, and last path time
        if self.last_path is None:
            return
        now_ns = stamp_ns(self.get_clock().now().to_msg())
        poses = self.last_path.poses
        times = waypoint_times_ns(poses)
        if times is None:
            dt = 0.1  # Preserve timing for legacy messages without waypoint stamps.
            elapsed = (now_ns - stamp_ns(self.last_path.header.stamp)) / NANOSECONDS_PER_SECOND
            idx = round(elapsed / dt)
        else:
            idx = bisect_right(times, now_ns) - 1
            # The first predicted pose is one sample ahead of the path's start.
            if stamp_ns(self.last_path.header.stamp) <= now_ns < times[0]:
                idx = 0
            if 0 <= idx < len(times) - 1:
                dt = (times[idx + 1] - times[idx]) / NANOSECONDS_PER_SECOND
        if idx < 0 or idx >= len(self.last_path.poses)-1:
            self.cmd_pub.publish(Twist()) # Stop the robot
            self._send_lekiwi_cmd(Twist())
            self.get_logger().warn("Index out of bounds for path poses, cannot publish planned velocity.")
            return
        # get the velocity from the path.pose[idx] - path.pose[idx]
        p1 = self.last_path.poses[idx].pose.position
        p2 = self.last_path.poses[idx + 1].pose.position
        q1 = self.last_path.poses[idx].pose.orientation
        q2 = self.last_path.poses[idx + 1].pose.orientation
        r1 = R.from_quat([q1.x, q1.y, q1.z, q1.w])
        r2 = R.from_quat([q2.x, q2.y, q2.z, q2.w])
        linear_velocity_vec = r1.inv().apply(np.array([p2.x - p1.x, p2.y - p1.y, p2.z - p1.z])/ dt) 
        angular_velocity_vec = (r2.inv() * r1).as_rotvec() / dt
        
        cmd = Twist()
        cmd.linear.x = np.clip(linear_velocity_vec[2], -2.0, 2.0)
        cmd.angular.z = np.clip(angular_velocity_vec[1], -1.0, 1.0)
        self._send_lekiwi_cmd(cmd)
        self.cmd_pub.publish(cmd)

    def destroy_node(self):
        self.get_logger().info("Destroying LeKiwi connection.")
        self.robot.stop_base()
        self.robot.disconnect()
        super().destroy_node() 
        
def main(args=None):
    rclpy.init(args=args)
    node = LeKiwiControlNode()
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
