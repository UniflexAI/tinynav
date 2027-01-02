import sys

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid, Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from tinynav.core.robot_specs import ROBOT_CONFIG


class SimulatorControlNode(Node):
    def __init__(self, web_turn_mpc=False):
        super().__init__('simulator_control_node')
        if web_turn_mpc:
            import message_filters

            self.cmd_pub = self.create_publisher(TwistStamped, '/tinynav_sim/step_cmd', 10)
            path = message_filters.Subscriber(self, Path, '/planning/trajectory_path')
            mask = message_filters.Subscriber(self, OccupancyGrid, '/planning/obstacle_mask')
            self.sync = message_filters.TimeSynchronizer([path, mask], queue_size=4)
            self.sync.registerCallback(self.step_callback)
            self.last_stamp = -1
        else:
            self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
            self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)

        self.turn_history = None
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

    def path_callback(self, msg):
        self.last_path = msg
        if self.last_path is None:
            return
        if len(msg.poses) < 2:
            self.get_logger().warn("Index out of bounds for path poses, cannot publish planned velocity.")
            return

        cmd = self.path_command(msg)
        print(f"cmd: {cmd}")
        self.cmd_pub.publish(cmd)

    def path_command(self, msg):
        def msg2np(pose_stamped):
            T = np.eye(4)
            position = pose_stamped.pose.position
            quat = pose_stamped.pose.orientation
            T[:3, :3] = R.from_quat([quat.x, quat.y, quat.z, quat.w]).as_matrix()
            T[:3, 3] = np.array([position.x, position.y, position.z]).ravel()
            return T

        step_idx = int(min(self.lookahead_steps, len(msg.poses) - 1))
        T1 = msg2np(msg.poses[0]) @ self.T_robot_to_camera
        T2 = msg2np(msg.poses[step_idx]) @ self.T_robot_to_camera
        T_robot_2_to_1 = np.linalg.inv(T1) @ T2
        dt = self.planner_dt * self.path_pose_stride * max(1, step_idx)
        p = T_robot_2_to_1[:3, 3]
        linear_velocity_vec = p / dt
        angular_velocity_vec = R.from_matrix(T_robot_2_to_1[:3, :3]).as_rotvec() / dt

        cmd = Twist()
        cmd.linear.x = float(np.clip(linear_velocity_vec[0], -self.max_forward_speed, self.max_forward_speed))
        cmd.angular.z = float(np.clip(angular_velocity_vec[2], -self.max_angular_speed, self.max_angular_speed))

        return cmd

    def step_callback(self, path, mask):
        stamp = path.header.stamp
        key = stamp.sec * 10**9 + stamp.nanosec
        if key <= self.last_stamp or stamp != mask.header.stamp:
            return
        self.last_stamp = key
        msg = TwistStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = 'base_link'
        msg.twist = self.step_command(path, mask)
        self.cmd_pub.publish(msg)

    def step_command(self, path, mask):
        from tinynav.platforms.turn_mpc import merge_obstacles, turn_budget, turn_rate

        info = mask.info
        p, q = info.origin.position, info.origin.orientation
        data = np.asarray(mask.data)
        if (path.header.frame_id != 'world' or mask.header != path.header
                or len(path.poses) != 4 or any(t.header != path.header for t in path.poses)
                or (info.width, info.height, data.size) != (100, 100, 10000)
                or not np.isfinite([p.x, p.y, p.z, info.resolution]).all() or info.resolution <= 0
                or (q.x, q.y, q.z, abs(q.w)) != (0, 0, 0, 1)
                or not np.all((data == 0) | (data == 100))):
            return Twist()

        pos = np.array([[v.x, v.y, v.z] for v in (t.pose.position for t in path.poses)])
        quat = np.array([[v.x, v.y, v.z, v.w] for v in (t.pose.orientation for t in path.poses)])
        if (not np.isfinite(pos).all() or not np.isfinite(quat).all()
                or np.any(abs(np.linalg.norm(quat, axis=1) - 1) > 1e-6)):
            return Twist()
        rot = R.from_quat(quat).as_matrix()
        if np.any(abs(rot[:, :, 1] - [0, 0, -1]) > 1e-6):
            return Twist()
        yaw = np.unwrap(np.arctan2(rot[:, 1, 2], rot[:, 0, 2]))
        rates = np.diff(yaw)
        if (abs(rates[0]) > self.max_angular_speed + 1e-6
                or np.any(abs(rates - rates[0]) > 1e-6)):
            return Twist()
        xy = pos[0, :2]
        moving = np.any(pos != pos[0])
        if moving:
            # Each one-second chord contains ten rotate-then-translate steps.
            angles = yaw[:-1, None] + rates[0] * self.planner_dt * np.arange(1, 11)
            chords = np.column_stack((np.cos(angles).mean(axis=1), np.sin(angles).mean(axis=1)))
            delta = np.diff(pos[:, :2], axis=0)
            speed = np.sum(delta * chords) / np.sum(chords ** 2)
            # Web planner translations span at least one grid cell per chord.
            if (np.any(np.linalg.norm(delta, axis=1) < info.resolution)
                    or not abs(speed) <= self.max_forward_speed + 1e-6
                    or np.ptp(pos[:, 2]) > 1e-6 or np.any(abs(delta - speed * chords) > 1e-7)):
                return Twist()
            # A requested translation may never execute. Use the observed center.
            xy = xy - self.planner_dt * speed * rot[0, :2, 2]

        origin = np.array([p.x, p.y])
        cells = (data == 100).reshape((100, 100), order='F')
        history = merge_obstacles(self.turn_history, xy, cells, origin, info.resolution)
        if history is None:
            return Twist()
        self.turn_history = history
        cmd = self.path_command(path)
        if moving:
            return cmd

        # Optical Z points forward. Pose zero already includes one planner step.
        cmd.linear.x = 0.0
        start = yaw[0] - self.planner_dt * rates[0]
        budget = turn_budget(xy, start, cmd.angular.z, ROBOT_CONFIG.footprint_from_control(),
                             cells, origin, info.resolution)
        cmd.angular.z = turn_rate(cmd.angular.z, budget)
        return cmd


def main(args=None):
    rclpy.init(args=args)
    node = SimulatorControlNode(web_turn_mpc='--web-turn-mpc' in sys.argv)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
