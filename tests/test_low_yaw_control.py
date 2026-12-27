"""Replay real ROS messages with a remapped topic and an in-memory sink."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROS = importlib.util.find_spec("rclpy") is not None
if ROS:
    import numpy as np
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path
    from scipy.spatial.transform import Rotation
    from std_msgs.msg import Bool
    from tinynav.core.robot_specs import G1_CONFIG
    from tinynav.platforms import cmd_vel_control as control


def arc(speed, rate):
    # Mirror planning_node: rotate, then advance; emit samples 1, 11, 21, 31.
    camera = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    path = Path()
    point = np.zeros(3)
    for j in range(31):
        body = Rotation.from_rotvec([0.0, 0.0, (j + 1) * 0.1 * rate])
        point += body.apply([0.1 * speed, 0.0, 0.0])
        if j % 10 == 0:
            p = PoseStamped()
            p.pose.position.x, p.pose.position.y = map(float, point[:2])
            q = p.pose.orientation
            q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(body.as_matrix() @ camera.T).as_quat())
            path.poses.append(p)
    return path


@unittest.skipUnless(ROS, 'requires a sourced ROS 2 environment')
class TimerTests(unittest.TestCase):
    def start(self, enabled=True):
        args = ['--ros-args', '-r', '/cmd_vel:=/test_low_yaw/unused']
        if enabled:
            args += ['-p', 'use_low_yaw_mpc:=true']
        rclpy.init(args=args)
        self.addCleanup(rclpy.shutdown)
        self.now = 100.0
        self.sent = []
        self.enterContext(patch.object(control, 'time', SimpleNamespace(monotonic=lambda: self.now)))
        with patch.object(control, 'ROBOT_CONFIG', G1_CONFIG):
            self.node = control.CmdVelControlNode()
        self.addCleanup(self.node.destroy_node)
        self.node.cmd_timer.cancel()
        self.node.cmd_pub = SimpleNamespace(publish=self.sent.append)
        self.node.pose_callback(Odometry())
        self.node._on_nav_active(Bool(data=True))

    def tick(self, path=None):
        self.now += 1 / 12
        if path is not None:
            self.node.path_callback(path)
        self.node.cmd_timer_callback()
        return self.sent[-1]

    def test_disabled_by_default(self):
        self.start(enabled=False)
        self.assertIsNone(self.node.low_yaw)
        path = arc(0.5, 0.75 / 7)
        for _ in range(24):
            self.assertEqual(self.tick(path).angular.z, 0.0)
        self.assertAlmostEqual(self.node.latest_cmd.angular.z, 0.75 / 7)

    def test_held_command_heading(self):
        self.start()
        for index in (-2, -1, 1, 2):
            rate = 0.75 * index / 7
            path = arc(0.5, rate)
            self.tick(arc(0.5, 0.0))
            error = 0.0
            for i in range(144):
                cmd = self.tick(path if i % 6 != 5 else None)
                self.assertIn(cmd.angular.z, (0.0, float(np.copysign(0.3, rate))))
                error += (rate - cmd.angular.z) / 12
                self.assertLess(abs(error), 0.065)

    def test_stale_slowdown_cannot_continue_an_active_turn(self):
        self.start()
        # Both scaled targets would still qualify without an explicit age gate.
        path = arc(5 / 6, 1.5 / 7)
        for _ in range(12):
            self.tick(path)
        # Keep ticking on time while the *planner* stops updating.
        for _ in range(5):
            last = self.tick()
        self.assertGreater(self.now - self.node.last_path_update_time, max(
            self.node.path_stale_slow_s, self.node.path_period_ema * self.node.path_stale_slow_factor
        ))
        self.assertGreater(last.linear.x, self.node.min_effective_linear_speed)
        self.assertEqual(last.angular.z, 0.0)
        self.assertIsNone(self.node.low_yaw.last_time)
        for _ in range(18):
            self.assertEqual(self.tick().angular.z, 0.0)
        self.assertEqual(self.sent[-1].linear.x, 0.0)

    def test_exit_conditions_take_priority(self):
        self.start()
        path = arc(0.5, 1.5 / 7)

        def pulse():
            for _ in range(3):
                self.assertEqual(self.tick(path).angular.z, 0.0)
            self.assertEqual(self.tick(path).angular.z, 0.3)

        pulse()
        self.node._on_paused(Bool(data=True))
        self.assertEqual(self.tick().angular.z, 0.0)
        self.node._on_paused(Bool(data=False))
        pulse()
        self.assertEqual(self.tick(arc(-0.3, 0.0)).angular.z, 0.0)
        self.assertEqual(self.sent[-1].linear.x, -0.3)
        pulse()
        self.assertAlmostEqual(self.tick(arc(0.5, -0.5)).angular.z, -0.5)
        pulse()
        self.assertEqual(self.tick(arc(0.0, 0.2)).angular.z, 0.0)
        pulse()
        self.now += 0.6
        self.assertEqual(self.tick().angular.z, 0.0)
        pulse()
        self.node._on_nav_active(Bool(data=False))
        self.assertEqual(self.sent[-1].angular.z, 0.0)
        count = len(self.sent)
        self.tick(path)
        self.assertEqual(len(self.sent), count)
        self.node._on_nav_active(Bool(data=True))
        pulse()


if __name__ == '__main__':
    unittest.main()
