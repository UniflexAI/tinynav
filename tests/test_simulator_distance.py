"""Straight-line replans in simulator_control. No motor or Gazebo required."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import rclpy
from nav_msgs.msg import Path
from scipy.spatial.transform import Rotation
from std_msgs.msg import Header

from tinynav.core.planning_node import PlanningNode, generate_trajectories
from tinynav.platforms.simulator_control import DistancePID, SimulatorControlNode


def path(x, t, speed=0.5, yaw_rate=0.0):
    # Use the planner's integration, sample stride and actual Path publisher.
    cam = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    trajectories, params = generate_trajectories(np.array([x, 0.0, 0.0]), cam.as_quat())
    i = np.argmin(np.linalg.norm(params - [speed, yaw_rate], axis=1))
    np.testing.assert_allclose(params[i], [speed, yaw_rate], atol=1e-8)
    header = Header()
    header.stamp.sec, header.stamp.nanosec = divmod(round(t * 1e9), 10**9)
    sink = Mock()
    PlanningNode.publish_selected_path(sink, trajectories, [i], header)
    return sink.path_pub.publish.call_args.args[0]


class TestDistancePID(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(
            args=[
                "--ros-args",
                "-r",
                "/cmd_vel:=~/test_output",
                "-r",
                "/planning/trajectory_path:=~/test_input",
            ]
        )
        cls.addClassCleanup(rclpy.shutdown)
        cls.node = SimulatorControlNode()
        cls.addClassCleanup(cls.node.destroy_node)
        cls.default = cls.node.distance_pid

    def setUp(self):
        self.node.distance_pid = DistancePID()
        self.sent = []
        self.node.cmd_pub = SimpleNamespace(publish=self.sent.append)

    def send(self, msg):
        self.node.path_callback(msg)
        self.assertEqual(len(self.sent), 1)
        return self.sent.pop()

    def test_default_off(self):
        self.assertIsNone(self.default)
        self.node.distance_pid = self.default
        for i in range(5):
            self.assertAlmostEqual(self.send(path(0.04 * i, i / 10)).linear.x, 0.5)

    def test_exact_motion_through_speed_changes_needs_no_trim(self):
        x, t = 3.0, 20.0
        for v, dt in [(1 / 3, 0.12), (5 / 6, 0.08), (1 / 6, 0.19), (0.5, 0.1)]:
            self.assertAlmostEqual(self.send(path(x, t, v)).linear.x, v)
            x += v * dt
            t += dt

    def test_signed_speed_bias(self):
        for gain in (0.85, 1.15):
            self.node.distance_pid.reset()
            x, t = 0.0, 0.0
            for i in range(60):
                cmd = self.send(path(x, t))
                self.assertLessEqual(abs(cmd.linear.x - 0.5), 0.125 + 1e-9)
                dt = 0.08 if i % 2 else 0.12
                x += cmd.linear.x * gain * dt
                t += dt
            self.assertLess(abs(x - 0.5 * t), 0.02)

    def test_cap_and_discontinuities(self):
        for i in range(8):
            self.assertAlmostEqual(self.send(path(0.07 * i, i / 10, 1.0)).linear.x, 1.0)
        self.assertEqual(self.node.distance_pid.integral, 0.0)

        for pos, stamp in ((0.08, 0.1), (0.08, 0.0), (0.2, 1.0), (10.0, 0.2), (0.04, 0.2)):
            self.node.distance_pid.reset()
            self.send(path(0.0, 0.0))
            self.assertGreater(self.send(path(0.04, 0.1)).linear.x, 0.5)
            self.assertAlmostEqual(self.send(path(pos, stamp)).linear.x, 0.5)
            self.assertIsNone(self.node.distance_pid.previous)

    def test_recheck_suspect_step_across_speed_change(self):
        # 0.5 m/s for 100 ms and 1/3 m/s for 120 ms should cover 90 mm.
        for end in (0.08, 0.09, 0.10):
            self.node.distance_pid.reset()
            self.send(path(0.0, 0.0))
            self.assertAlmostEqual(self.send(path(0.01, 0.1, 1 / 3)).linear.x, 1 / 3)
            trim = self.send(path(end, 0.22)).linear.x - 0.5
            if end == 0.09:
                self.assertAlmostEqual(trim, 0.0)
            else:
                self.assertGreater(trim * (0.09 - end), 0.0)

    def test_two_short_steps_do_not_build_up_trim(self):
        self.send(path(0.0, 0.0))
        for i in (1, 2, 3):
            self.assertAlmostEqual(self.send(path(0.01 * i, i / 10)).linear.x, 0.5)
        self.assertGreater(self.send(path(0.07, 0.4)).linear.x, 0.5)

    def test_pending_sample_cannot_bridge_a_discontinuity(self):
        for msg in (path(0.01, 0.2), path(0.1, 0.2, 0.5, 0.75),
                    path(0.1, 0.1), path(0.1, 0.55), path(5.0, 0.2)):
            self.node.distance_pid.reset()
            self.send(path(0.0, 0.0))
            self.send(path(0.01, 0.1))
            self.send(msg)
            self.assertIsNone(self.node.distance_pid.previous)
            self.assertAlmostEqual(self.send(path(0.2, 0.6)).linear.x, 0.5)
            self.assertAlmostEqual(self.send(path(0.25, 0.7)).linear.x, 0.5)

    def test_hold_trim_on_single_position_spike(self):
        self.send(path(0.0, 0.0))
        self.assertGreater(self.send(path(0.04, 0.1)).linear.x, 0.5)
        # A 130 mm reading exceeds the 125 mm one-step upper limit.
        self.assertAlmostEqual(self.send(path(0.17, 0.2)).linear.x, 0.5)
        self.assertGreater(self.send(path(0.14, 0.3)).linear.x, 0.5)

    def test_leave_straight_segment(self):
        for msg in (path(0.08, 0.2, 0.0), path(0.08, 0.2, -0.3), path(0.08, 0.2, 0.5, 0.75)):
            self.node.distance_pid.reset()
            self.send(path(0.0, 0.0))
            self.assertGreater(self.send(path(0.04, 0.1)).linear.x, 0.5)
            self.send(msg)
            self.assertIsNone(self.node.distance_pid.previous)
            self.assertAlmostEqual(self.send(path(0.12, 0.3)).linear.x, 0.5)

    def test_bad_path_stops_and_resets(self):
        bad = path(0.08, 0.2)
        bad.poses[1].pose.position.x = float("nan")
        zero_q = path(0.08, 0.2)
        zero_q.poses[0].pose.orientation.x = zero_q.poses[0].pose.orientation.y = 0.0
        zero_q.poses[0].pose.orientation.z = zero_q.poses[0].pose.orientation.w = 0.0
        for msg in (Path(), bad, zero_q):
            self.send(path(0.0, 0.0))
            self.assertGreater(self.send(path(0.04, 0.1)).linear.x, 0.5)
            cmd = self.send(msg)
            self.assertEqual((cmd.linear.x, cmd.angular.z), (0.0, 0.0))
            self.assertIsNone(self.node.distance_pid.previous)


if __name__ == "__main__":
    unittest.main()
