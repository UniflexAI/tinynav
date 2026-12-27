"""Run with python -m unittest tests.test_yaw_mpc (no ROS required)."""

import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from tinynav.platforms.yaw_mpc import preview_yaw


def simulate(enabled, bend=0.0, offset=0.12, heading=0.08):
    """Replan at 10 Hz against a fixed line or circular reference for 5 s."""
    speed = 0.6
    x, y = 0.0, offset
    errors = []
    for step in range(50):
        t = step / 10
        angle = bend * (t + 1)
        if bend:
            gx = speed * math.sin(angle) / bend
            gy = speed * (1 - math.cos(angle)) / bend
            error = math.hypot(x, y - speed / bend) - abs(speed / bend)
        else:
            gx, gy, error = speed * (t + 1), 0.0, y
        errors.append(error)
        c, s = math.cos(heading), math.sin(heading)
        goal = (
            c * (gx - x) + s * (gy - y),
            c * (gy - y) - s * (gx - x),
            angle - heading,
        )
        rate = preview_yaw(goal, speed, 1.0, bend, 0.1, 0.75) if enabled else bend
        # Independent midpoint integrator for the simulated plant.
        x += 0.06 * math.cos(heading + rate * 0.05)
        y += 0.06 * math.sin(heading + rate * 0.05)
        heading += rate * 0.1
    return float(np.sqrt(np.mean(np.square(errors))))


class PreviewTest(unittest.TestCase):
    def test_tracking(self):
        for bend in (0.0, 0.25, -0.25):
            with self.subTest(bend=bend):
                self.assertLess(simulate(True, bend), 0.6 * simulate(False, bend))
        self.assertEqual(simulate(True, offset=0, heading=0), 0)

    def test_symmetry_bounds_and_fallback(self):
        def turn(y):
            return preview_yaw((0.6, y, 0), 0.6, 1, 0, 0.1, 0.75)

        for y in (0.01, 0.1, 0.3, 1):
            rate = turn(y)
            self.assertEqual(rate, -turn(-y))
            self.assertTrue(rate == 0 or 0.1 <= rate <= 0.75)
        self.assertEqual(turn(0), 0)
        self.assertGreater(turn(0.1), 0)
        for x in (-1, 0, np.nan):
            self.assertEqual(preview_yaw((x, 0, 0), 0.5, 1, 0.2, 0.1, 0.75), 0.2)


def load_controller():
    # Isolate the ROS imports without replacing real ROS modules in other tests.
    modules = {
        name: MagicMock()
        for name in (
            "rclpy",
            "rclpy.node",
            "rclpy.qos",
            "geometry_msgs.msg",
            "nav_msgs.msg",
            "std_msgs.msg",
        )
    }

    class FakeNode:
        def __init__(self, name):
            self.create_subscription = self.create_timer = MagicMock()
            self.create_publisher = self.get_clock = self.get_logger = MagicMock()

        def declare_parameter(self, name, default):
            return NS(value=default)

    modules["rclpy.node"].Node = FakeNode
    modules["geometry_msgs.msg"].Twist = lambda: NS(
        linear=NS(x=0.0, y=0.0), angular=NS(z=0.0)
    )
    path = Path(__file__).resolve().parents[1] / "tinynav/platforms/cmd_vel_control.py"
    spec = spec_from_file_location("controller_test", path)
    module = module_from_spec(spec)
    with patch.dict("sys.modules", modules):
        spec.loader.exec_module(module)
    return module


def pose(x, z):
    return NS(position=NS(x=x, y=0.0, z=z), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))


class ControllerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_controller()

    def setUp(self):
        # Camera +Z is forward, -X is left. The robot is 12 cm to the right.
        self.node = node = self.module.CmdVelControlNode()
        node._nav_active = True
        self.assertFalse(node.use_yaw_mpc)
        node.robot = NS(cam_offset_3d=np.array([0.0, 0.0, 0.2]))
        node.min_effective_linear_speed = node.min_effective_angular_speed = 0.1
        node.max_angular_speed = 0.75
        node.max_forward_speed = 1.0
        node.pose = NS(
            header=NS(frame_id="world", stamp=NS(sec=11, nanosec=0)),
            pose=NS(pose=pose(0.12, 0.26)),
        )
        self.path = NS(
            header=NS(frame_id="world", stamp=NS(sec=10, nanosec=900000000)),
            poses=[NS(pose=pose(0, 0.06)), NS(pose=pose(0, 0.66))],
        )

    def command(self, enabled=True):
        self.node.use_yaw_mpc = enabled
        self.node.path_callback(self.path)
        cmd = self.node.latest_cmd
        return cmd.linear.x, cmd.angular.z

    def test_feedback_and_camera_offset(self):
        vx, yaw = self.command(False)
        self.assertAlmostEqual(vx, 0.6)
        self.assertEqual(yaw, 0)
        self.assertEqual(
            self.command(), (vx, preview_yaw((0.6, 0.12, 0), vx, 1, 0, 0.1, 0.75))
        )
        self.assertGreater(self.command()[1], 0)

    def test_unusable_odometry(self):
        node = self.node
        node.pose.header.stamp = NS(sec=10, nanosec=899000000)
        self.assertEqual(self.command(), self.command(False))
        node.pose.header.stamp = NS(sec=11, nanosec=0)
        node.pose.header.frame_id = "other"
        self.assertEqual(self.command(), self.command(False))
        node.pose.header.frame_id = "world"
        node.pose.header.stamp.sec = 12
        self.assertEqual(self.command(), self.command(False))
        node.pose.header.stamp.sec = 11
        node.pose.pose.pose.orientation.w = 0
        self.assertEqual(self.command(), self.command(False))

    def test_bends_in_world_frame(self):
        # World Z up, robot facing +Y. Optical axes are +X, -Z, +Y.
        def world_pose(x, y, yaw):
            p = pose(x, 0)
            p.position.y = y
            c, s = math.cos(yaw / 2) / math.sqrt(2), math.sin(yaw / 2) / math.sqrt(2)
            p.orientation = NS(x=-c, y=-s, z=s, w=c)
            return p

        node = self.node
        node.robot.cam_offset_3d = np.array([0.03, 0.0, 0.2])
        node.pose.pose.pose = world_pose(4.03, -1.8, 0)
        # Path starts at 10.9 s and its second sample is for 12.0 s.
        node.pose.header.stamp = NS(sec=11, nanosec=150000000)
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                self.path.poses[0].pose = world_pose(4, -2.09, 0)
                self.path.poses[1].pose = world_pose(4 - sign * 0.16, -1.49, sign * 0.25)
                with patch.object(self.module, "preview_yaw", wraps=preview_yaw) as mpc:
                    vx, yaw = self.command()
                mpc.assert_called_once()
                goal, speed, horizon, nominal, *_ = mpc.call_args.args
                np.testing.assert_allclose(goal, (0.51, sign * 0.16, sign * 0.25))
                self.assertAlmostEqual(speed, 0.6)
                self.assertAlmostEqual(horizon, 0.85)
                self.assertAlmostEqual(nominal, sign * 0.25)
                self.assertAlmostEqual(vx, speed)
                self.assertGreater(sign * yaw, 0.25)
                # The first tick must keep the yaw correction while limiting speed.
                node.prev_cmd.linear.x = 0.2
                node.last_cmd_pub_time = node.last_path_update_time
                tick = node.last_cmd_pub_time + 1 / node.cmd_rate_hz
                with patch.object(self.module, "time", monotonic=lambda: tick):
                    node.cmd_timer_callback()
                out = node.cmd_pub.publish.call_args.args[0]
                self.assertAlmostEqual(out.linear.x, 0.2 + node.max_linear_acc / node.cmd_rate_hz)
                self.assertAlmostEqual(out.angular.z, yaw)

    def test_special_commands(self):
        for x, z in ((0, -0.5), (0, 0.06), (-1, 0.66), (1, 0.07)):
            self.path.poses[1].pose = pose(x, z)
            with patch.object(self.module, "preview_yaw") as mpc:
                self.assertEqual(self.command(), self.command(False))
                mpc.assert_not_called()
        self.node._nav_active = False
        self.path.poses[1].pose = pose(0, 0.66)
        with patch.object(self.module, "preview_yaw") as mpc:
            self.command()
            mpc.assert_not_called()

    def test_timer_guards(self):
        node = self.node
        self.command()
        node._paused = True
        node.cmd_timer_callback()
        self.assertEqual(node.cmd_pub.publish.call_args.args[0].angular.z, 0)
        node._paused = False
        node.last_path_update_time -= 10
        node.cmd_timer_callback()
        cmd = node.cmd_pub.publish.call_args.args[0]
        self.assertEqual((cmd.linear.x, cmd.angular.z), (0, 0))
        node._on_nav_active(NS(data=False))
        node.cmd_pub.publish.reset_mock()
        node.cmd_timer_callback()
        node.cmd_pub.publish.assert_not_called()
