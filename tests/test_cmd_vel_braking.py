"""Braking is limited per robot, and separately from speeding up.

cmd_vel_control ramps forward speed toward the planner's request. Speeding up stays at
max_linear_acc; slowing down uses the robot's max_linear_decel (robot_specs), so a stop
the planner asks for is not stretched over a second of travel.

Needs rclpy, so this runs in the device container.
"""
from __future__ import annotations

import time
import unittest

import pytest
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path

from tinynav.core import robot_specs
from tinynav.platforms.cmd_vel_control import CmdVelControlNode

_DT = 1.0 / 12.0


def _path(dz):
    """Two poses `dz` apart along the robot's forward axis, 1 s apart in the planner's
    time: a request for dz m/s straight ahead."""
    m = Path()
    for z in (0.0, dz):
        p = PoseStamped()
        p.pose.position.z = float(z)
        p.pose.orientation.w = 1.0
        m.poses.append(p)
    return m


class BrakingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = CmdVelControlNode()
        self.sent: list[Twist] = []
        self.node.cmd_pub.publish = self.sent.append
        self.node._nav_active = True
        odom = Odometry()
        odom.pose.pose.orientation.w = 1.0
        self.node.pose = odom

    def tearDown(self):
        self.node.destroy_node()

    def _speeds(self, path, ticks):
        n = self.node
        n.path_callback(path)
        self.sent.clear()
        for _ in range(ticks):
            now = time.monotonic()
            n.last_path_update_time = now
            n.last_cmd_pub_time = now - _DT
            n.cmd_timer_callback()
        return [t.linear.x for t in self.sent]

    def test_speeding_up_is_limited_by_max_linear_acc(self):
        v = self._speeds(_path(0.6), 3)
        self.assertAlmostEqual(v[2] - v[1], self.node.max_linear_acc * _DT, places=2)

    def test_slowing_down_is_limited_by_the_robots_decel(self):
        self._speeds(_path(0.6), 40)                       # settle at 0.6
        v = self._speeds(_path(0.0), 3)
        step = self.node.max_linear_decel * _DT
        self.assertAlmostEqual(0.6 - v[0], step, places=2)
        self.assertAlmostEqual(v[0] - v[1], step, places=2)

    def test_a_stop_from_cruise_takes_cruise_over_decel(self):
        self._speeds(_path(0.6), 40)
        v = self._speeds(_path(0.0), 40)
        ticks = next(i for i, x in enumerate(v) if x == 0.0) + 1
        expected = 0.6 / (self.node.max_linear_decel * _DT)
        self.assertLessEqual(ticks, expected + 1)


@pytest.mark.parametrize('name', ['GO2', 'GO2W', 'B2', 'B2W'])
def test_every_quadruped_brakes_harder_than_it_accelerates(name):
    assert getattr(robot_specs, f'{name}_CONFIG').max_linear_decel > 0.6


def test_the_g1_speeds_up_on_half_the_ramp_and_brakes_on_the_default():
    g1 = robot_specs.G1_CONFIG
    assert (g1.max_linear_acc, g1.max_linear_decel) == (0.3, 0.6)
