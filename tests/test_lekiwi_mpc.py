"""Offline path replay. No ROS, LeRobot or connected hardware required."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation

from tinynav.platforms.lekiwi_mpc import LeKiwiMPC


def path(speed, yaw):
    # Independent forward integration in a translated, rotated world frame.
    camera = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    poses = []
    x, y, heading = 12.0, -6.0, 3.0
    for step in range(31):
        heading += yaw * 0.1
        x += speed * np.cos(heading) * 0.1
        y += speed * np.sin(heading) * 0.1
        if step % 10 == 0:
            q = (Rotation.from_euler('z', heading) * camera).as_quat()
            pose = NS(position=NS(x=x, y=y, z=0.0), orientation=NS(x=q[0], y=q[1], z=q[2], w=q[3]))
            poses.append(NS(pose=pose))
    return NS(poses=poses, header=NS(stamp=NS(sec=1, nanosec=0)))


class TestLeKiwiMPC(unittest.TestCase):
    def setUp(self):
        self.mpc = LeKiwiMPC(1.0, 0.75)

    def test_planner_commands(self):
        for v in np.linspace(0, 1, 7):
            for w in np.linspace(-0.75, 0.75, 15):
                with self.subTest(v=v, w=w):
                    np.testing.assert_allclose(self.mpc.update(path(v, w), 1_100_000_000), (v, w), atol=1e-10)

    def test_short_reverse(self):
        self.assertEqual(self.mpc.command(path(-0.3, 0).poses[:2]), (-0.3, 0.0))

    def test_freshness_and_single_timeout_stop(self):
        msg = path(0.5, 0)
        self.assertEqual(self.mpc.update(msg, 1_200_000_000), (0.5, 0.0))
        self.assertFalse(self.mpc.expired(1_249_999_999))
        self.assertTrue(self.mpc.expired(1_250_000_000))
        self.assertFalse(self.mpc.expired(1_300_000_000))
        for now in [999_999_999, 1_300_000_000]:
            self.assertEqual(self.mpc.update(msg, now), (0.0, 0.0))

    def test_inconsistent_horizon(self):
        msg = path(0.5, 0)
        msg.poses[-1].pose.position.x += 0.4
        self.assertEqual(self.mpc.command(msg.poses), (0.0, 0.0))

    def test_invalid_inputs_stop(self):
        poses = path(0.5, 0).poses
        self.assertEqual(self.mpc.command(poses[:1]), (0.0, 0.0))
        poses[1].pose.orientation = NS(x=0, y=0, z=0, w=0)
        self.assertEqual(self.mpc.command(poses), (0.0, 0.0))
        poses = path(0.5, 0).poses
        poses[2].pose.position.x = np.nan
        self.assertEqual(self.mpc.command(poses), (0.0, 0.0))
