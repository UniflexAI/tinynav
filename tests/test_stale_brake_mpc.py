"""Run with python -m unittest discover -s tests -p test_stale_brake_mpc.py."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tinynav.platforms import cmd_vel_control as control


class Timer:
    """Run the node's actual output callback without spinning a ROS graph."""
    _clamp_step = control.CmdVelControlNode._clamp_step
    _on_paused = control.CmdVelControlNode._on_paused
    _on_nav_active = control.CmdVelControlNode._on_nav_active
    cmd_timer_callback = control.CmdVelControlNode.cmd_timer_callback

    def __init__(self, enabled=True):
        self.stale_brake_mpc = enabled
        self.path_period_ema = 0.12
        self.path_stale_slow_s, self.path_stale_stop_s = 0.35, 0.8
        self.path_stale_slow_factor, self.path_stale_stop_factor = 3.5, 5.0
        self.max_linear_acc = 0.6
        self.max_angular_speed = 0.75
        self.min_effective_linear_speed = self.min_effective_angular_speed = 0.1
        self._nav_active, self._paused = True, False
        self.last_cmd_pub_time = self.last_path_update_time = 0.0
        self.latest_cmd = control.Twist()
        self.latest_cmd.linear.x = 1.0
        self.prev_cmd = control.Twist()
        self.sent = []
        self.cmd_pub = SimpleNamespace(publish=self.sent.append)

    def tick(self, now):
        with patch.object(control, "time", SimpleNamespace(monotonic=lambda: now)):
            self.cmd_timer_callback()


class TestStaleBrake(unittest.TestCase):
    def test_resume_without_replan(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                node = Timer(enabled)
                node.prev_cmd.linear.x = 0.45
                node._on_paused(SimpleNamespace(data=True))
                for i in range(1, 6):
                    node.tick(i / 12)
                node._on_paused(SimpleNamespace(data=False))
                for i in range(6, 16):
                    node.tick(i / 12)
                self.assertEqual(len(node.sent), 15)
                self.assertEqual(node.sent[5].linear.x, 0.0 if enabled else 0.1)
                if enabled:
                    self.assertTrue(all(cmd.linear.x == 0 for cmd in node.sent))
                node.last_path_update_time = 16 / 12
                node.tick(16 / 12)
                self.assertAlmostEqual(node.sent[-1].linear.x, 0.1)

    def test_shrinking_horizon_with_irregular_ticks(self):
        node = Timer()
        node.last_cmd_pub_time = 0.4
        node.prev_cmd.linear.x = 0.2
        for now, expected in [(0.45, 0.175), (0.58, 0.11), (0.66, 0.0), (0.80, 0.0)]:
            node.tick(now)
            self.assertAlmostEqual(node.sent[-1].linear.x, expected)

    def test_cannot_brake_in_time(self):
        node = Timer()
        node.prev_cmd.linear.x = 0.7
        node.last_cmd_pub_time = 0.65
        node.tick(0.75)
        self.assertAlmostEqual(node.sent[-1].linear.x, 0.64)
        node.tick(0.85)
        self.assertAlmostEqual(node.sent[-1].linear.x, 0.58)

    def test_dynamic_thresholds_and_stale_cap(self):
        node = Timer()
        node.path_period_ema = 0.2
        node.last_cmd_pub_time = 0.5
        node.prev_cmd.linear.x = 0.1
        node.tick(0.6)  # Fresh: 0.2 * 3.5 = 0.7.
        self.assertAlmostEqual(node.sent[-1].linear.x, 0.16)
        node.tick(0.71)  # Stop time is 1.0, not 0.8.
        self.assertAlmostEqual(node.sent[-1].linear.x, 0.16 * 0.29 / 0.4)
        node = Timer()
        node.last_cmd_pub_time = 0.35
        node.latest_cmd.linear.x = 0.4
        node.prev_cmd.linear.x = 0.2
        node.tick(0.5)
        self.assertAlmostEqual(node.sent[-1].linear.x, 0.12)

    def test_reverse_yaw_and_handoff(self):
        node = Timer()
        node.latest_cmd.linear.x = -0.3
        node.tick(0.48)
        self.assertAlmostEqual(node.sent[-1].linear.x, -0.09)
        node.latest_cmd.linear.x = 1.0
        node.latest_cmd.angular.z = 0.4
        node.tick(0.54)
        self.assertAlmostEqual(node.sent[-1].linear.x, 0.1)
        self.assertAlmostEqual(node.sent[-1].angular.z, 0.2)
        node._on_nav_active(SimpleNamespace(data=False))
        node.tick(0.6)
        self.assertEqual(len(node.sent), 3)
        self.assertEqual(node.sent[-1].linear.x, 0.0)
        self.assertEqual(node.sent[-1].angular.z, 0.0)


if __name__ == "__main__":
    unittest.main()
