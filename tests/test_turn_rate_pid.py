"""Offline controller callbacks using ROS messages, without a ROS graph."""
import unittest
from unittest.mock import DEFAULT, patch

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool

from tinynav.platforms import cmd_vel_control as control


def stamp(t):
    sec, ns = divmod(round(t * 1e9), 10**9)
    return Time(sec=1800000000 + sec, nanosec=ns)


def plan(t, rate, forward=0.0, left=0.0):
    path = Path()
    path.header.frame_id = "world"
    path.header.stamp = stamp(t)
    # Camera +y points down. TinyNav publishes every tenth 0.1 s pose.
    for i in range(2):
        pose = PoseStamped(header=path.header)
        p = pose.pose.position
        p.x, p.z = -i * left, i * forward
        q = pose.pose.orientation
        q.x, q.y, q.z, q.w = Rotation.from_rotvec([0, -i * rate, 0]).as_quat()
        path.poses.append(pose)
    return path


def odometry(t, rate):
    msg = Odometry(child_frame_id="camera")
    msg.header.frame_id = "world"
    msg.header.stamp = stamp(t)
    msg.twist.twist.angular.y = -rate
    msg.twist.twist.angular.z = 1.0
    return msg


class TestTurnRatePID(unittest.TestCase):
    def setUp(self):
        ros = self.enterContext(patch.multiple(
            control.Node, __init__=DEFAULT, get_logger=DEFAULT, get_clock=DEFAULT,
            create_timer=DEFAULT, create_publisher=DEFAULT, create_subscription=DEFAULT,
            declare_parameter=DEFAULT,
        ))
        ros["__init__"].return_value = None
        ros["get_clock"].return_value.now.return_value.to_msg.return_value = Time()
        self.parameter = ros["declare_parameter"]
        self.clock = self.enterContext(patch.object(control, "time"))
        self.start(True)

    def start(self, enabled):
        self.t = 0.0
        self.clock.monotonic.return_value = self.t
        self.parameter.return_value.value = enabled
        self.node = control.CmdVelControlNode()
        self.node._on_nav_active(Bool(data=True))
        self.publish = self.node.cmd_pub.publish

    def tick(self, measured=None, target=None, **path_kwargs):
        self.t += 1 / 12
        self.clock.monotonic.return_value = self.t
        if measured is not None:
            self.node.pose_callback(odometry(self.t, measured))
        if target is not None:
            self.node.path_callback(plan(self.t, target, **path_kwargs))
        self.node.cmd_timer_callback()
        return self.publish.call_args.args[0]

    def test_feedback_between_plans_in_both_directions(self):
        for sign in (1, -1):
            self.assertAlmostEqual(self.tick(sign * 0.35, sign * 0.45).angular.z, sign * 0.45)
            corrected = self.tick(sign * 0.35)
            self.assertGreater(sign * corrected.angular.z, 0.45)
            self.assertLessEqual(sign * corrected.angular.z, 0.54)
            self.assertEqual(corrected.linear.x, 0.0)
            self.assertEqual(self.tick().angular.z, corrected.angular.z)
        self.start(False)
        self.parameter.assert_called_with("use_turn_rate_pid", False)
        self.tick(0.2, 0.45)
        self.assertAlmostEqual(self.tick(0.2).angular.z, 0.45)

    def test_limits_and_transitions(self):
        self.tick(0.1, 0.45)
        for _ in range(30):
            self.assertAlmostEqual(self.tick(0.1, 0.45).angular.z, 0.54)
        self.assertLess(self.tick(0.65).angular.z, 0.45)
        self.assertAlmostEqual(self.tick(0.1, 0.75).angular.z, 0.75)
        self.assertAlmostEqual(self.tick(0.1).angular.z, 0.75)
        self.assertEqual(self.tick(0.15, 0.05), Twist())
        self.assertEqual(self.tick(0.15, 0.0), Twist())
        self.assertAlmostEqual(self.tick(0.35, -0.45).angular.z, -0.45)
        self.assertAlmostEqual(self.tick(0.35, -0.45).angular.z, -0.45)

    def test_offset_world_pose_and_minimum(self):
        self.node.pose_callback(odometry(0.0, 0.65))
        floor = self.node.min_effective_angular_speed
        path = plan(0.0, floor + 0.01)
        turn = Rotation.from_euler("xyz", [1.4, -0.2, 0.31])
        for pt in path.poses:
            p, q = pt.pose.position, pt.pose.orientation
            p.x, p.y, p.z = 120.5, -3.75, 0.75
            q.x, q.y, q.z, q.w = (turn * Rotation.from_quat([q.x, q.y, q.z, q.w])).as_quat()
        self.node.path_callback(path)
        self.assertAlmostEqual(self.tick().angular.z, floor + 0.01)
        slowed = self.tick(0.65)
        self.assertEqual(slowed.linear.x, 0.0)
        self.assertEqual(slowed.angular.z, floor)

    def test_invalid_or_stale_observation(self):
        self.tick(0.2, 0.45)
        self.assertGreater(self.tick(0.2).angular.z, 0.45)
        for _ in range(4):
            self.node.pose_callback(odometry(self.t - 0.2, 0.2))
            self.assertAlmostEqual(self.tick(target=0.45).angular.z, 0.45)
        for rate in (float("nan"), float("inf"), 0.0, -0.2):
            self.assertAlmostEqual(self.tick(rate, 0.45).angular.z, 0.45)
        for _ in range(3):
            msg = odometry(self.t, 0.2)
            msg.child_frame_id = "base_link"
            self.node.pose_callback(msg)
            self.assertAlmostEqual(self.tick(target=0.45).angular.z, 0.45)

    def test_clock_discontinuity_and_frozen_gyro(self):
        self.tick(0.3, 0.45)
        self.assertGreater(self.tick(0.3, 0.45).angular.z, 0.45)
        base = self.t
        for delta in (-0.01, -0.01 + 1e-9, 2.0):
            self.node.pose_callback(odometry(base + delta, 0.25))
            self.assertAlmostEqual(self.tick(target=0.45).angular.z, 0.45)
        self.tick(0.3, 0.45)
        self.assertGreater(self.tick(0.3, 0.45).angular.z, 0.45)
        frozen = self.node.pose.header.stamp
        for _ in range(3):
            self.node.pose_callback(self.node.pose)
            self.node.path_callback(self.node.path)
            out = self.tick()
        self.assertEqual(self.node.pose.header.stamp, frozen)
        self.assertAlmostEqual(out.angular.z, 0.45)

    def test_empty_path_drops_trim_without_renewing_plan(self):
        self.tick(0.2, 0.45)
        self.assertGreater(self.tick(0.2).angular.z, 0.45)
        previous = self.node.last_path_update_time
        self.node.path_callback(Path())
        self.assertEqual(self.node.last_path_update_time, previous)
        self.assertAlmostEqual(self.tick(0.2).angular.z, 0.45)
        self.assertAlmostEqual(self.tick(0.2, 0.45).angular.z, 0.45)

    def test_reverse_forward_and_bearing_gate_do_not_use_rate_feedback(self):
        for _ in range(3):
            reverse = self.tick(0.1, 0.45, forward=-0.2)
            self.assertEqual((reverse.linear.x, reverse.angular.z), (-0.3, 0.0))
        for _ in range(3):
            self.assertAlmostEqual(self.tick(0.2, 0.45, forward=0.5).angular.z, 0.45)
        for _ in range(3):
            self.assertAlmostEqual(self.tick(0.2, 0.45, forward=0.5, left=0.4).angular.z, 0.6)

    def test_gain_error_on_replanned_turn(self):
        # Synthetic lag and gain error, not a calibrated robot model.
        def last_second_mae(enabled, target, gain):
            self.start(enabled)
            rate = 0.0
            errors = []
            for i in range(72):
                cmd = self.tick(rate, target if i % 3 != 2 else None)  # 8 Hz planner, 12 Hz timer
                self.assertEqual(cmd.linear.x, 0.0)
                rate = 0.5 * (rate + gain * cmd.angular.z)
                errors.append(abs(rate - target))
            return sum(errors[-12:]) / 12

        for target in (-3 / 7, 3 / 7):
            for gain in (0.9, 1.1):
                baseline = last_second_mae(False, target, gain)
                self.assertLess(last_second_mae(True, target, gain), 0.3 * baseline)

    def test_stale_plan_pause_and_handoff(self):
        self.tick(0.2, 0.7)
        self.assertGreater(self.tick(0.2).angular.z, 0.7)
        for _ in range(5):
            slow = self.tick(0.2)
        self.assertAlmostEqual(slow.angular.z, 0.35)
        for _ in range(5):
            stopped = self.tick(0.2)
        self.assertEqual(stopped, Twist())
        self.assertAlmostEqual(self.tick(0.2, 0.45).angular.z, 0.45)
        self.assertGreater(self.tick(0.2).angular.z, 0.45)
        self.node._on_paused(Bool(data=True))
        self.assertEqual(self.tick(0.2), Twist())
        self.node._on_paused(Bool(data=False))
        self.assertAlmostEqual(self.tick(0.2, 0.45).angular.z, 0.45)
        self.node._on_nav_active(Bool(data=False))
        self.assertEqual(self.publish.call_args.args[0], Twist())
        count = self.publish.call_count
        self.tick(0.2, 0.45)
        self.assertEqual(self.publish.call_count, count)


if __name__ == "__main__":
    unittest.main()
