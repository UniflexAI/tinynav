import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tinynav.platforms.simulator_brake import (
    EXPIRY, GRACE, HALF_TRACK, MAX_HOLD, PERIOD, TRAVEL, SimulatorBrake, _first_speed,
)


class BrakeTest(unittest.TestCase):
    def test_one_move_of_the_constrained_solution(self):
        # Three equal drops when travel is unconstrained. With half the
        # travel, the minimum-norm drops are 7/12, 4/12 and 1/12.
        self.assertAlmostEqual(_first_speed(1., MAX_HOLD, 2), 2 / 3)
        self.assertAlmostEqual(_first_speed(1., 0.5 * MAX_HOLD, 2), 5 / 12)
        # Only two reductions remain positive at this tighter limit.
        self.assertAlmostEqual(_first_speed(1., 0.1 * MAX_HOLD, 2), 0.1)
        self.assertEqual(_first_speed(1., 0., 2), 0.)
        self.assertEqual(_first_speed(1., 1., 0), 0.)

    def test_travel_and_direction_across_timer_phases(self):
        for v, w in [(1., .75), (.5, 0.), (-.3, .4), (0., -.75), (.1, .1)]:
            for phase in (0., .003, .025, .049):
                with self.subTest(v=v, w=w, phase=phase):
                    brake = SimulatorBrake()
                    brake.reset(0., v, w)
                    self.assertIsNone(brake.step(GRACE - .001))
                    x, z = v, w
                    travel, last = 0., GRACE
                    for k in range(12):
                        t = GRACE + phase + PERIOD * k
                        peak = max(abs(x - HALF_TRACK*z), abs(x + HALF_TRACK*z))
                        travel += peak * (t - last)
                        last = t
                        a, b = brake.step(t)
                        self.assertAlmostEqual(a * w, b * v)
                        self.assertGreaterEqual(a * x + b * z, 0.)
                        self.assertLess(abs(a) + HALF_TRACK*abs(b), peak)
                        x, z = a, b
                        if (x, z) == (0., 0.):
                            break
                    self.assertEqual((x, z), (0., 0.))
                    self.assertLessEqual(last, EXPIRY + 1e-9)
                    self.assertLessEqual(travel, TRAVEL + 1e-9)
                    self.assertIsNone(brake.step(1.))

    def test_a_late_timer_accounts_for_actual_holding_time(self):
        brake = SimulatorBrake()
        self.assertIsNone(brake.step(0.))
        brake.reset(2., .8, .5)
        self.assertEqual(brake.step(2.50), (0., 0.))
        brake.reset(3., .05, 0.)
        self.assertEqual(brake.step(4.), (0., 0.))

    def test_fresh_replacement_and_stop(self):
        brake = SimulatorBrake()
        brake.reset(0., .4, -.2)
        self.assertGreater(brake.step(.4)[0], 0.)
        brake.reset(.44, -.3, 0.)
        self.assertIsNone(brake.step(.68))
        self.assertLess(brake.step(.82)[0], 0.)
        brake.reset(.83, 0., 0.)
        self.assertIsNone(brake.step(1.5))

    def test_jitter_uses_time_and_travel_left(self):
        brake = SimulatorBrake()
        for v, w in [(1., -.75), (.2, 0.), (0., .4)]:
            brake.reset(0., v, w)
            last = GRACE
            t, distance = GRACE, 0.
            for dt in [.064, .073, .041, .069, .035, .051, .074, .061, .075]:
                t += dt
                distance += (t - last) * (abs(v) + HALF_TRACK*abs(w))
                v, w = brake.step(t)
                last = t
                if not (v or w):
                    break
            self.assertEqual((v, w), (0., 0.))
            self.assertLessEqual(t, EXPIRY)
            self.assertLessEqual(distance, TRAVEL + 1e-9)

    def test_cancel_only_when_pending(self):
        brake = SimulatorBrake()
        self.assertFalse(brake.cancel())
        brake.reset(0., .4, 0.)
        self.assertTrue(brake.cancel())
        self.assertIsNone(brake.step(.45))
        self.assertFalse(brake.cancel())


@unittest.skipUnless(find_spec('rclpy'), 'requires ROS 2 messages')
class CallbackTest(unittest.TestCase):
    def test_silence_restart_and_invalid_path(self):
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Path
        from tinynav.platforms.simulator_control import SimulatorControlNode

        # Exercise the real callbacks and message types without creating
        # a ROS graph or publishing to a live velocity topic.
        class Probe(SimulatorControlNode):
            def __init__(self):
                with patch('rclpy.node.Node.__init__', return_value=None):
                    super().__init__()

            declare_parameter = Mock(return_value=SimpleNamespace(value=True))
            create_timer = Mock()
            create_publisher = Mock()
            create_subscription = Mock()

        with patch('tinynav.platforms.simulator_control.Clock') as clock:
            node = Probe()
            now = clock.return_value.now.return_value
            now.nanoseconds = 0
            node.create_timer.assert_called_once_with(PERIOD, node.brake_callback, clock=node.steady)
            first, second = PoseStamped(), PoseStamped()
            first.pose.orientation.w = second.pose.orientation.w = 1.
            second.pose.position.z = .5
            path = Path(poses=[first, second])
            send = node.cmd_pub.publish
            node.path_callback(path)
            self.assertAlmostEqual(send.call_args.args[0].linear.x, .5)
            now.nanoseconds = 400000000
            node.brake_callback()
            self.assertTrue(0 < send.call_args.args[0].linear.x < .5)
            node.path_callback(path)
            now.nanoseconds = 500000000
            node.brake_callback()
            self.assertEqual(send.call_count, 3)
            now.nanoseconds = 1300000000
            node.brake_callback()
            self.assertEqual(send.call_args.args[0].linear.x, 0.)
            node.brake_callback()
            self.assertEqual(send.call_count, 4)
            missing_rotation = PoseStamped()
            missing_rotation.pose.orientation.w = 0.
            missing_rotation.pose.position.z = .5
            missing_position = PoseStamped()
            missing_position.pose.orientation.w = 1.
            missing_position.pose.position.z = float('nan')
            for invalid in (Path(), Path(poses=[first, missing_rotation]), Path(poses=[first, missing_position])):
                node.path_callback(path)
                before = send.call_count
                node.path_callback(invalid)
                self.assertEqual(send.call_count, before + 1)
                self.assertEqual(send.call_args.args[0].linear.x, 0.)
                self.assertIsNone(node.brake.command)
