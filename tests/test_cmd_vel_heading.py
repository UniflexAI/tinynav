"""Upstream's heading control: a lookahead bearing, P-only, and no state.

This fork had replaced it with a PI on the drift between the robot's heading and the
heading of the path pose NEAREST the robot. That reference has no leverage -- the planner
replans from the current pose every cycle, so the nearest pose sits on top of the robot
with the robot's heading -- while the subtraction was large enough to flatten real turns:
measured on go2w, on near-straight stretches the plan asked a median +0.107 rad/s and
what reached /cmd_vel was a median of exactly 0.000.

Upstream instead takes the bearing to a pose `lookahead_steps` ahead, expressed in the
robot frame, and uses it only to REPLACE the command when it is large. These tests pin
the two properties that distinguish that from what was here: the reference moves the
output (leverage), and nothing accumulates between cycles (no integrator). The one
thing learned is the chassis's own yaw against odometry, never the path (YawBiasTest);
the one integrator is a forward turn's rate against odometry, never the path (TurnRateTest).

Frame: with identity pose orientations, cmd_vel_control's T_robot_to_camera makes world
+z the robot's forward axis and world -x its left, so heading_err = atan2(-dx, dz).

Needs rclpy, so this runs in the device container.
"""
from __future__ import annotations

import math
import os
import tempfile
import time
import unittest
from dataclasses import replace

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from scipy.spatial.transform import Rotation as R

from tinynav.core import robot_specs
from tinynav.platforms import cmd_vel_control
from tinynav.platforms.cmd_vel_control import CmdVelControlNode

_DT = 1.0 / 12.0


def _pose(x, y, z, yaw=0.0):
    """`yaw` is the robot's, left positive: a turn about world -y in this frame."""
    p = PoseStamped()
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    p.pose.position.z = float(z)
    p.pose.orientation.y = -math.sin(yaw / 2.0)
    p.pose.orientation.w = math.cos(yaw / 2.0)
    return p


def _path(*pts):
    m = Path()
    m.poses = [_pose(*p) for p in pts]
    return m


class _NodeCase(unittest.TestCase):
    """A live CmdVelControlNode with its publisher captured and nav running."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self._calib = tempfile.TemporaryDirectory()
        cmd_vel_control.YAW_BIAS_PATH = os.path.join(self._calib.name, 'calib', 'yaw_bias.json')
        self.node = CmdVelControlNode()
        # The classic gait's floors, whatever CHASSIS_GAIT the host has.
        self.node.min_effective_spin_speed = self.node.min_effective_angular_speed
        self.sent: list[Twist] = []
        self.node.cmd_pub.publish = self.sent.append
        self.node._nav_active = True
        self.node._paused = False
        odom = Odometry()
        odom.pose.pose.orientation.w = 1.0
        self.node.pose = odom

    def tearDown(self):
        self.node.destroy_node()
        self._calib.cleanup()

    def _tick(self, ticks=1, before=None):
        """Tick the timer `ticks` times, never stale. Returns the published Twists."""
        n = self.node
        self.sent.clear()
        for _ in range(ticks):
            if before is not None:
                before(n)
            now = time.monotonic()
            n.last_path_update_time = now
            n.last_cmd_pub_time = now - _DT
            n.cmd_timer_callback()
        return list(self.sent)

    def _asking(self, vx, wz):
        """The path of a planner asking for `vx` m/s and `wz` rad/s (left positive)."""
        t = self.node.planner_dt * self.node.path_pose_stride
        return _path((0, 0, 0), (0, 0, vx * t, wz * t))

    def _drive(self, path, ticks=1):
        """Feed one path, then tick. Returns the published Twists."""
        self.node.path_callback(path)
        return self._tick(ticks)


class HeadingControlTest(_NodeCase):
    def test_a_lateral_lookahead_moves_the_output(self):
        """The property the old nearest-pose reference did not have: an offset ahead of
        the robot produces a turn. Straight ahead produces none."""
        straight = self._drive(_path((0, 0, 0), (0, 0, 1.0)))[-1]
        offset = self._drive(_path((0, 0, 0), (-0.5, 0, 1.0)))[-1]
        self.assertAlmostEqual(straight.angular.z, 0.0, places=6)
        self.assertGreater(abs(offset.angular.z), abs(straight.angular.z))

    def test_the_turn_follows_the_side_the_lookahead_is_on(self):
        left = self._drive(_path((0, 0, 0), (-0.5, 0, 1.0)))[-1].angular.z
        right = self._drive(_path((0, 0, 0), (+0.5, 0, 1.0)))[-1].angular.z
        self.assertNotAlmostEqual(left, 0.0, places=3)
        self.assertAlmostEqual(left, -right, places=6)

    def test_a_bigger_bearing_asks_for_a_bigger_turn(self):
        # Monotone up to the clip -- the P in P-only.
        small = abs(self._drive(_path((0, 0, 0), (-0.25, 0, 1.0)))[-1].angular.z)
        large = abs(self._drive(_path((0, 0, 0), (-0.6, 0, 1.0)))[-1].angular.z)
        self.assertGreaterEqual(large, small)

    def test_a_bearing_past_the_force_turn_threshold_stops_the_robot(self):
        # dz small, dx large -> bearing near 90deg, past force_turn_heading_threshold.
        out = self._drive(_path((0, 0, 0), (-1.0, 0, 0.05)))[-1]
        self.assertEqual(out.linear.x, 0.0)
        self.assertGreater(abs(out.angular.z), 0.0)

    def test_nothing_accumulates_between_cycles(self):
        """The anti-integrator property against the path. A PI here would drift the output
        while the input is held fixed; that is exactly how the removed one parked a
        standing offset and how it banked relocalization steps into the yaw command. The
        chassis turns as told, so the turn-rate loop (TurnRateTest) has nothing to add."""
        path = _path((0, 0, 0), (-0.3, 0, 1.0))
        self.node.path_callback(path)
        out = [t.angular.z for t in self._tick(200, before=_Chassis(self, right=1.0))]
        self.assertEqual(len(set(round(v, 9) for v in out)), 1)

    def test_no_integral_state_survives_on_the_node(self):
        # Guards the reintroduction of the removed PI by name, so a future edit that adds
        # one back trips here rather than on a rig.
        for attr in ('_yaw_bias_per_m', '_drift_lp', 'yaw_kp', 'yaw_bias_ki'):
            self.assertFalse(hasattr(self.node, attr), f'{attr} is back')


def _face(case, heading):
    """Odometry z-up: the robot at `heading`, its camera's +z forward."""
    cam = R.from_euler('z', heading).as_matrix() @ case.node.T_robot_to_camera[:3, :3].T
    o = case.node.pose.pose.pose.orientation
    o.x, o.y, o.z, o.w = R.from_matrix(cam).as_quat()


class _Chassis:
    """A tick's `before`: turns by the last command sent, right turns at `right` of it."""

    def __init__(self, case, right):
        self.case, self.right, self.h = case, right, 0.0

    def __call__(self, n):
        wz = n.prev_cmd.angular.z
        self.h += (wz * self.right if wz < 0 else wz) * _DT
        _face(self.case, self.h)


class TurnRateTest(_NodeCase):
    """A forward turn the chassis executes short is raised until odometry turns at it.
    The path asks for `wz` rad/s (left positive)."""

    def _turn(self, wz, right, ticks=60):
        self.node.path_callback(self._asking(1.0, wz))
        return self._tick(ticks, before=_Chassis(self, right))[-1]

    # 0.3: above every model's turn floor, so `_snap` leaves it as asked.
    def test_a_short_right_turn_is_raised_until_it_turns_as_asked(self):
        out = self._turn(-0.3, right=0.75)
        self.assertGreater(out.linear.x, 0.0)
        self.assertAlmostEqual(out.angular.z * 0.75, -0.3, delta=0.005)

    def test_a_chassis_that_turns_as_told_gets_the_planner_s_turn(self):
        self.assertAlmostEqual(self._turn(-0.3, right=1.0).angular.z, -0.3, places=3)

    def test_the_correction_is_capped_and_ends_with_the_turn(self):
        cap = self.node.turn_rate_max_correction
        self.assertAlmostEqual(self._turn(-0.3, right=0.0).angular.z, -0.3 - cap, places=3)
        # The other side starts from no correction.
        self.assertAlmostEqual(self._turn(+0.3, right=0.0, ticks=1).angular.z, 0.3, places=3)


class YawBiasTest(_NodeCase):
    """The chassis's own yaw while told straight is learned from odometry and taken off
    the command. Odometry here is z-up: the robot at `heading`, its camera's +z forward."""

    STRAIGHT = _path((0, 0, 0), (0, 0, 1.0))

    def _face(self, heading):
        cam = R.from_euler('z', heading).as_matrix() @ self.node.T_robot_to_camera[:3, :3].T
        q = R.from_matrix(cam).as_quat()
        o = self.node.pose.pose.pose.orientation
        o.x, o.y, o.z, o.w = q

    def _walk(self, ticks, yaw_per_m, say=False, path=STRAIGHT):
        """Along `path` on a chassis that yaws `yaw_per_m` (rad/m) more than it is told;
        `say` makes every tick due to say (and save) the bias."""
        self.node.path_callback(path)
        state = {'h': 0.0}

        def chassis(n):
            if say:
                n._bias_said = -1e9
            sent = n.prev_cmd
            state['h'] += (yaw_per_m * sent.linear.x + sent.angular.z) * _DT
            self._face(state['h'])
        return self._tick(ticks, before=chassis)

    def test_a_chassis_that_yaws_left_is_told_right_until_it_walks_straight(self):
        bias = np.radians(3.0)
        out = self._walk(400, bias)[-1]           # 400 ticks at ~0.9 m/s: some 30 m
        self.assertAlmostEqual(out.angular.z, -bias * out.linear.x, places=3)

    def test_it_is_learned_from_a_path_that_always_turns_a_little(self):
        n = self.node
        n.min_effective_angular_speed = 0.0       # a body that follows any turn
        self._walk(400, np.radians(3.0), path=self._asking(1.0, 0.5 * n.angular_engage_threshold))
        self.assertAlmostEqual(np.degrees(n._yaw_bias), 3.0, places=1)

    def test_the_next_goal_starts_from_the_bias_learned(self):
        self._walk(400, np.radians(3.0), say=True)
        learned = self.node._yaw_bias
        self.assertGreater(learned, 0.0)
        self.assertAlmostEqual(CmdVelControlNode()._yaw_bias, learned, places=9)

    def test_a_heading_jump_is_not_learned(self):
        self._walk(5, 0.0)
        self._face(1.0)                           # an odometry restart
        self._tick(1)
        self.assertEqual(self.node._yaw_bias, 0.0)


class TurnInPlaceTest(_NodeCase):
    """A rollout that only rotates has no bearing: its position difference is float
    noise, and noise a hair behind the robot reads as heading_err = +/-pi. The force
    turn must not steer by it -- the planner's own yaw is the command."""

    #: Behind the robot by float noise: atan2 of this is +/-pi.
    NOISE = -1e-9

    def test_a_turn_in_place_turns_the_way_the_planner_asked(self):
        for yaw in (+0.4, -0.4):
            out = self._drive(self._asking(self.NOISE, yaw))[-1]
            self.assertEqual(out.linear.x, 0.0)
            self.assertAlmostEqual(out.angular.z, yaw, places=3, msg=f'asked {yaw:+}')

    def test_a_standstill_is_not_a_spin(self):
        # Same pose twice: the planner asked for nothing at all.
        out = self._drive(_path((0, 0, 0), (0, 0, self.NOISE)))[-1]
        self.assertEqual(out.linear.x, 0.0)
        self.assertEqual(out.angular.z, 0.0)

    def test_a_slow_turn_in_place_is_raised_to_what_the_chassis_executes(self):
        # A go2 in the free gait does not step below 0.45; the planner's smallest turn is 0.107.
        n = self.node
        n.min_effective_angular_speed, n.min_effective_spin_speed = 0.2, 0.45
        for yaw in (+0.107, -0.107):
            out = self._drive(self._asking(self.NOISE, yaw))[-1]
            self.assertAlmostEqual(out.angular.z, math.copysign(0.45, yaw), places=6)
        # The pair: a request below the engage threshold is still a stop.
        out = self._drive(self._asking(self.NOISE, 0.03))[-1]
        self.assertEqual(out.angular.z, 0.0)

    def test_a_real_sideways_segment_still_forces_the_turn(self):
        # The pair to the two above: past reverse_min_vx the bearing is real.
        out = self._drive(_path((0, 0, 0), (-1.0, 0, 0.05)))[-1]
        self.assertEqual(out.linear.x, 0.0)
        self.assertGreater(out.angular.z, 0.3)


class DeadbandTest(_NodeCase):
    """Inside the deadband the output is either a ramp engaging or a stop decaying, and
    the planner's own REQUEST says which -- judged against the engage threshold, not
    against the minimum the chassis can execute. Using the minimum for both made every
    request inside the band read as a stop.
    """

    def setUp(self):
        super().setUp()
        # Straight ahead, so heading control asks for no turn of its own.
        self.node.path_callback(_path((0, 0, 0), (0, 0, 2.0)))

    def _request(self, vx, ticks=40):
        """Ask for `vx` and let the ramp settle. Returns the last published linear.x."""
        def set_cmd(n):
            n.latest_cmd.linear.x = float(vx)
        return self._tick(ticks, before=set_cmd)[-1].linear.x

    def test_a_request_the_chassis_cannot_execute_still_drives(self):
        """Between the engage threshold and the minimum: the planner means to move, so
        the robot moves at the slowest speed it can. This is the case that was zeroed."""
        n = self.node
        self.assertLess(n.linear_engage_threshold, n.min_effective_linear_speed,
                        'the premise is gone: there is no band between the two')
        mid = (n.linear_engage_threshold + n.min_effective_linear_speed) / 2.0
        self.assertAlmostEqual(self._request(mid), n.min_effective_linear_speed,
                               places=6)

    def test_a_request_below_the_engage_threshold_stops(self):
        """The other half, and why this is not just deleting the deadband: the tail of
        a stop must not become a permanent creep."""
        n = self.node
        self.assertEqual(self._request(n.linear_engage_threshold / 2.0), 0.0)

    def test_a_request_above_the_minimum_is_untouched(self):
        n = self.node
        want = n.min_effective_linear_speed * 2.0
        self.assertAlmostEqual(self._request(want), want, places=6)

    def test_raising_the_minimum_does_not_create_a_dead_band(self):
        """Raising the minimum must widen the snap, not the silence: what stops is still
        only what the planner asked to be below the engage threshold."""
        n = self.node
        n.min_effective_linear_speed = 0.2
        self.assertAlmostEqual(self._request(0.15), 0.2, places=6)
        self.assertAlmostEqual(self._request(0.05), 0.2, places=6)
        self.assertEqual(self._request(0.02), 0.0)

    def test_both_axes_go_through_the_same_rule(self):
        """The two halves are one mechanism with different thresholds. Re-inlining either
        one (or giving the turn axis back the minimum-as-discriminator) trips here."""
        snap = self.node._snap
        for min_exec, engage in ((0.2, 0.04), (0.3, 0.3)):
            # Above the minimum: untouched, either sign.
            self.assertEqual(snap(0.5, 0.5, min_exec, engage), 0.5)
            self.assertEqual(snap(-0.5, -0.5, min_exec, engage), -0.5)
            # Inside the band, request still engaging: snap out to the minimum, signed.
            self.assertAlmostEqual(snap(0.01, engage, min_exec, engage), min_exec)
            self.assertAlmostEqual(snap(-0.01, -engage, min_exec, engage), -min_exec)
            # Inside the band, request below the engage threshold: this is a stop.
            self.assertEqual(snap(0.01, engage * 0.9, min_exec, engage), 0.0)



class BrakeTest(_NodeCase):
    """Someone steps in front of the robot: what the planner asks for then is not ramped to."""

    def _after_a_stop(self, brake):
        self.node.max_linear_brake = brake
        self._drive(self._asking(1.0, 0.0), ticks=30)
        return self._drive(self._asking(0.0, 0.0))[0].linear.x

    def test_a_quadruped_is_told_to_stop_at_once(self):
        self.assertEqual(self._after_a_stop(robot_specs.B2_CONFIG.max_linear_brake), 0.0)

    def test_a_humanoid_is_let_down_as_it_is_brought_up(self):
        self.assertAlmostEqual(self._after_a_stop(robot_specs.G1_CONFIG.max_linear_brake),
                               1.0 - robot_specs.G1_CONFIG.max_linear_acc * _DT, places=2)


class ReverseSpeedTest(_NodeCase):
    def _reverse(self, metres_per_pose):
        n = self.node
        poses = [(0, 0, -metres_per_pose * k) for k in range(n.lookahead_steps + 2)]
        return self._drive(_path(*poses), ticks=60)[-1].linear.x

    def test_a_reverse_is_driven_at_its_planned_speed_capped_at_the_fixed_one(self):
        n = self.node
        per_pose = n.planner_dt * n.path_pose_stride
        slow = self._reverse(0.5 * n.max_reverse_speed * per_pose)
        fast = self._reverse(3.0 * n.max_reverse_speed * per_pose)
        self.assertAlmostEqual(fast, -n.max_reverse_speed, places=3)
        self.assertLess(slow, 0.0)
        self.assertGreater(slow, fast + 0.05)

    def test_a_reverse_below_the_chassis_floor_is_raised_to_it(self):
        n = self.node
        per_pose = n.planner_dt * n.path_pose_stride
        n.robot = replace(n.robot, min_reverse_vel=0.2)
        self.assertAlmostEqual(self._reverse(0.15 * per_pose), -0.2, places=3)
        self.assertAlmostEqual(self._reverse(0.3 * per_pose), -0.3, places=3)


if __name__ == '__main__':
    unittest.main()
