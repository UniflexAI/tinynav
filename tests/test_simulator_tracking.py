"""ROS-free fixtures for the optical-frame poses published by TinyNav."""

import math
from types import SimpleNamespace as Msg
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tinynav.core.robot_specs import GO2_CONFIG as ROBOT
from tinynav.platforms.simulator_tracking import SimulatorTracker, STOP


def header(t):
    sec, ns = divmod(round(t * 1e9), 10**9)
    return Msg(stamp=Msg(sec=sec, nanosec=ns), frame_id="world")


def pose(x, y, yaw, offset=None):
    # The camera looks down optical +Z, with +X to its right and +Y down.
    basis = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    rotation = Rotation.from_euler("z", yaw) * basis
    xyz = np.array([x, y, 0.0])
    if offset is not None:
        xyz += rotation.apply(offset)
    return Msg(position=Msg(x=xyz[0], y=xyz[1], z=xyz[2]),
               orientation=Msg(**dict(zip("xyzw", rotation.as_quat()))))


def path(t, state, v, w):
    # Match generate_trajectory_library_3d and publish_selected_path:
    # integrate first, retain every tenth pose, reuse the sensor header.
    stamp = header(t)
    x, y, yaw = state
    poses = []
    for i in range(11):
        yaw += w * 0.1
        x += v * 0.1 * math.cos(yaw)
        y += v * 0.1 * math.sin(yaw)
        if i % 10 == 0:
            poses.append(Msg(header=stamp, pose=pose(x, y, yaw)))
    return Msg(header=stamp, poses=poses)


def odom(t, state):
    return Msg(header=header(t), child_frame_id="camera",
               pose=Msg(pose=pose(*state, ROBOT.cam_offset_3d)))


def advance(state, v, w, dt):
    x, y, yaw = state
    if abs(w) < 1e-10:
        return x + v * dt * math.cos(yaw), y + v * dt * math.sin(yaw), yaw
    end = yaw + w * dt
    return (x + v / w * (math.sin(end) - math.sin(yaw)),
            y - v / w * (math.cos(end) - math.cos(yaw)), end)


class TestSimulatorTracking(unittest.TestCase):
    def setUp(self):
        self.tracker = SimulatorTracker(ROBOT)
        self.start = (2.0, -1.0, math.pi - 0.05)

    def start_motion(self):
        self.assertTrue(self.tracker.set_path(path(40, self.start, 0.5, 0.2), 0))
        self.assertTrue(self.tracker.set_odometry(odom(40, self.start), 0))
        np.testing.assert_allclose(self.tracker.command(0), (0.5, 0.2), atol=1e-8)

    def test_arc_reconstruction_and_camera_offset_across_yaw_wrap(self):
        for w in (-0.7, 0.0, 0.7):
            tracker = SimulatorTracker(ROBOT)
            tracker.set_path(path(123, self.start, 0.65, w), 10)
            tracker.set_odometry(odom(123.16, advance(self.start, 0.65, w, 0.16)), 10.1)
            np.testing.assert_allclose(tracker.command(10.1), (0.65, w), atol=1e-8)

    def test_delayed_replan_uses_the_latest_odometry_without_a_second_pid_step(self):
        # The 20 Hz timer sees odometry before the path from that same frame.
        self.start_motion()
        state = advance(self.start, 0.5, 0.2, 0.05)
        self.tracker.set_odometry(odom(40.05, state), 0.05)
        np.testing.assert_allclose(self.tracker.command(0.05), (0.5, 0.2), atol=0.001)
        integral = self.tracker.integral.copy()
        derivative = self.tracker.derivative.copy()

        self.assertTrue(self.tracker.set_path(path(40.05, state, 1 / 6, -0.4), 0.08))
        for now in (0.10, 0.15, 0.20):
            v, w = self.tracker.command(now)
            self.assertAlmostEqual(v, 1 / 6, delta=0.002)
            self.assertAlmostEqual(w, -0.4, delta=0.002)
            np.testing.assert_array_equal(self.tracker.integral, integral)
            np.testing.assert_array_equal(self.tracker.derivative, derivative)
        self.assertEqual(self.tracker.command(0.41), STOP)

    def test_repeated_timer_ticks_hold_both_outputs_during_saturation(self):
        self.tracker.set_path(path(40, (0, 0, 0), 0.5, 0), 0)
        self.tracker.set_odometry(odom(40, (0, 0, 0)), 0)
        self.tracker.command(0)
        self.tracker.set_odometry(odom(40.1, (0.02, 0.1, 0)), 0.1)
        saturated = self.tracker.command(0.1)
        self.assertEqual(saturated[1], -ROBOT.max_angular_vel)
        self.assertEqual(self.tracker.command(0.15), saturated)

    def test_stopped_pivot_and_reverse_do_not_inherit_forward_correction(self):
        self.start_motion()
        for i, (v, w) in enumerate([(0, 0), (0, -0.4), (-0.3, 0)], 1):
            tracker = self.tracker
            tracker.set_path(path(40 + i, self.start, v, w), i)
            tracker.set_odometry(odom(40 + i, (1, -1.2, 0)), i)
            np.testing.assert_allclose(tracker.command(i), (v, w), atol=1e-8)

    def test_no_windup_or_repeat_integration_on_same_sample(self):
        self.start_motion()
        for k in range(1, 24):
            t = k * 0.05
            self.tracker.set_path(path(40 + t, self.start, 0.6, 0), t)
            self.tracker.set_odometry(odom(40 + t, (4, 3, self.start[2])), t)
            v, w = self.tracker.command(t)
            self.assertTrue(0 <= v <= ROBOT.max_linear_vel and abs(w) <= ROBOT.max_angular_vel)
            self.assertEqual((v, w), self.tracker.command(t + 0.01))
        np.testing.assert_allclose(self.tracker.integral, 0)

    def test_lost_input_expiry_and_timestamp_skew_stop(self):
        self.start_motion()
        self.tracker.set_odometry(odom(40.2, self.start), 0.2)
        self.assertEqual(self.tracker.command(0.36), STOP)
        self.tracker.set_path(path(41, self.start, 0.4, 0), 0.4)
        self.assertEqual(self.tracker.command(0.41), STOP)
        self.tracker.set_odometry(odom(41.6, self.start), 0.42)
        self.assertEqual(self.tracker.command(0.43), STOP)
        self.tracker.set_path(path(41.6, self.start, 0.4, 0), 0.44)
        self.assertGreater(self.tracker.command(0.44)[0], 0)
        self.tracker.set_path(path(41.7, self.start, 0.4, 0), 0.75)
        self.assertEqual(self.tracker.command(0.78), STOP)

    def test_replayed_invalid_or_mismatched_messages_stop(self):
        self.start_motion()
        stale = path(40, self.start, 0.5, 0)
        self.assertFalse(self.tracker.set_path(stale, 0.1))
        self.assertEqual(self.tracker.command(0.1), STOP)
        invalid = path(41, self.start, 0.5, 0)
        invalid.poses[1].pose.position.x = math.nan
        self.assertFalse(self.tracker.set_path(invalid, 0.2))
        invalid.poses.pop()
        self.assertFalse(self.tracker.set_path(invalid, 0.2))
        feedback = odom(41, self.start)
        feedback.header.frame_id = "map"
        self.assertFalse(self.tracker.set_odometry(feedback, 0.2))
        feedback.header.frame_id = "world"
        feedback.pose.pose.orientation = Msg(x=0, y=0, z=0, w=0)
        self.assertFalse(self.tracker.set_odometry(feedback, 0.2))
        self.assertEqual(self.tracker.command(0.2), STOP)

    def test_invalid_speed_and_wrong_plan_frame(self):
        self.start_motion()
        self.assertFalse(self.tracker.set_path(path(41, self.start, 2.0, 0.1), 0.2))
        wrong_frame = path(41, self.start, 0.5, 0.1)
        wrong_frame.poses[0].header = Msg(frame_id="camera")
        self.assertFalse(self.tracker.set_path(wrong_frame, 0.2))
        self.assertEqual(self.tracker.command(0.2), STOP)

    def test_tracking_under_slip_and_a_lateral_disturbance(self):
        # Differential-drive replay. Refresh the path at irregular intervals
        # and re-anchor each new plan to the actual displaced base.
        def rms(w, feedback):
            tracker = SimulatorTracker(ROBOT)
            v = 2 / 3
            state = self.start
            errors = []
            next_path = index = 0
            for step in range(120):
                t = 0.05 * step
                if step == 40:
                    x, y, yaw = state
                    state = x - 0.12 * math.sin(yaw), y + 0.12 * math.cos(yaw), yaw - 0.08
                if step == next_path:
                    msg = path(t, state, v, w)
                    tracker.set_path(msg, t)
                    next_path += (2, 5, 3, 4)[index % 4]
                    index += 1
                    # The original simulator uses forward displacement over
                    # one second, projected along the first published pose.
                    a, b = [item.pose.position for item in msg.poses]
                    first_yaw = state[2] + 0.1 * w
                    speed = (b.x - a.x) * math.cos(first_yaw) + (b.y - a.y) * math.sin(first_yaw)
                tracker.set_odometry(odom(t, state), t)
                command = tracker.command(t) if feedback else (speed, w)
                expected = advance(self.start, v, w, t)
                errors.append(math.dist(state[:2], expected[:2]))
                state = advance(state, 0.83 * command[0], 0.8 * command[1], 0.05)
            return np.sqrt(np.mean(np.square(errors)))

        for w in (-9 / 14, 0.0, 9 / 28, 9 / 14):
            with self.subTest(yaw_rate=w):
                self.assertLess(rms(w, True), rms(w, False))


if __name__ == "__main__":
    unittest.main()
