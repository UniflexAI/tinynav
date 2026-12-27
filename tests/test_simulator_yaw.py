import contextlib
import io
import unittest
from types import SimpleNamespace

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from scipy.spatial.transform import Rotation as R

from tinynav.platforms.simulator_control import SimulatorControlNode, _YawPID


def path(stamp, heading, rate, frame="world", speed=0.0):
    msg = Path()
    msg.header.frame_id = frame
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(round(stamp * 1e9), 10**9)
    # TinyNav advances before storing the sample and publishes indices 0, 10, ...
    xy = np.zeros(2)
    for i in range(11):
        heading += 0.1 * rate
        c, s = np.cos(heading), np.sin(heading)
        xy += 0.1 * speed * np.array([c, s])
        if i in (0, 10):
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x, pose.pose.position.y = map(float, xy)
            q = pose.pose.orientation
            q.x, q.y, q.z, q.w = map(float, R.from_matrix([[s, 0, c], [-c, 0, s], [0, -1, 0]]).as_quat())
            msg.poses.append(pose)
    return msg


def controller(enabled):
    # Run the actual path callback with ROS messages, without publishing to /cmd_vel.
    commands = []
    node = SimpleNamespace(
        cmd_pub=SimpleNamespace(publish=commands.append),
        T_robot_to_camera=np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]),
        planner_dt=0.1, path_pose_stride=10, lookahead_steps=1,
        max_forward_speed=1.0, max_angular_speed=0.75,
        yaw_pid=_YawPID(0.75) if enabled else None,
    )

    def send(msg):
        with contextlib.redirect_stdout(io.StringIO()):
            SimulatorControlNode.path_callback(node, msg)
        return commands.pop()

    return send


class SimulatorYawTest(unittest.TestCase):
    def test_turns_under_and_over_responding(self):
        for gain in (0.8, 1.2):
            for rate in (-3 / 7, 3 / 7):
                with self.subTest(gain=gain, rate=rate):
                    result = []
                    for enabled in (False, True):
                        send = controller(enabled)
                        theta = start = np.copysign(3.1, rate)
                        elapsed = 0.0
                        errors = []
                        for dt in [0.08, 0.12, 0.1] * 12:
                            cmd = send(path(1 + elapsed, theta, rate, speed=0.5))
                            self.assertGreater(cmd.angular.z * rate, 0)
                            self.assertLessEqual(abs(cmd.angular.z), 0.75)
                            theta += cmd.angular.z * gain * dt
                            elapsed += dt
                            errors.append(theta - start - rate * elapsed)
                        result.append(np.linalg.norm(errors))
                    self.assertLess(result[1], 0.5 * result[0])

    def test_reference_changes_and_perfect_tracking_need_no_correction(self):
        original, pid = controller(False), controller(True)
        theta = -3.12
        for i, rate in enumerate((-0.4, -0.4, -0.2, -0.2, 0.5, 0.5, 0.0)):
            msg = path(1 + 0.1 * i, theta, rate, speed=0.3)
            ref, cmd = original(msg), pid(msg)
            self.assertEqual(ref.linear.x, cmd.linear.x)
            self.assertAlmostEqual(ref.angular.z, cmd.angular.z)
            theta += 0.1 * rate

    def test_jitter_alone_does_not_start_an_adjustment(self):
        send = controller(True)
        for i, error in enumerate([0.002, -0.003, 0.0, 0.003] * 5):
            cmd = send(path(1 + 0.1 * i, i * 0.04 + error, 0.4))
            self.assertAlmostEqual(cmd.angular.z, 0.4)
        self.assertGreater(send(path(3.0, 0.77, 0.4)).angular.z, 0.4)

    def test_discontinuities_clear_feedback(self):
        for stamp, frame, angle, rate in [
            (1.1, "world", 0.0, 0.4), (1.0, "world", 0.0, 0.4),
            (1.7, "world", 0.0, 0.4), (1.2, "other", 0.0, 0.4),
            (1.2, "world", 1.0, 0.4), (1.2, "world", 0.0, -0.4),
            (1.2, "world", 0.0, 0.0), (1.2, "", 0.0, 0.4),
        ]:
            with self.subTest(stamp=stamp, frame=frame, angle=angle, rate=rate):
                send = controller(True)
                send(path(1.0, 0.0, 0.4))
                self.assertGreater(send(path(1.1, 0.0, 0.4)).angular.z, 0.4)
                self.assertAlmostEqual(send(path(stamp, angle, rate, frame)).angular.z, rate)

    def test_trim_and_actuator_limits_release_on_a_stop(self):
        for sign in (-1, 1):
            for rate, limit in ((0.1, 0.135), (0.5, 0.65), (0.7, 0.75)):
                with self.subTest(rate=rate, sign=sign):
                    send = controller(True)
                    for i in range(20):
                        cmd = send(path(1 + 0.1 * i, 0.0, sign * rate))
                        self.assertLessEqual(abs(cmd.angular.z), limit + 1e-10)
                    self.assertAlmostEqual(cmd.angular.z, sign * limit)
                    self.assertAlmostEqual(send(path(3.0, 0.0, 0.0)).angular.z, 0.0)
                    self.assertAlmostEqual(send(path(3.1, 0.0, sign * rate)).angular.z, sign * rate)
