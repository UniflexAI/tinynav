"""Offline checks for the closed-loop PID tracker and its cmd_vel node wiring.

Run from the repository root, no ROS installation required:

    python -m unittest tests.test_pid_tracker -v
"""
import logging
import math
import sys
import types
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from tinynav.platforms.pid_tracker import PathReference, PidTracker, TrackerConfig, wrap_angle

PLANNER_DT = 0.1
STRIDE = 10
POSE_DT = PLANNER_DT * STRIDE
CTRL_DT = 1.0 / 12.0
MAX_V = 1.0
MAX_W = 0.75
MIN_V = 0.1
MIN_W = 0.1


def plan(start, v, w, steps=31):
    """Same integration and publication stride as planning_node."""
    x, y, th = start
    out = []
    for _ in range(steps):
        th = wrap_angle(th + w * PLANNER_DT)
        x += v * PLANNER_DT * math.cos(th)
        y += v * PLANNER_DT * math.sin(th)
        out.append((x, y, th))
    return [out[i] for i in range(0, steps, STRIDE)]


def reverse_plan(start, speed=0.3, poses=4):
    x, y, th = start
    return [(x - speed * POSE_DT * (i + 1) * math.cos(th), y - speed * POSE_DT * (i + 1) * math.sin(th), th)
            for i in range(poses)]


def make_tracker(cfg=None):
    return PidTracker(cfg or TrackerConfig(), min_speed=MIN_V, max_speed=MAX_V,
                      max_turn_rate=MAX_W, min_turn_rate=MIN_W)


def run_single_plan(controller='tracker', v=0.5, w=0.3, gain=0.85, speed_gain=0.9,
                    offset=(0.0, 0.25, 0.12), horizon=2.8, cfg=None):
    """Planar unicycle: one plan, robot starts offset and with actuator gain bias."""
    path = plan((0.0, 0.0, 0.0), v, w)
    ref = PathReference(path, POSE_DT, MAX_W)
    pose = list(offset)
    tracker = make_tracker(cfg)
    p1, p2 = path[0], path[1]
    lat_vx = float(np.clip(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / POSE_DT, 0.0, MAX_V))
    lat_wz = float(np.clip(wrap_angle(p2[2] - p1[2]) / POSE_DT, -MAX_W, MAX_W))
    prev_v = 0.0
    lats, t = [], 0.0
    while t <= horizon + 1e-9:
        if controller == 'tracker':
            out = tracker.step(pose, speed_gain * prev_v, t, ref)
            tv, tw = out.vx, out.wz
        else:
            tv, tw = lat_vx, lat_wz
        if t > 0:
            max_dv = 0.6 * CTRL_DT
            ov = float(np.clip(tv - prev_v, -max_dv, max_dv) + prev_v)
            ow = float(np.clip(tw, -MAX_W, MAX_W))
            if 0 < ov < MIN_V:
                ov = MIN_V if tv >= MIN_V else 0.0
            elif abs(ov) < MIN_V:
                ov = 0.0
            if 0 < abs(ow) < MIN_W:
                ow = float(np.sign(ow) * MIN_W) if abs(tw) >= MIN_W else 0.0
        else:
            ov, ow = tv, tw
        prev_v = ov
        for _ in range(10):
            h = CTRL_DT / 10
            pose[2] = wrap_angle(pose[2] + gain * ow * h)
            pose[0] += speed_gain * ov * h * math.cos(pose[2])
            pose[1] += speed_gain * ov * h * math.sin(pose[2])
        lats.append(ref.project(pose[0], pose[1]).lateral)
        t += CTRL_DT
    lats = np.asarray(lats)
    return float(np.sqrt((lats ** 2).mean())), float(abs(lats[-1]))


class PathReferenceTests(unittest.TestCase):
    def test_reconstruction_recovers_planning_state(self):
        path = plan((1.0, 2.0, 0.3), 0.5, 0.3)
        ref = PathReference(path, POSE_DT, MAX_W)
        x0, y0, yaw0, omega0, speed0 = ref.interpolate(0.0)
        self.assertAlmostEqual(x0, 1.0, places=5)
        self.assertAlmostEqual(y0, 2.0, places=5)
        self.assertAlmostEqual(yaw0, 0.3, places=5)
        self.assertAlmostEqual(omega0, 0.3, places=9)
        self.assertAlmostEqual(speed0, 0.5, places=3)
        # Published nodes are reproduced at multiples of the pose spacing.
        self.assertEqual(ref.substeps, 10)
        for k, (px, py, pyaw) in enumerate(path):
            self.assertEqual(ref.node_index[k], 1 + k * ref.substeps)
            xk, yk, yawk, _, _ = ref.interpolate(ref.s[ref.node_index[k]])
            self.assertAlmostEqual(xk, px, places=5)
            self.assertAlmostEqual(yk, py, places=5)
            self.assertAlmostEqual(wrap_angle(yawk - pyaw), 0.0, places=5)

    def test_projection_signs_and_arc_length(self):
        path = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)]
        ref = PathReference(path, POSE_DT, MAX_W)
        left = ref.project(1.2, 0.3)
        self.assertAlmostEqual(left.lateral, 0.3, places=6)
        self.assertGreater(left.s, 1.0)
        right = ref.project(1.2, -0.2)
        self.assertAlmostEqual(right.lateral, -0.2, places=6)
        behind = ref.project(-0.5, 0.0)
        self.assertAlmostEqual(behind.s, 0.0, places=6)

    def test_reverse_and_rotation_only_flags(self):
        rev = PathReference(reverse_plan((0.0, 0.0, 0.0)), POSE_DT, MAX_W)
        self.assertTrue(rev.reverse)
        self.assertFalse(rev.is_rotation_only)
        rot = PathReference([(0.0, 0.0, 0.1), (0.0, 0.0, 0.4), (0.0, 0.0, 0.7)], POSE_DT, MAX_W)
        self.assertTrue(rot.is_rotation_only)
        self.assertFalse(rot.reverse)

    def test_invalid_poses_rejected(self):
        with self.assertRaises(ValueError):
            PathReference([(0.0, 0.0, 0.0)], POSE_DT, MAX_W)
        with self.assertRaises(ValueError):
            PathReference([(0.0, 0.0, 0.0), (float("nan"), 1.0, 0.0)], POSE_DT, MAX_W)


class PidTrackerTests(unittest.TestCase):
    def setUp(self):
        # Planning state (0, 0, 0); published nodes every second at 0.5 m/s.
        self.ref = PathReference([(0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.0, 0.0, 0.0)], POSE_DT, MAX_W)

    def test_wrap_angle(self):
        self.assertAlmostEqual(wrap_angle(math.pi), -math.pi)
        self.assertAlmostEqual(wrap_angle(3 * math.pi), -math.pi)
        self.assertAlmostEqual(wrap_angle(-3.0), -3.0)

    def test_lateral_error_turns_towards_path(self):
        left = make_tracker().step((0.0, 0.25, 0.0), 0.0, 0.1, self.ref)
        self.assertLess(left.wz, -0.05)  # robot left of path -> turn right
        right = make_tracker().step((0.0, -0.25, 0.0), 0.0, 0.1, self.ref)
        self.assertGreater(right.wz, 0.05)
        self.assertLessEqual(abs(left.wz), MAX_W)

    def test_heading_error_turns_towards_path(self):
        pose_ref = make_tracker().step((0.5, 0.0, 0.25), 0.0, 0.1, self.ref)
        self.assertLess(pose_ref.wz, -0.05)  # pointing left of a +x path -> turn right
        pose_ref = make_tracker().step((0.5, 0.0, -0.25), 0.0, 0.1, self.ref)
        self.assertGreater(pose_ref.wz, 0.05)

    def test_large_bearing_rotates_in_place(self):
        out = make_tracker().step((0.5, 0.0, 2.6), 0.0, 0.1, self.ref)
        self.assertTrue(out.rotating)
        self.assertEqual(out.vx, 0.0)
        self.assertLessEqual(abs(out.wz), MAX_W)
        self.assertGreater(abs(out.wz), 0.3)

    def test_speed_pid_tracks_measured_speed(self):
        on_path = (0.75, 0.0, 0.0)
        slow = make_tracker().step(on_path, 0.25, 0.1, self.ref)
        self.assertGreater(slow.vx, 0.5)
        self.assertLessEqual(slow.vx, MAX_V)
        exact = make_tracker().step(on_path, 0.5, 0.1, self.ref)
        self.assertAlmostEqual(exact.vx, 0.5, places=6)
        fast = make_tracker().step(on_path, 0.9, 0.1, self.ref)
        self.assertLess(fast.vx, 0.5)
        self.assertGreaterEqual(fast.vx, 0.0)

    def test_speed_integral_clamps_and_missing_measurement(self):
        tracker = make_tracker()
        for k in range(1, 80):
            out = tracker.step((0.75, 0.0, 0.0), 0.0, k * CTRL_DT, self.ref)
            self.assertLessEqual(out.vx, MAX_V)
            self.assertGreaterEqual(out.vx, 0.0)
        self.assertLessEqual(abs(tracker._i_speed), TrackerConfig().speed_integral_limit + 1e-9)
        no_meas = make_tracker().step((0.75, 0.0, 0.0), None, 0.1, self.ref)
        self.assertAlmostEqual(no_meas.vx, 0.5, places=6)

    def test_min_speed_semantics(self):
        # Reference slower than the executable minimum and measured at that
        # speed: the output snaps to zero instead of creeping below min speed.
        slow_ref = PathReference([(0.05, 0.0, 0.0), (0.10, 0.0, 0.0), (0.15, 0.0, 0.0)], POSE_DT, MAX_W)
        out = make_tracker().step((0.05, 0.0, 0.0), 0.05, 0.1, slow_ref)
        self.assertEqual(out.vx, 0.0)
        # Forward reference: a sub-minimum request engages at the minimum.
        tiny = make_tracker().step((0.75, 0.0, 0.0), 0.95, 0.1, self.ref)
        self.assertAlmostEqual(tiny.vx, 0.5 - 0.55 * 0.45, places=6)

    def test_reverse_returns_fixed_reverse(self):
        rev = PathReference(reverse_plan((1.0, 1.0, 0.0)), POSE_DT, MAX_W)
        out = make_tracker().step((1.0, 1.0, 0.0), 0.0, 0.1, rev)
        self.assertTrue(out.reverse)
        self.assertEqual(out.wz, 0.0)
        self.assertLess(out.vx, 0.0)

    def test_rotation_only_is_not_valid(self):
        rot = PathReference([(0.0, 0.0, 0.1), (0.0, 0.0, 0.4), (0.0, 0.0, 0.7)], POSE_DT, MAX_W)
        out = make_tracker().step((0.0, 0.0, 0.1), 0.0, 0.1, rot)
        self.assertFalse(out.valid)

    def test_world_origin_invariance(self):
        shift = np.array([1.0e5, -2.0e5, 0.0])
        shifted = PathReference([(x + shift[0], y + shift[1], th) for x, y, th in
                                 [(0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.0, 0.0, 0.0)]],
                                POSE_DT, MAX_W)
        for pose in [(0.4, 0.2, 0.1), (1.2, -0.15, -0.2)]:
            a = make_tracker().step(pose, 0.45, 0.1, self.ref)
            b = make_tracker().step((pose[0] + shift[0], pose[1] + shift[1], pose[2]), 0.45, 0.1, shifted)
            self.assertAlmostEqual(a.vx, b.vx, places=6)
            self.assertAlmostEqual(a.wz, b.wz, places=6)

    def test_closed_loop_single_plan_beats_legacy(self):
        cases = [
            dict(v=0.5, w=0.0, gain=0.85),
            dict(v=0.5, w=0.3, gain=0.85),
            dict(v=0.3, w=-0.5, gain=0.9),
            dict(v=0.8, w=0.2, gain=0.9),
            dict(v=0.5, w=0.3, gain=1.2),
        ]
        for case in cases:
            legacy_rmse, legacy_final = run_single_plan('legacy', **case)
            pid_rmse, pid_final = run_single_plan('tracker', **case)
            self.assertLess(pid_rmse, legacy_rmse, case)
            self.assertLess(pid_final, 0.08, case)
            self.assertLess(pid_final, legacy_final, case)


# --------------------------------------------------------------------------- #
# Node integration with minimal ROS stand-ins
# --------------------------------------------------------------------------- #
def _install_ros_stubs():
    try:
        import rclpy  # noqa: F401
        return None
    except ImportError:
        pass

    class Vec3:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x, self.y, self.z = x, y, z

    class Quat:
        def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
            self.x, self.y, self.z, self.w = x, y, z, w

    class Stamp:
        def __init__(self, sec=0, nanosec=0):
            self.sec, self.nanosec = sec, nanosec

    class Header:
        def __init__(self, sec=0, nanosec=0):
            self.stamp = Stamp(sec, nanosec)
            self.frame_id = "world"

    class Pose:
        def __init__(self):
            self.position = Vec3()
            self.orientation = Quat()

    class PoseWithCovariance:
        def __init__(self):
            self.pose = Pose()

    class Twist:
        def __init__(self):
            self.linear = Vec3()
            self.angular = Vec3()

    class TwistWithCovariance:
        def __init__(self):
            self.twist = Twist()

    class Odometry:
        def __init__(self):
            self.header = Header()
            self.pose = PoseWithCovariance()
            self.twist = TwistWithCovariance()

    class PoseStamped:
        def __init__(self):
            self.header = Header()
            self.pose = Pose()

    class Path:
        def __init__(self):
            self.header = Header()
            self.poses = []

    class BoolMsg:
        def __init__(self, data=False):
            self.data = data

    class DurabilityPolicy:
        TRANSIENT_LOCAL = "transient_local"

    class QoSProfile:
        def __init__(self, depth=1, durability=None):
            self.depth, self.durability = depth, durability

    class Publisher:
        def __init__(self):
            self.published = []

        def publish(self, msg):
            self.published.append(msg)

    class Node:
        def __init__(self, name):
            self._name = name
            self._params = {}
            self._subs = {}
            self._pubs = {}
            self._clock = SimpleNamespace(now=lambda: SimpleNamespace(
                to_msg=lambda: Stamp(0, 0)))

        def declare_parameter(self, name, value):
            self._params[name] = value

        def get_parameter(self, name):
            return SimpleNamespace(value=self._params[name])

        def create_publisher(self, msg_type, topic, qos):
            pub = Publisher()
            self._pubs[topic] = pub
            return pub

        def create_subscription(self, msg_type, topic, callback, qos):
            self._subs[topic] = callback
            return SimpleNamespace(topic=topic, callback=callback)

        def create_timer(self, period, callback):
            self._timer_cb = callback
            return SimpleNamespace(period=period, callback=callback)

        def get_clock(self):
            return self._clock

        def get_logger(self):
            return logging.getLogger("test_cmd_vel_control")

        def destroy_node(self):
            pass

    def module(name, **attrs):
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod
        return mod

    rclpy_mod = module("rclpy", ok=lambda: True, shutdown=lambda: None, spin=lambda node: None, init=lambda args=None: None)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", DurabilityPolicy=DurabilityPolicy, QoSProfile=QoSProfile)
    rclpy_mod.node = sys.modules["rclpy.node"]
    rclpy_mod.qos = sys.modules["rclpy.qos"]

    geometry = module("geometry_msgs")
    geometry_msg = module("geometry_msgs.msg", Twist=Twist)
    geometry.msg = geometry_msg
    nav = module("nav_msgs")
    nav_msg = module("nav_msgs.msg", Path=Path, Odometry=Odometry, PoseStamped=PoseStamped)
    nav.msg = nav_msg
    std = module("std_msgs")
    std_msg = module("std_msgs.msg", Bool=BoolMsg)
    std.msg = std_msg
    return SimpleNamespace(Twist=Twist, Odometry=Odometry, Path=Path, PoseStamped=PoseStamped,
                           Bool=BoolMsg, Vec3=Vec3, Quat=Quat, Stamp=Stamp, Header=Header,
                           Pose=Pose, PoseWithCovariance=PoseWithCovariance,
                           TwistWithCovariance=TwistWithCovariance)


_STUBS = _install_ros_stubs()
if _STUBS is None:  # real ROS available: still use its message classes
    from geometry_msgs.msg import Twist  # noqa: E402
    from nav_msgs.msg import Odometry, Path, PoseStamped  # noqa: E402
    from std_msgs.msg import Bool  # noqa: E402
    _STUBS = SimpleNamespace(Twist=Twist, Odometry=Odometry, Path=Path, PoseStamped=PoseStamped, Bool=Bool)

from tinynav.platforms import cmd_vel_control as control  # noqa: E402
from tinynav.core.robot_specs import ROBOT_CONFIG  # noqa: E402

# Camera axes in the robot frame (camera +Z is robot forward, same convention
# as planning_node's trajectory poses).
R_CAMERA_TO_ROBOT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def yaw_matrix(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def set_pose(pose_obj, x, y, z, rotation_matrix):
    pose_obj.position.x, pose_obj.position.y, pose_obj.position.z = float(x), float(y), float(z)
    q = Rotation.from_matrix(rotation_matrix).as_quat()
    pose_obj.orientation.x, pose_obj.orientation.y = float(q[0]), float(q[1])
    pose_obj.orientation.z, pose_obj.orientation.w = float(q[2]), float(q[3])


def make_odom(robot_x, robot_y, robot_yaw, sec=0.0):
    msg = _STUBS.Odometry()
    msg.header.stamp.sec = int(sec)
    msg.header.stamp.nanosec = int(round((sec - int(sec)) * 1e9))
    r_cam = yaw_matrix(robot_yaw) @ R_CAMERA_TO_ROBOT
    cam_offset = np.asarray(ROBOT_CONFIG.cam_offset_3d, dtype=float)
    cam_xyz = np.array([robot_x, robot_y, 0.0]) + r_cam @ cam_offset
    set_pose(msg.pose.pose, cam_xyz[0], cam_xyz[1], cam_xyz[2], r_cam)
    return msg


def make_path(poses, stamps=None):
    msg = _STUBS.Path()
    for i, (x, y, yaw) in enumerate(poses):
        ps = _STUBS.PoseStamped()
        if stamps is not None:
            ps.header.stamp.sec = int(stamps[i])
            ps.header.stamp.nanosec = int(round((stamps[i] - int(stamps[i])) * 1e9))
        r_cam = yaw_matrix(yaw) @ R_CAMERA_TO_ROBOT
        set_pose(ps.pose, x, y, 0.0, r_cam)
        msg.poses.append(ps)
    return msg


class FakeTime:
    def __init__(self):
        self.t = 100.0

    def monotonic(self):
        return self.t


class NodeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._real_time = control.time
        self.fake_time = FakeTime()
        control.time = self.fake_time
        self.params = {}

    def tearDown(self):
        control.time = self._real_time

    def build_node(self, **params):
        """Instantiate the node with parameter overrides applied to the stub."""
        real = control.CmdVelControlNode.__init__
        self._overrides = params

        def patched_init(node_self):
            # Pre-seed parameters before __init__ declares them.
            orig_declare = node_self.declare_parameter

            def declare(name, value):
                orig_declare(name, params.get(name, value))

            node_self.declare_parameter = declare
            real(node_self)

        node = control.CmdVelControlNode.__new__(control.CmdVelControlNode)
        patched_init(node)
        return node

    def tick(self, node, dt=CTRL_DT):
        self.fake_time.t += dt
        node.cmd_timer_callback()
        return node.cmd_pub.published[-1]

    def activate(self, node):
        node._on_nav_active(_STUBS.Bool(True))

    # ------------------------------------------------------------------ tests
    def test_legacy_mode_reproduces_open_loop_command(self):
        node = self.build_node(tracking_mode='legacy')
        self.activate(node)
        node.pose_callback(make_odom(0.0, 0.0, 0.0, sec=1.0))
        path = plan((0.0, 0.0, 0.3), 0.5, 0.3)
        node.path_callback(make_path(path))
        # The open-loop command projects the 1 s chord onto the first heading;
        # on a 0.3 rad/s arc that is slightly below the planned 0.5 m/s.
        legacy_v = node.latest_cmd.linear.x
        self.assertAlmostEqual(legacy_v, 0.5 * math.cos(0.15) * 0.9963, places=2)
        self.assertAlmostEqual(node.latest_cmd.angular.z, 0.3, places=2)
        cmd = None
        for _ in range(12):
            node.last_path_update_time = self.fake_time.t
            cmd = self.tick(node)
        self.assertAlmostEqual(cmd.linear.x, legacy_v, places=3)
        self.assertAlmostEqual(cmd.angular.z, 0.3, places=2)
        self.assertAlmostEqual(cmd.linear.y, 0.0)

    def test_pid_mode_is_default_and_steers_back_to_path(self):
        node = self.build_node()
        self.assertEqual(node.tracking_mode, 'pid')
        self.activate(node)
        node.pose_callback(make_odom(0.0, 0.25, 0.0, sec=1.0))
        node.path_callback(make_path([(0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.0, 0.0, 0.0)]))
        first = self.tick(node)
        self.assertLess(first.angular.z, -0.05)  # steer right towards the path
        cmd = first
        for k in range(20):
            # Odometry and the planner path keep arriving while the timer runs.
            node.pose_callback(make_odom(0.0, 0.25, 0.0, sec=1.0))
            if k % 4 == 0:
                node.path_callback(make_path([(0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.0, 0.0, 0.0)]))
            cmd = self.tick(node)
        self.assertGreater(cmd.linear.x, 0.3)
        self.assertLess(cmd.angular.z, -0.05)

    def test_pid_mode_faces_backwards_and_rotates_in_place(self):
        node = self.build_node()
        self.activate(node)
        node.pose_callback(make_odom(0.0, 0.0, 2.8, sec=1.0))
        node.path_callback(make_path([(0.5, 0.0, 0.0), (1.5, 0.0, 0.0), (2.5, 0.0, 0.0)]))
        cmd = self.tick(node)
        self.assertEqual(cmd.linear.x, 0.0)
        self.assertGreater(abs(cmd.angular.z), 0.3)

    def test_rotation_only_path_with_far_origin_does_not_reverse(self):
        # Regression for a zero-translation path planned far from the origin.
        for mode in ('pid', 'legacy'):
            node = self.build_node(tracking_mode=mode)
            self.activate(node)
            far = 1.0e5
            node.pose_callback(make_odom(far, -far, 0.0, sec=1.0))
            node.path_callback(make_path([(far, -far, 0.1), (far, -far, 0.2), (far, -far, 0.3), (far, -far, 0.4)]))
            cmd = self.tick(node)
            self.assertGreaterEqual(cmd.linear.x, 0.0, mode)
            self.assertAlmostEqual(cmd.angular.z, 0.1, places=2, msg=mode)

    def test_pose_timestamp_epoch_invariance(self):
        node = self.build_node(tracking_mode='legacy')
        self.activate(node)
        node.pose_callback(make_odom(0.0, 0.0, 0.0, sec=1.0))
        poses = [(0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.0, 0.0, 0.0)]
        # 1 ms gaps are valid timestamps and must not depend on the epoch.
        node.path_callback(make_path(poses, stamps=[0.0, 1.0, 2.0, 3.0]))
        vx_a = node.latest_cmd.linear.x
        node.path_callback(make_path(poses, stamps=[2.0e9, 2.0e9 + 1.0, 2.0e9 + 2.0, 2.0e9 + 3.0]))
        vx_b = node.latest_cmd.linear.x
        self.assertAlmostEqual(vx_a, 0.5, places=2)
        self.assertAlmostEqual(vx_a, vx_b, places=9)
        # Identical stamps (current planner) use the nominal spacing.
        stamps = [5.0, 5.0, 5.0, 5.0]
        node.path_callback(make_path(poses, stamps=stamps))
        node.path_callback(make_path(poses, stamps=[5.0 + 9.0e8] * 4))
        self.assertAlmostEqual(node.latest_cmd.linear.x, 0.5, places=2)

    def test_tracking_reverse_path_uses_fixed_reverse(self):
        node = self.build_node()
        self.activate(node)
        node.pose_callback(make_odom(0.0, 0.0, 0.0, sec=1.0))
        node.path_callback(make_path(reverse_plan((0.0, 0.0, 0.0))))
        cmd = self.tick(node)
        self.assertAlmostEqual(cmd.linear.x, -0.3, places=6)
        self.assertEqual(cmd.angular.z, 0.0)

    def test_tracking_needs_fresh_odometry(self):
        node = self.build_node()
        self.activate(node)
        node.pose_callback(make_odom(0.0, 0.0, 0.0, sec=1.0))
        node.path_callback(make_path([(0.5, 0.0, 0.0), (1.5, 0.0, 0.0), (2.5, 0.0, 0.0)]))
        self.tick(node)
        later = node.pose_time + node.odom_timeout_s + 0.1
        self.assertEqual(node._tracked_target(later), (0.0, 0.0))
        node._odom_xy = None
        self.assertEqual(node._tracked_target(node.pose_time), (0.0, 0.0))

    def test_stale_path_stops_and_resets_tracker(self):
        node = self.build_node()
        self.activate(node)
        node.pose_callback(make_odom(0.0, 0.0, 0.0, sec=1.0))
        node.path_callback(make_path([(0.5, 0.0, 0.0), (1.5, 0.0, 0.0), (2.5, 0.0, 0.0)]))
        for _ in range(10):
            self.tick(node)
        node.last_path_update_time -= 5.0
        cmd = None
        for _ in range(40):
            cmd = self.tick(node)
        self.assertEqual(cmd.linear.x, 0.0)
        self.assertEqual(cmd.angular.z, 0.0)

    def test_pause_and_nav_gate(self):
        node = self.build_node()
        node.pose_callback(make_odom(0.0, 0.0, 0.0, sec=1.0))
        node.path_callback(make_path([(0.5, 0.0, 0.0), (1.5, 0.0, 0.0)]))
        self.fake_time.t += CTRL_DT
        node.cmd_timer_callback()
        self.assertEqual(len(node.cmd_pub.published), 0)  # inactive navigation stays silent
        self.activate(node)
        self.tick(node)
        node._on_paused(_STUBS.Bool(True))
        cmd = self.tick(node)
        self.assertEqual(cmd.linear.x, 0.0)
        self.assertEqual(cmd.angular.z, 0.0)

    def test_odom_to_control_center_applies_camera_offset(self):
        for x, y, yaw in [(2.0, -1.0, 0.7), (0.0, 0.0, 0.0), (-3.0, 4.0, -2.1)]:
            msg = make_odom(x, y, yaw)
            cx, cy, cyaw = control.odom_to_control_center(msg, np.asarray(ROBOT_CONFIG.cam_offset_3d, dtype=float))
            self.assertAlmostEqual(cx, x, places=9)
            self.assertAlmostEqual(cy, y, places=9)
            self.assertAlmostEqual(wrap_angle(cyaw - yaw), 0.0, places=9)


if __name__ == '__main__':
    unittest.main()
