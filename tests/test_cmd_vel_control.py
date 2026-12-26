import importlib
from pathlib import Path
import sys
import types
import unittest
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation as R

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


@dataclass
class _Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class _Quat:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0


@dataclass
class _Twist:
    linear: _Vec3 = field(default_factory=_Vec3)
    angular: _Vec3 = field(default_factory=_Vec3)


@dataclass
class _Stamp:
    sec: int = 0
    nanosec: int = 0


@dataclass
class _Header:
    stamp: _Stamp = field(default_factory=_Stamp)
    frame_id: str = "world"


@dataclass
class _Pose:
    position: _Vec3 = field(default_factory=_Vec3)
    orientation: _Quat = field(default_factory=_Quat)


@dataclass
class _PoseStamped:
    header: _Header = field(default_factory=_Header)
    pose: _Pose = field(default_factory=_Pose)


@dataclass
class _Path:
    header: _Header = field(default_factory=_Header)
    poses: list = field(default_factory=list)


@dataclass
class _Bool:
    data: bool = False


class _FakeTimeMsg:
    def __init__(self, sec=0, nanosec=0):
        self.sec = sec
        self.nanosec = nanosec

    def to_msg(self):
        return _Stamp(sec=self.sec, nanosec=self.nanosec)


class _FakeClock:
    def now(self):
        return _FakeTimeMsg(sec=1798000000, nanosec=0)


class _FakeLogger:
    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warn(self, msg):
        pass


class _FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class _FakeNode:
    def __init__(self, name):
        self._name = name
        self._logger = _FakeLogger()
        self._clock = _FakeClock()

    def get_logger(self):
        return self._logger

    def get_clock(self):
        return self._clock

    def create_publisher(self, msg_type, topic, qos):
        return _FakePublisher()

    def create_subscription(self, msg_type, topic, callback, qos):
        return None

    def create_timer(self, period, callback):
        return None

    def destroy_node(self):
        pass


def _load_cmd_vel_module():
    """Import tinynav.platforms.cmd_vel_control with lightweight ROS stubs."""
    stub_names = [
        "rclpy",
        "rclpy.node",
        "rclpy.qos",
        "geometry_msgs",
        "geometry_msgs.msg",
        "nav_msgs",
        "nav_msgs.msg",
        "std_msgs",
        "std_msgs.msg",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    saved_mod = sys.modules.pop("tinynav.platforms.cmd_vel_control", None)

    rclpy = types.ModuleType("rclpy")
    rclpy.init = lambda args=None: None
    rclpy.spin = lambda node: None
    rclpy.ok = lambda: False
    rclpy.shutdown = lambda: None

    rclpy_node = types.ModuleType("rclpy.node")
    rclpy_node.Node = _FakeNode

    rclpy_qos = types.ModuleType("rclpy.qos")

    class _DurabilityPolicy:
        TRANSIENT_LOCAL = 1

    class _QoSProfile:
        def __init__(self, depth=1, durability=None):
            self.depth = depth
            self.durability = durability

    rclpy_qos.DurabilityPolicy = _DurabilityPolicy
    rclpy_qos.QoSProfile = _QoSProfile

    geometry_msgs = types.ModuleType("geometry_msgs")
    geometry_msgs_msg = types.ModuleType("geometry_msgs.msg")
    geometry_msgs_msg.Twist = _Twist

    nav_msgs = types.ModuleType("nav_msgs")
    nav_msgs_msg = types.ModuleType("nav_msgs.msg")
    nav_msgs_msg.Path = _Path
    nav_msgs_msg.Odometry = object

    std_msgs = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")
    std_msgs_msg.Bool = _Bool

    stubs = {
        "rclpy": rclpy,
        "rclpy.node": rclpy_node,
        "rclpy.qos": rclpy_qos,
        "geometry_msgs": geometry_msgs,
        "geometry_msgs.msg": geometry_msgs_msg,
        "nav_msgs": nav_msgs,
        "nav_msgs.msg": nav_msgs_msg,
        "std_msgs": std_msgs,
        "std_msgs.msg": std_msgs_msg,
    }
    try:
        sys.modules.update(stubs)
        return importlib.import_module("tinynav.platforms.cmd_vel_control")
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
        if saved_mod is not None:
            sys.modules["tinynav.platforms.cmd_vel_control"] = saved_mod
        else:
            sys.modules.pop("tinynav.platforms.cmd_vel_control", None)


def _pose_msg(pos, quat_xyzw, sec=0, nanosec=0):
    return _PoseStamped(
        header=_Header(stamp=_Stamp(sec=sec, nanosec=nanosec)),
        pose=_Pose(
            position=_Vec3(float(pos[0]), float(pos[1]), float(pos[2])),
            orientation=_Quat(float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]), float(quat_xyzw[3])),
        ),
    )


def _lattice_zero_speed_turn(init_p, init_q, omega_y, dt=0.1, steps=11):
    """Mirror planning_node.generate_trajectory_library_3d for vx=0."""
    p = np.asarray(init_p, dtype=np.float64).copy()
    q = R.from_quat(init_q).as_matrix()
    dq = R.from_rotvec(np.array([0.0, omega_y * dt, 0.0])).as_matrix()
    poses = []
    for _ in range(steps):
        q = q @ dq
        poses.append((p.copy(), R.from_matrix(q).as_quat()))
    return poses[0], poses[-1]


def _make_node(mod):
    node = mod.CmdVelControlNode()
    node._nav_active = True
    node.pose = object()
    return node


def _stamp_from_ns(total_ns: int) -> _Stamp:
    sec, nanosec = divmod(total_ns, 1_000_000_000)
    return _Stamp(sec=sec, nanosec=nanosec)


class TestCmdVelControlInvariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_cmd_vel_module()

    def test_in_place_turn_matches_across_world_origins(self):
        # Exact reproduction from issue #295:
        # init_q=[0.5, -0.5, 0.5, -0.5], max_angular_vel=0.75, trajectory 11
        # (omega_y = linspace(-0.75, 0.75, 15)[11] = 0.4285714285714286).
        init_q = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
        omega_y = float(np.linspace(-0.75, 0.75, 15)[11])

        (p0_a, q0_a), (p1_a, q1_a) = _lattice_zero_speed_turn([0.0, 0.0, 0.0], init_q, omega_y)
        (p0_b, q0_b), (p1_b, q1_b) = _lattice_zero_speed_turn([1.0, 2.0, 0.0], init_q, omega_y)

        node_a = _make_node(self.mod)
        node_a.path_callback(_Path(poses=[_pose_msg(p0_a, q0_a), _pose_msg(p1_a, q1_a)]))

        node_b = _make_node(self.mod)
        node_b.path_callback(_Path(poses=[_pose_msg(p0_b, q0_b), _pose_msg(p1_b, q1_b)]))

        self.assertEqual(node_a.latest_cmd.linear.x, 0.0)
        self.assertEqual(node_b.latest_cmd.linear.x, 0.0)
        self.assertAlmostEqual(node_a.latest_cmd.angular.z, -omega_y, places=6)
        self.assertAlmostEqual(node_b.latest_cmd.angular.z, -omega_y, places=6)

    def test_in_place_turn_sweep_headings_origins_omegas(self):
        # 12 headings x 6 origins x 15 zero-speed angular rates (issue #295).
        base_q = R.from_quat([0.5, -0.5, 0.5, -0.5])
        origins = [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 0.0],
            [-3.5, 4.25, 0.5],
            [10.0, -7.0, 1.5],
            [100.0, 250.0, -2.0],
            [1000.0, -2000.0, 3.0],
        ]
        omegas = np.linspace(-0.75, 0.75, 15)
        for heading in np.linspace(-np.pi, np.pi, 12, endpoint=False):
            init_q = (R.from_rotvec([0.0, 0.0, heading]) * base_q).as_quat()
            for origin in origins:
                for omega_y in omegas:
                    (p0, q0), (p1, q1) = _lattice_zero_speed_turn(origin, init_q, float(omega_y))
                    node = _make_node(self.mod)
                    node.path_callback(_Path(poses=[_pose_msg(p0, q0), _pose_msg(p1, q1)]))
                    self.assertEqual(
                        node.latest_cmd.linear.x,
                        0.0,
                        f"unexpected vx for heading={heading:.3f}, origin={origin}, omega={omega_y:.3f}",
                    )
                    self.assertAlmostEqual(node.latest_cmd.angular.z, -float(omega_y), places=6)

    def test_relative_robot_pose_nonzero_camera_offset_large_origin(self):
        T_rc = np.array([
            [0.0, -1.0, 0.0, 0.2],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.1],
            [0.0, 0.0, 0.0, 1.0],
        ])
        R1 = R.from_euler("z", 0.3).as_matrix()
        R2 = R.from_euler("z", 0.8).as_matrix()
        step_world = np.array([0.5, -0.2, 0.0])

        def make_T(origin):
            T1 = np.eye(4)
            T1[:3, :3] = R1
            T1[:3, 3] = origin
            T2 = np.eye(4)
            T2[:3, :3] = R2
            T2[:3, 3] = np.asarray(origin) + step_world
            return T1, T2

        p_ref, rot_ref = self.mod.relative_robot_pose(*make_T([0.0, 0.0, 0.0]), T_rc)
        p_far, rot_far = self.mod.relative_robot_pose(*make_T([1e5, -2e5, 50.0]), T_rc)
        np.testing.assert_allclose(p_far, p_ref, atol=1e-10)
        np.testing.assert_allclose(rot_far, rot_ref, atol=1e-12)

    def test_waypoint_timestamp_shift_invariance_1ms_gap(self):
        # Exact reproduction from issue #290:
        # start at Unix second 1798000000, relative offsets [0, 1, 500] ms,
        # shift start across all 1000 millisecond offsets.
        base_ns = 1_798_000_000 * 1_000_000_000
        rel_offsets_ns = [0, 1_000_000, 500_000_000]
        expected_ns = rel_offsets_ns

        for shift_ms in range(1000):
            start_ns = base_ns + shift_ms * 1_000_000
            stamps = [_stamp_from_ns(start_ns + off) for off in rel_offsets_ns]
            got_ns = self.mod.relative_pose_timestamps_ns(stamps)
            self.assertEqual(got_ns, expected_ns, f"shift_ms={shift_ms} changed relative timestamps")

    def test_path_callback_uses_exact_shifted_timestamps_for_dt(self):
        # Straight path along camera +Z (robot +X): x=[0, 0.0005, 0.25] m.
        # At 0.5 m/s, moving 0.0005 m in 1 ms gives vx = 0.5 regardless of epoch shift.
        base_ns = 1_798_000_000 * 1_000_000_000
        q_identity_robot = R.from_matrix(np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ])).as_quat()

        results = []
        for shift_ms in (0, 1):
            start_ns = base_ns + shift_ms * 1_000_000
            offsets_ns = (0, 1_000_000, 500_000_000)
            xs = (0.0, 0.0005, 0.25)
            poses = []
            for x, off in zip(xs, offsets_ns):
                st = _stamp_from_ns(start_ns + off)
                poses.append(_pose_msg([x, 0.0, 0.0], q_identity_robot, sec=st.sec, nanosec=st.nanosec))
            node = _make_node(self.mod)
            node.path_callback(_Path(poses=poses))
            results.append((node.latest_cmd.linear.x, node.latest_cmd.angular.z))

        self.assertEqual(results[0], results[1])
        self.assertAlmostEqual(results[0][0], 0.5, places=6)
        self.assertAlmostEqual(results[0][1], 0.0, places=6)

    def test_invalid_or_identical_timestamps_fall_back_to_stride_dt(self):
        base_ns = 1_798_000_000 * 1_000_000_000
        cases = [
            [0, 0, 0],                   # identical stamps (current planning_node.py)
            [0, 500_000, 500_000_000],   # sub-1ms gap
            [0, 0, 500_000_000],         # repeated stamp
            [0, 500_000_000, 200_000_000],  # out-of-order stamps
        ]
        for offsets_ns in cases:
            stamps = [_stamp_from_ns(base_ns + off) for off in offsets_ns]
            self.assertIsNone(self.mod.relative_pose_timestamps_ns(stamps))
            poses = [_pose_msg([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], st.sec, st.nanosec) for st in stamps]
            self.assertEqual(self.mod.segment_dt_s(poses, 1, fallback_dt_s=1.0), 1.0)

    def test_forward_and_reverse_commands_unchanged_across_origins(self):
        q_robot = R.from_matrix(np.array([
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ])).as_quat()
        for origin in ([0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [100.0, -250.0, 3.0]):
            o = np.asarray(origin, dtype=np.float64)
            # Forward segment: 0.4 m in fallback dt=1.0 s -> vx = 0.4
            node_fwd = _make_node(self.mod)
            node_fwd.path_callback(_Path(poses=[_pose_msg(o, q_robot), _pose_msg(o + [0.4, 0.0, 0.0], q_robot)]))
            self.assertAlmostEqual(node_fwd.latest_cmd.linear.x, 0.4, places=12)
            self.assertAlmostEqual(node_fwd.latest_cmd.angular.z, 0.0, places=12)

            # Reverse segment: -0.3 m -> fixed reverse speed -0.3, vyaw = 0.0
            node_rev = _make_node(self.mod)
            node_rev.path_callback(_Path(poses=[_pose_msg(o, q_robot), _pose_msg(o + [-0.3, 0.0, 0.0], q_robot)]))
            self.assertEqual(node_rev.latest_cmd.linear.x, -node_rev.fixed_reverse_speed)
            self.assertEqual(node_rev.latest_cmd.angular.z, 0.0)


if __name__ == "__main__":
    unittest.main()
