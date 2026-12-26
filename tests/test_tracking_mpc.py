"""CPU-only closed-loop checks. Exercise timer output but never send robot commands."""
import os
from itertools import product
from cmath import exp
from math import pi
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tinynav.core.robot_specs import GO2_CONFIG
from tinynav.platforms.tracking_mpc import arc, center, Tracker


DT = 1 / 12
CAMERA = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])


def walk(state, v, w, dt):
    z, yaw = state
    a = w * dt / 2
    return z + v * dt * np.sinc(a / pi) * exp(1j * (yaw + a)), yaw + 2 * a


def planner(z, yaw, v, w):
    # Same update and publication order as generate_trajectory_library_3d.
    out = []
    for i in range(31):
        yaw += w * 0.1
        z += v * 0.1 * exp(1j * yaw)
        if i % 10 == 0:
            out.append((z, yaw))
    return out


def pose(z, yaw, offset=None, cls=SimpleNamespace):
    rot = Rotation.from_euler("z", yaw).as_matrix() @ CAMERA
    xyz = np.array([z.real, z.imag, 0.33])
    if offset is not None:
        xyz += rot @ offset
    item = cls()
    if cls is SimpleNamespace:
        item.position, item.orientation = cls(), cls()
    item.position.x, item.position.y, item.position.z = map(float, xyz)
    q = item.orientation
    q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(rot).as_quat())
    return item


@pytest.mark.parametrize("w", [-0.7, -1e-10, 0.0, 0.5])
def test_planner_phase_and_wrap(w):
    start = (0.4 - 0.1j, pi - 0.14)
    offset = np.array([0.03, 0, 0.2])
    z, theta = center(pose(*start, offset), offset)
    assert z == pytest.approx(start[0])
    assert theta == pytest.approx(start[1])
    path = [center(pose(*p)) for p in planner(*start, 0.7, w)]
    p, a = arc(*path[:2], np.array([-0.1, 0, 1, 2, 3]))
    np.testing.assert_allclose(p, [z] + [v[0] for v in path], atol=1e-10)
    np.testing.assert_allclose(np.exp(1j * a), np.exp(1j * np.array([theta] + [v[1] for v in path])))


def test_straight_overshoot_and_speed_lock():
    t = Tracker(GO2_CONFIG, 12, 0.6, 0.1, 10)
    ref = planner(0j, 0, 0.6, 0)[:2]
    for x, last, expected in [(0.32, 0.6, 0.55), (0, 0, 0.1), (0, 0.6, 0.6)]:
        v, w = t.choose((complex(x), 0), *ref, 0, DT, last, 0.6, 0)
        assert v == pytest.approx(expected)
        assert w == 0


@pytest.fixture
def node(monkeypatch):
    rclpy = pytest.importorskip("rclpy")
    from tinynav.platforms import cmd_vel_control as control
    from std_msgs.msg import Bool

    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    rclpy.init(args=["test", "--ros-args", "-r", "/cmd_vel:=/test_only/cmd_vel",
                      "-p", "use_tracking_mpc:=true"])
    monkeypatch.setattr(control, "ROBOT_CONFIG", GO2_CONFIG)
    n = control.CmdVelControlNode()
    n.cmd_timer.cancel()
    n.cmd_pub = Mock()
    n.now = 20.0
    n.last_cmd_pub_time = n.now - DT
    monkeypatch.setattr(control, "time", SimpleNamespace(monotonic=lambda: n.now))
    n._on_nav_active(Bool(data=True))
    try:
        yield n
    finally:
        n.destroy_node()
        rclpy.shutdown()


def measure(n, state, time):
    from geometry_msgs.msg import Pose
    from nav_msgs.msg import Odometry
    odom = Odometry()
    odom.header.frame_id = "world"
    odom.header.stamp.sec, odom.header.stamp.nanosec = divmod(round(time * 1e9), 10**9)
    odom.child_frame_id = "camera"
    odom.pose.pose = pose(*state, GO2_CONFIG.cam_offset_3d, Pose)
    n.pose_callback(odom)


def publish_path(n, start=(0j, 0), v=0.6, w=0, delay=0, source_time=None):
    from geometry_msgs.msg import Pose, PoseStamped
    from nav_msgs.msg import Path
    path = Path()
    path.header.frame_id = "world"
    stamp = n.now if source_time is None else source_time
    secs, nanos = divmod(round((stamp - delay) * 1e9), 10**9)
    path.header.stamp.sec, path.header.stamp.nanosec = secs, nanos
    path.poses = [PoseStamped(header=path.header, pose=pose(*p, cls=Pose)) for p in planner(*start, v, w)]
    n.path_callback(path)


def tick(n):
    n.cmd_timer_callback()
    msg = n.cmd_pub.publish.call_args.args[0]
    n.now += DT
    return msg.linear.x, msg.angular.z


def test_updates_between_plans(node):
    n = node
    measure(n, (0j, 0), n.now)
    publish_path(n)
    assert tick(n) == pytest.approx((0.1, 0))
    measure(n, (0.05 + 0.13j, 0), n.now)
    assert tick(n)[1] < 0
    measure(n, (0.1 - 0.13j, 0), n.now)
    assert tick(n)[1] > 0


@pytest.mark.parametrize("fault", ["frame", "lag", "frozen", "duplicate", "orientation", "position", "short"])
def test_invalid_data_requires_new_plan(node, fault):
    from nav_msgs.msg import Path
    n = node
    measure(n, (0j, 0), n.now)
    publish_path(n)
    tick(n)
    if fault == "frame":
        n.pose.header.frame_id = "other"
    elif fault == "lag":
        n.pose.header.stamp.sec -= 1
    elif fault == "frozen":
        n.now += 0.26
    elif fault == "duplicate":
        n.now += 0.26
        n.pose_callback(n.pose)
    elif fault == "orientation":
        n.path.poses[0].pose.orientation.x = float("nan")
        n.path_callback(n.path)
    elif fault == "position":
        n.pose.pose.pose.position.x = float("inf")
    else:
        n.path_callback(Path())
    assert tick(n) == (0, 0)
    measure(n, (0j, 0), n.now)
    assert tick(n) == (0, 0)


@pytest.mark.parametrize("tracking", [False, True])
def test_turn_and_stop_away_from_world_origin(node, tracking):
    if not tracking:
        node.tracker = None
    for yaw, w in [(0.01, 0.4), (0.5, -0.4), (1.0, 0.0), (1.3, 0.4)]:
        state = (1 + 0.5j, yaw)
        measure(node, state, node.now)
        publish_path(node, state, v=0, w=w)
        assert tick(node) == pytest.approx((0, w))
    measure(node, state, node.now)
    publish_path(node, state, v=-0.3)
    assert tick(node) == pytest.approx((-0.3, 0))


def test_planner_overrides_pause_and_teleop(node):
    from std_msgs.msg import Bool
    n = node
    measure(n, (0j, 0), n.now)
    publish_path(n, v=-0.3)
    assert tick(n) == (-0.3, 0)
    measure(n, (0j, 0), n.now)
    publish_path(n, v=0, w=0.4)
    assert tick(n) == pytest.approx((0, 0.4))
    n._on_paused(Bool(data=True))
    assert tick(n) == (0, 0)
    n._on_paused(Bool(data=False))
    assert tick(n) == (0, 0)
    n._on_nav_active(Bool(data=False))
    n.cmd_pub.publish.reset_mock()
    n.cmd_timer_callback()
    n.cmd_pub.publish.assert_not_called()


def follow(n, state, v, w, track, delay=0, ticks=60, warm=True, gain=1.0, replan=False):
    """Replay one shared moving reference through both versions of the ROS timer."""
    from geometry_msgs.msg import Twist
    tracker = n.tracker
    n.tracker = tracker if track else None
    n.prev_cmd = Twist()
    n.prev_cmd.linear.x = float(v if warm else 0)
    n.last_path_update_time = None
    n.last_cmd_pub_time = n.now - DT
    n.path_period_ema = 0.12
    history = []
    lag = round(delay / DT)
    if replan:
        assert abs(delay - lag * DT) < 1e-9
        history = [walk(state, v * warm, w, -k * DT * warm) for k in range(lag, 0, -1)]
    log = []
    for k in range(ticks):
        history.append(state)
        measure(n, state, n.now)
        if k % 2 == 0:
            start = history[-lag - 1] if replan else walk((0j, 0), v, w, k * DT - delay)
            publish_path(n, start, v, w, delay)
        forward, rate = tick(n)
        assert 0 <= forward <= n.max_forward_speed
        assert abs(rate) <= n.max_angular_speed
        state = walk(state, forward, gain * rate, DT)
        desired, yaw = walk((0j, 0), v, w, (k + 1) * DT)
        err = (state[0] - desired) * exp(-1j * yaw)
        log.append((err.real, err.imag, state[1] - yaw, forward, rate))
    n.tracker = tracker
    return np.array(log)


@pytest.mark.parametrize("start,turn,delay", [
    ((0.2j, 0.0), 0.0, 0.0),
    ((0j, 0.12), 0.0, 0.13),
    ((0.18 + 0j, 0.0), -0.38, 0.18),
    ((-0.12j, 0.05), 0.38, 0.15),
])
def test_closed_loop(node, start, turn, delay):
    def rms(track):
        x = follow(node, start, 0.6, turn, track, delay)
        return np.sqrt(np.mean(x[:, 0]**2 + x[:, 1]**2))

    baseline = rms(False)
    assert rms(True) < 0.8 * baseline


def test_stale_plan_still_slows_and_stops_with_fresh_odom(node):
    n = node
    measure(n, (0j, 0), n.now)
    publish_path(n)
    n.prev_cmd.linear.x = 0.6
    n.now += 0.56
    measure(n, (0.336 + 0j, 0), n.now)
    speed, _ = tick(n)
    assert 0 < speed < 0.6
    n.now += 0.4
    measure(n, (0.6 + 0j, 0), n.now)
    assert tick(n) == (0, 0)


def test_replayed_sensor_time_does_not_use_wall_clock(node):
    n = node
    stamp = 1_750_000_000.0
    measure(n, (0.12 + 0.18j, 0), stamp)
    publish_path(n, delay=0.2, source_time=stamp)
    v, w = tick(n)
    assert v >= GO2_CONFIG.min_linear_vel
    assert w < 0


def test_replan_at_nominal_rate(node):
    x = follow(node, (0j, 0.0), 0.67, -0.32, True, delay=DT, replan=True)
    np.testing.assert_allclose(x[:, 4], -0.32, atol=1e-5)
    np.testing.assert_allclose(x[:, 3], 0.67, atol=1e-5)


def pair(node, start, speed, yaw, delay, warm, gain, replan=False):
    scores = []
    for active in (False, True):
        z = follow(node, start, speed, yaw, active, delay, warm=warm, gain=gain, replan=replan)
        x, y, angle = np.mean(z[:, :3]**2, axis=0)
        scores.append([np.sqrt(x + y), np.sqrt(angle), np.mean(abs(np.diff(z[:, 4])))])
        node.cmd_pub.publish.reset_mock()
    return scores


@pytest.mark.skipif(os.getenv("TINYNAV_TRACKING_BENCH") != "1", reason="opt-in 360 paired rollouts")
def test_paired_rollouts(node):
    rng = np.random.default_rng(463012)
    scores = []
    for _ in range(360):
        speed = rng.integers(1, 7) / 6
        rate = rng.integers(-7, 8) * 0.75 / 7
        lag = rng.uniform(0, 0.225)
        start = complex(*rng.uniform(-0.30, 0.30, 2)), rng.uniform(-0.31, 0.31)
        gain = rng.uniform(0.70, 1.24)
        warm = bool(rng.integers(2))
        scores.append(pair(node, start, speed, rate, lag, warm, gain))
    report(scores)


@pytest.mark.skipif(os.getenv("TINYNAV_TRACKING_BENCH") != "1", reason="opt-in 270 replanning pairs")
def test_reanchored_rollouts(node):
    scores = []
    rates = (-0.75, -3 * 0.75 / 7, 0, 3 * 0.75 / 7, 0.75)
    grid = product((2 / 6, 4 / 6, 1.0), rates, (0, 1, 2), (0.80, 1.0, 1.12), (True, False))
    for speed, yaw, delay, gain, warm in grid:
        scores.append(pair(node, (0j, 0), speed, yaw, delay * DT, warm, gain, replan=True))
    report(scores)


def report(scores):
    data = np.array(scores)
    diff = data[:, 1, 0] - data[:, 0, 0]
    print("Mean position RMSE, heading RMSE, absolute yaw command step")
    print("Default", data[:, 0].mean(axis=0))
    print("Tracker", data[:, 1].mean(axis=0))
    print("Lower position RMSE", int((diff < -1e-8).sum()), "of", len(diff),
          "worse", int((diff > 1e-8).sum()), "worst increase", diff.max())
    assert diff.mean() < 0
