"""Exercise the Isaac planning boundary without starting Kit or a ROS graph."""

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tinynav.core.robot_specs import GO2_CONFIG, H1_CONFIG
from tool.simulator import isaac_unitree
from tool.simulator.isaac_unitree import Navigation, build_corridor
from tool.simulator.planning_scene import SimObject, l_corridor_objects


def test_launcher_preserves_failure_on_fast_shutdown(monkeypatch):
    exit_codes = []
    app = SimpleNamespace(close=lambda exit_code: exit_codes.append(exit_code))
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=lambda config: app))
    monkeypatch.setattr(sys, "argv", ["example", "--headless", "--goal", "2", "0"])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("ROS_DOMAIN_ID", "92")
    monkeypatch.setenv("ROBOT_TYPE", "go2")
    monkeypatch.setattr(isaac_unitree, "run", lambda app, args: 1)
    assert isaac_unitree.main() == 1
    assert exit_codes == [1]


def test_default_domain_rejected_before_starting_kit(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["example"])
    monkeypatch.setenv("ROBOT_TYPE", "go2")
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    with pytest.raises(SystemExit, match="2"):
        isaac_unitree.main()


def test_discovery_failure_closes_kit_with_failure_status(monkeypatch, capsys):
    exit_codes = []
    app = SimpleNamespace(close=lambda exit_code: exit_codes.append(exit_code))
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=lambda config: app))
    monkeypatch.setattr(sys, "argv", ["example", "--startup-timeout", "25"])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("ROS_DOMAIN_ID", "92")
    monkeypatch.setenv("ROBOT_TYPE", "h1")

    def fail(app, args):
        assert args.startup_timeout == 25
        raise RuntimeError("ROS planner missing")

    monkeypatch.setattr(isaac_unitree, "run", fail)
    assert isaac_unitree.main() == 1
    assert exit_codes == [1] and "ROS planner missing" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_startup_timeout_rejected(monkeypatch, value):
    monkeypatch.setattr(sys, "argv", ["example", "--startup-timeout", value])
    monkeypatch.setenv("ROS_DOMAIN_ID", "92")
    with pytest.raises(SystemExit, match="2"):
        isaac_unitree.main()


def test_usd_collisions_match_depth_geometry():
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    walls = [SimObject(**obj) for obj in l_corridor_objects()]
    build_corridor(stage, walls)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for wall in walls:
        prim = stage.GetPrimAtPath("/World/Corridor/" + wall.name)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        extent = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
        np.testing.assert_allclose([extent.GetMin(), extent.GetMax()], wall.bounds, atol=1e-6)


class Publisher:
    def publish(self, msg):
        from rclpy.serialization import deserialize_message, serialize_message

        self.last = deserialize_message(serialize_message(msg), type(msg))


class Outputs(dict):
    def create_publisher(self, message_type, topic, qos):
        self[topic] = Publisher()
        return self[topic]

    def create_subscription(self, message_type, topic, callback, qos):
        self.topic = topic
        self.send = callback


@pytest.fixture
def ros():
    pytest.importorskip("rclpy")
    return Outputs()


@pytest.mark.parametrize("robot", [GO2_CONFIG, H1_CONFIG])
def test_measured_motion_drives_depth_and_odometry(ros, robot):
    from cv_bridge import CvBridge
    from scipy.spatial.transform import Rotation

    nav = Navigation(ros, robot, [2.0, 0.0])
    nav.advance(1.125)
    # Looking left (+Y) from the origin, the near wall is y=0.7.
    q = math.sqrt(0.5)
    nav.observe([0, 0, 0.5], [q, 0, 0, q])
    depth = ros["/slam/depth"].last
    pose = ros["/slam/odometry_visual"].last
    info = ros["/camera/camera/infra2/camera_info"].last
    assert depth.header.stamp == info.header.stamp == pose.header.stamp
    assert pose == ros["/slam/odometry"].last
    assert (pose.header.stamp.sec, pose.header.stamp.nanosec) == (1, 125000000)
    assert depth.encoding == "32FC1"
    assert (depth.width, depth.height) == (info.width, info.height)
    assert info.p[3] == pytest.approx(-info.k[0] * 0.06)
    assert info.p[7] == 0.0
    np.testing.assert_allclose(np.reshape(info.r, (3, 3)), np.eye(3))
    assert pose.pose.pose.position.y == pytest.approx(robot.camera_x)
    rot = pose.pose.pose.orientation
    forward = Rotation.from_quat([rot.x, rot.y, rot.z, rot.w]).apply([0, 0, 1])
    np.testing.assert_allclose(forward, [0, 1, 0], atol=1e-6)
    z = CvBridge().imgmsg_to_cv2(depth, "32FC1")
    assert z[depth.height // 2, depth.width // 2] == pytest.approx(0.7 - robot.camera_x)
    assert ros["/control/target_pose"].last.pose.pose.position.x == 2.0
    assert ros["/nav/active"].last.data


@pytest.mark.parametrize("robot", [GO2_CONFIG, H1_CONFIG])
def test_command_lifetime_and_goal_stop(ros, robot):
    from geometry_msgs.msg import Twist

    nav = Navigation(ros, robot, [2.0, 0.0])
    assert ros.topic == f"/isaac/{robot.name}/cmd_vel"
    msg = Twist()
    msg.linear.x, msg.angular.z = 10.0, -2.0
    ros.send(msg)
    np.testing.assert_allclose(nav.advance(0.1), [robot.max_linear_vel, 0.0, -robot.max_angular_vel])
    assert not nav.advance(0.41).any()
    msg.linear.x = float("nan")
    ros.send(msg)
    assert not nav.advance(0.01).any()
    msg.linear.x = 0.25
    ros.send(msg)
    nav.observe([1.9, 0, 0.5], [1, 0, 0, 0])
    assert nav.result == "reached"
    assert not ros["/nav/active"].last.data
    ros.send(msg)
    assert not nav.advance(0.01).any()


@pytest.mark.parametrize("robot, speed", [(GO2_CONFIG, -0.3), (H1_CONFIG, 0.0)])
def test_planner_and_policy_agree_on_reverse(ros, robot, speed, monkeypatch):
    from geometry_msgs.msg import Twist

    from tinynav.core import planning_node

    monkeypatch.setattr(planning_node, "ROBOT_CONFIG", robot)
    _, params = planning_node.generate_trajectories(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    assert np.min(params[:, 0]) == pytest.approx(speed)
    nav = Navigation(ros, robot, [2.0, 0.0])
    msg = Twist()
    msg.linear.x = -0.3
    msg.angular.z = 0.4
    ros.send(msg)
    np.testing.assert_allclose(nav.advance(0.1), [speed, 0.0, 0.4])


def test_stop_on_collision_or_fall(ros):
    nav = Navigation(ros, GO2_CONFIG, [2.0, 0.0])
    nav.observe([1.0, -0.65, 0.5], [1, 0, 0, 0])
    assert nav.result == "footprint touched a wall"
    assert not ros["/nav/active"].last.data
    with pytest.raises(RuntimeError, match="Invalid"):
        nav.observe([0, 0, 0.5], [0, 0, 0, 0])
    with pytest.raises(RuntimeError, match="fallen"):
        nav.observe([0, 0, 0.1], [0, 1, 0, 0])


def test_waypoint_handoff_keeps_navigation_active(ros):
    from geometry_msgs.msg import Twist

    nav = Navigation(ros, H1_CONFIG, [3.9, 4.4], via=[[4.3, 0.0]])
    nav.observe([0, 0, 1], [1, 0, 0, 0])
    assert ros["/control/target_pose"].last.pose.pose.position.x == 4.3
    cmd = Twist()
    cmd.linear.x = 0.4
    ros.send(cmd)
    nav.observe([4.0, 0, 1], [1, 0, 0, 0])
    assert nav.result is None and ros["/nav/active"].last.data
    assert ros["/control/target_pose"].last.pose.pose.position.y == 4.4
    ros.send(cmd)
    nav.observe([4.0, 4.3, 1], [1, 0, 0, 0])
    assert nav.result == "reached" and not ros["/nav/active"].last.data


@pytest.mark.parametrize("mode", ["absent", "zero", "stale"])
def test_policy_drift_cannot_pass_a_goal(ros, mode):
    from geometry_msgs.msg import Twist

    nav = Navigation(ros, H1_CONFIG, [2.0, 0.0])
    if mode == "stale":
        motion = Twist()
        motion.linear.x = 0.4
        ros.send(motion)
        nav.advance(0.6)
    if mode != "absent":
        ros.send(Twist())
    nav.observe([1.6, 0, 1.0], [1, 0, 0, 0])
    assert nav.result and nav.result != "reached"
    assert not ros["/nav/active"].last.data


@pytest.mark.parametrize("reply", [False, True])
def test_startup_hold_pumps_ros_and_resumes_for_a_fresh_frame(ros, monkeypatch, reply):
    import rclpy
    from geometry_msgs.msg import Twist

    clock = SimpleNamespace(now=0.0, playing=True)
    nav = Navigation(ros, H1_CONFIG, [2.0, 0.0])

    def spin(node, timeout_sec):
        assert not clock.playing
        clock.now += timeout_sec
        if reply:
            ros.send(Twist())

    timeline = SimpleNamespace(
        pause=lambda: setattr(clock, "playing", False),
        play=lambda: setattr(clock, "playing", True),
    )
    app = SimpleNamespace(is_running=lambda: True, update=lambda: None)
    monkeypatch.setattr(rclpy, "ok", lambda: True)
    monkeypatch.setattr(rclpy, "spin_once", spin)
    monkeypatch.setattr(isaac_unitree, "time", SimpleNamespace(monotonic=lambda: clock.now))
    isaac_unitree.wait_for_planner(app, timeline, ros, nav)
    assert clock.playing and nav.elapsed == 0.0
    assert nav.commands_received == int(reply)
    assert 0 < clock.now < 1 if reply else 4 <= clock.now < 4.1


@pytest.mark.parametrize("robot, expected", [(GO2_CONFIG, 0.25), (H1_CONFIG, 0.16)])
def test_policy_drift_during_settling_is_not_added_to_turn_speed(ros, robot, expected):
    from geometry_msgs.msg import Twist

    nav = Navigation(ros, robot, [2.0, 0.0])
    nav.advance(1.0)
    nav.observe([0.09, 0.0, 1.0], [1, 0, 0, 0])
    turn = Twist()
    turn.linear.x, turn.angular.z = 0.25, 0.5
    ros.send(turn)
    np.testing.assert_allclose(nav.advance(0.12), [expected, 0.0, 0.5])
    nav.observe([0.12, 0.0, 1.0], [1, 0, 0, 0])
    ros.send(turn)
    np.testing.assert_allclose(nav.advance(0.12), [expected, 0.0, 0.5])


def test_compensation_cannot_reverse_or_count_idle_drift_as_driving(ros):
    from geometry_msgs.msg import Twist

    nav = Navigation(ros, H1_CONFIG, [2.0, 0.0])
    nav.advance(1.0)
    nav.observe([0.09, 0.0, 1.0], [1, 0, 0, 0])
    msg = Twist()
    msg.linear.x, msg.angular.z = 0.05, 0.5
    ros.send(msg)
    np.testing.assert_allclose(nav.advance(0.12), [0.0, 0.0, 0.5])
    nav.observe([1.6, 0.0, 1.0], [1, 0, 0, 0])
    assert nav.result == "entered goal without a recent drive command"


@pytest.mark.parametrize("available", [True, False])
def test_cold_ros_graph_wait_is_separate_from_physics(monkeypatch, available):
    import rclpy

    clock = SimpleNamespace(now=0.0)
    app = SimpleNamespace(is_running=lambda: True, update=lambda: None)
    node = SimpleNamespace(
        count_publishers=lambda topic: int(topic == "/planning/trajectory_path" or (available and clock.now > 2)),
        count_subscribers=lambda topic: int(topic == "/planning/trajectory_path"),
    )

    def tick(dt):
        clock.now += dt

    monkeypatch.setattr(isaac_unitree, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=tick))
    monkeypatch.setattr(rclpy, "ok", lambda: True)
    if available:
        assert isaac_unitree.wait_for_graph(app, node, "/isaac/h1/cmd_vel", 3.0)
        assert 2 <= clock.now < 3
    else:
        with pytest.raises(RuntimeError, match="ROS"):
            isaac_unitree.wait_for_graph(app, node, "/isaac/h1/cmd_vel", 3.0)
        assert 3 <= clock.now < 3.2
