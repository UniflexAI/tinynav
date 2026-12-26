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
    nav = Navigation(ros, H1_CONFIG, [3.9, 4.4], via=[[4.3, 0.0]])
    nav.observe([0, 0, 1], [1, 0, 0, 0])
    assert ros["/control/target_pose"].last.pose.pose.position.x == 4.3
    nav.observe([4.0, 0, 1], [1, 0, 0, 0])
    assert nav.result is None and ros["/nav/active"].last.data
    assert ros["/control/target_pose"].last.pose.pose.position.y == 4.4
    nav.observe([4.0, 4.3, 1], [1, 0, 0, 0])
    assert nav.result == "reached" and not ros["/nav/active"].last.data
