"""CPU tests for the Isaac Unitree topic contract. No simulator assets or GPU needed."""

import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, Imu, CameraInfo

from tool.simulator.isaac_go2_bridge import (
    BASELINE, BODY_FROM_OPTICAL, CAMERAS, FOCAL_PX, IsaacBridge,
    HEIGHT, LEFT, RIGHT, STEP_NS, TOPICS, WIDTH, calibration, mono8, policy_input, stamp,
)


@pytest.fixture
def rig(monkeypatch, request):
    monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    context = Context()
    rclpy.init(args=[], context=context)
    robot, goal = getattr(request, "param", ("go2", None))
    bridge = IsaacBridge(robot, context=context, goal=goal)
    peer = Node('isaac_go2_test', context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(bridge)
    executor.add_node(peer)

    def wait_for(condition):
        end = time.monotonic() + 3
        while not condition():
            if time.monotonic() >= end:
                pytest.fail("Missing ROS 2 sample or discovery timeout")
            executor.spin_once(timeout_sec=.01)

    try:
        yield bridge, peer, wait_for
    finally:
        executor.shutdown()
        peer.destroy_node()
        bridge.destroy_node()
        rclpy.shutdown(context=context)


def test_stereo_geometry():
    # A target in front has positive left-minus-right disparity.
    assert np.isclose(np.linalg.det(BODY_FROM_OPTICAL), 1)
    np.testing.assert_allclose(BODY_FROM_OPTICAL.T @ (RIGHT - LEFT), [BASELINE, 0., 0.])
    point = np.array([2.7, .17, -.08]) + LEFT
    u = []
    for right in [False, True]:
        info = calibration(right)
        p = np.reshape(info.p, (3, 4))
        optical = BODY_FROM_OPTICAL.T @ (point - LEFT)
        pixels = p @ np.append(optical, 1)
        u.append(pixels[0] / pixels[2])
        np.testing.assert_allclose(p[:, :3], np.reshape(info.k, (3, 3)))
    assert FOCAL_PX * BASELINE / (u[0] - u[1]) == pytest.approx(2.7)


def test_pixels_and_invalid_frame():
    frame = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    frame[0, :4, :3] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]
    assert mono8(frame)[:4] == bytes([77, 149, 29, 255])
    assert mono8(frame[..., :3]) == mono8(frame)
    assert mono8(frame[::-1, :, 0]) == frame[..., 0][::-1].tobytes()
    for bad in (frame[1:], frame.astype(float), frame[..., :2]):
        with pytest.raises(ValueError):
            mono8(bad)


def test_pair_over_dds(rig):
    bridge, peer, wait = rig
    images, info = [[], []], [[], []]
    for i, topic in enumerate(TOPICS):
        peer.create_subscription(Image, topic + '/image_rect_raw', images[i].append, 5)
        peer.create_subscription(CameraInfo, topic + '/camera_info', info[i].append, 5)
    wait(lambda: all(pub.get_subscription_count() for pub in bridge._info_pub + bridge._image_pub))
    a = np.full((HEIGHT, WIDTH), 42, np.uint8)
    b = np.full_like(a, 217)
    bridge.step(np.zeros(3), np.eye(3))
    with pytest.raises(ValueError):
        bridge.stereo(a, a[:, :-1])
    sent = bridge.stereo(a, b)
    with pytest.raises(ValueError):
        bridge.stereo(a, b)
    wait(lambda: all(images + info))
    for i in [0, 1]:
        image, cal = images[i][0], info[i][0]
        assert image.header == cal.header
        assert cal.header.frame_id == CAMERAS[i]
        assert cal.header.stamp == stamp(1)
        assert (image.height, image.width, image.step) == (HEIGHT, WIDTH, WIDTH)
        assert image.encoding == 'mono8'
        assert bytes(image.data) == sent[i] == [a, b][i].tobytes()
        assert -cal.p[3] / cal.k[0] == pytest.approx(BASELINE if i else 0.)


def test_centered_imu_and_time(rig):
    bridge, peer, wait = rig
    clocks, imu = [], []
    peer.create_subscription(Clock, '/clock', clocks.append, 10)
    peer.create_subscription(Imu, '/camera/camera/imu', imu.append, 10)
    wait(lambda: bridge._clock_pub.get_subscription_count() and bridge._imu_pub.get_subscription_count())
    for i in range(4):
        t = (i + 1) * STEP_NS * 1e-9
        bridge.step(np.array([t * t, 0., .4]), np.eye(3))
    wait(lambda: len(clocks) == 4 and len(imu) == 2)
    assert [msg.clock for msg in clocks] == [stamp(i) for i in range(1, 5)]
    assert [msg.header.stamp for msg in imu] == [stamp(2), stamp(3)]
    a = imu[0].linear_acceleration
    np.testing.assert_allclose([a.x, a.y, a.z], [0., -9.81, 2.], atol=1e-7)
    assert imu[0].orientation_covariance[0] < 0
    assert (stamp(201).sec, stamp(201).nanosec) == (1, STEP_NS)


def test_turn_at_camera_mount(rig):
    bridge, peer, wait = rig
    imu = []
    peer.create_subscription(Imu, '/camera/camera/imu', imu.append, 10)
    wait(lambda: bridge._imu_pub.get_subscription_count())
    for t in (-.005, 0., .005):
        bridge.step(np.zeros(3), Rotation.from_euler('z', .6 * t).as_matrix())
    wait(lambda: len(imu) == 1)
    w = imu[0].angular_velocity
    np.testing.assert_allclose([w.x, w.y, w.z], [0., -.6, 0.], atol=1e-8)
    assert imu[0].linear_acceleration.z == pytest.approx(-LEFT[0] * .6**2, abs=1e-6)


def test_velocity_limits_and_expiry(rig):
    bridge, peer, wait = rig
    command = peer.create_publisher(Twist, '/cmd_vel', 1)
    wait(lambda: command.get_subscription_count())
    message = Twist()
    message.linear.x, message.linear.y, message.angular.z = 2., -.8, 1.
    assert not bridge.command().any()
    command.publish(message)
    wait(lambda: bool(bridge.command().any()))
    np.testing.assert_allclose(bridge.command(), [1., -.5, .75])
    for _ in range(79):
        bridge.step(np.zeros(3), np.eye(3))
    assert bridge.command()[0] == 1.
    bridge.step(np.zeros(3), np.eye(3))
    assert not bridge.command().any()
    command.publish(message)
    wait(lambda: bool(bridge.command().any()))
    message.linear.x = float('nan')
    command.publish(message)
    wait(lambda: not bridge.command().any())
    with pytest.raises(ValueError):
        bridge.step([0., 0., float('nan')], np.eye(3))
    assert bridge.tick == 80


@pytest.mark.parametrize("rig", [("go2", (0., 1.)), ("isaac_h1", (0., 1.))], indirect=True)
def test_optional_goal_in_odometry_frame(rig):
    bridge, peer, wait = rig
    targets, clears = [], []
    peer.create_subscription(Odometry, '/control/target_pose', targets.append, 1)
    peer.create_subscription(Odometry, '/mapping/poi_change', clears.append, 1)
    pub = peer.create_publisher(Odometry, '/slam/odometry_visual', 1)
    wait(lambda: pub.get_subscription_count() and bridge._target_pub.get_subscription_count()
         and bridge._clear_pub.get_subscription_count())
    msg = Odometry()
    msg.header.frame_id = 'world'
    q = msg.pose.pose.orientation
    yaw = Rotation.from_euler('z', np.pi / 2).as_matrix()
    q.x, q.y, q.z, q.w = Rotation.from_matrix(yaw @ BODY_FROM_OPTICAL).as_quat().tolist()
    bridge.tick = 400
    msg.header.stamp = stamp(bridge.tick)
    pub.publish(msg)
    wait(lambda: targets)
    assert targets[0].pose.pose.position.y == 1.0
    # The lens is within either radius. The control center is 30 cm short.
    msg.pose.pose.position.y = .9
    bridge._check_goal(msg)
    msg.pose.pose.position.y = 1.0 if bridge.get_name() == "isaac_go2_bridge" else 1.1
    msg.header.stamp = stamp(299)
    bridge._check_goal(msg)
    assert bridge._goal is not None
    msg.header.stamp = stamp(400)
    pub.publish(msg)
    wait(lambda: clears)
    assert bridge._goal is None and len(targets) == len(clears) == 1


def test_h1_trim_and_limits():
    from tinynav.core.robot_specs import ISAAC_H1_CONFIG as config

    np.testing.assert_allclose(LEFT[:2], [config.camera_x, config.camera_y])
    desired = np.array([1., .4, -.75], dtype=np.float32)
    np.testing.assert_allclose(policy_input(desired, "isaac_h1"),
                               [config.max_linear_vel - .15, 0., -config.max_angular_vel])
    np.testing.assert_allclose(policy_input(-desired, "isaac_h1"), [-.15, 0., .5])
    np.testing.assert_allclose(policy_input(desired, "go2"), [1., .4, -.75])
    np.testing.assert_allclose(policy_input(np.zeros(3), "isaac_h1"), [-.15, 0., 0.])
    with pytest.raises(ValueError):
        policy_input(desired, "unknown")


@pytest.mark.parametrize("robot", ["go2", "isaac_h1"])
def test_tinynav_control_loop(monkeypatch, robot):
    """Real TinyNav controller, local DDS domain, synthetic poses, no hardware."""
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path
    from tinynav.core import robot_specs
    from tinynav.platforms import simulator_control

    config = robot_specs.ISAAC_H1_CONFIG if robot == "isaac_h1" else robot_specs.GO2_CONFIG
    monkeypatch.setattr(simulator_control, "ROBOT_CONFIG", config)

    monkeypatch.delenv("ROS_LOCALHOST_ONLY", raising=False)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    rclpy.init(args=[])
    controller = simulator_control.SimulatorControlNode()
    bridge = IsaacBridge(robot)
    planner = Node("test_local_plan")
    executor = SingleThreadedExecutor()
    for node in (controller, bridge, planner):
        executor.add_node(node)
    publisher = planner.create_publisher(Path, '/planning/trajectory_path', 1)

    def waypoint(point, heading):
        pose = PoseStamped()
        p, q = pose.pose.position, pose.pose.orientation
        p.x, p.y, p.z = point.tolist()
        camera = Rotation.from_euler('z', heading).as_matrix() @ BODY_FROM_OPTICAL
        q.x, q.y, q.z, q.w = Rotation.from_matrix(camera).as_quat().tolist()
        return pose

    def spin_until(condition):
        end = time.monotonic() + 3
        while not condition():
            if time.monotonic() >= end:
                pytest.fail("TinyNav controller did not close the ROS loop")
            executor.spin_once(timeout_sec=.01)

    def plan(start, end, heading, turn=0.):
        bridge._last_command = None
        publisher.publish(Path(poses=[waypoint(start, heading), waypoint(end, heading + turn)]))
        spin_until(lambda: bridge._last_command == bridge.tick)
        return bridge.command()

    try:
        spin_until(lambda: publisher.get_subscription_count() and controller.cmd_pub.get_subscription_count())
        yaw = .72
        rotation = Rotation.from_euler('z', yaw).as_matrix()
        forward = rotation[:, 0]
        position = np.array([.36, -.74, .47])
        goal = position + .4 * forward
        velocity = plan(position, goal, yaw, .23)
        np.testing.assert_allclose(velocity, [.4, 0., .23], atol=1e-6)
        # Re-plan every 200 ms toward a fixed target in a rotated world frame.
        for _ in range(15):
            vx, vy, wz = plan(position, goal, yaw)
            assert vx > 0. and abs(wz) < 1e-5 and vy == 0.
            for _ in range(40):
                position += forward * vx * (STEP_NS * 1e-9)
                bridge.step(position, rotation)
        assert np.linalg.norm(goal - position) < .015
        for _ in range(40):
            bridge.step(position, rotation)
        assert not bridge.command().any()
        rest = [-.15, 0., 0.] if robot == "isaac_h1" else [0., 0., 0.]
        np.testing.assert_allclose(policy_input(bridge.command(), robot), rest)
    finally:
        executor.shutdown()
        for node in (controller, bridge, planner):
            node.destroy_node()
        rclpy.shutdown()

def test_usd_scene_projection():
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from tool.simulator.isaac_go2_scene import Rig, aisle

    stage = Usd.Stage.CreateInMemory()
    aisle(stage)
    mount = Rig(stage)
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    for leaf in ('Floor', 'Crate0', 'Crate1', 'Side1', 'End0'):
        assert stage.GetPrimAtPath('/World/Aisle/' + leaf).HasAPI(UsdPhysics.CollisionAPI)
    for angles in ([0., 0., 0.], [.2, -.05, .3], [-.4, .3, -1.25]):
        pos = np.array([.25, -.17, .48])
        rot = Rotation.from_euler('xyz', angles).as_matrix()
        mount.move(pos, rot)
        for i, path in enumerate(mount.paths):
            c = UsdGeom.Camera.Get(stage, path).GetCamera(Usd.TimeCode.Default())
            frustum = c.frustum
            np.testing.assert_allclose(frustum.position, pos + rot @ [LEFT, RIGHT][i], atol=1e-6)
            view = frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
            p = np.reshape(calibration(i).p, (3, 4))
            for optical in ([.2, .1, 2.], [-.1, -.1, .55], [-.35, .19, 5.]):
                world = pos + rot @ (LEFT + BODY_FROM_OPTICAL @ optical)
                x, y, _ = view.Transform(Gf.Vec3d(*world.tolist()))
                actual = np.array([(x + 1.) * WIDTH / 2., (1. - y) * HEIGHT / 2.])
                expected = p @ np.append(optical, 1.)
                np.testing.assert_allclose(actual, expected[:2] / expected[2], rtol=0., atol=1e-5)


@pytest.mark.parametrize("robot, layers", [("go2", 10), ("isaac_h1", 36)])
def test_planner_vertical_coverage(monkeypatch, robot, layers):
    from tinynav.core import planning_node as planner, robot_specs

    config = robot_specs.ISAAC_H1_CONFIG if robot == "isaac_h1" else robot_specs.GO2_CONFIG
    monkeypatch.setattr(planner, "ROBOT_CONFIG", config)
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF")
    rclpy.init(args=[])
    try:
        node = planner.PlanningNode()
        try:
            assert node.occupancy_grid.shape == (100, 100, layers)
            if robot == "isaac_h1":
                # A flat crate face 2 m away. The top sits 18 cm below the lens.
                # A 10-layer window clips it before the 20 cm wall-span test.
                pose = np.eye(4)
                pose[:3, :3] = BODY_FROM_OPTICAL
                depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
                depth[278:445, 180:390] = 2.
                # Each frame contributes at most 0.1. Occupancy must exceed 0.1.
                for _ in range(2):
                    node.update_occupancy_grid(depth, pose, FOCAL_PX, FOCAL_PX, WIDTH/2, HEIGHT/2)
                mask = planner.build_obstacle_map(node.occupancy_grid, node.origin,
                                                  node.resolution, 0., config.obstacle)
                assert mask[90, 60]  # 2 m forward, 0.5 m left
                assert not mask[:80].any()
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()
