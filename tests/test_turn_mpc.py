"""Offline Web turn regressions. No ROS graph or simulator process required."""

from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid, Path
from scipy.spatial.transform import Rotation

from tinynav.core.robot_specs import B2_CONFIG
from tinynav.platforms import simulator_control as control
from tinynav.platforms.turn_mpc import turn_budget, turn_rate
from tool.simulator.planning_scene import SimObject, make_camera_pose, robot_hits_objects

FOOTPRINT = B2_CONFIG.footprint_from_control()
ORIGIN = np.array([-2.5, -2.5])


@pytest.fixture
def node(monkeypatch):
    monkeypatch.setattr(control, "ROBOT_CONFIG", B2_CONFIG)
    for method in ("__init__", "create_publisher", "create_subscription"):
        monkeypatch.setattr(control.Node, method, lambda *args: None)
    return control.SimulatorControlNode()


def messages(xy, yaw, rate, cells, velocity=0.0):
    path, mask = Path(), OccupancyGrid()
    path.header.frame_id = "world"
    mask.header.frame_id = "world"
    mask.info.width = mask.info.height = 100
    mask.info.resolution = 0.05
    mask.info.origin.position.x, mask.info.origin.position.y = ORIGIN
    mask.info.origin.orientation.w = 1.0
    mask.data = (cells * 100).astype(np.int8).ravel(order="F").tolist()
    pos = np.array(xy, dtype=float)
    for i in range(31):
        yaw += rate * 0.1
        matrix = make_camera_pose(pos, np.degrees(yaw), mount_height=0.45)
        pos += 0.1 * velocity * matrix[:2, 2]
        if i % 10 == 0:
            t = PoseStamped(header=path.header)
            t.pose.position.x, t.pose.position.y = pos
            t.pose.position.z = 0.45
            q = t.pose.orientation
            q.x, q.y, q.z, q.w = (-1)**(i // 10) * Rotation.from_matrix(matrix[:3, :3]).as_quat()
            path.poses.append(t)
    return path, mask


@pytest.mark.parametrize("sign", [1, -1])
def test_b2_column(node, sign):
    xy = np.array([0.005, sign * 0.005])
    start = -sign * np.pi / 4
    column = SimObject("column", "box", (0.275, sign * 0.275, 0.45), (0.05, 0.05, 0.9))
    ix, iy = np.indices((100, 100))
    cells = abs(ix - 55) + abs(iy - (55 if sign == 1 else 44)) <= 2

    def hit(angle):
        return robot_hits_objects(xy, np.degrees(start + sign * angle), asdict(B2_CONFIG), [column])

    assert hit(9 * 0.125 * 0.75)
    # First inflated-cell contact: (0.39 cos(a) - 0.10 sin(a)) / sqrt(2) = 0.25.
    contact = np.arccos(0.25 * np.sqrt(2) / np.hypot(0.39, 0.10)) - np.arctan2(0.10, 0.39)

    def run(predict):
        angle, speeds = 0.0, []
        for frame in range(120):
            yaw = start + sign * angle
            observed = cells if frame < 62 else np.zeros_like(cells)
            path, mask = messages(xy, yaw, sign * 0.75, observed)
            budget = turn_budget(xy, yaw, sign * 0.75, FOOTPRINT, cells, ORIGIN, mask.info.resolution)
            limit = min(0.75, budget / 0.2)
            cmd = node.step_command(path, mask)
            assert cmd.linear.x == 0
            speed = sign * cmd.angular.z if predict else limit
            assert 0 <= speed <= limit + 1e-8
            speeds.append(speed)
            angle += speed * 0.125
            assert angle < contact and not hit(angle)
        assert speeds[-1] == 0
        return angle, np.sum(np.diff(speeds) ** 2)

    progress, braking = run(True)
    greedy, abrupt = run(False)
    assert progress >= max(0.75 * contact, greedy - 0.05 * contact)
    assert braking <= 0.85 * abrupt


@pytest.mark.parametrize("velocity,rate", [(0, 0), (0, 0.75), (0, -0.75), (0.5, 0), (-0.3, 0), (0.5, 0.5),
                                          (1 / 6, 0.75), (0.16, 0.75)])
def test_clear_path(node, velocity, rate):
    path, mask = messages([0.3, -0.1], 3.0, rate, np.zeros((100, 100)), velocity)
    cmd = node.step_command(path, mask)
    old = node.path_command(path)
    assert cmd.linear.x == pytest.approx(old.linear.x)
    assert cmd.angular.z == old.angular.z


def test_invalid_observation(node):
    path, mask = messages([0, 0], 0, 0.75, np.zeros((100, 100)))
    mask.header.stamp.nanosec = 1
    assert node.step_command(path, mask) == Twist()
    mask.header.stamp.nanosec = 0
    mask.data[0] = -1
    assert node.step_command(path, mask) == Twist()
    mask.data[0] = 0
    path.poses[2].pose.orientation.w = float("nan")
    assert node.step_command(path, mask) == Twist()
    path.poses[2].pose.orientation = PoseStamped().pose.orientation
    assert node.step_command(path, mask) == Twist()


def test_grid_boundary_and_sweep():
    cells = np.zeros((100, 100), dtype=bool)
    cells[60, 55] = True  # closed edge contact at y = 0.25
    assert turn_budget([0, 0], 0, -0.75, FOOTPRINT, cells, ORIGIN, 0.05) == 0
    cells[:] = False
    assert turn_budget([2, 0], 0, 0.75, FOOTPRINT, cells, ORIGIN, 0.05) == 0
    assert turn_rate(-0.75, 0) == 0


def test_corner_hits_only_inside_sweep():
    xy = [-0.0035, 0.025]
    cells = np.zeros((100, 100), dtype=bool)
    cells[62, 50] = True
    box = SimObject("cell", "box", (0.625, 0.025, 0.45), (0.05, 0.05, 0.9))
    mid = -np.arctan2(0.25, 0.55)
    hits = [robot_hits_objects(xy, np.degrees(mid + a), asdict(B2_CONFIG), [box])
            for a in (-0.1875, 0, 0.1875)]
    assert hits == [False, True, False]
    budget = turn_budget(xy, mid - 0.1875, 0.75, FOOTPRINT, cells, ORIGIN, 0.05)
    assert 0 < budget < 0.1875


def test_static_memory_and_relocation(node):
    cells = np.zeros((100, 100), bool)
    cells[55, 55] = cells[0, 99] = True
    xy = [0.005, 0.005]
    for frame, rate in enumerate((0.75, 0.0, -0.75, 0.75)):
        path, mask = messages(xy, 0, rate, cells)
        if frame:
            mask.info.origin.position.x += 0.15
            mask.info.origin.position.y -= 0.10
        assert node.step_command(path, mask) == Twist()
        if frame:
            assert not any(mask.data)
            assert np.argwhere(node.turn_history[1]).tolist() == [[52, 57]]
        cells[:] = False
    path, mask = messages([0.1, 0.0], 0, 0.75, cells)
    assert node.step_command(path, mask).angular.z == pytest.approx(0.75)


@pytest.mark.parametrize("velocity", [1.1e-5, 2e-5, 1e-4, 0.05])
def test_subcell_arc_preserves_column(node, velocity):
    ix, iy = np.indices((100, 100))
    column = abs(ix - 55) + abs(iy - 55) <= 2
    empty = np.zeros_like(column)
    xy = [0.005, 0.005]
    assert node.step_command(*messages(xy, -0.075, 0.75, column)) == Twist()
    # Keep the first pose fixed despite the initial 0.1 s translation.
    start = [xy[0] - 0.1 * velocity, xy[1]]
    arc = node.step_command(*messages(start, -0.075, 0.75, empty, velocity))
    remembered = node.turn_history[1].copy()
    turn = node.step_command(*messages(xy, -0.075, 0.75, empty))
    assert (arc, turn) == (Twist(), Twist())
    np.testing.assert_array_equal(remembered, column)


@pytest.mark.parametrize("velocity", [0.0, 1e-6, 1.01])
def test_invalid_chords(node, velocity):
    path, mask = messages([0, 0], -0.075, 0.75, np.zeros((100, 100)), velocity)
    if velocity == 0:
        for offsets in ([0, 1, 0, 1], [0, 1, 2, 3]):
            for pose, offset in zip(path.poses, offsets):
                pose.pose.position.y = 0.02 * offset
            assert node.step_command(path, mask) == Twist()
    else:
        assert node.step_command(path, mask) == Twist()


@pytest.fixture
def web_sim(monkeypatch):
    from tool.simulator import ros_planning_web as web

    monkeypatch.setenv("TINYNAV_WEB_TURN_MPC", "1")
    monkeypatch.setattr(web, "PROCS", [])
    monkeypatch.setattr(web, "time", Mock(monotonic=Mock(return_value=1000.0)))
    for method in ("__init__", "create_subscription", "create_timer"):
        monkeypatch.setattr(web.Node, method, lambda *args: None)
    monkeypatch.setattr(web.Node, "create_publisher", lambda *args: Mock())
    clock = Mock()
    clock.now().to_msg.side_effect = [Time(sec=i) for i in range(1, 10)]
    monkeypatch.setattr(web.Node, "get_clock", lambda self: clock)
    monkeypatch.setattr(web, "render_depth", lambda *args, **kwargs: np.zeros((2, 2), np.float32))
    node = web.RosPlanningSimNode()
    monkeypatch.setattr(web, "SIM_NODE", node)
    node.config["objects"] = []
    return web


def test_observation_commit_and_deadline(web_sim, monkeypatch):
    node = web_sim.SIM_NODE
    convert = node.bridge.cv2_to_imgmsg

    def reset(*args, **kwargs):
        node.set_config(node.config, reset=True)
        return convert(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(node.bridge, "cv2_to_imgmsg", reset)
        node.tick()
    assert node.step_stamp is None
    node.depth_pub.publish.assert_not_called()
    node.target_pub.publish.assert_not_called()
    node.tick()
    cmd = TwistStamped()
    cmd.header.stamp = node.step_stamp
    cmd.twist.linear.x = 0.25
    node.step_callback(cmd)
    node.step_callback(TwistStamped(header=cmd.header))
    web_sim.time.monotonic.return_value = 1000.2
    node.tick()
    assert node.control_xy[0] == pytest.approx(0.05)
    node.step_callback(cmd)  # Previous stamp cannot authorize another step.
    web_sim.time.monotonic.return_value = 1000.325
    node.tick()
    cmd.header.stamp = node.step_stamp
    node.step_callback(cmd)
    web_sim.time.monotonic.return_value = 1000.526
    node.tick()
    assert node.control_xy[0] == pytest.approx(0.05)


def test_scene_changes_restart_only_active_children(web_sim, monkeypatch):
    web = web_sim
    node = web.SIM_NODE
    started = []

    def spawn(args, cwd, env):
        started.append((args[3], env["ROBOT_TYPE"]))
        proc = Mock(args=args)
        proc.poll.return_value = None
        proc.terminate.side_effect = lambda: setattr(proc.poll, "return_value", 0)
        return proc

    monkeypatch.setattr(web, "subprocess", Mock(Popen=spawn))
    monkeypatch.setattr(web, "_LAST_PLANNING_RESET", 0.0)
    monkeypatch.setattr(web, "resolve_map_path", lambda *args: "fixture")
    monkeypatch.setattr(web, "map_config_for_path", lambda *args: dict(web.default_config("go2"), objects=[]))
    web.load_map(web.LoadMapRequest(map_name="fixture"))
    assert not started
    web.start_ros_loop()
    web.update_config(web.RunRequest(config=web.default_config("b2")))
    node.set_config(dict(node.config, target=[1, 0, 0]))
    node.set_config(dict(node.config, objects=[]))
    loaded = web.load_map(web.LoadMapRequest(map_name="fixture"))
    assert loaded["config"]["robot"]["name"] == "b2"
    assert started == [(script, name) for name in ("go2", "b2", "b2", "b2") for script in web.CHILD_SCRIPTS]
