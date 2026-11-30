"""planning_node --map-only (pilot-nav.json's `local_map`): pilot keeps it resident across
nav on and off. Map only it keeps the grid, the ESDF and the obstacle mask, at most a frame
every MAP_ONLY_PERIOD_S, and has no goal: what comes for one is held, so nothing is planned
and no trajectory goes out. MAP_ONLY_TOPIC false (nav's processes on top of it) and it
takes what it held and plans; true again and it drops its goal -- one process throughout."""
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import rclpy

from tinynav.core import planning_node as pn

GOAL_TOPICS = {'/control/target_pose', '/control/stop_pose', '/mapping/global_plan',
               '/mapping/poi_change'}


@pytest.fixture(scope='module', autouse=True)
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def _topics(node):
    return {s.topic_name for s in node.subscriptions}


def _stamp(t):
    return SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


def _cb(node, topic):
    (sub,) = [s for s in node.subscriptions if s.topic_name == topic]
    return sub.callback


def _odom(x, y):
    m = SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(
        position=SimpleNamespace(x=x, y=y, z=0.0))))
    return m


def _path(*xy):
    return SimpleNamespace(poses=[SimpleNamespace(pose=SimpleNamespace(
        position=SimpleNamespace(x=x, y=y))) for x, y in xy])


def test_map_only_holds_the_goal_and_still_takes_the_frames():
    n = pn.PlanningNode('map_only_test', map_only=True)
    try:
        assert GOAL_TOPICS | {pn.MAP_ONLY_TOPIC} <= _topics(n)
        assert {'/slam/depth', '/slam/odometry_visual'} <= _topics(n)
        _cb(n, '/control/target_pose')(_odom(3.0, 1.0))
        _cb(n, '/mapping/global_plan')(_path((0, 0), (3, 1)))
        _cb(n, '/control/stop_pose')(_odom(2.5, 1.0))
        assert n.target_pose is None
        assert n._global_route_map_xy is None
        assert n._stop_xy is None
    finally:
        n.destroy_node()


def test_nav_on_takes_what_was_held_in_order_and_plans_at_full_rate():
    n = pn.PlanningNode('map_only_switch_test', map_only=True)
    try:
        _cb(n, '/control/target_pose')(_odom(1.0, 0.0))
        _cb(n, '/mapping/poi_change')(_odom(0.0, 0.0))        # clears the first target
        _cb(n, '/control/target_pose')(_odom(3.0, 1.0))      # the leg's
        _cb(n, '/mapping/global_plan')(_path((0, 0), (3, 1)))
        _cb(n, pn.MAP_ONLY_TOPIC)(SimpleNamespace(data=False))
        assert not n._map_only
        assert list(n.target_pose[:2]) == [3.0, 1.0]
        assert n._global_route_map_xy is not None
        assert not n._map_only_skips(_stamp(1.0)) and not n._map_only_skips(_stamp(1.01))
        _cb(n, '/control/target_pose')(_odom(4.0, 0.0))      # driving: taken at once
        assert list(n.target_pose[:2]) == [4.0, 0.0]
    finally:
        n.destroy_node()


def test_nav_off_drops_the_goal_and_holds_again():
    n = pn.PlanningNode('map_only_back_test', map_only=True)
    try:
        _cb(n, pn.MAP_ONLY_TOPIC)(SimpleNamespace(data=False))
        _cb(n, '/control/target_pose')(_odom(3.0, 1.0))
        _cb(n, '/control/stop_pose')(_odom(2.5, 1.0))
        n.last_param = (0.5, 0.1)
        _cb(n, pn.MAP_ONLY_TOPIC)(SimpleNamespace(data=True))
        assert n._map_only
        assert n.target_pose is None and n._stop_xy is None
        assert n.last_param == (0.0, 0.0)
        _cb(n, '/control/target_pose')(_odom(5.0, 0.0))      # late, from the stopped nav
        assert n.target_pose is None
        _cb(n, pn.MAP_ONLY_TOPIC)(SimpleNamespace(data=True))  # said again: nothing
        assert n._map_only
    finally:
        n.destroy_node()


def test_without_it_the_goal_is_taken_as_before_and_the_topic_not_read():
    n = pn.PlanningNode('planner_test', map_only=False)
    try:
        assert GOAL_TOPICS <= _topics(n)
        assert pn.MAP_ONLY_TOPIC not in _topics(n)
        _cb(n, '/control/target_pose')(_odom(3.0, 1.0))
        assert list(n.target_pose[:2]) == [3.0, 1.0]
        assert not n._map_only_skips(_stamp(1.0)) and not n._map_only_skips(_stamp(1.01))
    finally:
        n.destroy_node()


def test_the_command_line_says_it():
    with mock.patch.object(sys, 'argv', ['planning_node.py', pn.MAP_ONLY_ARG]):
        n = pn.PlanningNode('map_only_argv_test')
    try:
        assert n._map_only
    finally:
        n.destroy_node()


def test_map_only_takes_a_frame_every_period():
    n = pn.PlanningNode('map_only_rate_test', map_only=True)
    try:
        p = pn.MAP_ONLY_PERIOD_S
        took = [not n._map_only_skips(_stamp(t))
                for t in (10.0, 10.0 + p / 2, 10.0 + p, 10.0 + 1.5 * p, 10.0 + 2.1 * p)]
        assert took == [True, False, True, False, True]
        assert not n._map_only_skips(_stamp(5.0))      # a stamp going back is taken
    finally:
        n.destroy_node()


def test_map_only_frames_plan_nothing():
    """A frame in map only stops at the goal: the planner's scan is never reached."""
    n = pn.PlanningNode('map_only_frame_test', map_only=True)
    try:
        n.K = None
        n.sync_callback(SimpleNamespace(header=SimpleNamespace(stamp=_stamp(1.0))), None)
        assert n.target_pose is None
    finally:
        n.destroy_node()


def test_pilot_nav_json_declares_the_map_only_set_without_the_controller():
    root = os.path.join(os.path.dirname(__file__), '..')
    provider = json.load(open(os.path.join(root, 'pilot-nav.json')))
    local = provider['local_map']
    assert local == {'planning': [pn.MAP_ONLY_ARG], 'planning_vis': []}
    assert set(local) <= set(provider['processes'])
    assert 'cmd_vel_control' not in local
