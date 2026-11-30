"""planning_node --map-only (pilot-nav.json's `local_map`): pilot runs it, without the
controller, to keep the local map coming while nav is off. It keeps the grid, the ESDF and
the obstacle mask, at most a frame every MAP_ONLY_PERIOD_S, and has no goal: it subscribes
no target, stop pose or route, so nothing is planned and no trajectory goes out."""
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


def test_map_only_subscribes_no_goal_and_still_the_frames():
    n = pn.PlanningNode('map_only_test', map_only=True)
    try:
        assert not _topics(n) & GOAL_TOPICS
        assert {'/slam/depth', '/slam/odometry_visual'} <= _topics(n)
        assert n.target_pose is None
    finally:
        n.destroy_node()


def test_without_it_the_goal_is_subscribed_as_before():
    n = pn.PlanningNode('planner_test', map_only=False)
    try:
        assert GOAL_TOPICS <= _topics(n)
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
