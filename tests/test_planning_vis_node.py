import os
import sys
import types
from dataclasses import replace
from unittest import mock

import numpy as np
from builtin_interfaces.msg import Time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tinynav.core.planning_node import PlanningNode
from tinynav.core import planning_vis_node
from tinynav.core.planning_vis_node import decode_mask, footprint_points
from tinynav.core.robot_specs import ROBOT_CONFIG


class _Capture:
    def publish(self, msg):
        self.msg = msg

    def get_subscription_count(self):
        return 1


def test_mask_arrives_as_planning_holds_it():
    # non-square, so a swapped axis or a row/column-major mix-up shows
    X, Y, Z, resolution = 40, 25, 7, 0.05
    origin = np.array([-1.23, 4.56, -0.35])
    mask = np.random.default_rng(0).random((X, Y)) > 0.7
    planning = types.SimpleNamespace(origin=origin, grid_shape=(X, Y, Z), resolution=resolution,
                                     obstacle_mask_pub=_Capture())
    PlanningNode.publish_obstacle_mask(planning, mask, Time(sec=1))
    got, got_resolution, plane = decode_mask(planning.obstacle_mask_pub.msg)
    assert np.array_equal(got, mask)
    assert got_resolution == resolution
    assert np.allclose(plane, origin + [0.0, 0.0, Z * resolution / 2])


def test_footprint_outlines_the_control_rectangle():
    yaw = 0.7
    T = np.eye(4)
    # camera convention: body z is forward, x is left
    T[:3, :3] = [[np.cos(yaw), 0, -np.sin(yaw)], [np.sin(yaw), 0, np.cos(yaw)], [0, 1, 0]]
    T[:3, 3] = [2.0, -1.0, 0.3]
    pts = footprint_points(T)
    fl, rl, hw = ROBOT_CONFIG.collision_footprint()
    rel = pts - (T[:3, 3] - T[:3, :3] @ ROBOT_CONFIG.cam_offset_3d)
    along, across = rel @ T[:3, 2], rel @ T[:3, 0]
    assert len(pts) == 84
    assert np.isclose(along.max(), fl) and np.isclose(along.min(), -rl) and np.isclose(np.abs(across).max(), hw)
    assert (np.isclose(along, fl) | np.isclose(along, -rl) | np.isclose(np.abs(across), hw)).all()


def test_the_footprint_drawn_is_the_one_checked():
    """At footprint_scale 0.8 the operator sees the 0.8 outline planning checks, around
    the same centre: the camera offset is not the scale's."""
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    body = ROBOT_CONFIG.footprint_from_control()
    with mock.patch.object(planning_vis_node, 'ROBOT_CONFIG',
                           replace(ROBOT_CONFIG, footprint_scale=(1.0, 1.0, 1.0))):
        full = footprint_points(T)
    with mock.patch.object(planning_vis_node, 'ROBOT_CONFIG',
                           replace(ROBOT_CONFIG, footprint_scale=(0.8, 0.8, 0.8))):
        scaled = footprint_points(T)
    center = T[:3, 3] - T[:3, :3] @ ROBOT_CONFIG.cam_offset_3d
    assert np.allclose(full[:, 0].max() - center[0], body[0])
    assert np.allclose(scaled - center, 0.8 * (full - center))
    with mock.patch.object(planning_vis_node, 'ROBOT_CONFIG',
                           replace(ROBOT_CONFIG, footprint_scale=(1.0, 0.6, 0.7))):
        rel = footprint_points(T) - center
    # this T: body forward is world +x, body left is world +y
    assert np.isclose(rel[:, 0].max(), body[0]) and np.isclose(rel[:, 0].min(), -0.6 * body[1])
    assert np.isclose(np.abs(rel[:, 1]).max(), 0.7 * body[2])


def test_the_outline_follows_the_factors_planning_says_it_uses():
    """A map's factors arrive on planning's in-use topics, one per direction; the
    outline is drawn at them, so the operator never sees the rig's outline while
    planning checks the map's."""
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    rig = replace(ROBOT_CONFIG, footprint_scale=(1.0, 1.0, 1.0))
    with mock.patch.object(planning_vis_node, 'ROBOT_CONFIG', rig):
        full = footprint_points(T)
        at = footprint_points(T, scale=(1.0, 0.7, 0.6))
    center = T[:3, 3] - T[:3, :3] @ ROBOT_CONFIG.cam_offset_3d
    fl, rl, hw = ROBOT_CONFIG.footprint_from_control()
    rel = at - center
    assert np.isclose(rel[:, 0].max(), fl) and np.isclose(rel[:, 0].min(), -0.7 * rl)
    assert np.isclose(np.abs(rel[:, 1]).max(), 0.6 * hw)

    vis = types.SimpleNamespace(scale_in_use=None)
    say = planning_vis_node.PlanningVisNode.scale_in_use_callback
    with mock.patch.object(planning_vis_node, 'ROBOT_CONFIG', rig):
        say(vis, 'rear', types.SimpleNamespace(data=float(np.float32(0.7))))
        assert vis.scale_in_use == (1.0, 0.7, 1.0), 'the directions not said yet are the rig\'s'
        say(vis, 'width', types.SimpleNamespace(data=float(np.float32(0.6))))
        assert vis.scale_in_use == (1.0, 0.7, 0.6)
        for not_a_factor in (float('nan'), 0.2, 1.5):
            say(vis, 'width', types.SimpleNamespace(data=not_a_factor))
            assert vis.scale_in_use == (1.0, 0.7, 0.6), not_a_factor

        vis.footprint_pub = types.SimpleNamespace(get_subscription_count=lambda: 1,
                                                  publish=lambda msg: setattr(vis, 'cloud', msg))
        odom = mock.Mock()
        odom.header.stamp = Time(sec=1)
        with mock.patch.object(planning_vis_node, 'msg2np', return_value=(T, None)):
            planning_vis_node.PlanningVisNode.odom_callback(vis, odom)
    drawn = np.array([[p.x, p.y, p.z] for p in vis.cloud.points])
    assert np.allclose(drawn, at, atol=1e-5)
    assert not np.allclose(drawn, full, atol=1e-3)


def _views_of(mask):
    """(height map BGR, occupancy grid values) planning_vis_node publishes for `mask`."""
    from cv_bridge import CvBridge
    planning = types.SimpleNamespace(origin=np.array([-2.5, -2.5, -0.3]), grid_shape=mask.shape + (14,),
                                     resolution=0.05, obstacle_mask_pub=_Capture())
    PlanningNode.publish_obstacle_mask(planning, mask, Time(sec=1))
    vis = types.SimpleNamespace(height_map_pub=_Capture(), occupancy_grid_pub=_Capture(), grid_sub=None,
                                bridge=CvBridge(), publish_clouds=lambda: None)
    planning_vis_node.PlanningVisNode.mask_callback(vis, planning.obstacle_mask_pub.msg)
    img = vis.bridge.imgmsg_to_cv2(vis.height_map_pub.msg)
    grid = np.frombuffer(bytes(vis.occupancy_grid_pub.msg.data), np.int8).reshape(mask.shape, order='F')
    return img, grid


def test_an_empty_mask_shows_no_obstacle_at_the_corner():
    """No obstacle: the height map is the far colour all over, the occupancy grid zero all over."""
    import cv2
    img, grid = _views_of(np.zeros((100, 100), bool))
    assert (img == cv2.applyColorMap(np.full((1, 1), 255, np.uint8), cv2.COLORMAP_JET)[0, 0]).all()
    assert (grid == 0).all()


def test_one_obstacle_shows_where_it_is():
    mask = np.zeros((100, 100), bool)
    mask[40, 70] = True
    img, grid = _views_of(mask)
    assert grid[40, 70] == 100 and (grid > 0).sum() > 1 and len(np.unique(img.reshape(-1, 3), axis=0)) > 1


if __name__ == "__main__":
    test_mask_arrives_as_planning_holds_it()
    test_footprint_outlines_the_control_rectangle()
    test_the_footprint_drawn_is_the_one_checked()
    test_the_outline_follows_the_factors_planning_says_it_uses()


def test_height_map_and_grid_at_most_every_vis_period():
    class Pub:
        def __init__(self):
            self.sent = 0

        def get_subscription_count(self):
            return 1

        def publish(self, _msg):
            self.sent += 1

    X, Y, Z, resolution = 20, 20, 4, 0.05
    planning = types.SimpleNamespace(origin=np.zeros(3), grid_shape=(X, Y, Z), resolution=resolution,
                                     obstacle_mask_pub=_Capture())
    node = types.SimpleNamespace(height_map_pub=Pub(), occupancy_grid_pub=Pub(), grid_sub=None,
                                 made_at=None, mask=None, grid_msg=None,
                                 bridge=planning_vis_node.CvBridge(), voxels_pub=Pub(), voxels_esdf_pub=Pub())
    node.publish_clouds = lambda: None
    for t in (0.0, 0.1, 0.25, 0.3, 0.5):
        PlanningNode.publish_obstacle_mask(planning, np.zeros((X, Y), bool),
                                           Time(sec=int(t), nanosec=int(round(t % 1 * 1e9))))
        planning_vis_node.PlanningVisNode.mask_callback(node, planning.obstacle_mask_pub.msg)
    assert (node.height_map_pub.sent, node.occupancy_grid_pub.sent) == (3, 3)   # 0.0, 0.25, 0.5

