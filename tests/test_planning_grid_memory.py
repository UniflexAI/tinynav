"""What the grid counts as seen (unknown_cells), which backing is held to.

Needs rclpy, so this runs in the device container.
"""
from __future__ import annotations

import unittest

import numpy as np
import rclpy

from tinynav.core import planning_node as pn

#: 8 x 8 pixels, every 4th sampled: the centre one looks straight down the optical axis.
_FX, _CX = 100.0, 4.0
_WALL_M = 2.5


def _camera_facing_world_x():
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T[:3, 3] = [0.0, 0.0, 0.5]
    return T


class GridMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.n = pn.PlanningNode('grid_memory_test')
        self.T = _camera_facing_world_x()
        self.wall = np.full((8, 8), _WALL_M, np.float32)
        self.n.update_occupancy_grid(np.zeros((8, 8), np.float32), self.T, _FX, _FX, _CX, _CX)

    def tearDown(self):
        self.n.destroy_node()

    def _voxel(self, offset):
        return tuple(np.floor((self.T[:3, 3] + offset - self.n.origin)
                              / self.n.resolution).astype(int))

    def _frames(self, k):
        for _ in range(k):
            self.n.update_occupancy_grid(self.wall, self.T, _FX, _FX, _CX, _CX)

    def test_unknown_is_what_no_ray_has_crossed(self):
        self._frames(1)
        unknown = self.n.unknown_cells()
        ahead, behind = self._voxel(np.array([1.5, 0.0, 0.0])), self._voxel(np.array([-1.6, 0.0, 0.0]))
        self.assertFalse(unknown[ahead[:2]], 'the optical axis was looked down')
        self.assertTrue(unknown[behind[:2]], 'behind the camera, past the body, nothing was')

    def test_the_floor_the_body_stands_on_is_known_though_never_seen(self):
        centre = self.n.camera_to_robot_center(self.T)
        under = self._voxel(centre - self.T[:3, 3])
        self._frames(1)
        self.assertFalse(self.n.unknown_cells()[under[:2]])


if __name__ == '__main__':
    unittest.main()
