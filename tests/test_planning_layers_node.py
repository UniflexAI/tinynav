"""The planner's grid keeps a wall it has turned away from.

Needs rclpy, so this runs in the device container.
"""
from __future__ import annotations

import unittest

import numpy as np
import rclpy

from tinynav.core import planning_node as pn
from tinynav.core.scan_grid import OCC_FORGET_S

_FX, _CX = 100.0, 4.0
_WALL_M = 1.5


def _camera_facing(x_sign):
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, x_sign], [-x_sign, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T[:3, 3] = [0.0, 0.0, 0.5]
    return T


class LayersNodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A centred grid: one off centre moves when the camera turns, and the wall's voxel
        # index with it.
        rclpy.init(args=['--ros-args', '-p', 'dynamic_source:=detection', '-p', 'local_grid_ahead_m:=0.0'])

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.n = pn.PlanningNode('layers_node_test')

    def tearDown(self):
        self.n.destroy_node()

    def test_a_wall_turned_away_from_is_kept_until_the_grid_forgets_it(self):
        ahead, behind = _camera_facing(1.0), _camera_facing(-1.0)
        wall = np.full((8, 8), _WALL_M, np.float32)
        t = 100.0
        for _ in range(5):
            t += 0.1
            self.n.update_occupancy_grid(wall, ahead, _FX, _FX, _CX, _CX, t)
        v = tuple(np.floor((ahead[:3, 3] + [_WALL_M, 0.0, 0.0] - self.n.origin)
                           / self.n.resolution).astype(int))
        self.assertGreater(self.n.occupancy_grid[v], self.n.obstacle_config.occ_threshold)
        nothing = np.full((8, 8), np.nan, np.float32)
        for _ in range(int(OCC_FORGET_S * 10) - 5):          # looking the other way
            t += 0.1
            self.n.update_occupancy_grid(nothing, behind, _FX, _FX, _CX, _CX, t)
        self.assertGreater(self.n.occupancy_grid[v], self.n.obstacle_config.occ_threshold)
        for _ in range(10):
            t += 0.1
            self.n.update_occupancy_grid(nothing, behind, _FX, _FX, _CX, _CX, t)
        self.assertEqual(self.n.occupancy_grid[v], 0.0)

    def test_a_non_finite_pose_does_not_poison_the_travel_odometer(self):
        wall = np.full((8, 8), _WALL_M, np.float32)
        bad = _camera_facing(1.0)
        bad[0, 3] = np.nan
        for k, T in enumerate((_camera_facing(1.0), bad, _camera_facing(1.0))):
            self.n.update_occupancy_grid(wall, T, _FX, _FX, _CX, _CX, 100.0 + 0.1 * k)
        self.assertTrue(np.isfinite(self.n._travel_m))

    def test_the_grid_is_tri_state(self):
        ahead = _camera_facing(1.0)
        wall = np.full((8, 8), _WALL_M, np.float32)
        t = 100.0
        for _ in range(5):
            t += 0.1
            self.n.update_occupancy_grid(wall, ahead, _FX, _FX, _CX, _CX, t)
        self.assertTrue(set(np.unique(self.n.occupancy_grid)) <= {-0.2, 0.0, 0.2})
        self.assertIn(0.2, self.n.occupancy_grid)

    def test_the_planner_reads_the_columns_of_the_grid_it_publishes(self):
        """The obstacles, the unknown cells and the dynamic ones come from ScanGrid.columns;
        they are what the 3D grid gives, at any camera height."""
        from dataclasses import replace
        wall = np.full((8, 8), _WALL_M, np.float32)
        t, walls = 100.0, 0
        for height in (0.5, 0.5, 0.3, 0.8, 0.8, 0.1):
            T = _camera_facing(1.0)
            T[2, 3] = height
            t += 0.1
            # The image's top row on the optical axis and fy a quarter of fx: the wall
            # reaches 0.4 m under the camera, through a band whose top is only a few cm over
            # it (ObstacleConfig.robot_z_top).
            self.n.update_occupancy_grid(wall, T, _FX, _FX / 4, _CX, 0.0, t)
            self.n.build_obstacle_and_esdf(T)
            grid = self.n.occupancy_grid
            np.testing.assert_array_equal(self.n._obstacles_undilated, pn.build_obstacle_map(
                grid, self.n.origin, self.n.resolution, height,
                replace(self.n.obstacle_config, dilation_cells=0)))
            np.testing.assert_array_equal(self.n.unknown_cells(),
                                          ~np.any(grid != 0.0, axis=2))        # fused is tri-state
            np.testing.assert_array_equal(self.n.dynamic_cells(), self.n._layers.dynamic().any(axis=2))
            walls += int(self.n._obstacles_undilated.any())
        self.assertGreater(walls, 0)

    def test_a_wall_is_a_whole_line_on_the_obstacle_map_at_any_alignment(self):
        """The planner reads columns, so a wall's voxels may each lack a neighbour's walk
        as long as every column across it has some voxel occupied."""
        w, h, f, cx, cy = 544, 640, 302.8, 272.0, 320.0
        wall_x, half_fov_m = 2.5, 2.2
        depth = np.empty((h, w), np.float32)
        fractions = []
        for k in range(10):
            n = pn.PlanningNode(f'wall_alignment_{k}')
            n._grid_ahead_m = 1.5               # the wall is 2.5 m out; a centred 5 m grid ends there
            try:
                T = _camera_facing(1.0)
                T[:3, 3] += [0.005 * k, 0.005 * k, 0.0]
                depth[:] = wall_x - T[0, 3]
                for i in range(2):
                    n.update_occupancy_grid(depth, T, f, f, cx, cy, 100.0 + 0.1 * i)
                n.build_obstacle_and_esdf(T)
                obstacles = n._obstacles_undilated
                res = n.resolution
                ix = int(np.floor((wall_x - n.origin[0]) / res))
                ys = n.origin[1] + (np.arange(obstacles.shape[1]) + 0.5) * res
                inside = np.abs(ys - T[1, 3]) <= half_fov_m
                self.assertGreater(inside.sum(), 40)
                # +-1 cell on purpose: exact-cell matching fails at some alignments, where
                # the wall's face falls in the neighbouring cell.
                present = obstacles[ix - 1:ix + 2, :].any(axis=0)
                fractions.append(float(present[inside].mean()))
            finally:
                n.destroy_node()
        self.assertEqual(fractions, [1.0] * 10)


if __name__ == '__main__':
    unittest.main()
