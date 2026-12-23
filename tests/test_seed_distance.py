"""seed_distance_grid against KD-tree queries of every voxel, the way generate_occupancy_map used to compute it."""
import unittest

import numpy as np
from scipy.spatial import cKDTree

from tinynav.core.math_utils import seed_distance_grid


def kdtree_distance(seeds, shape, resolution):
    tree = cKDTree(np.unique(seeds, axis=0).astype(np.float64) * resolution)
    points = np.stack(np.meshgrid(*(np.arange(n, dtype=np.float32) * resolution for n in shape), indexing="ij"), -1)
    return tree.query(points.reshape(-1, 3))[0].reshape(shape).astype(np.float32)


class SeedDistanceTest(unittest.TestCase):
    def test_random_grids(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            shape = tuple(int(n) for n in rng.integers(1, 40, 3))
            count = int(rng.integers(1, 30))
            seeds = np.stack([rng.integers(0, n, count) for n in shape], 1)
            np.testing.assert_allclose(seed_distance_grid(seeds, shape, 0.1), kdtree_distance(seeds, shape, 0.1),
                                       atol=1e-5)

    def test_a_route_along_one_axis(self):
        shape = (20, 300, 8)
        seeds = np.stack([np.full(300, 10), np.arange(300), np.full(300, 4)], 1)
        np.testing.assert_allclose(seed_distance_grid(seeds, shape, 0.1), kdtree_distance(seeds, shape, 0.1), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
