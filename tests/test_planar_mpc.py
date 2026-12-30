import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tinynav.platforms.planar_mpc import planar_mpc


def arc(v, w, dt=1.0, pitch=0.0, yaw=0.0):
    t = dt * np.arange(4)
    angle = yaw + w * t
    poses = np.repeat(np.eye(4)[None], len(t), axis=0)
    turn = Rotation.from_euler("z", angle[:, None])
    poses[:, :3, :3] = (turn * Rotation.from_euler("y", pitch)).as_matrix()
    if w:
        poses[:, 0, 3] = v * (np.sin(angle) - np.sin(yaw)) / w
        poses[:, 1, 3] = v * (np.cos(yaw) - np.cos(angle)) / w
    else:
        poses[:, 0, 3] = v * t * np.cos(yaw)
        poses[:, 1, 3] = v * t * np.sin(yaw)
    return poses


class PlanarMPCTest(unittest.TestCase):
    def test_flattened_straight_path(self):
        pitch = np.deg2rad(15)
        # The planner already projected a 1 m/s step into XY.
        v = np.cos(pitch)
        path = arc(v, 0, pitch=pitch)
        old = path[0, :3, 0] @ (path[1, :3, 3] - path[0, :3, 3])
        self.assertAlmostEqual(old, 0.933012702)
        np.testing.assert_allclose(planar_mpc(path, 1, 1, 0.75), (v, 0), atol=1e-12)

    def test_turns_crossing_pi_and_world_offset(self):
        for yaw, w in ((3.1, 0.48), (-3.1, -0.48)):
            path = arc(0.61, w, dt=0.5, pitch=-0.3, yaw=yaw)
            path[:, :3, 3] += [42, -108, 7]
            for n in (2, 3, 4):
                np.testing.assert_allclose(planar_mpc(path[:n], 0.5, 1, 0.75), (0.61, w))

    def test_stop_reverse_and_pivot(self):
        for v, w in ((0, 0), (-0.3, 0), (0, -0.5), (0, 0.6)):
            np.testing.assert_allclose(planar_mpc(arc(v, w), 1, 1, 0.75), (v, w), atol=1e-12)

    def test_future_sample_matters(self):
        path = arc(0.4, 0)[:3]
        path[2, 0, 3] = 0.9
        # (a-.4)^2 + (a+b-.9)^2 + .25*(a-b)^2 is minimal at a=19/45.
        self.assertAlmostEqual(planar_mpc(path, 1, 1, 0.75)[0], 19 / 45)

    def test_horizon_constraints_affect_first_move(self):
        path = arc(0.4, 0)[:3]
        path[2, 0, 3] = 1.6
        # Second control saturates at .7. Re-optimize the first with that constraint.
        self.assertAlmostEqual(planar_mpc(path, 1, 0.7, 0.75)[0], 1.475 / 2.25)
        np.testing.assert_allclose(planar_mpc(arc(-2, -1), 1, 1, 0.75), (-1, -0.75))

    def test_degenerate_projections_stop(self):
        invalid = arc(1, 0)
        invalid[2, 0, 3] = np.nan
        for path in (invalid, arc(1, 0, pitch=np.pi / 2), arc(1, np.pi)):
            self.assertEqual(planar_mpc(path, 1, 1, 0.75), (0, 0))


if __name__ == "__main__":
    unittest.main()
