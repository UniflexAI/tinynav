"""The lift of a tracked instance to the world by its class: a person's disc behind their surface,
a rigid object's footprint box completed to its prior on the side the camera cannot see.

Scenes are ray-cast in the world: a camera 0.5 m up looking along +x, an upright box or cylinder on
the floor, the instance mask exactly its pixels.
"""
import unittest

import numpy as np

from tinynav.core import mover_classes as mc
from tinynav.core import mover_lift
from tinynav.core.mover_lift import _quantiles, depth_sigma, fit_footprint

W, H = 320, 240
K = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])
T = np.eye(4)
T[:3, :3] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]     # optical z along world +x
T[:3, 3] = [0.0, 0.0, 0.5]
ID = 3


def _rays():
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
    return d_cam @ T[:3, :3].T            # world direction per pixel; its optical z is 1, so t is depth


def _scene(t):
    """(instances, ID, depth, K, T) of a hit distance per pixel (inf where nothing)."""
    hit = np.isfinite(t)
    depth = np.where(hit, t, np.nan).astype(np.float32)
    inst = np.where(hit, ID, 0).astype(np.uint8)
    return inst, ID, depth, K, T


def render_box(center, size, yaw):
    """An upright box of `size` (l, w, h) on the floor, centred at world `center` (x, y), its length along `yaw`."""
    d = _rays()
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])           # box axes as columns
    o = (T[:3, 3] - [center[0], center[1], size[2] / 2]) @ R
    db = d @ R
    half = np.asarray(size) / 2
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (-half - o) / db, (half - o) / db
    tn, tf = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    return _scene(np.where((tn <= tf) & (tn > 0), tn, np.inf))


def render_cylinder(center, r, h):
    d = _rays()
    o = T[:3, 3] - [center[0], center[1], 0.0]
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = 2 * (o[0] * d[..., 0] + o[1] * d[..., 1])
    c = o[0] ** 2 + o[1] ** 2 - r ** 2
    disc = b * b - 4 * a * c
    with np.errstate(invalid='ignore'):
        t = (-b - np.sqrt(disc)) / (2 * a)
    z = o[2] + t * d[..., 2]
    return _scene(np.where((disc > 0) & (t > 0) & (z >= 0) & (z <= h), t, np.inf))


def l_shape_points(center, size, yaw, n=400, seed=0):
    """Points on the two sides of a rectangle's footprint facing the origin, 1 cm noise."""
    rng = np.random.default_rng(seed)
    u, v = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    c = np.asarray(center, float)
    su = -np.sign(c @ u) or 1.0          # the sides facing the origin
    sv = -np.sign(c @ v) or 1.0
    a = rng.uniform(-0.5, 0.5, n)[:, None]
    side_u = c + sv * size[1] / 2 * v + a * size[0] * u   # the long side, along u
    side_v = c + su * size[0] / 2 * u + a * size[1] * v
    return np.vstack([side_u, side_v]) + rng.normal(0, 0.01, (2 * n, 2))


def mod_pi_err(a, b):
    return abs(np.angle(np.exp(2j * (a - b)))) / 2


class FootprintTest(unittest.TestCase):
    def test_a_frame_s_depth_view_lifts_the_same(self):
        """The depth's validity taken once a frame (depth_view) lifts every instance as before."""
        inst, i, depth, _, _ = render_box((2.5, 0.0), (0.7, 0.3, 0.4), np.pi / 2)
        a = mover_lift.lift(inst, i, depth, K, T, mc.spec('quadruped'))
        b = mover_lift.lift(inst, i, depth, K, T, mc.spec('quadruped'), view=mover_lift.depth_view(inst, depth))
        np.testing.assert_allclose(a.xy, b.xy)
        np.testing.assert_allclose(a.size, b.size)
        self.assertEqual(a.n_points, b.n_points)

    def test_footprint_yaw_of_an_l_shape(self):
        for yaw in (0.3, 1.0, 2.5):
            fp = fit_footprint(l_shape_points(center=(3.0, 1.0), size=(1.2, 0.5), yaw=yaw))
            self.assertTrue(fp.yaw_reliable)
            self.assertLess(mod_pi_err(fp.yaw, yaw), np.deg2rad(3), yaw)
            self.assertGreaterEqual(fp.size[0], fp.size[1])


class LiftTest(unittest.TestCase):
    def test_a_person_lands_behind_their_surface(self):
        lift = mover_lift.lift(*render_box((2.15, 0.0), (0.3, 0.5, 1.7), 0.0), mc.spec('person'))
        self.assertAlmostEqual(lift.xy[0], 2.0 + 0.15, delta=0.02)    # surface at 2.0 m, half of w=0.3
        self.assertAlmostEqual(lift.xy[1], 0.0, delta=0.02)
        self.assertAlmostEqual(lift.sigma, depth_sigma(2.0), delta=0.005)
        np.testing.assert_allclose(lift.size, mc.spec('person').size[:2] + (1.7,), atol=0.06)

    def test_a_quadruped_seen_side_on_is_as_long_as_seen_and_at_least_along_deep(self):
        lift = mover_lift.lift(*render_box((2.5, 0.0), (0.7, 0.3, 0.4), np.pi / 2), mc.spec('robot dog'))
        # The 5-95 % quantiles of an evenly seen face are 90 % of it.
        np.testing.assert_allclose(lift.size[:2], [0.9 * 0.7, mover_lift.ALONG_RAY_M], atol=0.05)
        self.assertAlmostEqual(lift.xy[0], 2.35 + mover_lift.ALONG_RAY_M / 2, delta=0.05)  # behind the face
        self.assertLess(mod_pi_err(lift.yaw, np.pi / 2), np.deg2rad(5))
        self.assertAlmostEqual(lift.z, 0.2, delta=0.05)

    def test_a_flat_face_is_not_completed_to_a_class_prior(self):
        # A car's back, 1.8 m wide, 3 m ahead: it is as long as the camera saw, not the 4.5 m a car is.
        lift = mover_lift.lift(*render_box((3.01, 0.0), (0.02, 1.8, 1.5), 0.0), mc.spec('car'))
        np.testing.assert_allclose(lift.size[:2], [0.9 * 1.8, mover_lift.ALONG_RAY_M], atol=0.1)
        self.assertAlmostEqual(lift.xy[0], 3.0 + mover_lift.ALONG_RAY_M / 2, delta=0.05)

    def test_a_box_class_is_sized_by_what_was_seen_not_by_its_class(self):
        scene = render_box((2.5, 0.0), (0.7, 0.3, 0.4), np.pi / 2)
        a, b = (mover_lift.lift(*scene, mc.spec(c)) for c in ('robot dog', 'motorcycle'))
        np.testing.assert_allclose(a.size, b.size)
        np.testing.assert_allclose(a.xy, b.xy)

    def test_a_round_footprint_is_deepened_along_the_ray(self):
        lift = mover_lift.lift(*render_cylinder((3.0, 1.0), 0.2, 0.5), mc.spec('wheeled robot'))
        self.assertFalse(lift.yaw_reliable)
        # Its side along the line of sight is ALONG_RAY_M; the wider one, across it, is its length.
        self.assertAlmostEqual(lift.size[1], mover_lift.ALONG_RAY_M, places=6)
        self.assertLess(mod_pi_err(lift.yaw, np.arctan2(1.0, 3.0) + np.pi / 2), np.deg2rad(8))
        surface = np.hypot(3.0, 1.0) - 0.2
        self.assertGreater(np.hypot(*lift.xy), surface + 0.1)           # behind the near arc

    def test_completion_across_the_line_of_sight_does_not_flip_with_a_step_aside(self):
        # A 3 m vehicle side-on at 4 m: its unseen width lies along the ray, its length across it,
        # where "away from the camera" has no side. Two centimetres must not move it a metre.
        ys = [mover_lift.lift(*render_box((4.0, y), (3.0, 0.5, 1.4), np.pi / 2), mc.spec('car')).xy[1]
              for y in (-0.02, 0.02)]
        self.assertLess(abs(ys[1] - ys[0]), 0.1)

    def test_too_few_points_is_none(self):
        inst, _, depth, K_, T_ = render_box((2.15, 0.0), (0.3, 0.5, 1.7), 0.0)
        self.assertIsNone(mover_lift.lift(inst, 9, depth, K_, T_, mc.spec('person')))


class TestQuantiles(unittest.TestCase):
    def test_matches_np_quantile_exactly(self):
        rng = np.random.default_rng(0)
        for shape in [(7,), (18, 999), (3, 2), (5, 1)]:
            a = rng.normal(size=shape)
            for q in [(0.01, 0.99), (0.0, 1.0), (0.05, 0.5, 0.95)]:
                got = _quantiles(a, q)
                for qi, g in zip(q, got):
                    np.testing.assert_array_equal(g, np.quantile(a, qi, axis=-1))


if __name__ == '__main__':
    unittest.main()
