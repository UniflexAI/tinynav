"""Mover tracks (mover_tracker) and how the planner keeps rows off their forecasts.

The planner parts need rclpy, so this runs in the device container.
"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import rclpy

from tinynav.core import mover_classes as mc
from tinynav.core import mover_tracker as mt
from tinynav.core import planning_node as pn
from std_msgs.msg import String

from tinynav.core.mover_lift import Lift, depth_sigma
from tinynav.core.movers_msg import MoversFrame, encode
from tinynav.core.occupancy_layers import HIT, LOST_HOLD_S, OUT, THROUGH
from tinynav.core.robot_specs import B2_CONFIG, GO2_CONFIG, G1_CONFIG

DT = 0.1


def _seen(v):
    return lambda xy: np.full(len(xy), v, np.int8)


def _obs(x, y, sigma=0.05, cls='person'):
    lift = Lift(np.array([x, y], float), 0.9, sigma, np.array(mc.spec(cls).size), 0.0, False, 100)
    return mt.Obs(lift, cls, 0.9)


def _run(f, frames, t0=0.0, sigma=0.05, vis=OUT):
    """Feed `f` (a MoverFilter) one frame per {track id: (x, y)} of `frames`, every DT s."""
    t = t0
    for frame in frames:
        f.step(t, {i: _obs(x, y, sigma) for i, (x, y) in frame.items()}, _seen(vis))
        t += DT
    return t


def _feed(node, frames):
    """Filter `frames` as mover_node would and hand the planner the movers it publishes, stamped
    with the last frame's time."""
    f = mt.MoverFilter()
    t = _run(f, frames) - DT
    node._on_movers(String(data=encode(MoversFrame(stamp=t, pub_wall=0.0, movers=f.movers(), timing={}))))
    return t


class FilterTest(unittest.TestCase):
    def test_a_walker_is_forecast_along_its_way(self):
        f = mt.MoverFilter()
        rng = np.random.default_rng(0)
        _run(f, [{1: (2.0 + 1.0 * k * DT + rng.normal(0, 0.03), 1.0 + rng.normal(0, 0.03))} for k in range(30)])
        (m,) = [m for m in f.movers() if m.confirmed]
        np.testing.assert_allclose([m.vx, m.vy], [1.0, 0.0], atol=0.15)
        centers, radii = mt.forecast(f.movers(), np.array([0.0, 1.0]), 0.0)
        np.testing.assert_allclose(centers[0, 1], [2.0 + 2.9 + 1.0, 1.0], atol=0.2)
        self.assertGreater(radii[0, 1], radii[0, 0])

    def test_a_single_detection_is_never_forecast(self):
        f = mt.MoverFilter()
        _run(f, [{1: (1.0, 1.0)}, {}, {}])
        self.assertEqual(f.confirmed(), [])
        self.assertEqual(f.movers(), [])
        self.assertEqual(mt.forecast(f.movers(), np.array([0.0]), 0.0)[0].shape, (0, 1, 2))

    def test_someone_out_of_view_is_held_where_they_stood_then_let_go(self):
        self.assertEqual(mt.COAST_MAX_S, LOST_HOLD_S)
        f = mt.MoverFilter()
        t = _run(f, [{1: (1.0, -0.8)}] * 20)
        t = _run(f, [{}] * 6, t0=t, vis=OUT)
        _, r_then = mt.forecast(f.movers(), np.array([0.0]), 0.0)
        t = _run(f, [{}] * 2, t0=t, vis=OUT)                      # 0.8 s out of view
        (m,) = f.movers()
        self.assertLess(np.hypot(m.x - 1.0, m.y + 0.8), 0.05)
        _, radii = mt.forecast(f.movers(), np.array([0.0, 3.0]), 0.0)
        np.testing.assert_allclose(radii[0], r_then[0, 0])
        self.assertLess(radii[0, 0], mc.spec('person').radius + 0.1)
        _run(f, [{}] * 4, t0=t, vis=OUT)                              # past LOST_HOLD_S
        self.assertEqual(f.movers(), [])

    def test_someone_who_walked_out_of_view_is_held_where_last_seen(self):
        f = mt.MoverFilter()
        t = _run(f, [{1: (2.0 + 1.0 * k * DT, 1.0)} for k in range(15)])
        _run(f, [{}] * 8, t0=t, vis=OUT)                              # frozen, within the hold
        (m,) = f.movers()
        np.testing.assert_allclose([m.x, m.y, m.vx, m.vy], [3.4, 1.0, 0.0, 0.0], atol=0.05)
        centers, radii = mt.forecast(f.movers(), np.array([0.0, 3.0]), 0.0)
        np.testing.assert_allclose(centers[0, 1], centers[0, 0])
        self.assertAlmostEqual(radii[0, 1], radii[0, 0])

    def test_seen_past_it_is_gone_but_hit_undetected_it_stays(self):
        f = mt.MoverFilter()
        t = _run(f, [{1: (1.0, -0.8)}] * 10)
        t = _run(f, [{}] * 5, t0=t, vis=HIT)
        self.assertEqual(len(f.confirmed()), 1)
        _run(f, [{}] * mt.SEEN_ABSENT_FRAMES, t0=t, vis=THROUGH)
        self.assertEqual(f.movers(), [])

    def test_a_frame_without_a_mask_only_coasts(self):
        f = mt.MoverFilter()
        t = _run(f, [{1: (1.0, -0.8)}] * 10)
        for k in range(10):
            f.step(t + k * DT, None, _seen(THROUGH))
        self.assertEqual(len(f.confirmed()), 1)

    def test_an_id_jump_resets_instead_of_dragging(self):
        f = mt.MoverFilter()
        t = _run(f, [{4: (2.0, 0.0)}] * 10)
        _run(f, [{4: (5.0, 2.0)}], t0=t)
        (m,) = f.movers()
        self.assertAlmostEqual(m.x, 5.0, places=6)
        self.assertEqual((m.vx, m.vy), (0.0, 0.0))

    def test_an_id_jump_takes_the_new_object_s_size_and_yaw(self):
        """An id reused for another object: nothing of the old one carries over."""
        f = mt.MoverFilter()
        dog = Lift(np.array([2.0, 0.0]), 0.3, 0.05, np.array([0.7, 0.3, 0.4]), 0.0, True, 100)
        for k in range(6):
            f.step(k * DT, {4: mt.Obs(dog, 'quadruped', 0.9)}, _seen(OUT))
        car = Lift(np.array([6.0, 2.0]), 0.75, 0.05, np.array([4.5, 1.8, 1.5]), np.pi / 2, True, 100)
        f.step(6 * DT, {4: mt.Obs(car, 'car', 0.9)}, _seen(OUT))
        (m,) = f.movers()
        np.testing.assert_allclose(m.size, [4.5, 1.8, 1.5])
        self.assertAlmostEqual(m.yaw, np.pi / 2, places=6)

    def test_time_going_back_starts_over(self):
        """A bag played --loop: the end's tracks do not stand at the start until it plays out."""
        f = mt.MoverFilter()
        _run(f, [{4: (2.0, 0.0), 5: (3.0, 1.0)}] * 10, t0=100.0)
        _run(f, [{6: (1.0, 0.0)}], t0=0.0)
        self.assertEqual(sorted(f.tracks), [6])

    def test_an_id_seen_after_its_track_expired_starts_fresh(self):
        f = mt.MoverFilter()
        t = _run(f, [{4: (2.0, 0.0)}] * 10)
        t = _run(f, [{}] * 15, t0=t, vis=OUT)                         # past COAST_MAX_S
        _run(f, [{4: (2.1, 0.0)}], t0=t)
        self.assertEqual(f.confirmed(), [])

    def test_a_long_object_is_covered_by_several_discs(self):
        off, r = mt.cover_discs(4.5, 1.8)
        self.assertEqual(len(off), 3)
        self.assertGreaterEqual(r, np.hypot(0.75, 0.9) - 1e-9)
        xs, ys = np.meshgrid(np.linspace(-2.25, 2.25, 31), np.linspace(-0.9, 0.9, 11))
        self.assertTrue(np.all(np.hypot(xs[..., None] - off, ys[..., None]).min(-1) <= r + 1e-9))

    def test_a_long_objects_discs_lie_along_its_yaw(self):
        f = mt.MoverFilter()
        lift = Lift(np.array([3.0, 0.0]), 0.75, 0.05, np.array([4.5, 1.8, 1.5]), np.pi / 2, True, 100)
        for k in range(4):
            f.step(k * DT, {9: mt.Obs(lift, 'car', 0.9)}, _seen(OUT))
        (m,) = f.movers()
        self.assertEqual(len(m.discs), 3)
        centers, _ = mt.forecast(f.movers(), np.array([0.0]), 0.0)
        np.testing.assert_allclose(sorted(centers[:, 0, 1]), [-1.5, 0.0, 1.5], atol=1e-6)
        np.testing.assert_allclose(centers[:, 0, 0], 3.0, atol=1e-6)

    def test_a_parked_car_keeps_its_footprint_s_yaw_under_stereo_noise(self):
        """Depth noise alone gives a parked car's filter a few frames over HEADING_SPEED_MPS; a
        velocity that small against its own uncertainty must not turn the car's discs."""
        rng = np.random.default_rng(0)
        r, wrong, n = 5.0, 0, 0
        sig = depth_sigma(r)
        for _ in range(10):
            f = mt.MoverFilter()
            for k in range(150):
                z = np.array([r + rng.normal(0, sig), rng.normal(0, 0.3 * sig)])
                lift = Lift(z, 0.7, sig, np.array([4.5, 1.8, 1.5]), np.pi / 2, True, 200)
                f.step(k * DT, {1: mt.Obs(lift, 'car', 0.9)}, _seen(OUT))
                if k > 15:
                    n += 1
                    wrong += abs(np.sin(f.tracks[1].yaw - np.pi / 2)) > 0.5      # off by over 30 deg
        self.assertLess(wrong / n, 0.01)

    def test_a_driving_car_faces_where_it_drives(self):
        f = mt.MoverFilter()
        for k in range(30):
            lift = Lift(np.array([3.0 + 1.0 * k * DT, 0.0]), 0.7, 0.05, np.array([4.5, 1.8, 1.5]),
                        np.pi / 2, True, 200)                          # its footprint says sideways
            f.step(k * DT, {1: mt.Obs(lift, 'car', 0.9)}, _seen(OUT))
        self.assertLess(abs(np.sin(f.tracks[1].yaw)), 0.2)

    def test_a_walker_faces_where_they_walk(self):
        f = mt.MoverFilter()
        _run(f, [{1: (2.0 + 0.1 * k, 1.0 + 0.1 * k)} for k in range(15)])
        self.assertAlmostEqual(f.movers()[0].yaw, np.pi / 4, delta=0.15)

    def test_the_forecast_starts_where_the_planner_stands_in_time(self):
        f = mt.MoverFilter()
        _run(f, [{1: (2.0 + 0.1 * k, 0.0)} for k in range(20)])          # 1 m/s
        c0, _ = mt.forecast(f.movers(), np.array([0.0]), 0.0)
        c5, _ = mt.forecast(f.movers(), np.array([0.0]), 0.5)
        self.assertAlmostEqual(c5[0, 0, 0] - c0[0, 0, 0], 0.5, delta=0.1)


class CirclesTest(unittest.TestCase):
    def test_the_circles_cover_the_footprint(self):
        for cfg in (B2_CONFIG, GO2_CONFIG, G1_CONFIG):
            for n in (1, 2, 4):
                off, r = cfg.__class__(**{**cfg.__dict__, 'body_circles': n}).circles()
                xs, ys = np.meshgrid(np.linspace(-cfg.rear_len, cfg.front_len, 41),
                                     np.linspace(-cfg.half_width, cfg.half_width, 11))
                d = np.hypot(xs[..., None] - off[:, 0], ys[..., None] - off[:, 1]).min(axis=-1)
                self.assertTrue(np.all(d <= r + 1e-9), (cfg.name, n))

    def test_b2_takes_four(self):
        off, r = B2_CONFIG.circles()
        # The body 0.44 ahead, 0.65 behind, 0.25 a side: four 0.2725 m slices.
        np.testing.assert_allclose(off, [[-0.51375, 0.0], [-0.24125, 0.0], [0.03125, 0.0], [0.30375, 0.0]])
        self.assertAlmostEqual(r, 0.285, places=3)


class PlannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(args=['--ros-args', '-p', 'track_movers:=true'])

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.n = pn.PlanningNode('mover_tracker_test')

    def tearDown(self):
        self.n.destroy_node()

    def _turns(self, degs):
        """From the origin facing +x: per delta, a turn in place by it at the full rate, then
        0.3 m straight on at 0.1 m/s, held to 40 steps. (rows, params, is_turn)."""
        w, dt = pn.ROBOT_CONFIG.max_angular_vel, self.n._traj_dt
        rows, params = [], []
        for d in np.deg2rad(np.asarray(degs, float)):
            h, xy, gone, heads, pos = 0.0, np.zeros(2), 0.0, [], []
            for _ in range(40):
                step = min(w * dt, abs(d) - abs(h))
                if step > 1e-9:
                    h += np.sign(d) * step
                elif gone < 0.3:
                    ds = min(0.1 * dt, 0.3 - gone)
                    xy = xy + ds * np.array([np.cos(h), np.sin(h)])
                    gone += ds
                heads.append(h)
                pos.append(xy)
            rows.append(pn.pose7_from(np.array(pos), heads, 0.0))
            params.append([0.1, np.sign(d) * w])
        return np.array(rows), np.array(params), np.ones(len(rows), dtype=bool)

    def test_a_turn_that_swings_the_body_into_someone_is_refused(self):
        circ, circ_r = pn.ROBOT_CONFIG.circles()
        # Standing off the front corner the turn toward them swings through.
        y = circ[-1, 1] - (circ_r + mc.spec('person').radius + 0.12)
        _feed(self.n, [{1: (circ[-1, 0], y)}] * 20)
        trajs, params, is_turn = self._turns([-45.0, 45.0])
        right = int(np.argmin([pn.heading_of_pose7(t[-1]) for t in trajs]))
        refused, cost = self.n.mover_costs(trajs, params, is_turn)
        self.assertEqual(list(refused), [i == right for i in range(2)])
        self.assertGreater(cost[right], cost[1 - right])

    def test_a_body_already_in_a_disc_may_leave_it(self):
        _feed(self.n, [{1: (0.0, -0.4)}] * 20)
        q = pn.matrix_to_quat(pn.LEVEL_CAMERA)
        away = np.tile(np.r_[0.0, 0.0, 0.0, q], (31, 1))
        away[:, 1] = np.linspace(0.0, 0.6, 31)                  # sideways off the person
        into = away.copy()
        into[:, 1] *= -1.0
        refused, _ = self.n.mover_costs(np.stack([away, into]), np.array([[0.2, 0.0, 0.0]] * 2),
                                        np.zeros(2, dtype=bool))
        self.assertEqual(list(refused), [False, True])

    def test_someone_walking_up_refuses_only_what_closes_in_faster(self):
        # Walking up the robot's heading at 0.5 m/s: standing still, they reach it.
        _feed(self.n, [{1: (1.6 + 0.5 * DT * (19 - k), 0.0)} for k in range(20)])
        q = pn.matrix_to_quat(pn.LEVEL_CAMERA)
        still = np.tile(np.r_[0.0, 0.0, 0.0, q], (31, 1))
        aside, into = still.copy(), still.copy()
        aside[:, 1] = np.linspace(0.0, 0.6, 31)
        into[:, 0] = np.linspace(0.0, 0.6, 31)
        refused, _ = self.n.mover_costs(np.stack([still, aside, into]),
                                        np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.0, 0.0]]),
                                        np.zeros(3, dtype=bool))
        self.assertEqual(list(refused), [False, False, True])

    def test_stale_movers_are_ignored(self):
        t = _feed(self.n, [{1: (0.0, -0.4)}] * 20)
        trajs, params, is_turn = self._turns([-45.0, 45.0])
        self.assertTrue(self.n.mover_costs(trajs, params, is_turn)[1].any())
        refused, cost = self.n.mover_costs(trajs, params, is_turn, now=t + LOST_HOLD_S + 0.1)
        self.assertFalse(refused.any())
        self.assertFalse(cost.any())

    def test_movers_from_later_in_a_looped_bag_are_stale(self):
        """Time going back: the end of the bag's movers are not the start's."""
        t = _feed(self.n, [{1: (2.0, 0.0)}] * 20)
        c, _ = self.n._mover_forecast(np.array([0.0]), now=t - 60.0)
        self.assertEqual(len(c), 0)

    def test_no_movers_frame_says_so(self):
        """track_movers on and mover_node silent: nothing is avoided, and the log says why."""
        with mock.patch.object(self.n, 'get_logger') as log:
            self.n._mover_forecast(np.array([0.0]), now=5.0)
        self.assertIn('mover_node', log.return_value.warning.call_args[0][0])

    def test_movers_are_carried_to_the_frame_time(self):
        t = _feed(self.n, [{1: (2.0 + 0.1 * k, 0.0)} for k in range(20)])   # 1 m/s, x 3.9 at t
        c, _ = self.n._mover_forecast(np.array([0.0]), now=t + 0.5)
        self.assertAlmostEqual(c[0, 0, 0], 3.9 + 0.5, delta=0.1)

    def test_the_planner_groups_the_class_table(self):
        self.assertIn('robot dog', self.n.get_parameter('mover_classes').value)
        self.assertIn('car', self.n.get_parameter('parkable_classes').value)
        self.assertEqual(self.n._masks.min_scores['robot dog'], 0.5)

    def test_nothing_tracked_costs_nothing(self):
        trajs, params, is_turn = self._turns([-45.0, 45.0])
        refused, cost = self.n.mover_costs(trajs, params, is_turn)
        self.assertFalse(refused.any())
        self.assertFalse(cost.any())


if __name__ == '__main__':
    unittest.main()
