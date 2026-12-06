"""scan_grid: SCAN-Planner's one-vote-per-voxel-per-frame grid on a ring buffer."""
from __future__ import annotations

import unittest

import numpy as np

from tinynav.core import occupancy_layers as ol
from tinynav.core.scan_grid import (DYNAMIC_TTL_S, FAST_HOLD_S, FAST_MIN_HITS, FAST_RANGE_M, GRID_CAP,
                                    L_HIT, L_MAX, L_MIN, L_OCC, OCC_FORGET_S, SETTLE_S, STATIC_KEEP_M,
                                    SUSPECT_FORGET_S, SUSPECT_FREE_S, SUSPECT_SEEN_S, ScanGrid, Touched)

#: 64 x 48 pixels, 60 px focal length: ~56 deg wide, ~44 deg tall.
_F, _W, _H = 60.0, 64, 48
_K = np.array([[_F, 0.0, _W / 2], [0.0, _F, _H / 2], [0.0, 0.0, 1.0]])
_RES = 0.05


def _camera_facing_world_x(height=0.5):
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T[:3, 3] = [0.0, 0.0, height]
    return T


def _shifted(a, shift):
    """`a` as the grid reads when its origin moves by `shift` voxels: what comes in is 0."""
    out = np.roll(a, tuple(-s for s in shift), axis=(0, 1, 2))
    for axis, s in enumerate(shift):
        sl = [slice(None)] * 3
        if s > 0:
            sl[axis] = slice(-s, None)
        elif s < 0:
            sl[axis] = slice(None, -s)
        else:
            continue
        out[tuple(sl)] = 0.0
    return out


class StaticTest(unittest.TestCase):
    """A 2 x 2 x 1 m grid from (0, -1, 0), the camera at (-0.5, 0, 0.5) facing +x, ten
    frames a second. Hits and passes are handed in directly."""
    SHAPE = (40, 40, 20)

    def setUp(self):
        self.G = ScanGrid(self.SHAPE, _RES)
        self.origin = np.array([0.0, -1.0, 0.0])
        self.T = _camera_facing_world_x()
        self.T[0, 3] = -0.5
        self.t = 100.0
        self.travel = 0.0
        self.slab = np.zeros(self.SHAPE[2], bool)
        self.blind = 0.0

    def vox(self, x, y, z=0.5):
        return tuple(np.floor((np.array([x, y, z]) - self.origin) / _RES).astype(int))

    def column(self, x, y, z0=0.31, z1=0.81):
        """The voxels at (x, y) from height z0 up to, not including, z1."""
        i, j, k0 = self.vox(x, y, z0)
        return [(i, j, k) for k in range(k0, self.vox(x, y, z1)[2])]

    def touch(self, touched, n=1, label=None, depth=np.nan):
        d = np.full((_H, _W), depth, np.float32)
        for _ in range(n):
            self.t += 0.1
            self.G.update(touched, d, self.T, _K, self.origin, self.t, self.slab,
                          have_mask=label is not None, travel=self.travel, blind_m=self.blind)

    def frame(self, hit=(), free=(), n=1, travel=None, label=None, depth=np.nan):
        """n frames at 10 Hz: each `hit` voxel one ray ending in it (hits=1, passes=1,
        SCAN's walk counts its own end), each `free` voxel one ray through it (passes=1)."""
        if travel is not None:
            self.travel = travel
        voxels = list(dict.fromkeys([*hit, *free]))
        hits = np.array([v in hit for v in voxels], np.int32)
        marks = hits if label is not None else np.zeros_like(hits)
        touched = Touched(
            np.array(voxels, np.int32).reshape(-1, 3), hits, np.ones(len(voxels), np.int32),
            marks if label == ol.MOVER else np.zeros_like(hits),
            marks if label == ol.PARKABLE else np.zeros_like(hits))
        self.touch(touched, n, label, depth)

    def fused(self, v):
        return self.G.fused()[v]

    def test_unknown_until_observed(self):
        self.assertTrue(np.all(self.G.fused() == 0.0))
        self.assertTrue(np.all(np.isnan(self.G.log_odds())))

    def test_one_ray_through_makes_it_known_free(self):
        v = self.vox(1.0, 0.0)
        self.frame(free=[v])
        self.assertEqual(self.fused(v), -GRID_CAP)
        self.assertEqual(self.G.log_odds()[v], L_MIN)

    def test_two_frames_to_occupy(self):
        v = self.vox(1.0, 0.0)
        self.frame(hit=[v])
        self.assertEqual(self.fused(v), -GRID_CAP)
        self.assertAlmostEqual(self.G.log_odds()[v], L_MIN + L_HIT)
        self.assertAlmostEqual(self.G.log_odds()[v], -0.2578, places=4)
        self.frame(hit=[v])
        self.assertEqual(self.fused(v), GRID_CAP)

    def test_saturated_clears_in_three(self):
        v = self.vox(1.0, 0.0)
        self.frame(hit=[v], n=4)
        self.assertEqual(self.G.log_odds()[v], L_MAX)
        self.frame(free=[v], n=2)
        self.assertEqual(self.fused(v), GRID_CAP)
        self.frame(free=[v])
        self.assertEqual(self.fused(v), -GRID_CAP)

    def test_majority_vote(self):
        a, b = self.vox(1.0, 0.0), self.vox(1.0, 0.5)
        touched = Touched(np.array([a, b], np.int32), np.array([1, 2], np.int32),
                          np.array([2, 2], np.int32), np.zeros(2, np.int32),
                          np.zeros(2, np.int32))
        self.touch(touched)
        self.assertEqual(self.G.log_odds()[a], L_MIN)
        self.assertAlmostEqual(self.G.log_odds()[b], L_MIN + L_HIT)

    def test_what_no_ray_hits_is_forgotten_as_the_old_grid_forgot(self):
        """Out of view, an occupied voxel is unknown OCC_FORGET_S after its last hit -- what a
        person who stood beside the robot leaves behind its head camera."""
        v = self.vox(1.0, 0.0)
        self.frame(hit=[v], n=4)
        self.frame(n=int(OCC_FORGET_S * 10) - 5)
        self.assertEqual(self.fused(v), GRID_CAP)
        self.frame(n=10)
        self.assertEqual(self.fused(v), 0.0)
        self.assertTrue(np.isnan(self.G.log_odds()[v]))

    def test_a_forgotten_voxel_leaves_its_column_unseen_not_floor(self):
        """A wall beside the body the head camera cannot see: once forgotten, the free seen
        over and under it must not make its column read as seen floor."""
        wall, over = self.vox(1.0, 0.0, 0.5), self.vox(1.0, 0.0, 0.9)
        self.frame(hit=[wall], free=[over], n=4)
        self.frame(n=int(OCC_FORGET_S * 10) + 5)
        self.assertEqual(self.fused(wall), 0.0)
        self.assertEqual(self.fused(over), 0.0)
        cols = self.G.columns(0, self.SHAPE[2], 0.05)
        self.assertFalse(cols.known[wall[:2]])

    def test_what_is_still_hit_in_a_column_stays(self):
        low, high = self.vox(1.0, 0.0, 0.3), self.vox(1.0, 0.0, 0.8)
        self.frame(hit=[low, high], n=4)
        for _ in range(int(OCC_FORGET_S) + 2):
            self.frame(hit=[high], n=10)
        self.assertEqual(self.fused(low), 0.0)
        self.assertEqual(self.fused(high), GRID_CAP)

    def rays(self, v, n_hit, n_pass=None, frames=1):
        """`n_hit` rays of one frame ending in `v` (each counts a pass there too), or `n_pass`
        going through it."""
        h = n_hit
        p = n_hit if n_pass is None else n_pass
        z = np.zeros(1, np.int32)
        self.touch(Touched(np.array([v], np.int32), np.array([h], np.int32), np.array([p], np.int32),
                           z, z), frames)

    def test_a_near_voxel_many_rays_end_in_is_occupied_at_once(self):
        """A person walking at the robot is in new voxels every frame: the two-frame rule
        never occupies one, the near layer does in one."""
        v = self.vox(1.0, 0.0)
        self.rays(v, FAST_MIN_HITS)
        self.assertEqual(self.fused(v), GRID_CAP)
        self.assertLess(self.G.log_odds()[v], L_OCC)
        cols = self.G.columns(0, self.SHAPE[2], 0.05)
        self.assertLess(cols.low[v[:2]], self.SHAPE[2])

    def test_one_ray_is_not_enough_for_the_near_layer(self):
        v = self.vox(1.0, 0.0)
        self.rays(v, FAST_MIN_HITS - 1)
        self.assertEqual(self.fused(v), -GRID_CAP)

    def test_the_near_layer_lets_go_after_its_hold(self):
        v = self.vox(1.0, 0.0)
        self.rays(v, FAST_MIN_HITS)
        self.frame(n=int(FAST_HOLD_S * 10) - 1)
        self.assertEqual(self.fused(v), GRID_CAP)
        self.frame(n=2)
        self.assertEqual(self.fused(v), -GRID_CAP)

    def test_a_ray_through_drops_the_near_layer_at_once(self):
        v = self.vox(1.0, 0.0)
        self.rays(v, FAST_MIN_HITS)
        self.rays(v, 0, 1)
        self.assertEqual(self.fused(v), -GRID_CAP)

    def test_the_near_layer_is_near(self):
        G = ScanGrid((140, 20, 20), _RES)
        origin = np.array([0.0, -0.5, 0.0])
        T = _camera_facing_world_x()
        z = np.zeros(1, np.int32)
        far, near = (int((FAST_RANGE_M + 0.5) / _RES), 10, 10), (int((FAST_RANGE_M - 0.5) / _RES), 10, 10)
        for v in (far, near):
            G.update(Touched(np.array([v], np.int32), np.array([4], np.int32), np.array([4], np.int32), z, z),
                     np.full((_H, _W), np.nan, np.float32), T, _K, origin, 100.0, np.zeros(20, bool))
        self.assertEqual(G.fused()[far], -GRID_CAP)
        self.assertEqual(G.fused()[near], GRID_CAP)

    def test_the_body_clears_the_near_layer(self):
        v = self.vox(1.0, 0.0)
        self.rays(v, FAST_MIN_HITS)
        mask = np.zeros(self.SHAPE[:2], bool)
        mask[v[:2]] = True
        self.G.clear_under(mask)
        self.assertEqual(self.fused(v), -GRID_CAP)

    def test_the_forgetting_is_the_old_grids_decay(self):
        """x0.99 a depth frame at 10.6 Hz, from the cap 0.2 to the 0.05 it was occupied above."""
        self.assertAlmostEqual(OCC_FORGET_S, np.log(0.05 / 0.2) / np.log(0.99) / 10.6, delta=0.1)

    def test_a_voxel_hit_again_is_kept(self):
        v = self.vox(1.0, 0.0)
        for _ in range(3):
            self.frame(hit=[v], n=4)
            self.frame(n=int(OCC_FORGET_S * 10) - 10)
        self.assertEqual(self.fused(v), GRID_CAP)

    def test_known_free_is_not_forgotten(self):
        v = self.vox(1.0, 0.0)
        self.frame(free=[v])
        self.frame(n=int(OCC_FORGET_S * 10) * 2)
        self.assertEqual(self.fused(v), -GRID_CAP)

    def test_the_backstop_drops_what_travel_left_behind(self):
        v = self.vox(1.0, 0.0)
        self.frame(hit=[v], n=4, travel=0.0)
        self.frame(travel=STATIC_KEEP_M - 1)
        self.assertEqual(self.fused(v), GRID_CAP)
        self.frame(travel=STATIC_KEEP_M + 1)
        self.assertEqual(self.fused(v), 0.0)

    def _suspect_column(self, x=0.2, y=0.0):
        """A column at (x, y) whose floor was seen free, then occupied from 0.31 to 0.81 m: a
        person who stepped in. The camera is at x = -0.5."""
        self.slab[:2] = True                      # the bottom 0.1 m is the floor slab
        col = self.column(x, y)
        self.frame(hit=[self.vox(x, y, 0.02)], free=col, n=int(SUSPECT_SEEN_S * 10) + 2)   # floor seen, bare
        self.frame(hit=col, n=2)
        return col

    def columns(self):
        return self.G.columns(2, self.SHAPE[2], 0.1)

    def test_something_where_the_floor_was_seen_is_suspect(self):
        col = self._suspect_column()
        cols = self.columns()
        self.assertTrue(cols.suspect[col[0][:2]])
        self.assertAlmostEqual(cols.last_hit[col[0][:2]], self.t)
        self.assertEqual(cols.last_hit[self.vox(1.5, 0.5)[:2]], -np.inf)

    def test_a_wall_first_seen_is_not_suspect(self):
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        self.frame(hit=col, n=2)
        self.assertFalse(self.columns().suspect[col[0][:2]])

    def test_floor_seen_long_before_is_not_suspect(self):
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        self.frame(hit=[self.vox(0.2, 0.0, 0.02)], free=col, n=int(SUSPECT_SEEN_S * 10) + 2)
        self.frame(n=int(SUSPECT_FREE_S * 10) + 2)
        self.frame(hit=col, n=2)
        self.assertFalse(self.columns().suspect[col[0][:2]])

    def test_a_ray_down_through_the_floor_slab_sees_the_column_free(self):
        """The floor under the grid: a ray through the slab on its way down to it."""
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        self.frame(free=[self.vox(0.2, 0.0, 0.02)] + col, n=int(SUSPECT_SEEN_S * 10) + 2)
        self.frame(hit=col, n=2)
        self.assertTrue(self.columns().suspect[col[0][:2]])

    def test_a_floor_seen_with_something_on_it_is_not_free(self):
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        self.frame(hit=[self.vox(0.2, 0.0, 0.02), col[-1]], n=int(SUSPECT_SEEN_S * 10) + 2)   # a hit above too
        self.frame(hit=col, n=2)
        self.assertFalse(self.columns().suspect[col[0][:2]])

    def test_a_suspect_column_in_the_blind_reach_goes_after_its_short_hold(self):
        col = self._suspect_column(x=0.2)                         # 0.7 m from the camera
        self.blind = 0.8
        self.frame(n=int(SUSPECT_FORGET_S * 10) - 2)
        self.assertEqual(self.fused(col[0]), GRID_CAP)
        self.frame(n=4)
        self.assertTrue(all(self.fused(v) == 0.0 for v in col))
        self.assertFalse(self.columns().suspect[col[0][:2]])

    def test_a_suspect_column_out_of_the_blind_reach_keeps_the_long_hold(self):
        col = self._suspect_column(x=0.2)
        self.blind = 0.6
        self.frame(n=int(SUSPECT_FORGET_S * 10) + 10)
        self.assertEqual(self.fused(col[0]), GRID_CAP)
        self.assertTrue(self.columns().suspect[col[0][:2]])

    def test_someone_still_there_is_hit_higher_up_and_stays(self):
        col = self._suspect_column(x=0.2)
        self.blind = 0.8
        for _ in range(int(SUSPECT_FORGET_S * 10) + 10):
            self.frame(hit=[col[-1]])                             # the top seen, the foot not
        self.assertEqual(self.fused(col[0]), GRID_CAP)

    def test_a_wall_in_the_blind_reach_keeps_the_long_hold(self):
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        self.frame(hit=col, n=2)
        self.blind = 0.8
        self.frame(n=int(SUSPECT_FORGET_S * 10) + 10)
        self.assertEqual(self.fused(col[0]), GRID_CAP)

    def test_the_body_standing_on_a_column_is_not_it_seen_free(self):
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        mask = np.zeros(self.SHAPE[:2], bool)
        mask[col[0][:2]] = True
        self.frame()
        self.G.clear_under(mask)
        self.frame(hit=col, n=2)
        self.assertFalse(self.columns().suspect[col[0][:2]])

    def test_a_wall_face_that_flickers_is_not_suspect(self):
        """Hit, seen past now and then (depth noise), hit again: not something come in."""
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        self.frame(hit=col, n=3)
        self.frame(free=[self.vox(0.2, 0.0, 0.02)] + col, n=3)    # seen past: cleared, floor seen
        self.frame(hit=col, n=2)
        self.assertFalse(self.columns().suspect[col[0][:2]])

    def test_a_wall_seen_free_one_frame_before_it_is_hit_is_not_suspect(self):
        """A wall coming into view: a ray past its foot once, then hit."""
        self.slab[:2] = True
        col = self.column(0.2, 0.0)
        self.frame(free=[self.vox(0.2, 0.0, 0.02)] + col)
        self.frame(hit=col, n=2)
        self.assertFalse(self.columns().suspect[col[0][:2]])

    def test_someone_walking_on_stays_suspect_cell_by_cell(self):
        a = self._suspect_column(x=0.2)
        b = self.column(0.25, 0.0)
        self.frame(hit=[a[-1]], free=[self.vox(0.25, 0.0, 0.02)] + b, n=int(SUSPECT_SEEN_S * 10) + 2)
        self.frame(hit=b + [a[-1]], n=2)
        self.assertTrue(self.columns().suspect[b[0][:2]])

    def test_a_vacated_column_drops_its_unseen_part(self):
        col = self.column(1.0, 0.0)
        self.assertEqual(len(col), 10)
        self.frame(hit=col, n=4)
        self.frame(free=col[:2])
        self.assertEqual([self.fused(v) for v in col[:2]], [GRID_CAP] * 2)
        self.assertEqual([self.fused(v) for v in col[2:]], [0.0] * 8)

    def test_a_hit_in_the_column_keeps_it(self):
        col = self.column(1.0, 0.0)
        self.frame(hit=col, n=4)
        self.frame(hit=col[-1:], free=col[:2])
        self.assertEqual([self.fused(v) for v in col], [GRID_CAP] * 10)

    def test_clear_under_is_known_free(self):
        col = self.column(1.0, 0.0)
        self.frame(hit=col, n=4)
        mask = np.zeros(self.SHAPE[:2], bool)
        mask[col[0][:2]] = True
        self.G.clear_under(mask)
        self.assertEqual([self.fused(v) for v in col], [-GRID_CAP] * 10)

    def test_roll_matches_a_shift(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            vs = [tuple(rng.integers(0, s) for s in self.SHAPE) for _ in range(60)]
            self.frame(hit=vs[:30], free=vs[30:])
        before = self.G.fused()
        self.assertTrue(np.any(before > 0) and np.any(before < 0))
        self.G.roll((3, -2, 1))
        np.testing.assert_array_equal(self.G.fused(), _shifted(before, (3, -2, 1)))

    def test_many_small_rolls_wrap(self):
        ref = np.zeros(self.SHAPE)
        v = (self.SHAPE[0] - 1, 5, 5)
        for _ in range(60):
            self.G.roll((1, 0, 0))
            ref = _shifted(ref, (1, 0, 0))
            self.frame(hit=[v], n=2)
            ref[v] = GRID_CAP
            np.testing.assert_array_equal(self.G.fused(), ref)

    def test_a_roll_past_the_grid_resets_it(self):
        self.frame(hit=self.column(1.0, 0.0), n=4)
        self.G.roll((50, 0, 0))
        self.assertTrue(np.all(self.G.fused() == 0.0))
        self.assertTrue(np.all(np.isnan(self.G.log_odds())))


class DynamicTest(StaticTest):
    """The dynamic layer: voxels most of whose hits came from a MOVER or PARKABLE pixel.
    Inherits the static tests, which must hold unchanged with the layer present."""

    def walk_in(self, x=1.0, y=0.0):
        body = self.column(x, y)
        self.frame(hit=body, label=ol.MOVER)
        return body

    def test_a_person_is_dynamic_at_once(self):
        body = self.walk_in()
        v = body[0]
        self.assertTrue(self.G.dynamic()[v])
        self.assertEqual(self.fused(v), GRID_CAP)
        self.assertLessEqual(self.G.log_odds()[v], L_OCC)

    def test_a_person_gone_out_of_view_becomes_unknown_not_free(self):
        body = self.walk_in()
        self.frame(n=int(DYNAMIC_TTL_S * 10) - 2)
        self.assertEqual(self.fused(body[0]), GRID_CAP)
        self.frame(n=5)
        self.assertEqual(self.fused(body[0]), 0.0)
        self.assertFalse(self.G.dynamic()[body[0]])

    def test_where_a_person_lapsed_the_whole_column_is_unknown(self):
        above = self.column(1.0, 0.0, 0.81, 0.95)
        self.frame(free=above, n=3)
        self.assertEqual(self.fused(above[0]), -GRID_CAP)
        body = self.walk_in()
        self.frame(n=int(DYNAMIC_TTL_S * 10) + 5)
        col = np.array([self.fused(v) for v in body + above])
        self.assertTrue(np.all(col == 0.0))

    def test_seen_through_is_gone_at_once(self):
        body = self.walk_in()
        self.frame(depth=4.0)
        self.assertFalse(self.G.dynamic()[body[0]])

    def test_a_ray_through_it_is_gone_at_once(self):
        body = self.walk_in()
        self.frame(free=body)
        self.assertFalse(self.G.dynamic()[body[0]])

    def test_hidden_is_held(self):
        body = self.walk_in()
        self.frame(depth=0.6, n=10)
        self.assertTrue(self.G.dynamic()[body[0]])

    def test_a_person_standing_in_view_never_settles(self):
        body = self.walk_in()
        self.frame(hit=body, label=ol.MOVER, n=int(SETTLE_S * 10) + 5)
        self.assertTrue(self.G.dynamic()[body[0]])

    def test_a_bicycle_left_standing_settles(self):
        bike = self.column(1.0, 0.0)
        v = bike[0]
        settled = None
        for k in range(1, int(SETTLE_S * 10) + 10):
            self.frame(hit=bike, label=ol.PARKABLE)
            if not self.G.dynamic()[v]:
                settled = k
                break
        self.assertIsNotNone(settled)
        self.assertLessEqual(abs(settled - int(SETTLE_S * 10)), 2)
        self.assertEqual(self.G.log_odds()[v], L_MAX)
        self.frame(n=100)
        self.assertEqual(self.fused(v), GRID_CAP)

    def test_a_frame_with_no_mask_has_nothing_dynamic(self):
        body = self.column(1.0, 0.0)
        self.frame(hit=body, label=None)
        self.assertFalse(self.G.dynamic()[body[0]])

    def test_unlabelled_hits_are_static(self):
        body = self.column(1.0, 0.0)
        self.frame(hit=body, label=0, n=2)
        self.assertFalse(self.G.dynamic()[body[0]])
        self.assertEqual(self.fused(body[0]), GRID_CAP)

    def test_the_floor_under_a_person_goes_with_them(self):
        self.slab[:2] = True
        floor = self.vox(1.0, 0.0, 0.05)
        body = self.column(1.0, 0.0)
        voxels = body + [floor]
        ones = np.ones(len(voxels), np.int32)
        tagged = np.array([1] * len(body) + [0], np.int32)      # the floor itself is unlabelled
        touched = Touched(np.array(voxels, np.int32), ones, ones, tagged, np.zeros_like(ones))
        self.touch(touched, label=ol.MOVER)
        self.assertTrue(self.G.dynamic()[floor])

    def test_a_person_still_lapses_through_frames_without_a_mask(self):
        body = self.walk_in()
        v = body[0]
        self.frame(hit=body, label=None, depth=1.5, n=10)   # touched, read as a hit, no mask
        self.assertTrue(self.G.dynamic()[v])
        self.assertGreater(self.G.dyn_since[v], 0.0)
        self.frame(n=int(DYNAMIC_TTL_S * 10) + 5)
        self.assertFalse(self.G.dynamic()[v])
        self.assertEqual(self.fused(v), 0.0)

    def test_a_person_with_a_mask_every_other_frame_leaves_no_ghost(self):
        body = self.column(1.0, 0.0)
        for _ in range(int(DYNAMIC_TTL_S * 10) // 2):
            self.frame(hit=body, label=ol.MOVER)
            self.frame(hit=body, label=None)
        for v in body:
            self.assertTrue(self.G.dynamic()[v])
            log_odds = self.G.log_odds()[v]
            self.assertTrue(np.isnan(log_odds) or log_odds <= L_OCC)
        self.frame(n=int(DYNAMIC_TTL_S * 10) + 10)
        self.assertTrue(all(self.fused(v) == 0.0 for v in body))

    def test_a_settled_bicycle_is_remembered_after_the_robot_looks_away(self):
        bike = self.column(1.0, 0.0)
        for _ in range(int(SETTLE_S * 10) + 10):
            self.frame(hit=bike, label=ol.PARKABLE)
            if not self.G.dynamic()[bike[0]]:
                break
        self.assertFalse(self.G.dynamic()[bike[0]])
        self.frame(hit=bike, label=ol.PARKABLE, n=30)
        self.frame(n=100)
        self.assertTrue(all(self.fused(v) == GRID_CAP for v in bike))

    def test_a_voxel_the_static_layer_held_is_unknown_when_its_person_lapses(self):
        v = self.vox(1.0, 0.0)
        self.frame(hit=[v], n=4)
        self.assertEqual(self.fused(v), GRID_CAP)
        self.frame(hit=[v], label=ol.MOVER)
        self.frame(n=int(DYNAMIC_TTL_S * 10) + 5)
        self.assertEqual(self.fused(v), 0.0)

    def test_a_person_in_a_column_keeps_what_the_static_layer_holds_there(self):
        col = self.column(1.0, 0.0)
        self.frame(hit=col[:4], n=4)
        self.frame(hit=col[5:6], label=ol.MOVER)
        self.frame(hit=col[5:6], free=col[:1], label=ol.MOVER)  # a pass on the low voxel
        self.assertEqual([self.fused(v) for v in col[1:4]], [GRID_CAP] * 3)

    def test_clear_under_drops_the_person(self):
        body = self.walk_in()
        mask = np.zeros(self.SHAPE[:2], bool)
        mask[body[0][:2]] = True
        self.G.clear_under(mask)
        self.assertFalse(self.G.dynamic()[body[0]])
        self.assertEqual(self.fused(body[0]), -GRID_CAP)

    def test_roll_moves_the_person(self):
        body = self.walk_in()
        self.G.roll((2, 0, 0))
        moved = (body[0][0] - 2,) + body[0][1:]
        self.assertTrue(self.G.dynamic()[moved])
        self.assertEqual(self.fused(moved), GRID_CAP)

    def test_seen_through_after_a_roll(self):
        body = self.walk_in()
        self.G.roll((2, 0, 0))
        self.origin = self.origin + np.array([2 * _RES, 0.0, 0.0])
        # 0.15 m past the voxel is through it, but only 0.05 m past the voxel two cells on:
        # an address read as a grid index would call it a hit and hold the person.
        self.frame(depth=1.675)
        self.assertFalse(self.G.dynamic()[(body[0][0] - 2,) + body[0][1:]])

    def test_a_person_walking_the_ring_lapses_clean(self):
        body = self.walk_in()
        self.G.roll((2, 0, 0))
        self.frame(n=int(DYNAMIC_TTL_S * 10) + 5)
        self.assertFalse(np.any(self.G.dynamic()))
        self.assertTrue(np.all(self.G.fused() == 0.0))

    def test_the_dynamic_hold_is_not_a_known_flag(self):
        """A dynamic voxel reads occupied even where the static layer never marked it."""
        v = self.vox(1.0, 0.0)
        self.G.dyn_until[v] = self.t + 1.0
        self.G.now = self.t
        self.assertEqual(self.G.fused()[v], GRID_CAP)


class CastTest(unittest.TestCase):
    """A 4 x 2 x 1 m grid from (0, -1, 0), the camera at (0.525, 0.025, 0.5) facing +x:
    voxel (10, 20, 10), every ray centred in its voxels. Tiny images with a given K make
    the rays' directions exact."""
    SHAPE = (80, 40, 20)
    CAM = (10, 20, 10)

    def setUp(self):
        self.G = ScanGrid(self.SHAPE, _RES)
        self.origin = np.array([0.0, -1.0, 0.0])
        self.T = _camera_facing_world_x()
        self.T[:3, 3] = [0.525, 0.025, 0.5]

    @staticmethod
    def K(fx=1.0, fy=1.0, cx=0.0, cy=0.0):
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    def cast(self, depth, K, groups=None, step=1):
        return self.G.cast(np.asarray(depth, np.float32), self.T, K, self.origin, step, groups)

    @staticmethod
    def rows(t):
        return {tuple(int(i) for i in v): (int(h), int(p), int(m), int(k)) for v, h, p, m, k
                in zip(t.idx, t.hits, t.passes, t.movers, t.parkables)}

    def test_one_ray(self):
        t = self.cast([[1.0]], self.K())
        rows = self.rows(t)
        self.assertEqual(len(rows), len(t.idx))
        self.assertEqual(rows[(30, 20, 10)][:2], (1, 1))
        for x in range(11, 30):
            self.assertEqual(rows[(x, 20, 10)][:2], (0, 1), x)
        self.assertEqual(len(rows), 20)
        self.assertNotIn(self.CAM, rows)
        self.assertEqual(t.idx.dtype, np.int32)

    def test_rays_with_one_end_walk_once(self):
        t = self.cast([[1.0, 1.0]], self.K(fx=1e4))
        rows = self.rows(t)
        self.assertEqual(rows[(30, 20, 10)][:2], (2, 1))
        for x in range(11, 30):
            self.assertEqual(rows[(x, 20, 10)][:2], (0, 1), x)
        self.assertEqual(len(rows), 20)

    def test_a_ray_stops_where_another_walked(self):
        t = self.cast([[2.0, 1.0]], self.K(fx=1e4))
        rows = self.rows(t)
        self.assertEqual(rows[(50, 20, 10)][:2], (1, 1))
        self.assertEqual(rows[(30, 20, 10)][:2], (1, 2))
        for x in range(11, 30):
            self.assertEqual(rows[(x, 20, 10)][:2], (0, 1), x)
        for x in range(31, 50):
            self.assertEqual(rows[(x, 20, 10)][:2], (0, 1), x)

    def test_an_end_past_the_grid_clears_the_way_and_hits_nothing(self):
        t = self.cast([[10.0]], self.K())
        rows = self.rows(t)
        self.assertEqual(sorted(rows), [(x, 20, 10) for x in range(11, 80)])
        self.assertTrue(all(r[:2] == (0, 1) for r in rows.values()))

    def test_invalid_depth_is_skipped(self):
        t = self.cast([[np.nan, 0.0], [-1.0, np.inf]], self.K())
        self.assertEqual(len(t.idx), 0)

    def test_a_camera_above_the_grid_walks_only_inside(self):
        """The camera is 0.5 m over the grid's top; its voxel is not on the grid."""
        self.T[2, 3] = 1.5
        K = self.K(cy=-0.5)
        rows = self.rows(self.cast([[1.5]], K))   # ends at z = 0.75, inside
        self.assertEqual(rows[(40, 20, 15)][:2], (1, 1))
        self.assertTrue(all(0 <= x < 80 and 0 <= y < 40 and 0 <= z < 20 for x, y, z in rows))
        self.assertEqual({z for _, _, z in rows}, set(range(15, 20)))
        self.assertTrue(all(r[0] == 0 for v, r in rows.items() if v != (40, 20, 15)))

    def test_a_ray_through_the_grid_from_outside_to_outside(self):
        """Camera above the grid, the end below it: the stretch on the grid is cleared."""
        self.T[2, 3] = 1.5
        t = self.cast([[2.0]], self.K(cy=-1.0))
        rows = self.rows(t)
        self.assertGreater(len(rows), 0)
        self.assertEqual(len(rows), len(t.idx))
        self.assertTrue(all(0 <= x < 80 and 0 <= y < 40 and 0 <= z < 20 for x, y, z in rows))
        self.assertTrue(all(r[:2] == (0, 1) for r in rows.values()))
        self.assertEqual({z for _, _, z in rows}, set(range(20)))

    def test_labelled_pixels_tag_their_hits(self):
        groups = np.array([[ol.MOVER, ol.PARKABLE, 0]], np.uint8)
        rows = self.rows(self.cast([[1.0, 1.0, 1.0]], self.K(fx=1e4), groups))
        self.assertEqual(rows[(30, 20, 10)], (3, 1, 1, 1))
        rows = self.rows(self.cast([[1.0]], self.K(), np.array([[ol.MOVER]], np.uint8)))
        self.assertEqual(rows[(30, 20, 10)], (1, 1, 1, 0))

    def test_the_same_frame_twice_gives_the_same_counts(self):
        depth = np.full((_H, _W), 2.5, np.float32)
        a = self.G.cast(depth, self.T, _K, self.origin, 2)
        b = self.G.cast(depth, self.T, _K, self.origin, 2)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(len(a.idx), len({tuple(v) for v in a.idx.tolist()}))
        self.assertGreater(a.hits.sum(), 0)

    def test_a_wall_two_frames_running_is_occupied_and_the_way_free(self):
        depth = np.full((8, 8), 2.5, np.float32)
        K = self.K(fx=20.0, fy=20.0, cx=4.0, cy=4.0)
        slab = np.zeros(self.SHAPE[2], bool)
        for i in range(2):
            t = self.G.cast(depth, self.T, K, self.origin, 1)
            self.G.update(t, depth, self.T, K, self.origin, 100.0 + 0.1 * i, slab)
        fused = self.G.fused()
        self.assertEqual(fused[60, 20, 10], GRID_CAP)
        for x in range(11, 60):
            self.assertEqual(fused[x, 20, 10], -GRID_CAP, x)
        self.assertEqual(fused[10, 20, 10], 0.0)

    def test_a_non_finite_pose_touches_nothing(self):
        depth = [[1.0]]
        self.T[0, 3] = np.nan
        self.assertEqual(len(self.cast(depth, self.K()).idx), 0)
        self.T[0, 3] = 0.525
        self.assertEqual(len(self.cast(depth, self.K(fx=0.0)).idx), 0)
        self.assertEqual(len(self.cast(depth, self.K(cy=np.nan)).idx), 0)
        self.assertEqual(len(self.cast(depth, self.K()).idx), 20)

    def test_groups_of_another_shape_than_the_depth_are_refused(self):
        with self.assertRaises(ValueError):
            self.cast([[1.0, 1.0]], self.K(), groups=np.zeros((1, 1), np.uint8))
        self.assertGreater(len(self.cast([[1.0, 1.0]], self.K(), groups=np.zeros((1, 2), np.uint8)).idx), 0)

    def test_a_dense_wall_two_frames_running_is_mostly_occupied(self):
        """A Looper-sized frame at step 4 puts rays under a voxel apart, so a neighbour's
        walk can pass through a wall voxel, which then has 1 hit and 2 passes and votes
        pass (SCAN's counting; it never occupies while the view holds still). How many
        depends on where the wall falls in its voxels: over 12 random sub-voxel origins
        0.6% to 20%, 10% on average. With this origin 6.6% do, and 93.4% of the voxels
        a ray ended in read occupied after two frames."""
        G = ScanGrid((110, 110, 24), _RES)
        origin = np.array([-2.764, -2.774, -0.149])
        T = _camera_facing_world_x()
        K = self.K(fx=302.8, fy=302.8, cx=272.0, cy=320.0)
        depth = np.full((640, 544), 2.5, np.float32)
        slab = np.zeros(24, bool)
        for i in range(2):
            t = G.cast(depth, T, K, origin, 4)
            G.update(t, depth, T, K, origin, 100.0 + 0.1 * i, slab)
        ended = t.idx[t.hits > 0]
        share = np.mean(G.fused()[tuple(ended.T)] == GRID_CAP)
        self.assertGreater(share, 0.90, share)


if __name__ == '__main__':
    unittest.main()
