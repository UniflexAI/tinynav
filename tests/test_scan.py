"""SCAN-Planner's B-spline local trajectory: tinynav_scan_bind's plan
and evaluate, and the planner's way of driving it.

Needs rclpy, so this runs in the device container, and the compiled module, which an
image built before it does not have.
"""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np
import rclpy
from scipy.ndimage import binary_dilation, distance_transform_edt

from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32, Header

from tinynav.core import planning_node as pn
from tinynav.platforms.cmd_vel_control import SCAN_SPIN_ACC, CmdVelControlNode
from tinynav.core.robot_specs import ROBOT_CONFIG, circles_over

try:
    from tinynav import tinynav_scan_bind as sb
except ImportError:
    sb = None

RES, OX, OY = 0.05, -2.0, -3.0
SHAPE = (200, 120)          # x -2..8, y -3..3
CIRC, CIRC_R = ROBOT_CONFIG.circles()


def _centres(p, yaw, circ=CIRC):
    """The circles' centres (..., n, 2) of a body at `p` (..., 2) facing `yaw` (...)."""
    c, s = np.cos(yaw)[..., None, None], np.sin(yaw)[..., None, None]
    rot = np.concatenate([np.concatenate([c, s], -1), np.concatenate([-s, c], -1)], -2)   # rows: fwd, lat
    return np.asarray(p, float)[..., None, :] + circ @ rot


def _box(mask, x0, x1, y0, y1):
    xs = OX + (np.arange(SHAPE[0]) + 0.5) * RES
    ys = OY + (np.arange(SHAPE[1]) + 0.5) * RES
    mask[np.ix_((xs >= x0) & (xs <= x1), (ys >= y0) & (ys <= y1))] = True
    return mask


def _corridor():
    """Walls at y = +-1.4, a box in the middle of the way at x 2..2.6, y -0.3..0.3."""
    m = np.zeros(SHAPE, bool)
    _box(m, -2, 8, 1.4, 3)
    _box(m, -2, 8, -3, -1.4)
    _box(m, 2.0, 2.6, -0.3, 0.3)
    return m


def _cell():
    """A closed cell round the robot at the origin: a wall at the nose, x 0.8..1.0, and room to
    back 0.8 m before the wall behind."""
    m = np.zeros(SHAPE, bool)
    _box(m, 0.8, 1.0, -0.8, 0.8)
    _box(m, -1.6, -1.4, -0.8, 0.8)
    _box(m, -1.6, 1.0, 0.6, 0.8)
    _box(m, -1.6, 1.0, -0.8, -0.6)
    return m


#: The relief's tests run on the dilated grid (SCAN_UNDILATED off), where a body pressed into
#: its clearance has the room they need; undilated, the clearance and the cap are a few cm.
dilated = mock.patch.multiple(pn, SCAN_UNDILATED=False, SCAN_CIRCLE_MARGIN_M=pn.SCAN_MARGIN_M,
                              SCAN_FOOT_CLEARANCE_M=0.0)


def _pressed():
    """A wall along the robot's left, x -2..8, its cells starting where the circles of a body at
    the origin facing +x fall 0.03 m short of radius + margin, to the nearest cell (so 0.005 to
    0.055), and clear of the footprint."""
    # The axis runs through cell centres RES / 2 off it (OY is whole cells), so the distance
    # the circles read is whole cells: round it, or a robot's radius can round it to no shortfall.
    wall = RES / 2 + round((CIRC_R + pn.SCAN_MARGIN_M - 0.03) / RES) * RES
    return _box(np.zeros(SHAPE, bool), -2, 8, wall - RES / 4, 3)


def _pressed_short_boxed():
    """_pressed's wall ending 0.6 m on, and a box behind the rear (the go2 rig, 2026-11-24)."""
    m = _pressed()
    m[OX + (np.arange(SHAPE[0]) + 0.5) * RES > 0.6] = False
    return _box(m, -ROBOT_CONFIG.rear_len - 0.35, -ROBOT_CONFIG.rear_len - 0.1, -0.4, 0.2)


def _sdf(mask):
    return ((distance_transform_edt(~mask) - distance_transform_edt(mask)) * RES).astype(np.float32)


def _plan(mask, start, target, v0=(0.0, 0.0), random_init=False, seed=0, **kw):
    params = dict(pn.SCAN_PARAMS, **dict(dict(max_vel=0.5), **kw))
    return sb.plan(_sdf(mask), OX, OY, RES, np.asarray(start, float), np.asarray(v0, float), np.zeros(2),
                   np.asarray(target, float), np.zeros(2), CIRC, CIRC_R, pn.SCAN_MARGIN_M, params,
                   random_init, 0, seed)


def _body_clear(mask, ctrl, ts, duration):
    """Least distance (m) of the body's circles beyond their radius along the spline."""
    t = np.linspace(0.0, duration, 200)
    p, v, _ = sb.evaluate(ctrl, ts, t)
    yaw = np.arctan2(v[:, 1], v[:, 0])
    sdf = _sdf(mask)
    worst = np.inf
    for c in _centres(p, yaw).transpose(1, 0, 2):
        i = np.clip(((c[:, 0] - OX) / RES).astype(int), 0, SHAPE[0] - 1)
        j = np.clip(((c[:, 1] - OY) / RES).astype(int), 0, SHAPE[1] - 1)
        worst = min(worst, float((sdf[i, j] - CIRC_R).min()))
    return worst


@unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
class PlanTest(unittest.TestCase):
    def test_it_goes_round_the_box_from_its_state_to_the_target(self):
        mask = _corridor()
        out = _plan(mask, [0.0, 0.0], [4.5, 0.0])
        self.assertTrue(out['ok'], out.get('reason'))
        p, v, _ = sb.evaluate(out['ctrl'], out['ts'], np.array([0.0, out['duration']]))
        np.testing.assert_allclose(p[0], [0.0, 0.0], atol=0.05)
        np.testing.assert_allclose(p[1], [4.5, 0.0], atol=0.1)
        np.testing.assert_allclose(v[0], [0.0, 0.0], atol=0.05)
        self.assertGreater(_body_clear(mask, out['ctrl'], out['ts'], out['duration'] * 2 / 3), 0.0)
        mid = sb.evaluate(out['ctrl'], out['ts'], np.linspace(0, out['duration'], 50))[0]
        self.assertGreater(np.abs(mid[:, 1]).max(), 0.5, 'it went round, not through')

    def test_it_keeps_to_the_speed_limit(self):
        out = _plan(np.zeros(SHAPE, bool), [0.0, 0.0], [3.0, 1.0], max_vel=0.3)
        self.assertTrue(out['ok'], out.get('reason'))
        _, v, _ = sb.evaluate(out['ctrl'], out['ts'], np.linspace(0, out['duration'], 100))
        self.assertLess(np.abs(v).max(), 0.3 * (1 + pn.SCAN_PARAMS['feasibility_tolerance']) + 0.05)

    def test_it_starts_from_the_robots_velocity(self):
        out = _plan(np.zeros(SHAPE, bool), [0.0, 0.0], [3.0, 0.0], v0=(0.3, 0.1))
        self.assertTrue(out['ok'], out.get('reason'))
        _, v, _ = sb.evaluate(out['ctrl'], out['ts'], np.array([0.0]))
        np.testing.assert_allclose(v[0], [0.3, 0.1], atol=0.05)

    def _open_plan(self, v0, target_v, dist=3.5):
        """A plan along the open x axis at the G1's limits (max_vel 0.8, max_acc 0.3): speeds
        every 0.1 s over its duration."""
        params = dict(pn.SCAN_PARAMS, max_vel=0.8, max_acc=0.3)
        out = sb.plan(_sdf(np.zeros(SHAPE, bool)), OX, OY, RES, np.zeros(2), np.array([v0, 0.0]), np.zeros(2),
                      np.array([dist, 0.0]), np.array([target_v, 0.0]), CIRC, CIRC_R, pn.SCAN_MARGIN_M, params,
                      False, 0, 0)
        self.assertTrue(out['ok'], out.get('reason'))
        _, v, _ = sb.evaluate(out['ctrl'], out['ts'], np.arange(0.0, out['duration'], 0.1))
        return np.hypot(*v.T)

    def test_a_walking_robot_is_not_slowed_on_the_way_to_a_local_target(self):
        """The first guess's duration is the start speed's, not a stop's: walking at 0.7 toward a
        local target it passes at max_vel, a plan does not sag on the way (yishang-G1,
        2026-11-27: to 0.19 m/s offline at 3.5 m, the robot then overran a replan and stopped)."""
        for dist in (1.7, 3.5):
            with self.subTest(dist=dist):
                speed = self._open_plan(0.7, 0.8, dist)
                self.assertGreater(speed.min(), 0.65, speed.round(2))
                self.assertGreater(speed.mean(), 0.72, speed.round(2))

    def test_a_plan_to_the_routes_end_still_comes_to_rest(self):
        speed = self._open_plan(0.7, 0.0)
        self.assertLess(speed[-1], 0.15, speed.round(2))

    def test_a_random_first_guess_also_goes_round(self):
        mask = _corridor()
        out = _plan(mask, [0.0, 0.0], [4.5, 0.0], random_init=True, seed=3)
        self.assertTrue(out['ok'], out.get('reason'))
        self.assertGreater(_body_clear(mask, out['ctrl'], out['ts'], out['duration'] * 2 / 3), 0.0)

    def _reach(self, mask, start, target):
        return sb.reach(_sdf(mask), OX, OY, RES, np.asarray(start, float), np.asarray(target, float),
                        CIRC, CIRC_R, pn.SCAN_MARGIN_M, 100000, 0.0)

    def test_reach_an_open_target_as_it_is(self):
        r = self._reach(_corridor(), [0.0, 0.0], [4.5, 0.0])
        self.assertEqual(r['kind'], 'in map')
        np.testing.assert_allclose(r['point'], [4.5, 0.0], atol=RES)

    def test_reach_past_an_occupied_target(self):
        r = self._reach(_corridor(), [0.0, 0.0], [2.3, 0.0])        # in the box at x 2..2.6
        self.assertEqual(r['kind'], 'in map')
        self.assertGreater(r['point'][0], 2.6)

    def test_reach_a_walled_in_target_heads_for_the_edge(self):
        # The target in a closed room; the robot outside it, the room against the grid's top.
        m = np.zeros(SHAPE, bool)
        _box(m, 3.0, 3.2, 0.0, 3.0)
        _box(m, 5.8, 6.0, 0.0, 3.0)
        _box(m, 3.0, 6.0, 0.0, 0.2)
        r = self._reach(m, [0.0, 0.0], [4.5, 1.5])
        self.assertEqual(r['kind'], 'fallback')
        top = OY + SHAPE[1] * RES
        # Toward the grid's top edge, and back from it: reach holds the body's circles, facing as
        # the way heads there (not straight at the edge), on the grid.
        self.assertGreater(r['point'][1], top - 1.0)
        self.assertLess(r['point'][1], top - RES)

    def test_reach_nowhere_from_a_closed_box(self):
        m = np.zeros(SHAPE, bool)
        for x0, x1, y0, y1 in ((-1.2, -1.0, -1, 1), (1.0, 1.2, -1, 1), (-1.2, 1.2, -1.2, -1.0), (-1.2, 1.2, 1.0, 1.2)):
            _box(m, x0, x1, y0, y1)
        self.assertEqual(self._reach(m, [0.0, 0.0], [4.5, 0.0])['kind'], 'none')

    def test_out_of_its_budget_it_fails(self):
        params = dict(pn.SCAN_PARAMS, max_vel=0.5)
        out = sb.plan(_sdf(_corridor()), OX, OY, RES, np.zeros(2), np.zeros(2), np.zeros(2), np.array([4.5, 0.0]),
                      np.zeros(2), CIRC, CIRC_R, pn.SCAN_MARGIN_M, params, False, 0, 0, 1e-3)
        self.assertFalse(out['ok'])
        self.assertEqual(out['reason'], 'time budget')

    @dilated
    def test_reach_from_a_body_pressed_to_a_wall_leaves_along_it(self):
        # Facing along the wall, short of radius + margin: on the A* way's grid (raised by the cap
        # near the start, _scan_relief) a way starting out as the robot heads gets off it.
        sdf = pn.start_relief(_sdf(_pressed()), _sdf(_pressed()), np.array([OX, OY]), RES, np.zeros(2),
                              CIRC, np.inf, 0.2,
                              float(np.hypot(max(ROBOT_CONFIG.front_len, ROBOT_CONFIG.rear_len),
                                             ROBOT_CONFIG.half_width)), pn.SCAN_RELIEF_M)[0]
        r = sb.reach(sdf, OX, OY, RES, np.zeros(2), np.array([3.0, -0.2]), CIRC, CIRC_R,
                     pn.SCAN_MARGIN_M, 100000, 0.0)
        self.assertEqual(r['kind'], 'in map')

    @dilated
    def test_reach_from_pressed_with_the_target_behind_leaves_nose_first(self):
        # A way off backing, or turning about by the wall, is one the robot cannot drive.
        m = _pressed_short_boxed()
        sdf = pn.start_relief(_sdf(m), _sdf(m), np.array([OX, OY]), RES, np.zeros(2),
                              CIRC, np.inf,
                              ROBOT_CONFIG.obstacle.dilation_cells * RES + pn.SCAN_MARGIN_M,
                              float(np.hypot(max(ROBOT_CONFIG.front_len, ROBOT_CONFIG.rear_len),
                                             ROBOT_CONFIG.half_width)), pn.SCAN_RELIEF_M)[0]
        r = sb.reach(sdf, OX, OY, RES, np.zeros(2), np.array([-1.5, -0.2]), CIRC, CIRC_R,
                     pn.SCAN_MARGIN_M, 100000, 0.0)
        self.assertEqual(r['kind'], 'in map')
        k = r['turns'][0]
        self.assertGreaterEqual(k, 1)
        self.assertTrue((r['way'][:k + 1, 0] >= -RES).all(), r['way'][:k + 1])   # no backing before it

    def test_reach_a_target_behind_in_the_open_turns_at_the_start(self):
        r = self._reach(np.zeros(SHAPE, bool), [0.0, 0.0], [-1.0, 0.0])
        self.assertEqual(list(r['turns']), [0])
        self.assertLess(r['way'][3][0], 0.0)

    def test_reach_along_a_corridor_round_a_box_makes_no_turn(self):
        r = self._reach(_corridor(), [0.0, 0.0], [4.5, 0.0])
        self.assertEqual(r['kind'], 'in map')
        self.assertEqual(list(r['turns']), [])

    def test_the_body_terms_gradient_matches_its_cost(self):
        sdf = _sdf(_corridor())
        rng = np.random.default_rng(1)
        # A way past the box's corner, close enough that the circles feel it.
        ctrl = np.stack([np.linspace(0.8, 3.6, 12), 0.45 + 0.1 * np.sin(np.linspace(0, 3, 12))], axis=1)
        ctrl += rng.normal(0, 0.02, ctrl.shape)
        prm = dict(lambda_body=1.0, body_clear=0.1)
        args = (sdf, OX, OY, RES)
        cost, grad = sb.body_cost(*args, ctrl, CIRC, CIRC_R, pn.SCAN_MARGIN_M, prm)
        self.assertGreater(cost, 0.0)
        num = np.zeros_like(ctrl)
        for i in range(3, len(ctrl) - 3):
            for j in range(2):
                e = np.zeros_like(ctrl); e[i, j] = 1e-5
                num[i, j] = (sb.body_cost(*args, ctrl + e, CIRC, CIRC_R, pn.SCAN_MARGIN_M, prm)[0]
                             - sb.body_cost(*args, ctrl - e, CIRC, CIRC_R, pn.SCAN_MARGIN_M, prm)[0]) / 2e-5
        np.testing.assert_allclose(grad[3:-3], num[3:-3], rtol=0.05, atol=1e-3)

    def _walker(self, x0=2.0, y0=-1.2, vx=0.0, vy=0.5, r=0.35):
        times = np.arange(0.0, 3.0 + 1e-9, 0.1)
        centres = np.stack([x0 + vx * times, y0 + vy * times], axis=1)[None]
        return times, np.ascontiguousarray(centres), np.full((1, len(times)), r)

    def test_the_movers_terms_gradient_matches_its_cost(self):
        times, centres, radii = self._walker(x0=1.6, y0=-0.6, vy=0.4)
        rng = np.random.default_rng(2)
        ctrl = np.stack([np.linspace(0.0, 3.4, 18), 0.05 * np.sin(np.linspace(0, 3, 18))], axis=1)
        ctrl += rng.normal(0, 0.02, ctrl.shape)
        prm = dict(lambda_dyn=1.0, dyn_margin=0.1)
        f = lambda c: sb.dyn_cost(c, 0.4, CIRC, CIRC_R, prm, times, centres, radii)
        cost, grad = f(ctrl)
        self.assertGreater(cost, 0.0)
        num = np.zeros_like(ctrl)
        for i in range(3, len(ctrl) - 3):
            for j in range(2):
                e = np.zeros_like(ctrl); e[i, j] = 1e-5
                num[i, j] = (f(ctrl + e)[0] - f(ctrl - e)[0]) / 2e-5
        np.testing.assert_allclose(grad[3:-3], num[3:-3], rtol=0.05, atol=1e-3)

    def test_it_keeps_off_someone_crossing_in_time(self):
        sdf = _sdf(np.zeros(SHAPE, bool))
        base = dict(pn.SCAN_PARAMS, max_vel=0.5)

        def plan(params, walker):
            out = sb.plan(sdf, OX, OY, RES, np.zeros(2), np.zeros(2), np.zeros(2), np.array([4.0, 0.0]),
                          np.zeros(2), CIRC, CIRC_R, pn.SCAN_MARGIN_M, params, False, 0, 0, 0.0,
                          mover_times=walker[0], mover_centres=walker[1], mover_radii=walker[2])
            self.assertTrue(out['ok'], out.get('reason'))
            return out

        def least_gap(out, x0, y0):
            t = np.arange(0.0, min(3.0, out['duration']), 0.05)
            p, v, _ = sb.evaluate(out['ctrl'], out['ts'], t)
            yaw = np.arctan2(v[:, 1], v[:, 0])
            m = np.stack([x0 + 0 * t, y0 + 0.5 * t], axis=1)
            return float(np.hypot(*(_centres(p, yaw) - m[:, None]).T).min()) - CIRC_R - 0.35

        # Someone walking across the way at 0.5 m/s, on it where the robot is 2 s on.
        free = plan(dict(base, lambda_dyn=0.0), self._walker())
        x0 = float(sb.evaluate(free['ctrl'], free['ts'], np.array([2.0]))[0][0, 0]) + 0.3
        walker = self._walker(x0=x0, y0=-1.0, vy=0.5)
        without = least_gap(plan(dict(base, lambda_dyn=0.0), walker), x0, -1.0)
        self.assertLess(without, 0.0, 'without the term it runs into them')
        # The default weight takes most of the way off them (what is left, the movers' hard
        # check refuses); a heavier one clears them.
        self.assertGreater(least_gap(plan(base, walker), x0, -1.0), 0.6 * without)
        self.assertGreater(least_gap(plan(dict(base, lambda_dyn=3000.0), walker), x0, -1.0), 0.0)

    def test_a_wall_across_the_way_is_a_failure(self):
        mask = _box(_corridor(), 2.0, 2.6, -3, 3)
        out = _plan(mask, [0.0, 0.0], [4.5, 0.0])
        self.assertFalse(out['ok'])


def _wrap(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))


def _turn_reach():
    """How far round a turn in place sweeps the circles' clearance."""
    return float(np.max(np.hypot(*CIRC.T))) + CIRC_R + pn.SCAN_CIRCLE_MARGIN_M


def _side():
    """A wall's face from the body's axis a little past what its circles keep off when straight."""
    return float(np.max(np.abs(CIRC[:, 1]))) + CIRC_R + pn.SCAN_CIRCLE_MARGIN_M + 0.06


def _pocket():
    """The robot at the origin facing +x, walls left, right and ahead too close for a turn in
    place; open behind once the rear is 0.2 m past the side walls' ends."""
    m = np.zeros(SHAPE, bool)
    nose = float(np.max(CIRC[:, 0])) + _side()
    _box(m, nose, nose + 0.2, -1.0, 1.0)
    _box(m, -0.2, nose + 0.2, _side(), 1.0)
    return _box(m, -0.2, nose + 0.2, -1.0, -_side())


def _narrow(x0, x1, mask=None):
    """A corridor along x from x0 to x1 the body fits along but cannot turn round in."""
    m = np.zeros(SHAPE, bool) if mask is None else mask
    _box(m, x0, x1, _side(), 3)
    return _box(m, x0, x1, -3, -_side())


def _bind(**over):
    """tinynav_scan_bind as the planner calls it, the functions in `over` in its place."""
    return types.SimpleNamespace(**dict(dict(escape=sb.escape, escape_smooth=sb.escape_smooth, evaluate=sb.evaluate,
                                             rows_clear=sb.rows_clear, plan=sb.plan, reach=sb.reach), **over))


def _escape_way(moves, start=(0.0, 0.0, 0.0)):
    """An escape search's answer: `moves` from `start`, headings as the search gives them --
    the start's plus a multiple of 45 deg in [0, 360), so a turn- from the start reads +315."""
    poses, b = [np.asarray(start, float)], 0
    for mv in moves:
        x, y, h = poses[-1]
        f, l = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        d = {'forward': 0.1 * f, 'back': -0.1 * f, 'left': 0.1 * l, 'right': -0.1 * l}.get(mv, np.zeros(2))
        b = (b + {'turn+': 1, 'turn-': -1}.get(mv, 0)) % 8
        poses.append(np.r_[x + d[0], y + d[1], start[2] + b * np.pi / 4])
    return dict(kind='found', poses=np.array(poses), moves=list(moves), expanded=len(moves), checks=1, budget=False)


@unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
class EscapeTest(unittest.TestCase):
    """tinynav_scan_bind.escape: forward, back, sidestep and turn moves to where SCAN drives on."""

    def _escape(self, mask, start, target, seen=None, radius=1.5, sidestep=True, sdf=None,
                origin=(OX, OY), res=RES):
        sdf = _sdf(mask) if sdf is None else sdf
        unknown = np.zeros(mask.shape, bool) if seen is None else ~seen
        r = sb.escape(sdf, pn.distance_to_unseen(unknown, res), origin[0], origin[1], res,
                      np.asarray(start, float), np.asarray(target, float), np.zeros((0, 2)), CIRC,
                      CIRC_R, pn.SCAN_CIRCLE_MARGIN_M, radius, sidestep, 200000, pn.ESCAPE_GOAL_CHECKS, 100000)
        if r['kind'] == 'found':
            self.assertEqual(len(r['moves']), len(r['poses']) - 1)
            np.testing.assert_allclose(r['poses'][0], start, atol=1e-9)
        return r

    def _rig_1515(self):
        z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'scan_go2_20261124_1515.npz'))
        mask = np.unpackbits(z['mask'])[:int(np.prod(z['shape']))].reshape(z['shape']).astype(bool)
        c, th = z['centre'], float(z['heading'])
        sdf = pn.sdf_off_the_body(mask, z['origin'], float(z['resolution']), c, np.array([np.cos(th), np.sin(th)]),
                                  *ROBOT_CONFIG.collision_footprint())
        return mask, sdf, z['origin'], np.r_[c, th], z['target']

    def test_escape_from_the_1515_wall_steps_left_then_turns(self):
        # The rig, 2026-11-24 15:15: the nose 0.16 m off a wall, cells rear-right, the target behind.
        mask, sdf, origin, start, target = self._rig_1515()
        r = self._escape(mask, start, target, sdf=sdf, origin=origin)
        self.assertEqual(r['kind'], 'found')
        self.assertIn('left', r['moves'])
        self.assertTrue(any(mv.startswith('turn') for mv in r['moves']), r['moves'])
        end = r['poses'][-1]
        self.assertLess(abs(_wrap(np.arctan2(*(target - end[:2])[::-1]) - end[2])), np.pi / 2 + 1e-6)

    def test_escape_in_a_corridor_turns_about_where_it_widens(self):
        # No turn in place where it stands; a bay ahead has room for one.
        bay0, bay1 = 0.6, 0.6 + 2 * _turn_reach() + 0.3
        m = _narrow(-2.0, bay0)
        _narrow(bay1, 8.0, m)
        _box(m, bay0, bay1, _turn_reach() + 0.1, 3)
        _box(m, bay0, bay1, -3, -_turn_reach() - 0.1)
        r = self._escape(m, [0.0, 0.0, 0.0], [-1.5, 0.0])
        self.assertEqual(r['kind'], 'found')
        self.assertIn('forward', r['moves'])
        # Turned in the bay to within a right angle of the target behind: SCAN's from there.
        self.assertGreater(r['poses'][:, 0].max(), 0.6)
        self.assertLessEqual(abs(_wrap(r['poses'][-1][2] - np.pi)), np.pi / 2 + 1e-6)

    def test_escape_never_backs_or_sidesteps_onto_unseen_cells(self):
        seen = np.ones(SHAPE, bool)
        seen[OX + (np.arange(SHAPE[0]) + 0.5) * RES < -0.6] = False
        r = self._escape(_pocket(), [0.0, 0.0, 0.0], [-2.0, 0.0], seen=seen)
        if r['kind'] != 'found':
            return
        far = pn.distance_to_unseen(~seen, RES)

        def at(pose):
            i, j = np.floor((_centres(pose[:2], pose[2]) - [OX, OY]) / RES).astype(int).T
            return far[i, j]
        for mv, a, b in zip(r['moves'], r['poses'][:-1], r['poses'][1:]):
            if mv in ('back', 'left', 'right'):
                for da, db in zip(at(a), at(b)):
                    self.assertGreater(db, 0.0, (mv, b))
                    self.assertTrue(db >= CIRC_R - RES or db >= da - 1e-6, (mv, b))

    def test_escape_with_a_circle_near_unseen_cells_still_sidesteps_away_along_them(self):
        # 15:15 with the cells behind the tail unseen: the rear circle within its radius of them
        # from the start, the way out is the sidestep left that keeps its distance.
        mask, sdf, origin, start, target = self._rig_1515()
        fwd = np.array([np.cos(start[2]), np.sin(start[2])])
        xs = origin[0] + (np.arange(mask.shape[0]) + 0.5) * RES
        ys = origin[1] + (np.arange(mask.shape[1]) + 0.5) * RES
        along = (xs[:, None] - start[0]) * fwd[0] + (ys[None, :] - start[1]) * fwd[1]
        seen = along > min(CIRC[:, 0]) - CIRC_R + 0.1
        r = self._escape(mask, start, target, seen=seen, sdf=sdf, origin=origin)
        self.assertEqual(r['kind'], 'found', r)
        self.assertIn('left', r['moves'])

    def test_escape_blocked_by_unseen_cells_says_where_to_look(self):
        seen = np.ones(SHAPE, bool)
        seen[OX + (np.arange(SHAPE[0]) + 0.5) * RES < -0.4] = False
        r = self._escape(_pocket(), [0.0, 0.0, 0.0], [-2.0, 0.0], seen=seen)
        self.assertEqual(r['kind'], 'unknown')
        self.assertAlmostEqual(_wrap(r['look_yaw'] - np.pi), 0.0, delta=0.8)

    def test_escape_without_sidesteps_takes_none(self):
        mask, sdf, origin, start, target = self._rig_1515()
        r = self._escape(mask, start, target, sdf=sdf, origin=origin, sidestep=False)
        self.assertTrue(r['kind'] != 'found' or not {'left', 'right'} & set(r['moves']), r)

    def test_escape_from_a_start_already_free_to_go_says_start(self):
        self.assertEqual(self._escape(np.zeros(SHAPE, bool), [0.0, 0.0, 0.0], [2.0, 0.0])['kind'], 'start')

    @dilated
    def test_escape_from_a_pressed_start_still_searches(self):
        # On the relieved grid, as reach gets it (test_reach_from_pressed_with_the_target_behind...).
        m = _pressed_short_boxed()
        sdf = pn.start_relief(_sdf(m), _sdf(m), np.array([OX, OY]), RES, np.zeros(2),
                              CIRC, np.inf,
                              ROBOT_CONFIG.obstacle.dilation_cells * RES + pn.SCAN_MARGIN_M,
                              float(np.hypot(max(ROBOT_CONFIG.front_len, ROBOT_CONFIG.rear_len),
                                             ROBOT_CONFIG.half_width)), pn.SCAN_RELIEF_M)[0]
        r = self._escape(m, [0.0, 0.0, 0.0], [-1.5, -0.2], sdf=sdf)
        self.assertEqual(r['kind'], 'found')

    def test_escape_moves_out_of_a_pressed_start(self):
        # The nose circle 0.04 m under its clearance off a wall across the way, on the plain
        # grid; the way out is behind: backing off gets it no nearer, so the search goes on.
        x_wall = OX + (int((1.0 - OX) / RES) + 0.5) * RES        # the wall's first cell centre
        m = _box(np.zeros(SHAPE, bool), x_wall - RES / 4, x_wall + 0.2, -3, 3)
        x0 = x_wall - (CIRC_R + pn.SCAN_CIRCLE_MARGIN_M - 0.04) - float(np.max(CIRC[:, 0]))
        r = self._escape(m, [x0, 0.0, 0.0], [x0 - 1.5, 0.0])
        self.assertEqual(r['kind'], 'found', r)
        self.assertGreater(r['expanded'], 1)

    def test_escape_stops_at_its_budget(self):
        mask, sdf, origin, start, target = self._rig_1515()
        r = sb.escape(sdf, pn.distance_to_unseen(np.zeros(mask.shape, bool), RES), origin[0], origin[1], RES,
                      start, target, np.zeros((0, 2)), CIRC, CIRC_R, pn.SCAN_CIRCLE_MARGIN_M, 1.5, True,
                      200000, 5, 100000, 1e-6)
        self.assertEqual(r['kind'], 'none')
        self.assertTrue(r['budget'])

    def test_escape_keeps_to_its_radius(self):
        # Nose to the end of a corridor 2 m long: out of it, it turns about.
        nose = float(np.max(CIRC[:, 0])) + _side()
        m = _box(_narrow(0.0, 2.0 + nose + 0.2), 2.0 + nose, 2.0 + nose + 0.2, -3, 3)
        self.assertEqual(self._escape(m, [2.0, 0.0, 0.0], [-1.5, 0.0], radius=1.5)['kind'], 'none')
        r = self._escape(m, [2.0, 0.0, 0.0], [-1.5, 0.0], radius=3.0)
        self.assertEqual(r['kind'], 'found')
        self.assertLessEqual(np.hypot(*(r['poses'][:, :2] - [2.0, 0.0]).T).max(), 3.0 + 1e-6)


def _cell_centre(x, y):
    """The centre of the grid cell holding (x, y)."""
    return OX + (np.floor((x - OX) / RES) + 0.5) * RES, OY + (np.floor((y - OY) / RES) + 0.5) * RES


def _unseen_behind(x):
    """Unseen cells where x < `x`, the rest seen."""
    unseen = np.zeros(SHAPE, bool)
    unseen[OX + (np.arange(SHAPE[0]) + 0.5) * RES < x] = True
    return unseen


class CircleTest(unittest.TestCase):
    """circles_over's layout, and tinynav_scan_bind.rows_clear: the circles along rows of poses."""
    SIDE = np.array([[0.0, -0.2], [0.0, 0.2]])      # two circles side by side
    AXIS = np.array([[-0.2, 0.0], [0.2, 0.0]])      # two along the nose

    def test_circles_lie_along_the_longer_side(self):
        off, r = circles_over(0.15, 0.15, 0.25, 2)                 # g1: wider than long
        np.testing.assert_allclose(off, [[0.0, -0.125], [0.0, 0.125]], atol=1e-9)
        self.assertAlmostEqual(r, np.hypot(0.125, 0.15), places=9)

    def test_circles_along_a_long_body_are_unchanged(self):
        off, r = circles_over(0.34, 0.36, 0.17, 2)                 # go2
        np.testing.assert_allclose(off, [[-0.185, 0.0], [0.165, 0.0]], atol=1e-9)
        self.assertAlmostEqual(r, np.hypot(0.175, 0.17), places=9)

    def test_a_scale_that_makes_the_outline_wider_turns_the_circles(self):
        off, _ = circles_over(0.34 * 0.3, 0.36 * 0.3, 0.17, 2)    # 0.21 long, 0.34 wide
        self.assertTrue(np.allclose(off[:, 0], off[0, 0]) and off[0, 1] < 0 < off[1, 1])

    def _rows_clear(self, poses, circ, r, margin, mask=None, unseen=None):
        mask = np.zeros(SHAPE, bool) if mask is None else mask
        unseen = np.zeros(SHAPE, bool) if unseen is None else unseen
        return sb.rows_clear(_sdf(mask), pn.distance_to_unseen(unseen, RES), OX, OY, RES,
                             np.asarray(poses, float), circ, r, margin)

    def _assert_fails(self, out, index, why):
        self.assertEqual((out['ok'], out['index'], out['why']), (False, index, why))

    def _assert_ok(self, out):
        self.assertEqual((out['ok'], out['index'], out['why']), (True, -1, ''))

    @unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
    def test_rows_clear_sees_an_obstacle_beside_a_lateral_circle(self):
        # Circles at lat +-0.2, r 0.1; an obstacle cell 0.33 m left of where the rows end.
        x, y = _cell_centre(0.0, 0.33)
        mask = np.zeros(SHAPE, bool)
        mask[int((x - OX) / RES), int((y - OY) / RES)] = True
        facing_x = [[x - 0.5, 0.0, 0.0], [x, 0.0, 0.0]]
        self._assert_fails(self._rows_clear(facing_x, self.SIDE, 0.1, 0.05, mask), 1, 'collides')
        facing_y = [[x, -0.5, np.pi / 2], [x, 0.0, np.pi / 2]]
        self._assert_ok(self._rows_clear(facing_y, self.SIDE, 0.1, 0.05, mask))

    @unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
    def test_rows_clear_lets_a_pressed_start_move_away(self):
        # A wall whose cells start at y 0.175: the circles at y 0 read 0.175, 0.02 under 0.195.
        mask = _box(np.zeros(SHAPE, bool), -2, 8, 0.16, 3)
        away = [[0.0, -0.02 * k, 0.0] for k in range(4)]
        self._assert_ok(self._rows_clear(away, self.AXIS, 0.145, 0.05, mask))
        along = [[0.05 * k, 0.0, 0.0] for k in range(4)]
        self._assert_ok(self._rows_clear(along, self.AXIS, 0.145, 0.05, mask))
        closer = [[0.0, 0.02 * k, 0.0] for k in range(4)]
        self._assert_fails(self._rows_clear(closer, self.AXIS, 0.145, 0.05, mask), 1, 'collides')

    @unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
    def test_rows_clear_refuses_backing_onto_unseen_cells(self):
        # Unseen cells from 0.3 m behind, the rear circle at -0.2 with r 0.15: within its radius.
        unseen = _unseen_behind(-0.3)
        back = [[-0.05 * k, 0.0, 0.0] for k in range(4)]
        self._assert_fails(self._rows_clear(back, self.AXIS, 0.15, 0.0, unseen=unseen), 1, 'unseen')
        forward = [[-0.05 * k, 0.0, np.pi] for k in range(4)]
        self._assert_ok(self._rows_clear(forward, self.AXIS, 0.15, 0.0, unseen=unseen))
        left = [[0.0, 0.05 * k, 0.0] for k in range(4)]             # sideways, getting no nearer
        self._assert_ok(self._rows_clear(left, self.AXIS, 0.15, 0.0, unseen=unseen))

    @unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
    def test_rows_clear_lets_a_turn_in_place_sweep_unseen_cells(self):
        # Facing +y, turning right to face +x and drifting back under a millimetre a step: the
        # rear circle nearer the unseen cells behind at every step, ending 0.1 m off them.
        turn = [[-0.0008 * k, 0.0, h] for k, h in enumerate(np.linspace(np.pi / 2, 0.0, 10))]
        self._assert_ok(self._rows_clear(turn, self.AXIS, 0.15, 0.0, unseen=_unseen_behind(-0.3)))

    @unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
    def test_rows_clear_does_not_judge_a_held_row_as_moving(self):
        # Facing -x, forward until the front circle is 0.05 m off unseen cells, then held there.
        rows = [[-0.025 * k, 0.0, np.pi] for k in range(3)] + [[-0.05, 0.0, np.pi]] * 10
        self._assert_ok(self._rows_clear(rows, self.AXIS, 0.15, 0.0, unseen=_unseen_behind(-0.3)))

    @unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
    def test_rows_clear_counts_off_grid_circles_as_colliding(self):
        # The grid ends at x 8: the front circle, 0.2 ahead, leaves it at pose 3.
        rows = [[7.65 + 0.05 * k, 0.0, 0.0] for k in range(3)] + [[7.85, 0.0, 0.0]]
        self._assert_fails(self._rows_clear(rows, self.AXIS, 0.1, 0.0), 3, 'collides')

    @unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
    def test_the_body_and_movers_gradients_hold_with_circles_off_the_axis(self):
        circ = np.array([[0.05, -0.2], [0.05, 0.2]])
        sdf = _sdf(_corridor())
        times = np.arange(0.0, 3.0 + 1e-9, 0.1)
        centres = np.ascontiguousarray(np.stack([1.6 + 0 * times, -0.6 + 0.4 * times], axis=1)[None])
        radii = np.full((1, len(times)), 0.35)

        def body(c):
            return sb.body_cost(sdf, OX, OY, RES, c, circ, 0.15, 0.05, dict(lambda_body=1.0, body_clear=0.1))

        def movers(c):
            return sb.dyn_cost(c, 0.4, circ, 0.15, dict(lambda_dyn=1.0, dyn_margin=0.1), times, centres, radii)
        rng = np.random.default_rng(1)
        s = np.sin(np.linspace(0, 3, 12))
        # Along the box, the right circle deep in its clearance; across the walker.
        for f, ctrl in ((body, np.stack([np.linspace(0.8, 3.6, 12), 0.5 + 0.1 * s], axis=1)),
                        (movers, np.stack([np.linspace(0.0, 3.4, 12), 0.05 * s], axis=1))):
            ctrl = ctrl + rng.normal(0, 0.02, ctrl.shape)
            cost, grad = f(ctrl)
            self.assertGreater(cost, 0.0)
            num = np.zeros_like(ctrl)
            for i in range(3, len(ctrl) - 3):
                for j in range(2):
                    e = np.zeros_like(ctrl)
                    e[i, j] = 1e-5
                    num[i, j] = (f(ctrl + e)[0] - f(ctrl - e)[0]) / 2e-5
            np.testing.assert_allclose(grad[3:-3], num[3:-3], rtol=0.05, atol=1e-3)


def _rest_to_rest_s(d, v, a):
    """The least time to go `d` from rest to rest no faster than `v`, accelerating at most `a`."""
    return d / v + v / a if d >= v * v / a else 2.0 * np.sqrt(d / a)


def _chain_s(moves, w_max, lat):
    """How long the move chain takes with each move from rest to rest: translations at
    SCAN_SPOT_SPEED (sidesteps no faster than `lat`) under traj_max_acc, turns at `w_max` spun
    up at SCAN_SPIN_ACC."""
    return sum(_rest_to_rest_s(np.pi / 4, w_max, SCAN_SPIN_ACC) if mv.startswith('turn') else
               _rest_to_rest_s(0.1, min(pn.SCAN_SPOT_SPEED, lat) if mv in ('left', 'right') else pn.SCAN_SPOT_SPEED,
                               ROBOT_CONFIG.traj_max_acc)
               for mv in moves)


def _pocket_by_unseen():
    """(mask, unseen, start): _pocket a cell to the left, the cells back-left of the body unseen
    with the rear circle 0.006 m past its radius off them, the robot at `start` facing +x."""
    y0 = RES / 2
    xs = OX + (np.arange(SHAPE[0]) + 0.5) * RES
    ys = OY + (np.arange(SHAPE[1]) + 0.5) * RES
    unseen = (xs[:, None] < -0.2) & (ys[None, :] > y0 + CIRC_R + 0.006)
    return np.roll(_pocket(), 1, axis=1), unseen, [0.0, y0, 0.0]


def _open_edge():
    """Free up to the grid's edge at x 8, one box far off so the distance is finite."""
    return _box(np.zeros(SHAPE, bool), -2.0, -1.5, -3.0, 3.0)


@unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
class SmoothTest(unittest.TestCase):
    """tinynav_scan_bind.escape_smooth: an escape's moves as one quintic x, y, heading trajectory."""
    W_MAX = min(pn.SCAN_MAX_VYAW, ROBOT_CONFIG.max_angular_vel)
    LAT = ROBOT_CONFIG.max_lateral_vel
    DT, TUBE = 0.1, 0.10
    STILL = 1e-3 / DT          # m/s: a millimetre a row is no motion (rows_clear's STILL_M)
    _rig_1515 = EscapeTest._rig_1515
    _escape = EscapeTest._escape

    def _smooth(self, poses, moves, sdf, unseen=None, origin=(OX, OY), lat_max=None, budget_ms=0.0):
        unseen = np.zeros(sdf.shape, bool) if unseen is None else unseen
        return sb.escape_smooth(sdf, pn.distance_to_unseen(unseen, RES), origin[0], origin[1], RES,
                                np.asarray(poses, float), list(moves), CIRC, CIRC_R, pn.SCAN_CIRCLE_MARGIN_M,
                                ROBOT_CONFIG.traj_max_vel, pn.SCAN_SPOT_SPEED, pn.SCAN_SPOT_SPEED,
                                ROBOT_CONFIG.traj_max_acc, self.W_MAX, self.LAT if lat_max is None else lat_max,
                                self.TUBE, self.DT, budget_ms)

    def _rates(self, out):
        """Body-frame forward and lateral speed and heading rate between consecutive rows."""
        rows = out['poses']
        t = np.minimum(np.arange(len(rows)) * self.DT, out['duration'])
        d, dt = np.diff(rows, axis=0), np.diff(t)
        mid = rows[:-1, 2] + d[:, 2] / 2
        fwd = (d[:, 0] * np.cos(mid) + d[:, 1] * np.sin(mid)) / dt
        lat = (-d[:, 0] * np.sin(mid) + d[:, 1] * np.cos(mid)) / dt
        return fwd, lat, d[:, 2] / dt

    def _assert_drives(self, out, poses):
        """ok, from the search's start to its end at rest, every DT, the heading continuous."""
        self.assertEqual((out['ok'], out['why']), (True, ''), out)
        rows = out['poses']
        self.assertEqual(len(rows), int(np.ceil(out['duration'] / self.DT - 1e-9)) + 1)
        np.testing.assert_allclose(rows[0], poses[0], atol=1e-6)
        np.testing.assert_allclose(rows[-1, :2], poses[-1, :2], atol=1e-6)
        self.assertAlmostEqual(_wrap(rows[-1, 2] - poses[-1, 2]), 0.0, places=6)
        self.assertLessEqual(np.abs(self._rates(out)[2]).max(), 1.1 * self.W_MAX + 1e-6)

    def _rows_clear(self, rows, sdf, unseen=None, origin=(OX, OY)):
        unseen = np.zeros(sdf.shape, bool) if unseen is None else unseen
        return sb.rows_clear(sdf, pn.distance_to_unseen(unseen, RES), origin[0], origin[1], RES, rows, CIRC,
                             CIRC_R, pn.SCAN_CIRCLE_MARGIN_M)

    def test_escape_smooth_on_the_1515_frame_is_clear_and_shorter(self):
        mask, sdf, origin, start, target = self._rig_1515()
        r = self._escape(mask, start, target, sdf=sdf, origin=origin)
        out = self._smooth(r['poses'], r['moves'], sdf, origin=origin)
        self._assert_drives(out, r['poses'])
        self.assertEqual(out['rung'], 'blend')
        self.assertTrue(self._rows_clear(out['poses'], sdf, origin=origin)['ok'])
        self.assertLess(out['duration'], _chain_s(r['moves'], self.W_MAX, self.LAT))

    def test_escape_smooth_respects_the_turning_sidestep_limit(self):
        mask, sdf, origin, start, target = self._rig_1515()
        r = self._escape(mask, start, target, sdf=sdf, origin=origin)
        self.assertIn('left', r['moves'])
        out = self._smooth(r['poses'], r['moves'], sdf, origin=origin)
        self._assert_drives(out, r['poses'])
        _, lat, w = self._rates(out)
        self.assertGreater(np.abs(lat).max(), 0.05)
        allowed = self.LAT * np.maximum(0.0, 1.0 - np.abs(w) / self.W_MAX) * 1.1 + self.STILL
        self.assertTrue(np.all(np.abs(lat) <= allowed), np.c_[lat, w][np.abs(lat) > allowed])

    def test_escape_smooth_keeps_backing_on_seen_cells(self):
        # Backs 0.5 m out of the pocket, the rear circle ending 0.1 m past its radius off the
        # unseen cells: the smoothing may not overshoot onto them.
        unseen = _unseen_behind(-1.0)
        r = self._escape(_pocket(), [0.0, 0.0, 0.0], [-1.0, 0.0], seen=~unseen)
        self.assertEqual(r['moves'][:5], ['back'] * 5)
        sdf = _sdf(_pocket())
        out = self._smooth(r['poses'], r['moves'], sdf, unseen=unseen)
        self._assert_drives(out, r['poses'])
        self.assertTrue(self._rows_clear(out['poses'], sdf, unseen=unseen)['ok'])
        self.assertLess(out['duration'], _chain_s(r['moves'], self.W_MAX, self.LAT))
        # The unseen cells 0.2 m nearer, where the search finds no way: the chain backs the rear
        # circle within its radius of them, the smoothing swings it aside as it backs and turns.
        nearer = _unseen_behind(-0.8)
        self.assertEqual(self._rows_clear(r['poses'], sdf, unseen=nearer)['why'], 'unseen')
        out = self._smooth(r['poses'], r['moves'], sdf, unseen=nearer)
        self._assert_drives(out, r['poses'])
        self.assertTrue(self._rows_clear(out['poses'], sdf, unseen=nearer)['ok'])

    def test_escape_smooth_backs_and_turns_along_unseen_cells_at_their_radius(self):
        # The search backs along the unseen cells and turns left, which swings the nose toward
        # them; the blended smoothing keeps them as the gate does.
        mask, unseen, start = _pocket_by_unseen()
        sdf = _sdf(mask)
        r = self._escape(mask, start, [-1.5, start[1]], seen=~unseen)
        self.assertEqual(r['moves'], ['back'] * 4 + ['turn+', 'back', 'turn+'])
        self.assertTrue(self._rows_clear(r['poses'], sdf, unseen=unseen)['ok'])
        out = self._smooth(r['poses'], r['moves'], sdf, unseen=unseen)
        self._assert_drives(out, r['poses'])
        self.assertEqual(out['rung'], 'blend')
        self.assertTrue(self._rows_clear(out['poses'], sdf, unseen=unseen)['ok'])

    def test_escape_smooth_rests_between_backing_and_a_turn_swinging_toward_unseen_cells(self):
        # Every way to the target behind and right backs along the unseen cells and turns right,
        # swinging the tail toward them: blended, the back runs into the turn, which the seen rule
        # refuses; at rest between them, the gate passes the rows.
        mask, unseen, start = _pocket_by_unseen()
        sdf = _sdf(mask)
        r = self._escape(mask, start, [-1.5, -0.5], seen=~unseen)
        for poses, moves in [(r['poses'], r['moves'])] + list(r['others']):
            self.assertEqual((moves[:5], moves[5]), (['back'] * 5, 'turn-'))
            out = self._smooth(poses, moves, sdf, unseen=unseen)
            self._assert_drives(out, poses)
            self.assertEqual(out['rung'], 'rest', moves)
            self.assertTrue(self._rows_clear(out['poses'], sdf, unseen=unseen)['ok'], moves)
            self.assertLess(out['duration'], _chain_s(moves, self.W_MAX, self.LAT))

    def test_escape_smooth_refuses_where_unseen_cells_wrap_the_end(self):
        # Backing out of the pocket into unseen cells behind and both sides, the rear circle
        # ending within its radius of them: no way of driving it keeps the seen rule.
        xs = OX + (np.arange(SHAPE[0]) + 0.5) * RES
        ys = OY + (np.arange(SHAPE[1]) + 0.5) * RES
        unseen = _unseen_behind(-0.8) | ((xs[:, None] < -0.3) & (np.abs(ys[None, :]) > 0.3))
        moves = ['back'] * 5 + ['turn+'] * 2
        out = self._smooth(_escape_way(moves)['poses'], moves, _sdf(_pocket()), unseen=unseen)
        self.assertEqual((out['ok'], out['why'], out['rung']), (False, 'unseen', 'rest'))

    def test_escape_smooth_from_a_pressed_start_gets_no_nearer_unseen_cells(self):
        # The rear circle 0.03 m inside its radius of the unseen cells behind: sidestepping along
        # them it keeps its distance, need its start distance; turning after, it rests first.
        x = -float(np.max(-CIRC[:, 0])) - (CIRC_R - 0.03)
        unseen = _unseen_behind(x + RES / 2)
        sdf = _sdf(_open_edge())
        for moves, rung in ((['left'] * 3, 'blend'), (['left'] * 3 + ['turn+'] * 2, 'rest')):
            poses = _escape_way(moves)['poses']
            out = self._smooth(poses, moves, sdf, unseen=unseen)
            self._assert_drives(out, poses)
            self.assertEqual(out['rung'], rung)
            self.assertTrue(self._rows_clear(out['poses'], sdf, unseen=unseen)['ok'], moves)

    def test_escape_smooth_drives_forward_by_unseen_cells_as_if_seen(self):
        # Forward toward unseen cells ahead-left, within the circles' radius of them by the end:
        # the seen rule holds no forward motion.
        moves = ['forward'] * 8
        poses = _escape_way(moves, start=(0.0, RES / 2, 0.0))['poses']
        xs = OX + (np.arange(SHAPE[0]) + 0.5) * RES
        ys = OY + (np.arange(SHAPE[1]) + 0.5) * RES
        unseen = (xs[:, None] > 0.6) & (ys[None, :] > 0.15)
        sdf = _sdf(_open_edge())
        out = self._smooth(poses, moves, sdf, unseen=unseen)
        self._assert_drives(out, poses)
        np.testing.assert_allclose(out['poses'], self._smooth(poses, moves, sdf)['poses'], atol=1e-3)
        far = pn.distance_to_unseen(unseen, RES)
        i, j = np.floor((_centres(out['poses'][-1, :2], out['poses'][-1, 2]) - [OX, OY]) / RES).astype(int).T
        self.assertLess(far[i, j].min(), CIRC_R)
        # The integrand there: moving forward, as with every cell seen; backing, the seen rule's.

        def f(v, u):
            return sb.smooth_cost(sdf, pn.distance_to_unseen(u, RES), OX, OY, RES, poses, CIRC, CIRC_R,
                                  pn.SCAN_CIRCLE_MARGIN_M, 0.6, 0.3, 0.3, 0.6, 1.0, 0.3, 0.1, self.DT, poses[-1],
                                  np.array(v, float), np.zeros(3))
        nothing = np.zeros(SHAPE, bool)
        for got, want in zip(f([0.3, 0.0, 0.0], unseen), f([0.3, 0.0, 0.0], nothing)):
            np.testing.assert_array_equal(got, want)
        self.assertGreater(f([-0.3, 0.0, 0.0], unseen)[0], f([-0.3, 0.0, 0.0], nothing)[0])

    def test_escape_smooth_without_lateral_speed_never_sidesteps(self):
        mask, sdf, origin, start, target = self._rig_1515()
        r = self._escape(mask, start, target, sdf=sdf, origin=origin, sidestep=False)
        self.assertEqual(r['kind'], 'found')
        out = self._smooth(r['poses'], r['moves'], sdf, origin=origin, lat_max=0.0)
        self._assert_drives(out, r['poses'])
        self.assertLessEqual(np.abs(self._rates(out)[1]).max(), self.STILL)

    def test_escape_smooth_out_of_budget_says_budget(self):
        mask, sdf, origin, start, target = self._rig_1515()
        r = self._escape(mask, start, target, sdf=sdf, origin=origin)
        out = self._smooth(r['poses'], r['moves'], sdf, origin=origin, budget_ms=1e-6)
        self.assertEqual((out['ok'], out['why'], out['rung']), (False, 'budget', 'blend'))

    def test_escape_smooth_stays_on_the_grid(self):
        # Nose to the grid's edge at x 8 -- the front circle 0.03 m inside it --, a turn left
        # and on: every circle stays on the grid.
        x_end = 8.0 - 0.03 - float(np.max(CIRC[:, 0]))
        moves = ['forward'] * 2 + ['turn+'] * 2 + ['forward'] * 3
        poses = _escape_way(moves, start=(x_end - 0.2, -1.0, 0.0))['poses']
        sdf = _sdf(_open_edge())
        self.assertTrue(self._rows_clear(poses, sdf)['ok'])
        out = self._smooth(poses, moves, sdf)
        self._assert_drives(out, poses)
        rows = out['poses']
        self.assertLess(_centres(rows[:, :2], rows[:, 2])[..., 0].max(), 8.0)
        self.assertTrue(self._rows_clear(rows, sdf)['ok'])
        # Ending with the nose 0.03 m off the grid: refused, off the grid counting as occupied.
        out = self._smooth(poses[:3] + [0.06, 0.0, 0.0], moves[:2], sdf)
        self.assertEqual((out['ok'], out['why']), (False, 'clearance'))

    def test_escape_smooth_unwraps_headings_across_pi(self):
        moves = ['turn+', 'turn+', 'forward']
        poses = _escape_way(moves, start=(1.0, 0.0, 3.0))['poses']
        wrapped = poses.copy()
        wrapped[:, 2] = [_wrap(h) for h in poses[:, 2]]
        self.assertLess(wrapped[-1, 2], 0.0)
        out = self._smooth(wrapped, moves, _sdf(_open_edge()))
        self._assert_drives(out, wrapped)
        self.assertAlmostEqual(out['poses'][-1, 2], 3.0 + np.pi / 2, places=6)
        self.assertLess(out['duration'], _chain_s(moves, self.W_MAX, self.LAT))

    def test_escape_smooth_turns_on_past_a_whole_turn(self):
        # Nine turn- in place: the search's headings run 315, 270, ..., 0, 315 deg; the smoothing
        # turns -405 deg the short way each step, never back by +315.
        moves = ['turn-'] * 9
        poses = _escape_way(moves)['poses']
        out = self._smooth(poses, moves, _sdf(_open_edge()))
        self._assert_drives(out, poses)
        self.assertAlmostEqual(out['poses'][-1, 2], -9 * np.pi / 4, places=6)
        self.assertLessEqual(np.diff(out['poses'][:, 2]).max(), 1e-9)

    def test_the_smoothing_integrands_gradient_matches_its_cost(self):
        sdf = _sdf(_corridor())
        unseen = pn.distance_to_unseen(_unseen_behind(-0.7), RES)
        way = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])

        def f(p, v, a):
            return sb.smooth_cost(sdf, unseen, OX, OY, RES, way, CIRC, CIRC_R, pn.SCAN_CIRCLE_MARGIN_M, 0.6, 0.3,
                                  0.3, 0.6, 1.0, 0.3, 0.1, self.DT, p, v, a)
        # The front circle within its clearance of the box, off the tube, too fast forward and
        # sideways for its turn, accelerating hard; backing too fast past the yaw cap; backing
        # with the rear circle within its radius of the unseen cells; so slowly, and so near the
        # nose, that the seen rule's weight is ramping in.
        slow = 0.75e-3 / self.DT * np.array([np.cos(0.2 + np.radians(42.5)), np.sin(0.2 + np.radians(42.5))])
        for p, v, a in (([1.75, 0.45, 0.3], [0.75, 0.45, 0.4], [0.7, -0.4, 0.2]),
                        ([0.9, 0.35, 0.2], [-0.45, 0.2, -1.3], [0.1, 0.2, 0.0]),
                        ([-0.35, 0.1, 0.2], [-0.2, 0.1, 0.5], [0.0, 0.0, 0.0]),
                        ([-0.35, 0.1, 0.2], [*slow, 0.5], [0.0, 0.0, 0.0])):
            state = np.array([p, v, a])
            cost, grad = f(*state)
            self.assertGreater(cost, 0.0)
            num = np.zeros((3, 3))
            for i in range(3):
                for j in range(3):
                    e = np.zeros((3, 3))
                    e[i, j] = 1e-6
                    num[i, j] = (f(*(state + e))[0] - f(*(state - e))[0]) / 2e-6
            np.testing.assert_allclose(grad, num, rtol=1e-4, atol=1e-2)


@dilated
class ReliefTest(unittest.TestCase):
    ORIGIN = np.array([OX, OY])

    def test_a_start_short_of_nothing_keeps_the_grid(self):
        sdf = _sdf(_corridor())
        out, raised = pn.start_relief(sdf, sdf, self.ORIGIN, RES, np.zeros(2), np.zeros((1, 2)), 0.3, 0.2, 0.6,
                                      0.3)
        self.assertIs(out, sdf)
        self.assertEqual(raised, 0.0)

    def test_the_raise_is_the_shortfall_near_the_start_and_none_far_off(self):
        sdf = _sdf(_pressed())
        pts = CIRC
        need = CIRC_R + pn.SCAN_MARGIN_M
        out, raised = pn.start_relief(sdf, sdf, self.ORIGIN, RES, np.zeros(2), pts, need, 0.2, 0.6, 0.3)
        self.assertGreater(raised, 0.0)

        def at(f, x, y):
            return float(f[int((x - OX) / RES), int((y - OY) / RES)])
        for x, y in CIRC:
            self.assertGreaterEqual(at(out, x, y), need)            # the start passes
        self.assertEqual(at(out, 3.0, 0.0), at(sdf, 3.0, 0.0))      # far off, as it was

    def test_the_slack_is_capped(self):
        sdf = _sdf(_corridor())
        y = 1.4 - 0.25                          # 0.05 short of 0.3 off the wall at y = 1.4
        out, raised = pn.start_relief(sdf, sdf, self.ORIGIN, RES, np.zeros(2), np.array([[0.0, y]]), 0.3, 0.06,
                                      0.6, 0.3)
        self.assertAlmostEqual(raised, 0.06, places=6)

    def test_past_the_cap_the_start_passes_and_no_deeper(self):
        # The body's point 0.1 into an obstacle, needing 0.3: short 0.4, past a cap of 0.2.
        sdf = _sdf(_box(np.zeros(SHAPE, bool), 0.0, 1.0, -1.0, 1.0))

        def at(f, x, y):
            return float(f[int(np.floor((x - OX) / RES)), int(np.floor((y - OY) / RES))])
        start = np.array([[0.1, 0.0]])
        out, raised = pn.start_relief(sdf, sdf, self.ORIGIN, RES, np.zeros(2), start, 0.3, 0.2, 0.6, 0.3)
        self.assertAlmostEqual(raised, 0.3 - at(sdf, 0.1, 0.0) + pn.SCAN_RELIEF_FLOOR_M, places=6)
        self.assertGreater(at(out, 0.1, 0.0), 0.3)                  # where it stands passes
        self.assertGreater(at(out, -0.05, 0.0), 0.3)                # a step back passes
        self.assertLess(at(out, 0.2, 0.0), 0.3)                     # a step in does not

    def test_an_infinite_need_raises_by_the_cap(self):
        sdf = _sdf(_pressed())
        _, raised = pn.start_relief(sdf, sdf, self.ORIGIN, RES, np.zeros(2), CIRC,
                                    np.inf, 0.2, 0.6, 0.3)
        self.assertEqual(raised, 0.2)



class ScanSpeedTest(unittest.TestCase):
    """scan_speed: the speed SCAN plans at under pilot's path_prior speed cap."""

    def test_no_cap_is_traj_max_vel(self):
        for cap in (None, float('inf'), float('nan')):
            self.assertEqual(pn.scan_speed(cap), ROBOT_CONFIG.traj_max_vel, cap)

    def test_a_cap_is_held_between_the_walking_floor_and_max_linear_vel(self):
        between = (ROBOT_CONFIG.traj_max_vel + ROBOT_CONFIG.max_linear_vel) / 2
        self.assertEqual(pn.scan_speed(0.35), 0.35)
        self.assertEqual(pn.scan_speed(between), between)       # over traj_max_vel
        self.assertEqual(pn.scan_speed(0.01), ROBOT_CONFIG.min_linear_vel)
        self.assertEqual(pn.scan_speed(0.0), ROBOT_CONFIG.min_linear_vel)
        self.assertEqual(pn.scan_speed(5.0), ROBOT_CONFIG.max_linear_vel)


@unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
class NodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.n = pn.PlanningNode('scan_test')
        self.n.origin, self.n.resolution = np.array([OX, OY, 0.0]), RES
        self.n.unknown_cells = lambda: np.zeros(SHAPE, bool)
        self.n.dynamic_cells = lambda: np.zeros(SHAPE, bool)   # the masks here are the whole grid

    def tearDown(self):
        self.n.destroy_node()

    def _body(self, xy, th):
        return (self.n.origin, RES, np.asarray(xy, float), np.array([np.cos(th), np.sin(th)]),
                *ROBOT_CONFIG.footprint_from_control())

    def _esdf(self, mask, xy, th):
        """As the frame builds it: the footprint held SCAN_FOOT_CLEARANCE_M off the obstacles."""
        return pn.esdf_off_the_body(mask, (distance_transform_edt(~mask) * RES).astype(np.float32),
                                    *self._body(xy, th)) - pn.SCAN_FOOT_CLEARANCE_M

    def _gate(self, mask, xy, th):
        """(grid, unseen): _scan_refusal's grids for the body at `xy` facing `th` (rad), unrelieved."""
        return pn.sdf_off_the_body(mask, *self._body(xy, th)), pn.distance_to_unseen(self.n.unknown_cells(), RES)

    def _stub(self, way=None, turns=(), plan=None, kind='in map'):
        """reach answering `way` with `turns` (None: no way), plan as given (default sb.plan)."""
        r = dict(kind='none') if way is None else dict(kind=kind, point=way[-1], way=way, turns=list(turns))
        self.reached = []
        self.n._scan = _bind(plan=plan or sb.plan, reach=lambda *a, **k: self.reached.append(1) or r)

    def _no_plan(self, escape=None):
        """reach finding no way and every plan failing; the escape search `escape` (default
        sb.escape), the radius of each call in self.radii."""
        self._stub(None, plan=lambda *a, **k: dict(ok=False, reason='no'))
        self.radii = []
        search = escape or sb.escape

        def spy(*a, **k):
            self.radii.append(k['radius'])
            return search(*a, **k)
        self.n._scan.escape = spy

    def _run(self, mask, target, t0, t1, xy=(0.0, 0.0), th=0.0, until=None):
        """What each frame every 0.1 s from t0 to t1 said, the robot held where it is; up to the
        first that starts with `until`."""
        saids = []
        for k in range(int(round((t1 - t0) / 0.1))):
            saids.append(self._frame(mask, list(xy), th, target, t0 + 0.1 * k)[2])
            if until and saids[-1].startswith(until):
                break
        return saids

    def _radius(self, later):
        length = sum(self.n._collision_fp[:2])
        return max(2.5, 2.5 * length) if later else max(1.5, 1.5 * length)

    def _frame(self, mask, xy, th, target, now):
        return self.n._plan_scan(np.array([xy[0], xy[1], 0.0]), th, mask, self._body(xy, th),
                                 np.asarray(target, float), 31, now, self._esdf(mask, xy, th))

    def test_it_plans_round_the_box_and_drives_on_it(self):
        mask = _corridor()
        row, p, said, stopped = self._frame(mask, [0.0, 0.0], 0.0, [2.2, 0.0], 100.0)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('plan'), said)
        np.testing.assert_allclose(row[0, 0, :2], [0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(pn.heading_of_pose7(row[0, 0]), 0.0, places=6)
        # A tenth of a second on, where it planned: driven on, not planned again.
        traj = self.n._scan_traj
        here = sb.evaluate(traj['ctrl'], traj['ts'], np.array([0.1]))[0][0]
        _, _, said, _ = self._frame(mask, here, 0.0, [2.2, 0.0], 100.1)
        self.assertEqual(said, 'commit')
        self.assertAlmostEqual(self.n._scan_traj['t'], 0.1, places=6)

    def test_standing_sends_the_controller_a_standing_dense_trajectory(self):
        """Stood still -- arrived, or strict follow's blocked route --, the dense trajectory
        cmd_vel_control tracks stands too: the last one driven, sent again, would keep it
        driving that for as long as it stays fresh."""
        from std_msgs.msg import Header
        mask = _corridor()
        self._frame(mask, [0.0, 0.0], 0.0, [2.2, 0.0], 100.0)
        self.assertIsNotNone(self.n._scan_dense)               # a driving one, before
        sent = []
        self.n.dense_pub = type('P', (), {'publish': lambda _s, m: sent.append(m)})()
        body = self._body([0.3, 0.0], 0.0)
        T = np.eye(4)
        T[:3, 3] = [0.3 + ROBOT_CONFIG.camera_fwd, 0.0, 0.0]
        header = Header()
        header.stamp.sec = 100
        self.n._scan_frame(header, T, np.array([0.3, 0.0, 0.0]), mask, body, np.array([2.2, 0.0, 0.0]),
                           True, 1e3, False, 2, None)
        (dense,), = [sent]
        xy = np.array([[q.pose.position.x, q.pose.position.y] for q in dense.poses])
        np.testing.assert_allclose(xy, [[0.3, 0.0]] * len(xy), atol=1e-9)

    def _cap(self, speed, age_s=0.0):
        """/planning/speed_cap as path_prior sends it, a float32, `age_s` (s) ago."""
        self.n.speed_cap_callback(Float32(data=float(np.float32(speed))))
        self.n._speed_cap_stamp_ns -= int(age_s * 1e9)

    def _planned(self, mask, target):
        """(params, the local target's velocity) of each plan a frame from the origin facing +x
        makes to `target`, and what the frame said."""
        calls = []

        def plan(*a, **k):
            calls.append((a[12], np.asarray(a[8], float)))
            return sb.plan(*a, **k)
        self.n._scan, self.n._scan_traj = _bind(plan=plan), None
        said = self._frame(mask, [0.0, 0.0], 0.0, target, 100.0)[2]
        return calls, said

    def test_a_fresh_speed_cap_is_the_speed_scan_plans_at(self):
        """pilot's path_prior speed cap (the capture speed times the map's gain) is the speed
        SCAN plans at, the local target's speed and the trajectory's limit. Without one, or a
        stale one, SCAN_PARAMS as they are."""
        mask = np.zeros(SHAPE, bool)
        for cap, age, want in ((None, 0.0, ROBOT_CONFIG.traj_max_vel), (0.3, 0.0, 0.3),
                               (0.3, 3.0, ROBOT_CONFIG.traj_max_vel)):
            if cap is not None:
                self._cap(cap, age)
            calls, said = self._planned(mask, [3.0, 0.0])
            self.assertTrue(said.startswith('plan'), (cap, said))
            traj = self.n._scan_traj
            self.assertAlmostEqual(traj['max_vel'], want, places=6, msg=cap)
            for params, goal_v in calls:
                self.assertEqual(params, dict(pn.SCAN_PARAMS, max_vel=traj['max_vel']), cap)
                self.assertAlmostEqual(float(np.hypot(*goal_v)), want, places=6, msg=cap)
            v = sb.evaluate(traj['ctrl'], traj['ts'], np.linspace(0.0, traj['duration'], 100))[1]
            self.assertLess(np.hypot(*v.T).max(), want * (1 + pn.SCAN_PARAMS['feasibility_tolerance']) + 0.05, cap)

    def test_a_speed_cap_that_moves_off_the_planned_speed_plans_again(self):
        mask = _corridor()
        self._frame(mask, [0.0, 0.0], 0.0, [2.2, 0.0], 100.0)
        t = 100.0
        for cap, said in ((ROBOT_CONFIG.traj_max_vel - pn.SCAN_SPEED_REPLAN_MPS / 2, 'commit'),
                          (0.3, 'plan')):
            self._cap(cap)
            traj = self.n._scan_traj
            t += 0.1
            here = sb.evaluate(traj['ctrl'], traj['ts'], np.array([t - traj['now'] + traj['t']]))[0][0]
            got = self._frame(mask, here, 0.0, [2.2, 0.0], t)[2]
            self.assertTrue(got.startswith(said), (cap, got))
        self.assertAlmostEqual(self.n._scan_traj['max_vel'], 0.3, places=6)

    def test_a_driven_trajectory_is_held_to_a_lower_cap_while_no_plan_at_it_is_found(self):
        mask = _corridor()
        self._frame(mask, [0.0, 0.0], 0.0, [2.2, 0.0], 100.0)
        traj = self.n._scan_traj
        here = sb.evaluate(traj['ctrl'], traj['ts'], np.array([0.1]))[0][0]
        self.n._scan = _bind(plan=lambda *a, **k: dict(ok=False, reason='no'))
        self._cap(0.3)
        said = self._frame(mask, here, 0.0, [2.2, 0.0], 100.1)[2]
        self.assertTrue(said.startswith('kept'), said)
        self.assertIs(self.n._scan_traj, traj)
        self.assertAlmostEqual(self.n._scan_dense_vel, 0.3, places=6)

    def test_the_escapes_forward_moves_go_no_faster_than_the_cap(self):
        v_fwd = []

        def smooth(*a, **k):
            v_fwd.append(k['v_fwd'])
            return dict(ok=False, why='no', ms=0.0, iters=0, duration=0.0, rung='')
        self.n._scan = _bind(escape_smooth=smooth)
        for cap, want in ((None, ROBOT_CONFIG.traj_max_vel), (0.3, 0.3), (5.0, ROBOT_CONFIG.traj_max_vel)):
            if cap is not None:
                self._cap(cap)
            self.n._escape_smooth_rows(np.zeros((2, 3)), ['forward'], 0.0, None, None, 10.0)
            self.assertAlmostEqual(v_fwd[-1], want, places=6, msg=cap)

    def test_a_start_from_rest_sets_off_no_faster_than_the_speed_planned_at(self):
        nose = (np.zeros(3), 0.0, np.array([2.0, 0.0]), np.array([3.0, 0.0, 0.0]))
        with mock.patch.object(pn, 'ROBOT_CONFIG', dataclasses.replace(
                ROBOT_CONFIG, scan_start_along_heading=True, scan_start_speed=0.3)):
            np.testing.assert_allclose(self.n._scan_start_state(*nose)[0], [0.3, 0.0])
            np.testing.assert_allclose(self.n._scan_start_state(*nose, 0.25)[0], [0.25, 0.0])

    def test_the_controller_is_told_the_speed_the_trajectory_driven_was_planned_at(self):
        sent = []
        self.n.scan_max_vel_pub = type('P', (), {'publish': lambda _s, m: sent.append(m.data)})()
        mask = np.zeros(SHAPE, bool)
        T = np.eye(4)
        T[:3, 3] = [ROBOT_CONFIG.camera_fwd, 0.0, 0.0]
        header = Header()
        header.stamp.sec = 100
        for cap, blocked, want in ((0.4, False, 0.4), (0.4, True, ROBOT_CONFIG.traj_max_vel),
                                   (None, False, ROBOT_CONFIG.traj_max_vel)):
            self.n._speed_cap_stamp_ns = None
            if cap is not None:
                self._cap(cap)
            self.n._scan_traj = None
            self.n._scan_frame(header, T, np.zeros(3), mask, self._body([0.0, 0.0], 0.0),
                               np.array([3.0, 0.0, 0.0]), blocked, 1e3, False, 2 if blocked else 0,
                               self._esdf(mask, [0.0, 0.0], 0.0))
            self.assertAlmostEqual(sent[-1], want, places=6, msg=(cap, blocked))

    def test_a_corridor_a_little_wider_than_the_body_and_its_clearance_is_planned_through(self):
        # Walls 0.03 m further off each side than the footprint's clearance: the circles,
        # 0.31 m off the walls, keep SCAN_CIRCLE_MARGIN_M beyond their radius on the grid.
        front, rear, half_w = ROBOT_CONFIG.footprint_from_control()
        y = half_w + pn.SCAN_FOOT_CLEARANCE_M + 0.03 + (0.0 if pn.SCAN_UNDILATED else 0.15)
        mask = _box(_box(np.zeros(SHAPE, bool), -2, 8, y, 3), -2, 8, -3, -y)
        _, _, said, stopped = self._frame(mask, [0.0, 0.0], 0.0, [3.0, 0.0], 100.0)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('plan'), said)

    def _from_rest_on(self, route, mask=None, along=True, speed=None):
        """The first frame from rest at the origin facing +x on `route`, the model's start
        along the nose `along` at `speed` (None: the model's)."""
        mask = np.zeros(SHAPE, bool) if mask is None else mask
        self.n._route_in_world = lambda: np.asarray(route, float)
        cfg = dataclasses.replace(pn.ROBOT_CONFIG, scan_start_along_heading=along,
                                  **({} if speed is None else {'scan_start_speed': speed}))
        with mock.patch.object(pn, 'ROBOT_CONFIG', cfg):
            return self._frame(mask, [0.0, 0.0], 0.0, list(route[-1]), 100.0)

    def _start(self):
        """(heading the controller is given first, deg off the nose; speed at t=0, m/s) of the
        trajectory planned."""
        traj = self.n._scan_traj
        _, v, _ = sb.evaluate(traj['ctrl'], traj['ts'], np.array([0.0]))
        return np.rad2deg(pn.heading_of_pose7(self.n._scan_dense[0, 0])), float(np.hypot(*v[0]))

    def test_from_rest_a_route_bending_later_is_set_off_on_along_the_nose(self):
        """A route turning 45 deg right 2 m on: planned from rest it first swung 44 deg the
        other way, which the controller turned the body to (8038, 2026-11-27); along the
        nose it sets off within a few degrees of it, at the model's start speed."""
        route = [[0.0, 0.0], [2.0, 0.0], [2.0 + 3.0 * np.cos(-np.pi / 4), 3.0 * np.sin(-np.pi / 4)]]
        _, _, said, stopped = self._from_rest_on(route, along=False)
        self.assertFalse(stopped, said)
        swung, _ = self._start()
        self.assertGreater(swung, 10.0)         # left, away from the bend (44 deg for a g1)
        self.n._scan_traj = None
        _, _, said, stopped = self._from_rest_on(route, speed=0.2)
        self.assertFalse(stopped, said)
        self.assertIn(', along', said)
        heading, speed = self._start()
        self.assertLess(abs(heading), 10.0)
        self.assertLess(abs(heading), swung - 5.0)
        self.assertAlmostEqual(speed, 0.2, places=3)

    def test_from_rest_at_no_start_speed_it_sets_off_from_rest_accelerating_along_the_nose(self):
        """A model with no start speed (every one but the g1): from rest, as it was, its
        acceleration along the nose -- the swing away from the bend under 70% of what it was
        (a g1's 44 deg to 19, a go2's 14 to 9: its speed does the rest, test above)."""
        route = [[0.0, 0.0], [2.0, 0.0], [2.0 + 3.0 * np.cos(-np.pi / 4), 3.0 * np.sin(-np.pi / 4)]]
        self._from_rest_on(route, along=False)
        swung, _ = self._start()
        self.n._scan_traj = None
        _, _, said, _ = self._from_rest_on(route, speed=0.0)
        self.assertIn(', along', said)
        heading, speed = self._start()
        self.assertLess(abs(heading), 0.7 * swung)
        self.assertLess(speed, 1e-3)

    def test_a_start_along_the_nose_refused_is_planned_from_rest_as_before(self):
        """A box 0.55 m in front: the start along the nose runs into it, and the plan is the
        one from rest, round it."""
        mask = _box(np.zeros(SHAPE, bool), 0.55, 1.0, -0.5, 0.5)
        route = [[0.0, 0.0], [4.0, 0.0]]
        _, _, before, _ = self._from_rest_on(route, mask, along=False)
        self.n._scan_traj = None
        _, _, said, stopped = self._from_rest_on(route, mask)
        self.assertFalse(stopped, said)
        self.assertNotIn(', along', said)
        self.assertEqual(said.split(', rebounds')[0], before.split(', rebounds')[0])

    def test_refused_along_the_nose_and_from_rest_that_target_is_not_tried_along_it_again(self):
        """Standing, every plan refused: the start along the nose is not spent on again each
        frame for the same target; from rest is tried every frame, as it was."""
        starts = []

        def no(*a, **k):
            starts.append(bool(np.asarray(a[5], float).any() or np.asarray(a[6], float).any()))
            return dict(ok=False, reason='no')
        self._stub(np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]), plan=no)
        route = [[0.0, 0.0], [4.0, 0.0]]
        self._from_rest_on(route, speed=0.2)
        self.assertEqual(starts[0], True)
        self.assertFalse(any(starts[1:]), starts)
        del starts[:]
        self._from_rest_on(route, speed=0.2)
        self.assertTrue(starts)
        self.assertFalse(any(starts), starts)

    def test_a_target_behind_the_shoulder_is_not_set_off_on_along_the_nose(self):
        """At or past a right angle off the nose the controller turns to it first, as it did."""
        _, _, said, _ = self._from_rest_on([[0.0, 0.0], [-0.5, 2.5]])
        self.assertNotIn(', along', said)

    def test_switched_off_a_plan_from_rest_is_the_one_from_rest(self):
        route = [[0.0, 0.0], [2.0, 0.0], [2.0 + 3.0 * np.cos(-np.pi / 4), 3.0 * np.sin(-np.pi / 4)]]
        _, _, off, _ = self._from_rest_on(route, along=False)
        ctrl_off = self.n._scan_traj['ctrl'].copy()
        self.n._scan_traj = None
        self._from_rest_on(route, along=False)
        self.assertNotIn(', along', off)
        np.testing.assert_allclose(self.n._scan_traj['ctrl'], ctrl_off)

    def test_the_last_legs_trajectory_left_standing_does_not_stop_the_next_setting_off_along_the_nose(self):
        """Pilot ends a leg on its own arrival radius, before the planner's, and the frames stop
        there with the leg's trajectory kept: the next leg, from rest, was planned "under way"
        from it, its start left to SCAN -- 150 deg off the nose on 8038 (2026-11-30, step 18),
        turned to in place and back. Not planned on for SCAN_STALE_S, it is no plan under way."""
        self._from_rest_on([[0.0, 0.0], [0.0, -4.0]], speed=0.2)         # the last leg's
        self.assertIsNotNone(self.n._scan_traj)
        route = [[0.0, 0.0], [2.0, 0.0], [2.0 + 3.0 * np.cos(-np.pi / 4), 3.0 * np.sin(-np.pi / 4)]]
        self.n._route_in_world = lambda: np.asarray(route, float)
        cfg = dataclasses.replace(pn.ROBOT_CONFIG, scan_start_along_heading=True, scan_start_speed=0.2)
        with mock.patch.object(pn, 'ROBOT_CONFIG', cfg):
            _, _, said, stopped = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, list(route[-1]),
                                              100.0 + 60.0)
        self.assertFalse(stopped, said)
        self.assertIn(', along', said)
        heading, speed = self._start()
        self.assertLess(abs(heading), 10.0)
        self.assertAlmostEqual(speed, 0.2, places=3)

    def test_a_trajectory_planned_on_within_the_stale_time_is_still_under_way(self):
        """A frame under SCAN_STALE_S after the last, the robot where the trajectory has it:
        driven on, as before."""
        route = [[0.0, 0.0], [4.0, 0.0]]
        self._from_rest_on(route, speed=0.2)
        traj = self.n._scan_traj
        dt = 0.9 * pn.SCAN_STALE_S
        here = sb.evaluate(traj['ctrl'], traj['ts'], np.array([dt]))[0][0]
        cfg = dataclasses.replace(pn.ROBOT_CONFIG, scan_start_along_heading=True, scan_start_speed=0.2)
        with mock.patch.object(pn, 'ROBOT_CONFIG', cfg):
            _, _, said, _ = self._frame(np.zeros(SHAPE, bool), here, 0.0, [4.0, 0.0], 100.0 + dt)
        self.assertEqual(said, 'commit')
        self.assertIs(self.n._scan_traj, traj)

    def test_a_plan_while_driving_starts_from_the_driven_one_not_the_nose(self):
        """Only a plan from rest is set off along the nose: one planned again under way starts
        at the driven trajectory's velocity, as SCAN does."""
        route = [[0.0, 0.0], [4.0, 0.0]]
        self._from_rest_on(route, speed=0.2)
        calls = []

        def spy(*a, **k):
            calls.append(np.asarray(a[5], float).copy())
            return sb.plan(*a, **k)
        self.n._scan = _bind(plan=spy)
        traj = self.n._scan_traj
        traj['t'] = traj['duration']     # driven to its end: planned again, under way
        cfg = dataclasses.replace(pn.ROBOT_CONFIG, scan_start_along_heading=True, scan_start_speed=0.2)
        with mock.patch.object(pn, 'ROBOT_CONFIG', cfg):
            _, _, said, _ = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [4.0, 0.0], 100.1)
        self.assertNotIn(', along', said)

    def test_a_way_leading_back_is_planned_from_rest(self):
        """Driving +x, the way round now leads back behind the robot while the target is still
        ahead of it: planned from rest, the trajectory sets off along the way -- not a U-turn on
        the spot from the driven velocity, whose heading sweeps the long way round."""
        self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [4.0, 0.0], 100.0)
        traj = self.n._scan_traj
        traj['t'] = 1.0
        here, v, _ = sb.evaluate(traj['ctrl'], traj['ts'], np.array([1.0]))
        self.assertGreater(v[0][0], 0.1)                         # under way, +x
        calls = []

        def spy(*a, **k):
            calls.append(np.asarray(a[5], float).copy())
            return sb.plan(*a, **k)
        self.n._scan = _bind(plan=spy)
        x = float(here[0][0])
        # A wall from just ahead on, between the robot and a target ahead-left: the way is
        # round its near end, behind the robot.
        mask = _box(np.zeros(SHAPE, bool), x - 0.6, 8, 0.6, 1.0)
        target = [x + 0.6, 2.5]
        _, _, said, stopped = self._frame(mask, [x, 0.0], 0.0, target, 101.0)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('plan'), said)
        np.testing.assert_allclose(calls[0], [0.0, 0.0])
        # Where it leaves for: its first point 0.3 m off. (The first dense poses may face the
        # nose: from rest a slow model's trajectory moves under 1 cm in SCAN_LOOK_S.)
        t = self.n._scan_traj
        pos = sb.evaluate(t['ctrl'], t['ts'], np.arange(0.0, t['duration'], 0.05))[0]
        off = pos[np.argmax(np.hypot(*(pos - [x, 0.0]).T) >= 0.3)] - [x, 0.0]
        self.assertGreater(abs(np.degrees(np.arctan2(off[1], off[0]))), 90.0)   # back round the wall

    def test_the_way_direction_is_to_its_first_point_half_a_metre_off(self):
        way = [[0.0, 0.0], [0.1, 0.0], [0.2, 0.3], [-0.5, 0.5], [3.0, 3.0]]
        np.testing.assert_allclose(pn.way_direction([0.0, 0.0], way, [9.0, 9.0]), [-0.5, 0.5])
        np.testing.assert_allclose(pn.way_direction([0.0, 0.0], way[:3], [9.0, 9.0]), [0.2, 0.3])
        np.testing.assert_allclose(pn.way_direction([1.0, 0.0], None, [9.0, 9.0]), [8.0, 9.0])

    def _ghost_gate(self, ghost=True):
        """A wall across x 0.8..1.2 but for a gap at |y| < 0.4 that a ghost fills (or a real
        obstacle: `ghost` False), the target past it; the camera seeing 40 deg each way."""
        mask = _box(_box(np.zeros(SHAPE, bool), 0.8, 1.2, -3, -0.4), 0.8, 1.2, 0.4, 3)
        gap = _box(np.zeros(SHAPE, bool), 0.8, 1.2, -0.4, 0.4)
        self.n._hfov_half = np.deg2rad(40.0)
        self.n.stale_ghosts = lambda now: gap if ghost else np.zeros(SHAPE, bool)
        return mask | gap

    def test_blocked_by_a_ghost_out_of_view_it_turns_to_look_at_it(self):
        mask = self._ghost_gate()
        row, _, said, stopped = self._frame(mask, [0.0, 0.0], np.pi / 2, [2.5, 0.0], 100.0)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('ghost look'), said)
        turned = np.degrees(pn.heading_of_pose7(self.n._scan_back[1][0, -1]))
        self.assertAlmostEqual(turned, 0.0, delta=20.0)            # facing the gap
        # Driven on while it turns, held to the grid without the ghost.
        _, _, said, _ = self._frame(mask, [0.0, 0.0], np.pi / 2 - 0.2, [2.5, 0.0], 100.2)
        self.assertTrue(said.startswith('ghost look'), said)

    def test_a_real_obstacle_in_the_gap_is_no_reason_to_look(self):
        mask = self._ghost_gate(ghost=False)
        _, _, said, _ = self._frame(mask, [0.0, 0.0], np.pi / 2, [2.5, 0.0], 100.0)
        self.assertNotIn('ghost', said)

    def test_a_ghost_in_view_is_not_looked_at(self):
        mask = self._ghost_gate()
        _, _, said, _ = self._frame(mask, [0.0, 0.0], 0.0, [2.5, 0.0], 100.0)
        self.assertNotIn('ghost', said)

    def test_a_ghost_out_of_the_way_is_not_looked_at(self):
        self.n._hfov_half = np.deg2rad(40.0)
        ghost = _box(np.zeros(SHAPE, bool), -1.2, -0.8, -0.2, 0.2)          # behind, the way ahead
        self.n.stale_ghosts = lambda now: ghost
        mask = _box(np.zeros(SHAPE, bool), 0.8, 1.2, -3, 3) | ghost          # and the way shut
        _, _, said, _ = self._frame(mask, [0.0, 0.0], 0.0, [2.5, 0.0], 100.0)
        self.assertNotIn('ghost', said)

    def test_it_looks_once_then_not_again_soon(self):
        mask = self._ghost_gate()
        _, _, said, _ = self._frame(mask, [0.0, 0.0], np.pi / 2, [2.5, 0.0], 100.0)
        self.assertTrue(said.startswith('ghost look'), said)
        self.n._scan_back = None
        _, _, said, _ = self._frame(mask, [0.0, 0.0], np.pi / 2, [2.5, 0.0], 100.0 + pn.GHOST_AGAIN_S / 2)
        self.assertNotIn('ghost', said)
        self.n._scan_back = None
        _, _, said, _ = self._frame(mask, [0.0, 0.0], np.pi / 2, [2.5, 0.0], 100.0 + pn.GHOST_LOOKED_S + 0.5)
        self.assertTrue(said.startswith('ghost look'), said)

    def test_a_ghost_looked_at_is_not_looked_at_again_for_a_while(self):
        """Looked at, then moved off: the same ghost is no reason to look again until
        GHOST_LOOKED_S has passed."""
        mask = self._ghost_gate()
        _, _, said, _ = self._frame(mask, [0.0, 0.0], np.pi / 2, [2.5, 0.0], 100.0)
        self.assertTrue(said.startswith('ghost look'), said)
        self.n._scan_back = None
        t = 100.0 + pn.GHOST_AGAIN_S + 0.5
        _, _, said, _ = self._frame(mask, [0.0, -0.9], np.pi / 2, [2.5, 0.0], t)
        self.assertNotIn('ghost', said)
        self.n._scan_back = None
        _, _, said, _ = self._frame(mask, [0.0, -0.9], np.pi / 2, [2.5, 0.0], 100.0 + pn.GHOST_LOOKED_S + 0.5)
        self.assertTrue(said.startswith('ghost look'), said)

    def test_it_looks_at_most_twice_in_a_while(self):
        mask = self._ghost_gate()
        self.n._ghost_points = [(99.0, np.array([5.0, 2.0])), (99.5, np.array([5.0, -2.0]))]
        _, _, said, _ = self._frame(mask, [0.0, 0.0], np.pi / 2, [2.5, 0.0], 100.0)
        self.assertNotIn('ghost', said)

    def test_a_plan_turning_about_round_a_ghost_looks_at_it_first(self):
        """The ghost shuts the way ahead; a way round is open behind, a turn about: it looks first."""
        self.n._hfov_half = np.deg2rad(40.0)
        ghost = _box(np.zeros(SHAPE, bool), 0.5, 0.9, -0.6, 0.6)
        self.n.stale_ghosts = lambda now: ghost
        mask = _box(_box(np.zeros(SHAPE, bool), 0.5, 0.9, -3, -0.6), 0.5, 0.9, 0.6, 1.6) | ghost
        th = np.deg2rad(-120.0)                   # the way round sets off 139 deg off the nose
        _, _, said, _ = self._frame(mask, [0.0, 0.0], th, [2.0, 0.0], 100.0)
        self.assertTrue(said.startswith('ghost look'), said)
        self.n.stale_ghosts = lambda now: np.zeros(SHAPE, bool)                # the same, a real one
        self.n._scan_back = self.n._ghost_looked = None
        _, _, said, _ = self._frame(mask, [0.0, 0.0], th, [2.0, 0.0], 100.1)
        self.assertNotIn('ghost', said)

    def test_its_clock_stands_while_the_controller_turns_first(self):
        mask = np.zeros(SHAPE, bool)
        _, _, said, _ = self._frame(mask, [0.0, 0.0], 0.0, [0.0, 2.0], 100.0)   # to the left
        self.assertTrue(said.startswith('plan'), said)
        self.n._scan_frozen = (True, time.monotonic())
        _, _, said, _ = self._frame(mask, [0.0, 0.0], 0.0, [0.0, 2.0], 100.5)
        self.assertEqual(said, 'commit')
        self.assertEqual(self.n._scan_traj['t'], 0.0)
        self.n._scan_frozen = (False, time.monotonic())
        self._frame(mask, [0.0, 0.0], 0.0, [0.0, 2.0], 100.6)
        self.assertAlmostEqual(self.n._scan_traj['t'], 0.1, places=6)

    def test_a_turn_in_place_into_a_wall_is_refused(self):
        # A wall to the left, clear of the body standing, inside what a turn sweeps.
        front, rear, half_w = ROBOT_CONFIG.footprint_from_control()
        y = (half_w + float(np.hypot(max(front, rear), half_w))) / 2
        mask = _box(np.zeros(SHAPE, bool), -2, 8, y, 3)
        _, _, said, stopped = self._frame(mask, [0.0, 0.0], 0.0, [-1.5, 0.0], 100.0)
        self.assertNotIn('plan', said)

    def test_the_back_off_is_gone(self):
        # Walled in, the target outside: no blind back-off; the escape finds nothing and gives up.
        saids = self._run(_cell(), [3.0, 0.0], 100.0, 106.0)
        self.assertFalse(any(s.startswith('back off') for s in saids), saids)
        self.assertIn('give up', saids[-1])

    def test_a_turn_about_with_no_way_yet_is_checked_too(self):
        # Setting off away from the nose, the trajectory's heading a turn about: the controller
        # turns in place to it, and that turn is checked.
        ctrl = np.array([[0.0, 0.0]] * 3 + [[-0.3, 0.0], [-0.7, 0.0], [-1.0, 0.0]] + [[-1.0, 0.0]] * 2)
        traj = dict(ctrl=ctrl, ts=1.0, duration=float(len(ctrl) - 3))
        row, turn, _ = self.n._scan_rows(traj, 0.0, np.zeros(3), 0.0, 31)
        self.assertGreater(abs(turn), 3.0)
        # Boxes either side, clear of the body standing, inside what a turn sweeps.
        front, rear, half_w = ROBOT_CONFIG.footprint_from_control()
        y = (half_w + float(np.hypot(max(front, rear), half_w))) / 2
        mask = _box(_box(np.zeros(SHAPE, bool), -0.2, 0.2, y, y + 0.4), -0.2, 0.2, -y - 0.4, -y)
        refusal, _ = self.n._scan_refusal(row, turn, np.zeros(3), 0.0, *self._gate(mask, [0.0, 0.0], 0.0))
        self.assertEqual(refusal, 'turn collides')

    def test_its_way_run_out_and_no_plan_it_stands(self):
        mask = np.zeros(SHAPE, bool)
        self._frame(mask, [0.0, 0.0], 0.0, [2.0, 0.0], 100.0)
        self.n._scan_traj['t'] = self.n._scan_traj['duration']
        self.n._scan = _bind(plan=lambda *a, **k: dict(ok=False, reason='no'))
        _, _, said, stopped = self._frame(mask, [2.0, 0.0], 0.0, [4.0, 0.0], 103.0)
        self.assertTrue(stopped, said)

    def test_its_local_target_is_along_the_route(self):
        route = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 3.0]])
        self.n._route_in_world = lambda: route
        sdf = _sdf(np.zeros(SHAPE, bool))
        pt, v, end = self.n._scan_local_target(sdf, np.array([0.0, 0.1, 0.0]), np.array([1.0, 3.0, 0.0]))
        # 3.5 m on would be (1, 2.5), past the grid's edge (y < 2) less SCAN_EDGE_M.
        np.testing.assert_allclose(pt, [1.0, OY + self.n.grid_shape[1] * RES - pn.SCAN_EDGE_M], atol=RES)
        np.testing.assert_allclose(v, [0.0, pn.SCAN_PARAMS['max_vel']], atol=1e-6)
        self.assertFalse(end)

    def test_an_occupied_route_end_is_moved_back_along_it(self):
        route = np.array([[0.0, 0.0], [1.5, 0.0]])
        self.n._route_in_world = lambda: route
        sdf = _sdf(_box(np.zeros(SHAPE, bool), 1.6, 2.0, -0.5, 0.5))
        pt, v, end = self.n._scan_local_target(sdf, np.zeros(3), np.array([1.5, 0.0, 0.0]))
        self.assertTrue(end)
        np.testing.assert_allclose(v, [0.0, 0.0])
        self.assertLess(pt[0], 1.5)
        self.assertTrue(self.n._scan_free(sdf, pt, 0.0))


    def test_the_grid_sits_ahead_of_the_camera(self):
        self.n._grid_ahead_m = 1.0
        T = np.eye(4)
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # camera z = world x
        T[:3, 3] = [2.0, 3.0, 0.5]
        c = self.n._grid_center(T)
        np.testing.assert_allclose(c[:2], [3.0, 3.0])
        self.assertAlmostEqual(c[2], 0.5 - self.n.z_grid_drop)


    def test_a_local_target_walled_off_gives_way_to_the_route_past_it(self):
        # A closed box round the route at x 2..5, room for the body inside: the local target,
        # 3.5 m on at (3.5, 0), is free but walled off; the route past the box is got to round it.
        route = np.array([[-1.0, 0.0], [7.0, 0.0]])
        self.n._route_in_world = lambda: route
        mask = np.zeros(SHAPE, bool)
        for box in ((2.0, 5.0, 1.0, 1.1), (2.0, 5.0, -1.1, -1.0), (2.0, 2.1, -1.1, 1.1), (4.9, 5.0, -1.1, 1.1)):
            _box(mask, *box)
        row, _, said, stopped = self._frame(mask, [0.0, 0.0], 0.0, [7.0, 0.0], 100.0)
        self.assertFalse(stopped, said)
        self.assertIn('detour', said)
        end = sb.evaluate(self.n._scan_traj['ctrl'], self.n._scan_traj['ts'],
                          np.array([self.n._scan_traj['duration']]))[0][0]
        self.assertGreater(end[0], 5.0)                            # past the box, on the route
        self.assertLess(abs(end[1]), 0.2)

    def test_the_mask_shown_is_the_one_planned_on(self):
        undilated = _box(np.zeros(SHAPE, bool), 1.0, 1.2, -0.1, 0.1)
        dilated = binary_dilation(undilated, iterations=3)
        self.n._obstacles_undilated = undilated
        self.assertIs(self.n._plan_mask(dilated), undilated if pn.SCAN_UNDILATED else dilated)

    def test_the_frame_esdf_is_the_distance_off_the_mask_planned_on(self):
        from dataclasses import replace
        grid = np.zeros(SHAPE + (24,))
        grid[60:64, 40:80, 3:12] = 0.2                     # a wall in the band about z = 0.5
        T = np.eye(4)
        T[2, 3] = 0.5
        self.n.obstacle_config = replace(self.n.obstacle_config, dilation_cells=3)
        band = pn.obstacle_band(grid.shape[2], self.n.origin, RES, T[2, 3], self.n.obstacle_config)
        low, high = pn.occupied_columns(grid, *band, self.n.obstacle_config.occ_threshold)
        cols = types.SimpleNamespace(low=low, high=high, z_lo=band[0], z_hi=band[1])
        self.n._layer_columns = lambda robot_z=None: cols
        for undilated in (True, False):
            with mock.patch.object(pn, 'SCAN_UNDILATED', undilated):
                _, mask, esdf = self.n.build_obstacle_and_esdf(T)
                planned = self.n._obstacles_undilated if undilated else mask
                self.assertEqual(int(mask.sum()) > int(planned.sum()), undilated)
                np.testing.assert_allclose(esdf, distance_transform_edt(~planned).astype(np.float32) * RES,
                                           rtol=1e-6)

    def test_pressed_past_the_cap_it_still_gets_off(self):
        # The nose 0.02 off a wall across its way -- on a b2 0.06 into the side clearance, past
        # the relief's cap: stood still, it gets off rather than stand for good.
        front, _, _ = ROBOT_CONFIG.footprint_from_control()
        mask = _box(np.zeros(SHAPE, bool), front + 0.02, front + 0.42, -0.5, 0.5)
        for k in range(int(pn.ESCAPE_AFTER_S / 0.1) + 2):
            _, _, said, stopped = self._frame(mask, [0.0, 0.0], 0.0, [3.0, -1.2], 100.0 + 0.1 * k)
            if not stopped:
                break
        self.assertFalse(stopped, said)

    @dilated
    def test_pressed_to_a_wall_it_stops_then_plans_off_it(self):
        # Driving, nothing is relieved; stood still, the next frame is.
        _, _, said, stopped = self._frame(_pressed(), [0.0, 0.0], 0.0, [3.0, -0.2], 100.0)
        self.assertTrue(stopped, said)
        _, _, said, stopped = self._frame(_pressed(), [0.0, 0.0], 0.0, [3.0, -0.2], 100.1)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('plan'), said)

    @dilated
    def test_pressed_to_a_wall_it_still_may_not_turn_into_it(self):
        # Behind it on the wall's side: the turn about sweeps its front corner into the wall.
        for now in (100.0, 100.1):
            _, _, said, _ = self._frame(_pressed(), [0.0, 0.0], 0.0, [-3.0, 0.6], now)
            self.assertFalse(said.startswith('plan'), said)

    @dilated
    def test_pressed_with_the_target_behind_it_makes_room_for_the_turn(self):
        # The go2 rig, 2026-11-24: every plan past reach's turn about started with that turn.
        for now in (100.0, 100.1, 100.2):
            row, _, said, stopped = self._frame(_pressed_short_boxed(), [0.0, 0.0], 0.0, [-3.0, -0.8], now)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith(('turn spot (ahead', 'sidestep')), said)
        self.assertGreater(row[0, -1, 0], 0.0)

    def test_a_target_behind_in_the_open_is_planned_without_a_cut(self):
        _, _, said, stopped = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [-1.0, 0.0], 100.0)
        self.assertFalse(stopped, said)
        self.assertNotIn('to turn', said)

    def test_a_turn_a_cell_on_still_drives_or_stands(self):
        way = np.array([[0.0, 0.0], [0.05, 0.0], [0.0, 0.0], [-0.5, 0.0], [-1.0, 0.0]])
        self.n._scan = _bind(reach=lambda *a, **k: dict(kind='in map', point=way[-1], way=way, turns=[1]))
        for now in (100.0, 100.1, 100.2):
            _, _, said, _ = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [-1.0, 0.0], now)
            self.assertTrue(said.startswith(('plan', 'commit', 'stop', 'turn', 'kept', 'back')), said)

    def test_every_attempts_reason_is_said(self):
        # The last attempt's reason alone ('time budget', mostly, on the rig) hid what failed.
        reasons = iter(['solver -1005', 'start in an obstacle', 'solver -1008', 'solver -1005'])
        self.n._scan = _bind(plan=lambda *a, **k: dict(ok=False, reason=next(reasons)))
        _, _, said, stopped = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [2.0, 0.0], 100.0)
        self.assertTrue(stopped, said)
        for why in ('solver -1005', 'start in an obstacle', 'solver -1008'):
            self.assertIn(why, said)

    def test_a_slow_reach_does_not_eat_the_plans_budget(self):
        # On the Jetson a dead end's reach alone took the 15 ms: no plan was ever tried.
        calls = []

        def reach(*a, **k):
            time.sleep(2 * pn.SCAN_BUDGET_MS / 1e3)
            return sb.reach(*a, **k)

        def plan(*a, **k):
            calls.append(1)
            return dict(ok=False, reason='no')
        self.n._scan = _bind(reach=reach, plan=plan)
        self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [2.0, 0.0], 100.0)
        self.assertTrue(calls)

    def _rig_1515(self):
        """(mask, centre, heading, target) of the go2 rig's planner at 2026-11-24 15:15 (its
        own grid, route and target): the nose 0.16 m off a wall, cells behind to the right, the
        target behind; no turn in place passes, nor backing off, and reach finds no way."""
        z = np.load(os.path.join(os.path.dirname(__file__), 'data', 'scan_go2_20261124_1515.npz'))
        mask = np.unpackbits(z['mask'])[:int(np.prod(z['shape']))].reshape(z['shape']).astype(bool)
        self.n.origin, self.n.resolution = np.r_[z['origin'], 0.0], float(z['resolution'])
        self.n.grid_shape = (mask.shape[0], mask.shape[1], self.n.grid_shape[2])
        self.n.unknown_cells = lambda: np.zeros(mask.shape, bool)
        self.n.dynamic_cells = lambda: np.zeros(mask.shape, bool)
        route = z['route'].astype(float)
        self.n._route_in_world = lambda: route
        return mask, z['centre'], float(z['heading']), np.r_[z['target'], 0.0]

    def test_on_the_rigs_dead_end_it_sidesteps_to_where_reach_can_turn_all_the_way(self):
        # 0.1 m left the footprint turns all the way round, but reach's circles do not (27 of 36
        # headings): it would still find no way, and step again, and again. 0.2 m both do.
        mask, c, th, target = self._rig_1515()
        for k in range(4):
            _, _, said, stopped = self._frame(mask, c, th, target, 100.0 + 0.1 * k)
            if not stopped:
                break
        self.assertEqual(said, 'sidestep (left 0.20 m)')

    def test_on_the_rigs_dead_end_it_sidesteps_left(self):
        mask, c, th, target = self._rig_1515()
        for k in range(4):
            row, _, said, stopped = self._frame(mask, c, th, target, 100.0 + 0.1 * k)
            if not stopped:
                break
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('sidestep (left'), said)
        left = np.array([-np.sin(th), np.cos(th)])
        self.assertGreater(float((row[0, -1, :2] - c) @ left), 0.05)
        np.testing.assert_allclose([pn.heading_of_pose7(q) for q in row[0]], th, atol=1e-6)

    def test_a_turn_about_with_no_room_is_not_planned_to(self):
        # A corridor no turn about fits in: driven to reach's turn, the robot would stand there
        # as it stands here (the rig drove into a dead end so at 15:15).
        front, rear, half_w = ROBOT_CONFIG.footprint_from_control()
        y = half_w + 0.12
        m = _box(_box(np.zeros(SHAPE, bool), -2, 8, y, 3), -2, 8, -3, -y)
        out = np.c_[np.arange(21) * 0.05, np.zeros(21)]
        way = np.r_[out, out[::-1][1:] - [0.0, 0.0]]
        self.n._scan = _bind(reach=lambda *a, **k: dict(kind='in map', point=way[-1], way=way, turns=[20]))
        for k in range(3):
            _, _, said, _ = self._frame(m, [0.0, 0.0], 0.0, [-1.0, 0.0], 100.0 + 0.1 * k)
            self.assertNotIn('to turn', said)

    def test_stood_long_it_keeps_the_scene_once(self):
        # The planner's own view of a standstill, to replay it: its grid, pose, target, route
        # and why, written once per standstill.
        with tempfile.TemporaryDirectory() as d:
            self.n._stuck_dump_dir = d
            self.n.unknown_cells = lambda: np.ones(SHAPE, bool)     # no backing off: nothing seen
            self.n._route_in_world = lambda: np.array([[0.0, 0.0], [2.0, 0.0]])
            self.n._scan = _bind(plan=lambda *a, **k: dict(ok=False, reason='no'))
            for k in range(50):
                self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [2.0, 0.0], 100.0 + 0.1 * k)
            files = os.listdir(d)
            self.assertEqual(len(files), 1, files)
            z = np.load(os.path.join(d, files[0]))
            for key in ('mask', 'unknown', 'origin', 'resolution', 'pose', 'target', 'route', 'circles',
                        'margin', 'why', 'escape'):
                self.assertIn(key, z.files)
            self.assertEqual(tuple(z['shape']), SHAPE)
            self.assertLess(os.path.getsize(os.path.join(d, files[0])), 1 << 20)

    def test_a_way_turning_at_the_start_and_on_is_not_turned_to_nowhere(self):
        # turns [0, k]: the turn at the start is the plan's to make; a spot taken for the later one
        # turned by nothing, frame after frame, and the stand-then-back-off clock never ran.
        way = np.array([[0.0, 0.0], [-0.05, 0.0], [-0.10, 0.0], [-0.15, 0.0], [-0.10, 0.0], [-0.05, 0.0],
                        [0.0, 0.0], [0.05, 0.0], [0.10, 0.0], [0.15, 0.0], [0.20, 0.0]])
        self.n._scan = _bind(plan=lambda *a, **k: dict(ok=False, reason='no'),
                             reach=lambda *a, **k: dict(kind='in map', point=way[-1], way=way, turns=[0, 3]))
        saids = [self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [0.2, 0.0], 100.0 + 0.1 * k)[2]
                 for k in range(int(pn.ESCAPE_AFTER_S / 0.1) + 3)]
        self.assertNotIn('turn first', saids)

    def test_a_right_angle_corner_far_on_is_driven_round_not_turned_to(self):
        # A grid corner of reach's way 2 m on is no turn about to stop for: the B-spline rounds it.
        way = np.r_[np.c_[np.arange(41) * 0.05, np.zeros(41)], np.c_[np.full(20, 2.0), np.arange(1, 21) * 0.05]]
        self._stub(way, [40])
        _, _, said, stopped = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [2.0, 1.0], 100.0)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('plan'), said)
        self.assertNotIn('to turn', said)

    def test_a_turn_about_far_on_is_planned_to_not_past(self):
        way = np.r_[np.c_[np.arange(41) * 0.05, np.zeros(41)], np.c_[2.0 - np.arange(1, 11) * 0.05, np.arange(1, 11) * 0.05]]
        self._stub(way, [40])
        _, _, said, stopped = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [1.5, 0.5], 100.0)
        self.assertFalse(stopped, said)
        self.assertIn('to turn', said)

    def test_a_turn_about_near_after_a_start_turn_is_planned_to_not_past(self):
        # turns [0, k]: the escape is not this one's (the start's turn is the plan's), but the
        # B-spline still may not be planned through the turn about at k.
        way = np.r_[np.c_[-np.arange(7) * 0.05, np.zeros(7)], np.c_[-0.3 + np.arange(1, 27) * 0.05, np.zeros(26)]]
        self._stub(way, [0, 6])
        _, _, said, _ = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [1.0, 0.0], 100.0)
        self.assertIn('to turn', said)

    def test_with_room_to_turn_round_no_room_is_made_for_the_turn_to_the_target(self):
        # No plan, the target off the nose, room all round: stepping aside makes no way appear
        # (each step would only restart the frames stood, for ever).
        self._stub(None, plan=lambda *a, **k: dict(ok=False, reason='no'))
        for k in range(60):
            _, _, said, _ = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [-1.0, 1.0], 100.0 + 0.1 * k)
            self.assertFalse(said.startswith(('turn spot', 'sidestep')), said)

    def test_room_made_for_the_turn_to_the_target_ends_with_the_escapes_rounds(self):
        # The rig's 15:15 scene, the robot not getting anywhere (the frames keep its pose): each
        # standstill makes such moves for ESCAPE_AFTER_S at most, and none once it has given up
        # until ESCAPE_RETRY_S starts the rounds over.
        mask, c, th, target = self._rig_1515()
        self._stub(None, plan=lambda *a, **k: dict(ok=False, reason='no'))
        starts, prev, gave_up = [], '', None
        for k in range(450):
            _, _, said, _ = self._frame(mask, c, th, target, 100.0 + 0.1 * k)
            head = said.split(' (')[0]
            if head != prev and head in ('turn spot', 'sidestep'):
                starts.append(k)
            prev = head
            if gave_up is None and 'give up' in said:
                gave_up = k
        self.assertTrue(starts)
        self.assertIsNotNone(gave_up)
        self.assertLess(gave_up, 400)
        retry = gave_up + int(pn.ESCAPE_RETRY_S / 0.1)
        self.assertFalse([k for k in starts if gave_up < k < retry], starts)

    def test_stood_2s_with_no_plan_it_escapes_and_drives_the_moves(self):
        mask, c, th, target = self._rig_1515()
        self._no_plan()
        self.n._scan_escape = lambda *a, **k: None       # step 1 finds nothing
        saids = []
        for k in range(int(pn.ESCAPE_AFTER_S / 0.1) + 4):
            saids.append(self._frame(mask, c, th, target, 100.0 + 0.1 * k)[2])
            if saids[-1].startswith('escape ('):
                break
        self.assertTrue(saids[-1].startswith('escape ('), saids[-3:])
        self.assertIn('left', saids[-1])
        self.assertEqual(self.n._escape_said, 'drive')
        self.assertGreaterEqual(len(saids), int(pn.ESCAPE_AFTER_S / 0.1))

    def test_step_one_moves_do_not_restart_the_episode(self):
        mask, c, th, target = self._rig_1515()
        self._no_plan()

        def useless(init_p, theta0, *a, **k):
            rows = np.repeat(pn.pose7_from(init_p[None, :2], [theta0], init_p[2])[None], 31, axis=1)
            return rows, np.zeros((1, 3)), 'sidestep (useless)', False
        self.n._scan_escape = useless
        saids = [self._frame(mask, c, th, target, 100.0 + 0.1 * k)[2] for k in range(int(pn.ESCAPE_AFTER_S / 0.1) + 4)]
        self.assertIn('sidestep (useless)', saids)
        self.assertTrue(any(s.startswith('escape (') for s in saids), saids[-4:])

    def test_an_escape_free_to_go_leaves_step_one_moving(self):
        # The escape's start passes its goal while SCAN still finds no plan: step 1's moves go on.
        mask, c, th, target = self._rig_1515()
        self._no_plan(lambda *a, **k: dict(kind='start', expanded=0, checks=0, budget=False))
        made = []

        def step_one(init_p, theta0, *a, **k):
            made.append(len(self.radii))
            rows = np.repeat(pn.pose7_from(init_p[None, :2], [theta0], init_p[2])[None], 31, axis=1)
            return rows, np.zeros((1, 3)), 'turn spot (stub)', False
        self.n._scan_escape = step_one
        self._run(mask, target, 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0, xy=c, th=th)
        self.assertTrue(self.radii)
        self.assertTrue(any(k > 0 for k in made), made)

    def test_an_escape_free_to_go_with_no_move_nor_turn_to_make_fails_the_round(self):
        # The escape's start passes its goal while SCAN still finds no plan, step 1 has no move
        # and no turn in place passes here: the round fails.
        mask, c, th, target = self._rig_1515()
        self._no_plan(lambda *a, **k: dict(kind='start', way_yaw=th + np.pi, expanded=0, checks=0, budget=False))
        asked = []
        self.n._scan_escape = lambda *a, **k: asked.append(len(self.radii))
        saids = self._run(mask, target, 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0, xy=c, th=th)
        self.assertTrue(self.radii)
        self.assertTrue(any(k > 0 for k in asked), asked)
        self.assertTrue(any('escape start' in s for s in saids), saids)

    def test_free_to_go_with_no_step_one_move_turns_toward_the_way(self):
        # The target ahead: step 1 has no turn to make room for.
        self._no_plan(lambda *a, **k: dict(kind='start', way_yaw=1.2, expanded=0, checks=1, budget=False))
        saids = self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0,
                          until='escape (')
        self.assertEqual(saids[-1], 'escape (turn +69)')
        self.assertEqual(len(self.radii), 1)

    def test_free_to_go_step_one_moves_first_the_turn_toward_the_way_only_without_one(self):
        # Stood past ESCAPE_AFTER_S, the search finds the start free to go, the target off the
        # nose and (stubbed) no room to turn all the way round.
        self._no_plan(lambda *a, **k: dict(kind='start', way_yaw=1.2, expanded=0, checks=1, budget=False))
        self.n._scan_turns_round = lambda *a, **k: False

        def frame(step_one):
            self.n._escape, self.n._scan_back, self.n._scan_stood = None, None, None
            self.n._scan_still, self.n._scan_episode = 96.9, None
            self.n._scan_standstill(97.0, np.zeros(2))
            self.n._scan_escape = step_one
            return self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [0.0, 3.0], 100.0)[2]

        def move(init_p, theta0, *a, **k):
            rows = np.repeat(pn.pose7_from(init_p[None, :2], [theta0], init_p[2])[None], 31, axis=1)
            return rows, np.zeros((1, 3)), 'turn spot (stub)', False
        self.assertEqual(frame(move), 'turn spot (stub)')
        self.assertEqual(len(self.radii), 1)
        self.assertEqual(frame(lambda *a, **k: None), 'escape (turn +69)')
        self.assertEqual(len(self.radii), 2)

    def test_free_to_go_three_times_gives_up(self):
        # Turned toward the way, SCAN still finds no plan, the robot held where it is: each start
        # is a round, searched ESCAPE_AFTER_S into the standstill after the last turn, and the
        # third is the last.
        self._no_plan(lambda *a, **k: dict(kind='start', way_yaw=1.2, expanded=0, checks=1, budget=False))
        saids = []
        for k in range(300):
            saids.append(self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [3.0, 0.0], 100.0 + 0.1 * k)[2])
            if 'give up' in saids[-1]:
                break
        self.assertIn('give up', saids[-1])
        self.assertEqual([s for s in saids[:-1] if not s.startswith('stop')][-1], 'escape (turn +69)')
        self.assertEqual(len(self.radii), pn.ESCAPE_ROUNDS)

    def test_the_escape_rows_pass_the_refusal_before_driving(self):
        self._no_plan(lambda *a, **k: _escape_way(['forward'] * 9))     # into _cell's wall at x 0.8
        saids = self._run(_cell(), [3.0, 0.0], 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0)
        self.assertTrue(self.radii)
        self.assertFalse(any(s.startswith('escape (') for s in saids), saids)

    def test_a_refused_row_researches_at_most_twice_then_the_round_fails(self):
        self._no_plan(lambda *a, **k: _escape_way(['back'] * 3))
        refusal, refuse = self.n._scan_refusal, [False]

        def refusing(row, *a):
            if refuse[0] and self.n._scan_back is not None:
                return 'collides', refusal(row, *a)[1]
            return refusal(row, *a)
        self.n._scan_refusal = refusing
        t = 100.0 + 0.1 * len(self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 104.0, until='escape ('))
        refuse[0] = True
        self._run(np.zeros(SHAPE, bool), [3.0, 0.0], t, t + 6.0)
        first = self._radius(False)
        self.assertEqual(self.radii[:pn.ESCAPE_RESEARCHES + 1], [first] * (pn.ESCAPE_RESEARCHES + 1))
        self.assertEqual(self.radii[pn.ESCAPE_RESEARCHES + 1], self._radius(True))

    def test_a_found_escape_drives_the_smoothed_rows(self):
        mask, c, th, target = self._rig_1515()
        self._no_plan()
        self.n._scan_escape = lambda *a, **k: None       # step 1 finds nothing
        said = self._run(mask, target, 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0, xy=c, th=th, until='escape (')[-1]
        self.assertTrue(said.startswith('escape (') and said.endswith('; smooth)'), said)
        smooth = self.n._escape['last']['smooth']
        self.assertEqual((smooth['ok'], smooth['why']), (True, ''), smooth)
        rows = self.n._scan_back[1]
        self.assertEqual(rows.shape[1], int(np.ceil(smooth['duration'] / self.n._traj_dt - 1e-9)) + 1)

    def test_a_smoothing_at_rest_says_so(self):
        way = _escape_way(['back'] * 3)
        self._no_plan(lambda *a, **k: way)
        smooth = self.n._scan.escape_smooth
        self.n._scan.escape_smooth = lambda *a, **k: dict(smooth(*a, **k), rung='rest')
        logged = []
        with mock.patch.object(pn, 'frame_log', lambda level, text: logged.append(text)):
            said = self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0,
                             until='escape (')[-1]
        self.assertEqual(said, 'escape (back 0.30; smooth (rest))')
        self.assertRegex([s for s in logged if s.startswith('escape search')][-1],
                         r'smooth \(rest\): ok [\d.]+ ms \d+ it [\d.]+ s')

    def test_a_failed_smoothing_drives_the_move_chain(self):
        way = _escape_way(['back'] * 3)
        self._no_plan(lambda *a, **k: way)
        self.n._scan.escape_smooth = lambda *a, **k: dict(ok=False, why='solver', poses=np.zeros((0, 3)),
                                                          duration=0.0, ms=0.5, iters=7, rung='rest')
        said = self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0,
                         until='escape (')[-1]
        self.assertTrue(said.endswith('; chain: solver)'), said)
        np.testing.assert_allclose(self.n._scan_back[1], self.n._escape_rows(way['poses'], way['moves'], 0.0))
        self.assertEqual(self.n._escape['last']['smooth'],
                         dict(ok=False, why='solver', ms=0.5, iters=7, duration=0.0, rung='rest'))

    def test_smoothed_rows_the_gate_refuses_fall_back_to_the_chain(self):
        # Smoothed through _cell's wall at the nose: the gate refuses them, the moves back pass.
        way = _escape_way(['back'] * 3)
        self._no_plan(lambda *a, **k: way)
        through = np.c_[np.arange(13) * 0.1, np.zeros(13), np.zeros(13)]
        self.n._scan.escape_smooth = lambda *a, **k: dict(ok=True, why='', poses=through, duration=1.2, ms=1.0,
                                                          iters=40, rung='blend')
        said = self._run(_cell(), [3.0, 0.0], 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0, until='escape (')[-1]
        self.assertEqual(said, 'escape (back 0.30; chain: gate)')
        np.testing.assert_allclose(self.n._scan_back[1], self.n._escape_rows(way['poses'], way['moves'], 0.0))
        self.assertEqual(self.n._escape['last']['smooth']['why'], 'gate')

    def test_the_move_chain_turns_the_short_way(self):
        # The search's own answer backing out of the pocket and turning right: its heading after
        # a turn- from the start reads +315 deg, which the chain turns as -45, at the yaw rate.
        mask, unseen, start = _pocket_by_unseen()
        r = sb.escape(_sdf(mask), pn.distance_to_unseen(unseen, RES), OX, OY, RES, np.asarray(start, float),
                      np.array([-1.5, -0.5]), np.zeros((0, 2)), CIRC, CIRC_R, pn.SCAN_CIRCLE_MARGIN_M, 1.5, True,
                      200000, pn.ESCAPE_GOAL_CHECKS, 100000)
        moves = r['moves']
        self.assertEqual((moves[:5], moves[5]), (['back'] * 5, 'turn-'))
        self.assertAlmostEqual(r['poses'][6, 2], 7 * np.pi / 4)
        rows = self.n._escape_rows(r['poses'], moves, 0.0)
        heads = np.unwrap([pn.heading_of_pose7(q) for q in rows[0]])
        w = min(pn.SCAN_MAX_VYAW, ROBOT_CONFIG.max_angular_vel) * self.n._traj_dt
        net = np.pi / 4 * (moves.count('turn+') - moves.count('turn-'))
        self.assertAlmostEqual(heads[-1] - heads[0], net)
        self.assertLessEqual(np.abs(np.diff(heads)).max(), w + 1e-9)
        turns = sum(mv.startswith('turn') for mv in moves)
        self.assertEqual(int((np.abs(np.diff(heads)) > 1e-9).sum()), turns * int(np.ceil(np.pi / 4 / w)))

    @dilated
    def test_escape_candidates_are_gated_on_the_grid_unrelieved(self):
        # Stood pressed to _pressed's wall, the search (stubbed) answers a sidestep 0.06 m toward
        # it, and the smoothing (stubbed) the same: the relieved grid searched on passes it at
        # the gate's margin, the gate's own grid does not, so neither the smoothed rows nor the
        # chain are driven (stuck_unseen_go2).
        way = dict(kind='found', poses=np.array([[0.0, 0.0, 0.0], [0.0, 0.06, 0.0]]), moves=['left'], expanded=1,
                   checks=1, budget=False)
        searched = []
        self._no_plan(lambda *a, **k: searched.append(a[0]) or way)
        chain = self.n._escape_rows(way['poses'], way['moves'], 0.0)
        poses = np.c_[chain[0, :, :2], [pn.heading_of_pose7(q) for q in chain[0]]]
        self.n._scan.escape_smooth = lambda *a, **k: dict(ok=True, why='', poses=poses, ms=1.0, iters=10, rung='blend',
                                                          duration=(len(poses) - 1) * self.n._traj_dt)
        self.n._scan_escape = lambda *a, **k: None       # step 1 finds nothing
        saids = self._run(_pressed(), [3.0, -0.2], 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0, until='escape (')
        self.assertTrue(searched)
        self.assertTrue(self.n._scan_raised)
        self.assertFalse(any(s.startswith('escape (') for s in saids), saids[-3:])
        self.assertTrue(any('escape refused' in s for s in saids), saids[-3:])
        self.assertEqual(self.n._escape['last']['smooth']['why'], 'gate')
        gate, unseen = self._gate(_pressed(), [0.0, 0.0], 0.0)
        self.assertIsNone(self.n._scan_refusal(chain, 0.0, np.zeros(3), 0.0, searched[-1], unseen)[0])
        self.assertEqual(self.n._scan_refusal(chain, 0.0, np.zeros(3), 0.0, gate, unseen)[0], 'collides')

    def test_the_smoothing_shares_one_frame_budget_with_the_search(self):
        # Twelve candidates into _cell's wall, each smoothing spending all it is given: what is
        # handed out ends by the frame's deadline, and the candidates past it are chains only.
        way = _escape_way(['forward'] * 9)
        searched_at, given, chains = [], [], []
        search = dict(way, others=[(way['poses'], way['moves'])] * 11)
        self._no_plan(lambda *a, **k: searched_at.append(time.monotonic()) or search)

        def spending(*a, budget_ms, **k):
            given.append(((time.monotonic() - searched_at[-1]) * 1e3, budget_ms))
            time.sleep(budget_ms / 1e3)
            return dict(ok=False, why='budget', poses=np.zeros((0, 3)), duration=0.0, ms=budget_ms, iters=1,
                        rung='blend')
        self.n._scan.escape_smooth = spending
        chain = self.n._escape_rows
        self.n._escape_rows = lambda *a: chains.append(1) or chain(*a)
        for k in range(int(pn.ESCAPE_AFTER_S / 0.1) + 4):        # up to the first search
            said = self._frame(_cell(), [0.0, 0.0], 0.0, [3.0, 0.0], 100.0 + 0.1 * k)[2]
            if self.radii:
                break
        self.assertIn('escape refused', said)
        self.assertTrue(given)
        for at, budget in given:
            self.assertGreater(budget, 0.0)
            self.assertLessEqual(at + budget, pn.ESCAPE_FRAME_BUDGET_MS)
        self.assertLess(len(given), 12)
        self.assertEqual(len(chains), 12)
        self.assertEqual(self.n._escape['last']['smooth']['why'], 'budget')

    def test_a_refused_smooth_drive_researches_like_a_move_chain(self):
        # Someone steps in under way: the smoothed moves are refused as a move chain's are.
        self._no_plan(lambda *a, **k: _escape_way(['back'] * 3))
        refusal, refuse = self.n._scan_refusal, [False]

        def refusing(row, *a):
            if refuse[0] and self.n._scan_back is not None:
                return 'movers', refusal(row, *a)[1]
            return refusal(row, *a)
        self.n._scan_refusal = refusing
        saids = self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 104.0, until='escape (')
        self.assertEqual(saids[-1], 'escape (back 0.30; smooth)')
        t, refuse[0] = 100.0 + 0.1 * len(saids), True
        researches = []
        for k in range(20):
            said = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [3.0, 0.0], t + 0.1 * k)[2]
            if said.startswith('escape ('):
                self.assertTrue(said.endswith('; smooth)'), said)
                researches.append(self.n._escape['researches'])
            if 'refused under way' in said:
                break
        self.assertEqual(researches, list(range(1, pn.ESCAPE_RESEARCHES + 1)))
        self.assertIn('escape refused under way', said)
        self.assertEqual(self.n._escape['round'], 2)

    def test_a_footprint_grown_mid_escape_refuses_and_researches(self):
        # Backing toward a wall 0.57 m behind the rear: clear for the body, not for it x1.3.
        wall = _box(np.zeros(SHAPE, bool), -2, -1.0, -3, 3)
        answers = iter([_escape_way(['back'] * 5)])
        self._no_plan(lambda *a, **k: next(answers, None) or _escape_way(['forward'] * 3))
        saids = self._run(wall, [3.0, 0.0], 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0, until='escape (')
        self.assertEqual(saids[-1], 'escape (back 0.50; smooth)')
        t = 100.0 + 0.1 * len(saids)
        self.assertEqual(self._frame(wall, [0.0, 0.0], 0.0, [3.0, 0.0], t)[2], saids[-1])
        self.n._use_footprint_scale((1.3, 1.3, 1.3))
        said = self._frame(wall, [0.0, 0.0], 0.0, [3.0, 0.0], t + 0.1)[2]
        self.assertTrue(said.startswith('escape (forward 0.30'), said)
        self.assertEqual(self.n._escape['researches'], 1)
        self.assertEqual(len(self.radii), 2)

    def test_the_dump_and_log_carry_the_smoothing(self):
        mask, c, th, target = self._rig_1515()
        self._no_plan()
        self.n._scan_escape = lambda *a, **k: None       # step 1 finds nothing
        logged = []
        with mock.patch.object(pn, 'frame_log', lambda level, text: logged.append(text)):
            self._run(mask, target, 100.0, 100.0 + pn.ESCAPE_AFTER_S + 1.0, xy=c, th=th, until='escape (')
        searched = [s for s in logged if s.startswith('escape search')]
        self.assertTrue(searched, logged)
        self.assertRegex(searched[-1], r'smooth: ok [\d.]+ ms \d+ it [\d.]+ s')
        with tempfile.TemporaryDirectory() as d:
            self.n._stuck_dump_dir = d
            self.n._dump_standstill(mask, np.r_[c, 0.0], th, target, 100.2, 'test')
            z = np.load(os.path.join(d, os.listdir(d)[0]))
            smooth = json.loads(str(z['escape']))['last']['smooth']
        self.assertEqual(set(smooth), {'ok', 'why', 'ms', 'iters', 'duration', 'rung'})
        self.assertTrue(smooth['ok'])

    def test_three_failed_rounds_give_up_until_the_target_changes(self):
        self._no_plan(lambda *a, **k: dict(kind='none', expanded=0, checks=0, budget=False))
        saids = self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 106.0)
        self.assertIn('give up', saids[-1])
        self.assertEqual(self.radii, [self._radius(False)] + [self._radius(True)] * (pn.ESCAPE_ROUNDS - 1))
        self.assertEqual(self.n._escape_said, 'give_up')
        gave_up_at = self.n._escape['gave_up_at']
        self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 106.0, gave_up_at + pn.ESCAPE_RETRY_S - 0.3)
        self.assertEqual(len(self.radii), pn.ESCAPE_ROUNDS)
        self.n._scan = _bind()
        _, _, said, _ = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [3.0, 2.0], 110.0)
        self.assertTrue(said.startswith('plan'), said)
        self.assertIsNone(self.n._escape_said)

    def test_given_up_it_searches_again_after_ESCAPE_RETRY_S(self):
        """Stood where people hemmed it in, the grid forgets them (OCC_FORGET_S): the rounds
        start over rather than standing for good (G1, 2026-11-30 11:59, 325 s)."""
        self._no_plan(lambda *a, **k: dict(kind='none', expanded=0, checks=0, budget=False))
        self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 106.0)
        gave_up_at = self.n._escape['gave_up_at']
        self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 106.0, gave_up_at + pn.ESCAPE_RETRY_S + 1.0)
        self.assertEqual(self.radii[pn.ESCAPE_ROUNDS], self._radius(False))

    def test_stuck_again_at_the_escape_end_grows_the_radius(self):
        self._no_plan(lambda *a, **k: _escape_way(['back'] * 2))
        self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 106.0)
        self.assertGreaterEqual(len(self.radii), 2)
        self.assertEqual(self.radii[:2], [self._radius(False), self._radius(True)])

    def test_unknown_looks_then_searches_once_more(self):
        answers = iter([dict(kind='unknown', look_yaw=np.pi / 2, expanded=1, checks=0, budget=False)])
        self._no_plan(lambda *a, **k: next(answers, None) or _escape_way(['back']))
        saids = self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 106.0, until='escape (')
        looks = [k for k, s in enumerate(saids) if s.startswith('look (')]
        self.assertTrue(looks, saids)
        self.assertTrue(saids[-1].startswith('escape ('), saids[-3:])
        self.assertEqual(self.radii[:2], [self._radius(False)] * 2)     # the look is the same round

    def test_a_new_target_mid_escape_aborts_it(self):
        self._no_plan(lambda *a, **k: _escape_way(['back'] * 5))
        saids = self._run(np.zeros(SHAPE, bool), [3.0, 0.0], 100.0, 104.0, until='escape (')
        self.assertTrue(saids[-1].startswith('escape ('), saids[-3:])
        self.n._scan = _bind()
        _, _, said, _ = self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [0.0, 2.0], 100.0 + 0.1 * len(saids))
        self.assertTrue(said.startswith('plan'), said)

    def test_the_escape_wait_does_not_hold_the_turn_in_place(self):
        self.n._scan_escape_after = 1e9
        out = self.n._scan_escape(np.zeros(3), 0.0, 2.0, *self._gate(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0), 100.0, 31)
        self.assertIsNotNone(out)
        self.assertEqual(out[2], 'turn first')

    def test_a_standstill_that_cannot_be_written_does_not_stop_the_planner(self):
        self._stub(None, plan=lambda *a, **k: dict(ok=False, reason='no'))
        with tempfile.NamedTemporaryFile() as f:
            self.n._stuck_dump_dir = os.path.join(f.name, 'sub')      # under a file: unwritable
            for k in range(45):
                _, _, said, _ = self._frame(_cell(), [0.0, 0.0], 0.0, [3.0, 0.0], 100.0 + 0.1 * k)
        self.assertTrue(said.startswith(('stop', 'back off')), said)

    def test_a_standstill_with_escape_searches_is_still_written(self):
        self._stub(None, plan=lambda *a, **k: dict(ok=False, reason='no'))
        with tempfile.TemporaryDirectory() as d:
            self.n._stuck_dump_dir = d
            for k in range(70):      # past the escape's search at 2 s
                self._frame(_cell(), [0.0, 0.0], 0.0, [3.0, 0.0], 100.0 + 0.1 * k)
            self.assertTrue([f for f in os.listdir(d) if f.endswith('.npz')])

    def test_a_sidestep_into_someone_is_refused(self):
        gate = self._gate(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0)
        self.n._mover_forecast = lambda times, now=None: (np.tile([[[0.0, 0.6]]], (1, len(times), 1)),
                                                          np.full((1, len(times)), 0.25))
        rows = pn.pose7_from(np.c_[np.zeros(11), np.arange(11) * 0.03], np.zeros(11), 0.0)[None]
        self.assertEqual(self.n._scan_refusal(rows, 0.0, np.zeros(3), 0.0, *gate)[0], 'movers')

    def test_stood_still_an_unchanged_frame_is_not_planned_again(self):
        self._stub(None, plan=lambda *a, **k: dict(ok=False, reason='no'))
        counts = []
        for now in (100.0, 100.1, 100.15, 100.4):
            before = len(self.reached)
            self._frame(_cell(), [0.0, 0.0], 0.0, [3.0, 0.0], now)
            counts.append(len(self.reached) - before)
        self.assertEqual(counts[2], 0)
        self.assertGreater(counts[3], 0)

    def test_the_warm_up_runs_before_the_first_frame(self):
        # At start no frame has set the grid's origin yet.
        del self.n.origin
        self.n._warm_up()
        self.assertFalse(hasattr(self.n, 'origin'))

    def test_the_warm_up_leaves_no_trace(self):
        before = self.n.unknown_cells
        self.n._warm_up()
        self.assertIs(self.n.unknown_cells, before)
        self.assertIsNone(self.n._scan_traj)
        self.assertIsNone(self.n._scan_back)
        self.assertIsNone(self.n._scan_still)
        self.assertIsNone(self.n._scan_episode)

    @dilated
    def test_pressed_the_raise_never_grows_frame_to_frame(self):
        # A frame further in than the last is not raised from where it now stands: the slack
        # would let it in a little deeper every frame.
        self._frame(_pressed(), [0.0, 0.0], 0.0, [3.0, -0.2], 100.0)        # stands
        self._frame(_pressed(), [0.0, 0.0], 0.0, [3.0, -0.2], 100.05)       # relieved
        first = dict(self.n._scan_raised)
        self.assertIn('circles', first)
        self.n._scan_traj = None
        self._frame(_pressed(), [0.0, 0.04], 0.0, [3.0, -0.2], 100.1)
        for k, v in self.n._scan_raised.items():
            self.assertLessEqual(v, first[k] + 1e-9, k)
        self._frame(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0, [3.0, -0.2], 100.2)
        self.assertEqual(self.n._scan_raised, {})          # off the wall: a fresh start next time

    @dilated
    def test_pressed_by_a_person_it_is_not_relieved(self):
        # The same wall as _pressed, but on the dynamic layer: someone standing there.
        wall = _pressed()
        self.n.dynamic_cells = wall.copy
        for now in (100.0, 100.1):
            _, _, said, stopped = self._frame(wall, [0.0, 0.0], 0.0, [3.0, -0.2], now)
            self.assertFalse(said.startswith('plan'), said)

    def test_refused_only_its_turn_about_it_drives_on_to_where_it_can_turn(self):
        # A box by the rear-left corner inside what a turn about sweeps, walls clear of a full
        # turn, the target behind.
        front, rear, half_w = ROBOT_CONFIG.footprint_from_control()
        reach = float(np.hypot(max(front, rear), half_w))
        about = reach + 2 * RES
        k = 0.8 * reach / np.sqrt(2.0)
        m = np.zeros(SHAPE, bool)
        _box(m, -2, 8, about + 0.15, 3)
        _box(m, -2, 8, -3, -about - 0.15)
        _box(m, -k - 0.2, -k, k, k + 0.2)
        row, p, said, stopped = self._frame(m, [0.0, 0.0], 0.0, [-3.0, 0.0], 100.0)
        self.assertFalse(stopped, said)
        self.assertTrue(said.startswith('turn spot (ahead'), said)
        self.assertGreater(p[0, 0], 0.0)
        self.assertGreater(row[0, -1, 0], 0.0)                      # straight on along +x
        np.testing.assert_allclose(row[0, :, 1], 0.0, atol=1e-9)
        _, _, said, _ = self._frame(m, [0.05, 0.0], 0.0, [-3.0, 0.0], 100.2)
        self.assertTrue(said.startswith('turn spot'), said)            # driven on while it passes

    def _bend(self):
        # From the robot facing +x, a row that sidesteps along +x facing +y: the controller
        # turns in place at its second pose first.
        k = np.arange(1, 11)
        pos = np.c_[np.r_[0.0, 0.05 + 0.0 * k], np.zeros(11)]
        heads = np.r_[0.0, np.full(10, np.pi / 2)]
        return pn.pose7_from(pos, heads, 0.0)[None]

    def test_driven_a_sharp_bend_is_a_turn_in_place_first(self):
        driven = self.n._scan_executed(self._bend(), 0.0, np.zeros(3))
        heads = np.unwrap([pn.heading_of_pose7(q) for q in driven[0]])
        w = min(pn.SCAN_MAX_VYAW, ROBOT_CONFIG.max_angular_vel) * self.n._traj_dt
        self.assertTrue((np.abs(np.diff(heads)) <= w + 1e-9).all())
        self.assertAlmostEqual(heads[-1], np.pi / 2, delta=pn.SCAN_HEADING_THRESHOLD)
        # A tick that starts over the threshold off the row's heading turns where it stands.
        xy = driven[0, :, :2]
        spun = np.abs(np.pi / 2 - heads[1:-1]) > pn.SCAN_HEADING_THRESHOLD
        self.assertTrue(spun.any())
        np.testing.assert_allclose(xy[2:][spun], xy[1:-1][spun], atol=1e-12)
        self.assertLessEqual(np.hypot(*xy.T).max(), 0.05 + 1e-9)          # never past the row's step

    def test_what_the_turn_mid_way_sweeps_refuses_the_rows(self):
        # A post at the circles' far end, facing in between: clear of them facing +x and facing
        # +y, inside them on the way -- what the controller's turn in place sweeps. On a 1 cm grid.
        res, shape = 0.01, (200, 200)
        self.n.origin, self.n.resolution = np.array([-1.0, -1.0, 0.0]), res
        circ, r = self.n._circles
        end = int(np.argmax(np.abs(circ[:, 0])))
        ang = np.pi / 4 + (np.pi if circ[end, 0] < 0 else 0.0)
        c = np.array([0.05, 0.0]) + (abs(circ[end, 0]) + r - 0.03) * np.array([np.cos(ang), np.sin(ang)])
        xs = -1.0 + (np.arange(shape[0]) + 0.5) * res
        ys = -1.0 + (np.arange(shape[1]) + 0.5) * res
        mask = np.zeros(shape, bool)
        mask[np.ix_(np.abs(xs - c[0]) <= 0.01, np.abs(ys - c[1]) <= 0.01)] = True
        grid = pn.sdf_off_the_body(mask, self.n.origin, res, np.zeros(2), np.array([1.0, 0.0]), *self.n._collision_fp)
        row = self._bend()
        self.assertTrue(self._clear(row, grid)['ok'])                     # the rows, as they face
        refusal, _ = self.n._scan_refusal(row, 0.0, np.zeros(3), 0.0, grid, self._far(shape))
        self.assertEqual(refusal, 'collides')

    def _passage(self, slack):
        # Walls along x from 0.6 m, a passage as wide as the body and its side clearance both
        # sides, plus `slack` (m).
        w = 2 * (ROBOT_CONFIG.half_width + pn.SCAN_FOOT_CLEARANCE_M) + slack
        return _box(_box(np.zeros(SHAPE, bool), 0.6, 4.0, w / 2, 3.0), 0.6, 4.0, -3.0, -w / 2)

    @unittest.skipUnless(pn.SCAN_UNDILATED, 'the robot plans on the dilated grid')
    def test_undilated_a_passage_a_little_wider_than_body_and_clearance_plans_through(self):
        _, _, said, stopped = self._frame(self._passage(0.04), [0.0, 0.0], 0.0, [3.5, 0.0], 100.0)
        self.assertTrue(said.startswith('plan'), said)

    @unittest.skipUnless(pn.SCAN_UNDILATED, 'the robot plans on the dilated grid')
    def test_undilated_a_passage_narrower_than_body_and_clearance_does_not(self):
        # Whatever it does instead -- stand, or head elsewhere (reach's fallback) --, its body
        # does not go in.
        row, _, said, stopped = self._frame(self._passage(-0.06), [0.0, 0.0], 0.0, [3.5, 0.0], 100.0)
        self.assertLess(row[0, :, 0].max(), 0.6, said)

    def test_a_dead_end_plans_toward_the_grids_edge(self):
        m = np.zeros(SHAPE, bool)
        _box(m, 1.5, 1.7, -3.0, 3.0)                                            # wall across, ahead
        self.n.grid_shape = (SHAPE[0], SHAPE[1], self.n.grid_shape[2])
        self.n._route_in_world = lambda: np.array([[0.0, 0.0], [3.0, 0.0]])
        _, _, said, stopped = self._frame(m, [0.0, 0.0], 0.0, [3.0, 0.0], 100.0)
        self.assertIn('fallback', said)

    def _clear(self, row, grid, unseen=None):
        """sb.rows_clear on the rows `row` (1, S, 7) with the node's circles and gate margin."""
        if unseen is None:
            unseen = np.zeros(grid.shape, bool)
        poses = np.c_[row[0, :, :2], [pn.heading_of_pose7(q) for q in row[0]]]
        return sb.rows_clear(grid, pn.distance_to_unseen(unseen, self.n.resolution), float(self.n.origin[0]),
                             float(self.n.origin[1]), self.n.resolution, poses, *self.n._circles,
                             self.n._gate_margin())

    def _straight(self, x0, x1, y=0.0, step=0.03):
        """Rows facing +x along y = `y` from x0 to x1 (m), every `step` (m)."""
        xs = np.r_[np.arange(x0, x1, np.sign(x1 - x0) * step), x1]
        return pn.pose7_from(np.c_[xs, np.full(len(xs), y)], np.zeros(len(xs)), 0.0)[None]

    def _far(self, shape):
        return pn.distance_to_unseen(np.zeros(shape, bool), self.n.resolution)

    def test_the_gate_reads_circles_not_the_footprint(self):
        # A wall 0.03 m off the body's side from x 0.6 on: the footprint clears it, the circles'
        # bulge past the side (radius less half-width, 0.07 m on a go2) does not.
        front, rear, half_w = self.n._collision_fp
        self.assertGreater(self.n._circles[1] - half_w, 0.05)
        mask = _box(np.zeros(SHAPE, bool), 0.6, 8, half_w + 0.03, 3)
        row = self._straight(0.0, 1.0)
        for q in row[0]:
            self.assertFalse((mask & pn.footprint_cells(SHAPE, self.n.origin, RES, q[:2], np.array([1.0, 0.0]),
                                                        front, rear, half_w)).any())
        grid = pn.sdf_off_the_body(mask, *self._body([0.0, 0.0], 0.0))
        self.assertEqual(self.n._scan_refusal(row, 0.0, np.zeros(3), 0.0, grid, self._far(SHAPE))[0], 'collides')

    def _drive(self, mask, target, frames):
        """(said, row, pose (x, y, heading)) of each frame every traj_dt, the robot put where the
        frame before had it next."""
        xy, th, out = np.zeros(2), 0.0, []
        for k in range(frames):
            row, _, said, _ = self._frame(mask, xy, th, target, 100.0 + self.n._traj_dt * k)
            out.append((said, row, np.r_[xy, th]))
            xy, th = row[0, 1, :2].copy(), pn.heading_of_pose7(row[0, 1])
        return out

    def test_rows_scan_plans_pass_the_gate(self):
        for mask, target in ((_corridor(), [3.5, 0.0]), (_cell(), [-0.9, 0.0])):
            frames = self._drive(mask, target, 30)
            driven = [f for f in frames if f[0] == 'commit' or f[0].startswith('plan')]
            self.assertGreater(len(driven), 20, [f[0] for f in frames])
            for said, row, pose in driven:
                grid = pn.sdf_off_the_body(mask, *self._body(pose[:2], pose[2]))
                out = self._clear(row, grid)
                self.assertTrue(out['ok'], (said, pose, out))

    def test_b2_keeps_its_side_clearance_at_the_gate(self):
        # On a 5 mm grid, the circles' centres on cell centres: the distance read is the gap to
        # the wall to within 5 mm. The wall starts ahead, so the rows bring the body to it.
        from tinynav.core.robot_specs import B2_CONFIG
        res, shape = 0.005, (600, 400)
        self.n.origin, self.n.resolution = np.array([-1.0, -1.0, 0.0]), res
        y = -1.0 + 200.5 * res
        ys = -1.0 + (np.arange(shape[1]) + 0.5) * res
        xs = -1.0 + (np.arange(shape[0]) + 0.5) * res
        with mock.patch.object(pn, 'ROBOT_CONFIG', B2_CONFIG), mock.patch.object(pn, 'SCAN_UNDILATED', True):
            self.n._use_footprint_scale(B2_CONFIG.footprint_scale)
            front, _, half_w = self.n._collision_fp
            self.assertAlmostEqual(self.n._gate_margin(), self.n._circle_margin())
            self.assertAlmostEqual(self.n._circles[1] + self.n._gate_margin(), half_w + 0.08)
            row = self._straight(0.0, 1.0, y)
            body = (self.n.origin, res, np.array([0.0, y]), np.array([1.0, 0.0]), *self.n._collision_fp)
            for gap, refused in ((0.07, 'collides'), (0.09, None)):
                mask = np.zeros(shape, bool)
                mask[np.ix_(xs >= front + 0.3, ys >= y + half_w + gap)] = True
                grid = pn.sdf_off_the_body(mask, *body)
                self.assertEqual(self.n._scan_refusal(row, 0.0, np.r_[0.0, y, 0.0], 0.0, grid,
                                                      self._far(shape))[0], refused, gap)

    def test_backing_onto_unseen_cells_is_refused_anywhere_in_the_row(self):
        # Forward 0.3 m, then back 0.5 m: the rear circle ends within its radius of the unseen
        # cells, which begin 0.1 m behind the circles where the robot stands.
        row = np.concatenate([self._straight(0.0, 0.3), self._straight(0.3, -0.2)[:, 1:]], axis=1)
        grid = pn.sdf_off_the_body(np.zeros(SHAPE, bool), *self._body([0.0, 0.0], 0.0))
        behind = _unseen_behind(float(self.n._circles[0][:, 0].min() - self.n._circles[1]) - 0.1)
        unseen = pn.distance_to_unseen(behind, RES)
        self.assertEqual(self.n._scan_refusal(row, 0.0, np.zeros(3), 0.0, grid, unseen)[0], 'unseen')
        self.assertIsNone(self.n._scan_refusal(row[:, :11], 0.0, np.zeros(3), 0.0, grid, unseen)[0])

    @dilated
    def test_a_pressed_start_planned_on_the_relieved_grid_drives_out_past_the_gate(self):
        # SCAN plans out of it on the relieved grid; the gate passes the plan on the unrelieved.
        mask, target = _pressed(), [3.0, -0.2]
        self._frame(mask, [0.0, 0.0], 0.0, target, 100.0)
        row, _, said, _ = self._frame(mask, [0.0, 0.0], 0.0, target, 100.1)
        self.assertTrue(self.n._scan_raised)
        self.assertTrue(said.startswith('plan'), said)
        out = self._clear(row, self._gate(mask, [0.0, 0.0], 0.0)[0])
        self.assertTrue(out['ok'], out)

    def _faces_on_cell_centres(self, inside):
        """The mask, on a grid shifted half a cell so the faces of what `inside(x, y)` marks fall
        on cell centres: the distance read is the gap to them (on the plain grid, faces on cell
        edges, stuck_unseen_go2's 0.8 m corridor reads 5 cm wider than it is)."""
        self.n.origin = np.array([OX - RES / 2, OY - RES / 2, 0.0])
        xs = self.n.origin[0] + (np.arange(SHAPE[0]) + 0.5) * RES
        ys = self.n.origin[1] + (np.arange(SHAPE[1]) + 0.5) * RES
        return inside(*np.meshgrid(np.round(xs, 6), np.round(ys, 6), indexing='ij'))

    def test_the_gate_reads_the_grid_unrelieved_when_the_body_is_pressed(self):
        # stuck_unseen_go2: a go2 stood in a 0.8 m corridor facing 64 deg, its circles pressed.
        # SCAN turns it +92 deg, then drives toward -x: on the relieved grid the gate passed
        # that, and the controller drove its front corner 0.028 m into the wall.
        mask = self._faces_on_cell_centres(lambda x, y: (x <= 0.55) & (
            ((np.abs(y) >= 0.40) & (np.abs(y) <= 0.45)) | ((x >= 0.50) & (np.abs(y) <= 0.45))))
        th, here = np.radians(64.0), np.zeros(3)
        ctrl = np.array([[0.0, 0.0]] * 3 + [[-0.08, 0.04], [-0.3, 0.08], [-0.6, 0.08], [-1.0, 0.05],
                                            [-1.4, 0.0]] + [[-1.4, 0.0]] * 2)
        traj = dict(ctrl=ctrl, ts=0.5, duration=(len(ctrl) - 3) * 0.5)
        self._stub(np.array([[0.0, 0.0], [-1.8, 0.0]]),
                   plan=lambda *a, **k: dict(ok=True, rebounds=0, restarts=0, **traj))
        self.n._scan.escape = lambda *a, **k: dict(kind='none')
        self.n._scan_still = 99.9                                   # stood: relieved
        _, _, said, stopped = self._frame(mask, here[:2], th, [-1.8, 0.0], 100.0)
        self.assertTrue(self.n._scan_raised)
        self.assertTrue(stopped, said)
        self.assertIn('turn collides', said)
        # The same rows on the relieved grid pass: the frame above read it unrelieved.
        row, turn, _ = self.n._scan_rows(traj, 0.0, here, th, 31)
        self.assertGreater(np.degrees(turn), 80.0)
        relieved, _ = self.n._scan_relief(mask, self._body(here[:2], th), self._esdf(mask, here[:2], th))
        self.assertIsNone(self.n._scan_refusal(row, turn, here, th, relieved, self._far(SHAPE))[0])

        # Its nose 0.01 m into its circle's clearance of a wall ahead, stood: it backs straight out.
        self.n._scan_raised, self.n._scan_traj = {}, None
        circ, circ_r = self.n._circles
        face = float(circ[:, 0].max() + circ_r - 0.01)
        mask = self._faces_on_cell_centres(lambda x, y: (x >= face - 1e-6) & (x <= face + 0.4) & (np.abs(y) <= 0.5))
        self.n._scan_still = 99.9
        self.n._scan_back = (100.0, self._straight(0.0, -0.3), 'turn spot (back 0.30 m)')
        _, _, said, _ = self._frame(mask, [0.0, 0.0], 0.0, [-1.8, 0.0], 100.0)
        self.assertTrue(self.n._scan_raised)
        self.assertEqual(said, 'turn spot (back 0.30 m)')

    def test_a_target_behind_with_unseen_cells_under_the_rear_is_turned_to(self):
        # The cells behind never seen, from under the rear circle on: the turn about is no
        # backing, and the way on after it is nose first.
        circ, r = self.n._circles
        self.n.unknown_cells = lambda: _unseen_behind(float(circ[:, 0].min() - r) + 0.15)
        saids = self._run(np.zeros(SHAPE, bool), [-1.5, 0.0], 100.0, 100.4)
        for said in saids:
            self.assertTrue(said.startswith(('turn first', 'plan', 'commit')), saids)

    def test_the_rows_as_driven_round_a_bend_are_not_backing(self):
        # Turning to a trajectory that leaves to the left, and one bending left 90 deg: the
        # controller translates with up to SCAN_HEADING_THRESHOLD of heading error, which may
        # not read as sideways onto the unseen cells right behind the robot.
        circ, r = self.n._circles
        unseen = _unseen_behind(float(circ[:, 0].min() - r) - 0.05)
        grid = pn.sdf_off_the_body(np.zeros(SHAPE, bool), *self._body([0.0, 0.0], 0.0))
        for ctrl in ([[0.0, 0.0]] * 3 + [[0.0, 0.3], [0.0, 0.7], [0.0, 1.0]] + [[0.0, 1.0]] * 2,
                     [[0.0, 0.0]] * 3 + [[0.3, 0.0], [0.5, 0.2], [0.5, 0.5], [0.5, 0.9]] + [[0.5, 0.9]] * 2):
            ctrl = np.array(ctrl)
            row, turn, _ = self.n._scan_rows(dict(ctrl=ctrl, ts=1.0, duration=float(len(ctrl) - 3)), 0.0,
                                             np.zeros(3), 0.0, 31)
            driven = self.n._scan_executed(row, 0.0, np.zeros(3))
            self.assertTrue(self._clear(driven, grid, unseen)['ok'], self._clear(driven, grid, unseen))
            self.assertIsNone(self.n._scan_refusal(row, turn, np.zeros(3), 0.0, grid,
                                                   pn.distance_to_unseen(unseen, RES))[0])

    def test_the_rows_are_driven_at_their_first_steps_speed_unless_turned_to_first(self):
        # 0.5 m/s along +x from the robot facing 30 deg left of it: driven from 0.43 forward and
        # 0.25 right; turned to first (a turn over SCAN_TURN_CHECK_RAD), from a standstill.
        grid, unseen = self._gate(np.zeros(SHAPE, bool), [0.0, 0.0], 0.0)
        k = np.arange(11)
        row = pn.pose7_from(np.c_[0.05 * k, np.zeros(11)], np.zeros(11), 0.0)[None]
        th = np.pi / 6
        for turn, v0 in ((0.0, [0.5 * np.cos(th), -0.5 * np.sin(th)]), (np.pi / 2, [0.0, 0.0])):
            with mock.patch.object(self.n, '_scan_executed', wraps=self.n._scan_executed) as executed:
                self.n._scan_refusal(row, turn, np.zeros(3), th, grid, unseen)
            np.testing.assert_allclose(executed.call_args.args[3], v0, atol=1e-9)



@unittest.skipUnless(sb is not None, 'tinynav_scan_bind is not built')
class TrackTest(unittest.TestCase):
    """cmd_vel_control's _track_dense: SCAN's closed-loop controller on the dense trajectory."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.c = CmdVelControlNode()
        self.frozen = []
        self.c.frozen_pub.publish = lambda m: self.frozen.append(m.data)

    def tearDown(self):
        self.c.destroy_node()

    def _robot(self, x, y, yaw):
        q = pn.pose7_from(np.array([[x, y]]), [yaw], 0.0)[0]
        R_ = pn.quat_to_matrix(q[3:])
        cam = np.array([x, y, 0.0]) + R_ @ ROBOT_CONFIG.cam_offset_3d
        o = Odometry()
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, cam)
        o.pose.pose.orientation.x, o.pose.pose.orientation.y = float(q[3]), float(q[4])
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = float(q[5]), float(q[6])
        self.c.pose = o

    def _dense(self, xy, heads):
        rows = pn.pose7_from(np.asarray(xy, float), heads, 0.0)
        m = Path()
        for r in rows:
            ps = PoseStamped()
            ps.pose.position.x, ps.pose.position.y = float(r[0]), float(r[1])
            ps.pose.orientation.x, ps.pose.orientation.y = float(r[3]), float(r[4])
            ps.pose.orientation.z, ps.pose.orientation.w = float(r[5]), float(r[6])
            m.poses.append(ps)
        self.c._on_dense(m)

    def test_on_its_heading_it_drives_along_it(self):
        self._robot(0.0, 0.0, 0.0)
        self._dense([[0.03 * k, 0.0] for k in range(31)], [0.0] * 31)            # 0.3 m/s along x
        cmd = self.c._track_dense(0.1)
        self.assertAlmostEqual(cmd.linear.x, 0.3 + self.c.scan_kp_pos * 0.03, delta=0.01)   # 0.1 s on
        self.assertAlmostEqual(cmd.linear.y, 0.0, delta=1e-6)
        self.assertEqual(self.frozen, [False])

    def test_off_to_one_side_it_steps_across(self):
        self._robot(0.0, -0.1, 0.0)                                              # 0.1 m right of it
        self._dense([[0.03 * k, 0.0] for k in range(31)], [0.0] * 31)
        cmd = self.c._track_dense(0.1)
        self.assertAlmostEqual(cmd.linear.y, self.c.scan_kp_pos * 0.1, delta=0.01)

    def test_a_tracked_tick_logs_what_it_tracked_and_sent(self):
        """The `[track]` line a sway is read off: the heading and the position error the tick
        tracked from, and the command as published."""
        said, sent = [], []
        self.c.logger = type('L', (), {'info': lambda _s, m: said.append(m),
                                       'warning': lambda _s, m: None, 'error': lambda _s, m: None})()
        self.c.cmd_pub = type('P', (), {'publish': lambda _s, m: sent.append(m)})()
        self.c._nav_active = True
        self._robot(0.0, -0.1, 0.0)                                              # 0.1 m right of it
        self._dense([[0.03 * k, 0.0] for k in range(31)], [0.0] * 31)
        self.c.cmd_timer_callback()
        lines = [m for m in said if m.startswith('[track]')]
        self.assertEqual(len(lines), 1, said)
        self.assertIn(' vio ', lines[0])
        self.assertIn('e_left=+0.100', lines[0])
        self.assertIn(f'vy={sent[-1].linear.y:+.3f}', lines[0])

    def test_the_depth_brake_caps_the_forward_speed_while_fresh(self):
        self._robot(0.0, 0.0, 0.0)
        self._dense([[0.06 * k, 0.0] for k in range(31)], [0.0] * 31)            # 0.6 m/s along x
        self.c.prev_cmd.linear.x = 0.6
        self.c._brake = (0.3, time.monotonic())
        self.assertAlmostEqual(self.c._gentle(self.c._track_dense(0.1), 0.1).linear.x, 0.3)
        self.c._brake = (0.3, time.monotonic() - 1.0)                            # stale
        self.assertGreater(self.c._gentle(self.c._track_dense(0.1), 0.1).linear.x, 0.5)

    def test_it_holds_its_forward_speed_to_the_speed_the_trajectory_was_planned_at(self):
        """planning_node sends the speed each trajectory was planned at (the map's speed cap,
        or traj_max_vel): a lower one slows the robot, a higher one lets it past traj_max_vel,
        never past max_linear_vel."""
        self._robot(0.0, 0.0, 0.0)
        fast = [[0.12 * k, 0.0] for k in range(31)]                              # 1.2 m/s along x
        for sent, want in ((None, ROBOT_CONFIG.traj_max_vel), (0.3, 0.3), (0.95, 0.95),
                           (5.0, ROBOT_CONFIG.max_linear_vel)):
            if sent is not None:
                self.c._on_scan_max_vel(Float32(data=sent))
            self._dense(fast, [0.0] * 31)
            self.assertAlmostEqual(self.c._track_dense(0.1).linear.x, want, places=6, msg=sent)

    def test_a_brake_under_the_chassis_floor_stands_it(self):
        self._robot(0.0, 0.0, 0.0)
        self._dense([[0.06 * k, 0.0] for k in range(31)], [0.0] * 31)
        self.c.prev_cmd.linear.x = 0.6
        self.c._brake = (0.5 * ROBOT_CONFIG.min_linear_vel, time.monotonic())
        self.assertEqual(self.c._gentle(self.c._track_dense(0.1), 0.1).linear.x, 0.0)

    def test_far_off_its_heading_it_turns_in_place_and_says_so(self):
        self._robot(0.0, 0.0, 0.0)
        self._dense([[0.0, 0.03 * k] for k in range(31)], [np.pi / 2] * 31)      # off to the left
        cmd = self.c._track_dense(0.1)
        self.assertEqual((cmd.linear.x, cmd.linear.y), (0.0, 0.0))
        self.assertGreater(cmd.angular.z, 0.0)
        self.assertEqual(self.frozen, [True])
        self.assertEqual(self.c.exec_time, 0.0)

    def _driven(self, xy, heads, theta0=0.0, v0=(0.0, 0.0)):
        """(positions, headings): planning_node.controller_drive on these rows with this
        controller's gains and limits, from the first row's place facing `theta0` at the
        body-frame speed `v0`."""
        c, xy = self.c, np.asarray(xy, float)
        return pn.controller_drive(xy, np.asarray(heads, float), xy[0].copy(), theta0, np.asarray(v0, float),
                                   c.scan_kp_yaw, c.scan_kp_pos, c.scan_heading_threshold, c.scan_max_vyaw,
                                   c.scan_max_vx, c.scan_max_vy, c.max_linear_acc, SCAN_SPIN_ACC, c.planner_dt)

    def test_the_model_drives_as_the_controller_does(self):
        # _gentle(_track_dense) ticked without the chassis floors from what was sent last, its
        # commands integrated as the model does: the same poses. A clock of 1/8 s keeps
        # exec_time exact.
        for name in ('min_effective_linear_speed', 'min_effective_angular_speed', 'min_effective_spin_speed'):
            setattr(self.c, name, 0.0)
        self.c.planner_dt = dt = 0.125
        k = np.arange(30)
        xy = np.c_[0.04 * k, 0.15 * np.sin(k / 6.0)]
        heads = np.r_[np.zeros(3), np.full(10, 1.2), np.linspace(1.2, -0.3, 17)]
        self._dense(xy, heads)
        self.c.prev_cmd.linear.x, self.c.prev_cmd.linear.y = 0.2, 0.05
        out_p, out_h = self._driven(xy, heads, v0=(0.2, 0.05))
        x, y, yaw = 0.0, 0.0, 0.0
        for m in range(1, len(out_p)):
            self._robot(x, y, yaw)
            cmd = self.c.prev_cmd = self.c._gentle(self.c._track_dense(dt), dt)
            c, s = np.cos(yaw), np.sin(yaw)
            x += (c * cmd.linear.x - s * cmd.linear.y) * dt
            y += (s * cmd.linear.x + c * cmd.linear.y) * dt
            yaw += cmd.angular.z * dt
            np.testing.assert_allclose(out_p[m], [x, y], atol=1e-6, err_msg=f'tick {m}')
            self.assertAlmostEqual(out_h[m], yaw, delta=1e-6)
        self.assertIn(True, self.frozen)                         # it turned in place on the way
        self.assertLessEqual(len(out_p), 3 * len(xy))

    def test_driven_sidestep_while_turning_fast_falls_behind(self):
        # 0.3 m left at 0.3 m/s while the heading turns 90 deg at the yaw cap: at the cap the
        # controller does not step sideways, so the body falls behind the rows.
        w, dt = self.c.scan_max_vyaw, self.c.planner_dt
        k = np.arange(31)
        xy = np.c_[np.zeros(31), 0.03 * np.minimum(k, 10)]
        out_p, _ = self._driven(xy, np.minimum(w * dt * k, np.pi / 2))
        self.assertLess(out_p[10, 1], 0.5 * xy[10, 1])

    def test_driven_straight_rows_at_their_speed_keep_up_with_them(self):
        # Forward 1 m at 0.5 m/s, then held, the body already at 0.5 m/s: on the rows' line facing
        # along it, tick for tick never behind them and at most one row step ahead (the P term
        # chases the pose the clock has just moved to), never past their end, and ends at it.
        k = np.arange(51)
        xy = np.c_[np.minimum(0.05 * k, 1.0), np.zeros(51)]
        out_p, out_h = self._driven(xy, np.zeros(51), v0=(0.5, 0.0))
        np.testing.assert_allclose(out_h, 0.0, atol=1e-12)
        np.testing.assert_allclose(out_p[:, 1], 0.0, atol=1e-12)
        ahead = out_p[:, 0] - xy[:len(out_p), 0]
        self.assertGreaterEqual(ahead[:20].min(), -1e-9)
        self.assertLessEqual(ahead.max(), 0.05)
        self.assertLessEqual(out_p[:, 0].max(), 1.0 + 1e-9)
        self.assertAlmostEqual(out_p[-1, 0], 1.0, delta=0.02)

    def test_driven_round_a_bend_at_speed_holds_to_it(self):
        # 0.6 m straight, a 90 deg arc of radius 0.6 m, 0.6 m straight, at 0.6 m/s: the body
        # already at the rows' speed keeps within 0.02 m inside the arc; from rest it lags and
        # its position term cuts the arc's inside by more than 0.05 m.
        v, r, dt = 0.6, 0.6, self.c.planner_dt
        arc = np.pi / 2 * r
        s = np.minimum(np.arange(60) * v * dt, 1.2 + arc)
        a = np.clip((s - 0.6) / r, 0.0, np.pi / 2)
        xy = np.c_[np.minimum(s, 0.6) + r * np.sin(a), r - r * np.cos(a) + np.maximum(s - 0.6 - arc, 0.0)]
        centre = np.array([0.6, r])

        def cut(out_p):
            rel = out_p - centre
            on = (rel[:, 0] > 0.0) & (rel[:, 1] < 0.0)            # beside the arc
            return float((r - np.hypot(*rel[on].T)).max())
        self.assertLess(cut(self._driven(xy, a, v0=(v, 0.0))[0]), 0.02)
        self.assertGreater(cut(self._driven(xy, a)[0]), 0.05)

    def test_a_driven_reversal_starts_from_zero(self):
        # Forward 0.2 m, then back 0.2 m, facing +x: where the driven speed changes sign, the
        # new one is at most a tick's acceleration (_gentle counts a reversal from zero).
        dt = self.c.planner_dt
        k = np.arange(21)
        xy = np.c_[0.05 * np.minimum(k, np.maximum(8 - k, 0)), np.zeros(21)]
        out_p, _ = self._driven(xy, np.zeros(21))
        v = np.diff(out_p[:, 0]) / dt
        flips = np.nonzero(v[:-1] * v[1:] < 0.0)[0]
        self.assertGreater(len(flips), 0)
        for i in flips:
            self.assertLessEqual(abs(v[i + 1]), self.c.max_linear_acc * dt + 1e-9, (i, v))


if __name__ == '__main__':
    unittest.main()
