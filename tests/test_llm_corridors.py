import unittest
from types import SimpleNamespace as NS
import numpy as np
from tinynav.llm.corridors import clear_corridor, retreat_candidates


def grid():
    mask = np.zeros((80, 80), dtype=np.int8)
    mask[44, :] = 100
    info = NS(
        resolution=0.05, width=80, height=80, origin=NS(position=NS(x=-2.0, y=-2.0))
    )
    return mask, NS(
        header=NS(frame_id="world"), info=info, data=mask.ravel(order="F").tolist()
    )


def observation():
    return {
        "pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "frame": "world"},
        "pose_age_s": 0.1,
        "grid_age_s": 0.1,
    }


def history(x=-0.8, frame="world", outcome="arrived"):
    return [
        {
            "start": {"x": x, "y": 0.0, "yaw_deg": 0.0, "frame": frame},
            "outcome": outcome,
        }
    ]


def trail():
    return [
        {"x": float(x), "y": 0.0, "frame": "world"} for x in np.linspace(0, -0.8, 9)
    ]


class CorridorTests(unittest.TestCase):
    def test_egress_leaves_existing_inflation_without_weakening_ordinary_moves(self):
        _, g = grid()
        self.assertFalse(clear_corridor(0, 0, -0.8, 0, g))
        self.assertTrue(clear_corridor(0, 0, -0.8, 0, g, egress=True))
        self.assertFalse(clear_corridor(0, 0, 0.8, 0, g, egress=True))

    def test_unknown_rear_corridor_is_never_a_retreat(self):
        mask, g = grid()
        mask[25, 40] = -1
        g.data = mask.ravel(order="F").tolist()
        self.assertFalse(retreat_candidates(observation(), history(), g, trail()))

    def test_new_obstacle_or_incomplete_clearance_rejects_retreat(self):
        mask, g = grid()
        mask[25, :] = 100
        g.data = mask.ravel(order="F").tolist()
        self.assertFalse(retreat_candidates(observation(), history(), g, trail()))
        _, g = grid()
        self.assertFalse(clear_corridor(0, 0, -0.1, 0, g, egress=True))

    def test_only_recent_measured_positions_behind_robot_are_offered(self):
        _, g = grid()
        result = retreat_candidates(observation(), history(), g, trail())
        self.assertEqual(result[0]["recovery"], "verified_backtrack")
        self.assertEqual(result[0]["x"], -0.8)
        for h in (
            history(frame="other"),
            history(outcome="timeout"),
            history(x=2),
            history(x=0.8),
        ):
            self.assertFalse(retreat_candidates(observation(), h, g, trail()))
        o = observation()
        o["grid_age_s"] = 2
        self.assertFalse(retreat_candidates(o, history(), g, trail()))

    def test_sparse_or_missing_breadcrumbs_cannot_authorize_an_unseen_chord(self):
        _, g = grid()
        self.assertFalse(retreat_candidates(observation(), history(), g))
        self.assertFalse(
            retreat_candidates(observation(), history(), g, [trail()[0], trail()[-1]])
        )
