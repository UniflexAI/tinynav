import unittest
from types import SimpleNamespace as NS
import numpy as np
from tinynav.llm.corridors import (
    clear_corridor,
    retreat_candidates,
    candidates,
    known_corridor,
)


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


BODY = dict(
    front_m=0.34,
    rear_m=0.36,
    half_width_m=0.17,
    camera_forward_m=0.3,
    camera_left_m=0.0,
    margin_m=0.05,
)


def corridor_map():
    mask = np.zeros((160, 120), dtype=np.int8)
    info = NS(
        resolution=0.05, width=120, height=160, origin=NS(position=NS(x=-3.0, y=-3.0))
    )
    return mask, NS(
        header=NS(frame_id="world"), info=info, data=mask.ravel(order="F").tolist()
    )


class BodyCorridorTests(unittest.TestCase):
    def test_narrow_corridor_passes_body_sweep_without_changing_obstacles(self):
        mask, g = corridor_map()
        mask[:, 51] = 100
        mask[:, 69] = 100
        g.data = mask.ravel(order="F").tolist()
        before = list(g.data)
        self.assertFalse(clear_corridor(0, 0, 1.2, 0, g))
        self.assertTrue(clear_corridor(0, 0, 1.2, 0, g, geometry=BODY))
        self.assertEqual(g.data, before)

    def test_far_goal_requires_free_body_corridor_for_the_entire_distance(self):
        mask, g = corridor_map()
        mask[:, 51] = 100
        mask[:, 69] = 100
        mask[94, :] = 100
        g.data = mask.ravel(order="F").tolist()
        points = candidates(observation()["pose"], g, BODY, known=g)
        ids = {p["id"] for p in points}
        self.assertIn("forward", ids)
        self.assertIn("forward_medium", ids)
        self.assertNotIn("forward_far", ids)
        self.assertEqual(
            next(p for p in points if p["id"] == "forward_medium")["distance_m"], 1.2
        )

    def test_long_body_follows_heading_in_a_vertical_non_square_grid(self):
        mask, g = corridor_map()
        mask[51, :] = 100
        mask[69, :] = 100
        g.data = mask.ravel(order="F").tolist()
        self.assertTrue(clear_corridor(0, 0, 0, 1.2, g, geometry=BODY, yaw_deg=90))
        self.assertFalse(clear_corridor(0, 0, 0, 1.2, g, geometry=BODY, yaw_deg=0))

    def test_turning_checks_the_rear_corner_before_advancing(self):
        mask, g = corridor_map()
        mask[50, 53] = 100
        g.data = mask.ravel(order="F").tolist()
        self.assertTrue(clear_corridor(0, 0, 0.6, 0, g, geometry=BODY))
        self.assertFalse(clear_corridor(0, 0, 0.45, 0.3, g, geometry=BODY))

    def test_unknown_cells_obstacles_and_grid_edges_stay_blocked(self):
        for value in [-1, 100]:
            mask, g = corridor_map()
            mask[76, 60] = value
            g.data = mask.ravel(order="F").tolist()
            self.assertFalse(clear_corridor(0, 0, 1.2, 0, g, geometry=BODY))
        _, g = corridor_map()
        self.assertFalse(clear_corridor(-2.9, 0, -2, 0, g, geometry=BODY))
        self.assertFalse(clear_corridor(0, 0, 5, 0, g, geometry=BODY))

    def test_missing_geometry_keeps_legacy_filter_and_no_far_targets(self):
        _, g = corridor_map()
        self.assertEqual(len(candidates(observation()["pose"], g)), 5)
        self.assertEqual(len(candidates(observation()["pose"], g, BODY)), 5)
        self.assertEqual(len(candidates(observation()["pose"], g, BODY, known=g)), 7)
        self.assertFalse(
            clear_corridor(
                0, 0, 1, 0, g, geometry={**BODY, "half_width_m": float("nan")}
            )
        )
        self.assertFalse(
            clear_corridor(0, 0, 1, 0, g, geometry={**BODY, "margin_m": 0.0})
        )

    def test_discretization_checks_an_obstacle_between_sweep_samples(self):
        mask, g = corridor_map()
        mask[81, 60] = 100
        g.data = mask.ravel(order="F").tolist()
        self.assertFalse(clear_corridor(0, 0, 2, 0, g, geometry=BODY))

    def test_provider_geometry_uses_camera_optical_offset_and_not_observer_config(self):
        import sys
        from unittest.mock import patch
        from tinynav.llm.footprint import planner_geometry

        class Provider:
            pass

        class Wrapped(Provider):
            pass

        Provider.__module__ = "fixture_planning_provider"
        config = NS(
            footprint_from_control=lambda: (0.34, 0.36, 0.17),
            cam_offset_3d=[0.05, 0.0, 0.3],
        )
        with patch.dict(
            sys.modules, {"fixture_planning_provider": NS(ROBOT_CONFIG=config)}
        ):
            actual = planner_geometry(Wrapped())
        self.assertEqual(actual["front_m"], 0.34)
        self.assertEqual(actual["camera_left_m"], -0.05)


class FarCoverageTests(unittest.TestCase):
    def test_unobserved_and_missing_depth_coverage_withhold_far_goals(self):
        _, g = corridor_map()
        _, known = corridor_map()
        known.data = [-1] * len(known.data)
        self.assertFalse(
            known_corridor(observation()["pose"], dict(x=1.2, y=0), g, None, BODY)
        )
        ids = {p["id"] for p in candidates(observation()["pose"], g, BODY, known)}
        self.assertIn("forward", ids)
        self.assertNotIn("forward_medium", ids)
        self.assertNotIn("forward_far", ids)

    def test_one_unknown_cell_in_a_distant_observed_strip_blocks_it(self):
        _, g = corridor_map()
        mask, known = corridor_map()
        mask[83, 60] = -1
        known.data = mask.ravel(order="F").tolist()
        self.assertFalse(
            known_corridor(observation()["pose"], dict(x=1.2, y=0), g, known, BODY)
        )
        known.info.origin.position.x += 0.05
        self.assertFalse(
            known_corridor(observation()["pose"], dict(x=1.2, y=0), g, known, BODY)
        )

    def test_provider_marks_ray_carved_voxels_known_without_altering_obstacles(self):
        from tinynav.llm.footprint import known_space_message

        mask, g = corridor_map()
        voxels = np.zeros((160, 120, 3))
        voxels[80, 60, 1] = -0.1
        message = known_space_message(NS(occupancy_grid=voxels), g)
        seen = np.array(message.data).reshape(160, 120, order="F")
        self.assertEqual(seen[80, 60], 0)
        self.assertEqual(seen[79, 60], -1)
        self.assertTrue(np.all(np.array(g.data) == 0))

    def test_dispatch_rechecks_geometry_and_new_unknown_coverage(self):
        from tinynav.llm.client import target_for

        _, g = corridor_map()
        mask, known = corridor_map()
        pose = {**observation()["pose"], "z": 0.0}
        obs = dict(
            id="frame",
            pose=pose,
            robot_geometry=BODY,
            candidates=candidates(pose, g, BODY, known),
            pose_age_s=0.1,
            grid_age_s=0.1,
        )
        action = dict(action="move", candidate_id="forward_medium")
        self.assertEqual(target_for(action, obs, obs, g, known=known)["x"], 1.2)
        with self.assertRaisesRegex(ValueError, "geometry changed"):
            target_for(
                action,
                obs,
                {**obs, "robot_geometry": {**BODY, "half_width_m": 0.3}},
                g,
                known=known,
            )
        mask[83, 60] = -1
        known.data = mask.ravel(order="F").tolist()
        with self.assertRaisesRegex(ValueError, "observed space"):
            target_for(action, obs, obs, g, known=known)
