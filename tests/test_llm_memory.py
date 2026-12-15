import json
import math
import unittest

from tinynav.llm.memory import ExplorationMemory
from tinynav.llm import providers


def obs(x=0, y=0, yaw=0, stamp=1, frame="odom"):
    return {
        "pose": {"x": x, "y": y, "yaw_deg": yaw, "frame": frame},
        "image_stamp_ns": stamp,
        "image_base64": "image-" + str(stamp),
        "candidates": [
            {"id": name, "x": x + dx, "y": y + dy}
            for name, dx, dy in [
                ("forward", 0.6, 0),
                ("left", 0, 0.4),
                ("front_left", 0.45, 0.3),
            ]
        ],
    }


class MemoryTests(unittest.TestCase):
    def test_anchor_history_and_keyframes_are_bounded(self):
        m = ExplorationMemory("Find a chair on the left", obs())
        for i in range(20):
            o = obs(i * 0.7, stamp=i + 1)
            context, images = m.prepare(o)
            m.begin({"action": "move", "candidate_id": "forward"}, o)
            m.finish(obs(i * 0.7 + 0.5, stamp=i + 2), "arrived")
        self.assertEqual(context["task_start"]["x"], 0)
        self.assertEqual(context["requested_side"], 1)
        self.assertLessEqual(len(images), 2)
        self.assertLessEqual(len(m.frames), 3)
        self.assertLessEqual(len(m.history), 12)
        self.assertNotIn("image_base64", json.dumps(context))

    def test_repeated_left_is_rejected_but_new_corridor_allowed(self):
        m = ExplorationMemory("Look for a door to the left", obs())
        for i in range(2):
            m.begin({"action": "move", "candidate_id": "left"}, obs(y=i * 0.3))
            m.finish(obs(y=(i + 1) * 0.3), "arrived")
        context, _ = m.prepare(obs(y=0.6))
        self.assertTrue(context["guard"])
        with self.assertRaisesRegex(ValueError, "guard rejected"):
            m.validate({"action": "move", "candidate_id": "left"})
        m.validate({"action": "move", "candidate_id": "forward"})
        m.begin({"action": "move", "candidate_id": "forward"}, obs(y=0.6))
        m.finish(obs(x=0.6, y=0.6), "arrived")
        self.assertFalse(m.guard)

    def test_full_rotation_is_detected_even_wrapping_yaw(self):
        m = ExplorationMemory("Search left", obs())
        m.begin({"action": "move", "candidate_id": "left"}, obs())
        for yaw in (90, 179, -90, 0):
            m.sample(obs(yaw=yaw))
        self.assertTrue(m.guard)

    def test_closed_circuit_is_not_progress(self):
        m = ExplorationMemory("Explore", obs())
        points = [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5), (0, 0)]
        for a, b in zip(points, points[1:]):
            m.begin({"candidate_id": "forward"}, obs(*a))
            m.finish(obs(*b), "arrived")
        self.assertIn("same area", m.guard)

    def test_large_twelve_step_circuit_is_detected(self):
        m = ExplorationMemory("Explore left", obs(1, 0))
        for i in range(12):
            a, b = i * math.pi / 6, (i + 1) * math.pi / 6
            m.begin({"candidate_id": "front_left"}, obs(math.cos(a), math.sin(a)))
            m.finish(obs(math.cos(b), math.sin(b)), "arrived")
        self.assertIn("same area", m.guard)

    def test_long_translation_with_turns_is_not_rotation_in_place(self):
        m = ExplorationMemory("Explore left", obs())
        m.begin({"candidate_id": "forward"}, obs())
        for i in range(1, 20):
            m.sample(obs(i * 0.2, 0, i * 25))
        self.assertFalse(m.guard)

    def test_historical_anchor_is_retained_after_many_keyframes(self):
        m = ExplorationMemory("Explore left", obs())
        for i in range(1, 8):
            _, images = m.prepare(obs(i * 0.7, stamp=i + 1))
        self.assertEqual(images[0]["stamp"], 1)
        self.assertEqual(len(images), 2)

    def test_frame_change_fails_closed(self):
        m = ExplorationMemory("Explore", obs())
        with self.assertRaisesRegex(ValueError, "frame changed"):
            m.prepare(obs(frame="map"))

    def test_all_protocols_attach_labeled_historical_and_current_views(self):
        for kind in ("openai", "responses", "anthropic", "gemini", "custom"):
            profile = providers.validate(
                {
                    "kind": kind,
                    "model": "test",
                    "base_url": "https://example.com",
                    "vision": True,
                    "response_path": "result.answer",
                    "request_template": {"images": "{{images}}", "state": "{{state}}"},
                }
            )
            _, _, body = providers.request(
                profile,
                [{"role": "user", "content": "test"}],
                "system",
                "CURRENT",
                {"_memory_images": [{"stamp": 1, "pose": {}, "image_base64": "PAST"}]},
            )
            encoded = json.dumps(body)
            self.assertIn("PAST", encoded)
            self.assertIn("CURRENT", encoded)
            self.assertIn("Historical view", encoded)
            self.assertNotIn("_memory_images", encoded)
            if kind == "custom":
                self.assertEqual(body["state"], {})


class DeadEndMemoryTests(unittest.TestCase):
    def test_dead_end_targets_are_filtered_but_verified_backtrack_is_allowed(self):
        m = ExplorationMemory("Find printer", obs())
        m.mark_dead_end(obs(0.6, 0))
        o = obs()
        m.filter_dead_ends(o)
        self.assertNotIn("forward", [c["id"] for c in o["candidates"]])
        m.guard = "Repeated turns"
        o["candidates"] = [
            {"id": "retreat_1", "x": -0.6, "y": 0, "recovery": "verified_backtrack"}
        ]
        context, _ = m.prepare(o)
        self.assertIn("retreat_1", context["recovery_candidates"])
        self.assertEqual(context["dead_ends"][0]["x"], 0.6)
        m.validate({"action": "move", "candidate_id": "retreat_1"})
