import json
import tempfile
import threading
import time
import unittest
from tinynav.llm.engine import Engine
from tinynav.llm.store import Store


class Robot:
    def __init__(self):
        self.state = {"active": False}
        self.sent = []

    def snapshot(self, image=False):
        return {
            "id": "fresh",
            "observed_ns": 1,
            "pose": {"x": 0, "y": 0, "z": 0, "yaw_deg": 0, "frame": "world"},
            "candidates": [
                {"id": "forward", "x": 0.6, "y": 0, "z": 0, "frame": "world"}
            ],
            "image_base64": "fixture-image" if image else None,
        }

    def cancel_recovery(self,operator=True):
        self.recovery_cancelled=operator

    def goal(self):
        return dict(self.state)

    def hold(self, cancel):
        if cancel.is_set():
            raise ValueError("Cancelled")
        self.cancel_goal()

    def plan(self, action, obs, cancel, resume):
        self.sent.append(action)
        self.state = {"active": True, "status": "planned", "goal_id": "native-goal"}
        return {**self.state, "planning": True, "goal_active": True}

    def cancel_goal(self, identity=None, expected=None):
        self.state.update(active=False, status="cancelled")
        return dict(self.state)


def wait(engine, job):
    until = time.monotonic() + 3
    while time.monotonic() < until:
        result = engine.get(job["id"])
        if result["status"] not in ("queued", "running"):
            return result
        time.sleep(0.01)
    raise AssertionError("job did not finish")


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(self.tmp.name)
        self.store.save_profile(
            {
                "id": "test",
                "kind": "openai",
                "model": "example-model",
                "base_url": "https://example.test/v1",
                "api_key": "fixture-secret-key",
            }
        )
        self.robot = Robot()
        self.calls = []
        self.action = "wait"

        def call(p, m, s, i, c):
            self.calls.append(m)
            return json.dumps(
                {
                    "observation_id": c["id"],
                    "action": self.action,
                    "candidate_id": "forward",
                    "reply": "A room",
                }
            )

        self.engine = Engine(self.store, self.robot, call)

    def tearDown(self):
        self.engine.close()
        self.tmp.cleanup()

    def test_ordinary_question_keeps_target_and_only_submissions_call_model(self):
        self.robot.state = {"active": True, "goal_id": "old"}
        result = wait(
            self.engine,
            self.engine.submit(
                "assistant", {"text": "What is ahead?", "session_id": "s"}
            ),
        )
        self.assertEqual(result["result"], "A room")
        self.assertEqual(self.robot.goal()["goal_id"], "old")
        for _ in range(10):
            self.engine.get(result["id"])
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(self.robot.sent)

    def test_target_outlives_completed_model_request(self):
        self.action = "move"
        result = wait(
            self.engine,
            self.engine.submit("assistant", {"text": "Go forward", "session_id": "s"}),
        )
        self.assertEqual(result["status"], "completed")
        self.assertTrue(self.robot.goal()["active"])
        self.robot.state.update(active=False, status="arrived")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.store.history("s")), 2)

    def test_explicit_stop_does_not_submit_another_target(self):
        self.action = "stop"
        self.robot.state = {"active": True}
        wait(self.engine, self.engine.submit("assistant", {"text": "Stop"}))
        self.assertFalse(self.robot.goal()["active"])
        self.assertFalse(self.robot.sent)

    def test_cancelled_late_reply_cannot_move_or_write_history(self):
        entered, release = threading.Event(), threading.Event()

        def call(*_):
            entered.set()
            release.wait(2)
            return json.dumps(
                {
                    "observation_id": "fresh",
                    "action": "move",
                    "candidate_id": "forward",
                    "reply": "go",
                }
            )

        self.engine.call = call
        job = self.engine.submit("assistant", {"text": "Go", "session_id": "s"})
        self.assertTrue(entered.wait(1))
        self.engine.control(job["id"], "cancel")
        release.set()
        time.sleep(0.05)
        self.assertFalse(self.robot.sent)
        self.assertFalse(self.store.history("s"))

    def test_nav_on_cancels_pending_requests_immediately_and_drops_late_reply(self):
        entered, release = threading.Event(), threading.Event()

        def call(*_):
            entered.set()
            release.wait(2)
            return json.dumps(
                {
                    "observation_id": "fresh",
                    "action": "move",
                    "candidate_id": "forward",
                    "reply": "Go",
                }
            )

        self.engine.call = call
        job = self.engine.submit("assistant", {"text": "Go", "session_id": "nav-on"})
        self.assertTrue(entered.wait(1))
        self.engine.cancel_requests()
        self.assertEqual(self.engine.get(job["id"])["status"], "cancelled")
        release.set()
        self.engine.pool.shutdown(wait=True)
        self.assertEqual(self.engine.get(job["id"])["status"], "cancelled")
        self.assertFalse(self.robot.sent)
        self.assertFalse(self.store.history("nav-on"))

    def test_operator_change_invalidates_late_movement_but_allows_chat(self):
        for action in ("move", "stop", "wait"):
            entered, release = threading.Event(), threading.Event()

            def call(*_):
                entered.set()
                release.wait(2)
                return json.dumps(
                    {
                        "observation_id": "fresh",
                        "action": action,
                        "candidate_id": "forward",
                        "reply": "A room",
                    }
                )

            self.engine.call = call
            job = self.engine.submit(
                "assistant", {"text": "Request", "session_id": action}
            )
            self.assertTrue(entered.wait(1))
            self.engine.invalidate_navigation()
            release.set()
            result = wait(self.engine, job)
            self.assertEqual(
                result["status"], "completed" if action == "wait" else "failed"
            )
            self.assertFalse(self.robot.sent)

    def test_invalid_or_stale_decisions_fail_before_planning(self):
        self.engine.call = lambda *_: json.dumps(
            {"observation_id": "old", "action": "move", "candidate_id": "forward"}
        )
        result = wait(self.engine, self.engine.submit("assistant", {"text": "Go"}))
        self.assertEqual(result["status"], "failed")
        self.assertFalse(self.robot.sent)

    def test_configuration_never_returns_saved_keys(self):
        public = self.store.public()
        self.assertNotIn("fixture-secret-key", json.dumps(public))
        self.assertTrue(public["profiles"][-1]["has_api_key"])

    def test_saved_header_roundtrip_preserves_credentials_across_ui_language_change(
        self,
    ):
        profile = self.store.profile("test")
        profile["headers"] = {"X-Custom-Key": "fixture-header-secret"}
        self.store.save_profile(profile)
        for mask in (
            "******** (saved)",
            "\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022\uff08\u5df2\u4fdd\u5b58\uff09",
        ):
            edited = self.store.public()["profiles"][-1]
            edited["headers"]["X-Custom-Key"] = mask
            self.store.save_profile(edited)
            self.assertEqual(
                self.store.profile("test")["headers"]["X-Custom-Key"],
                "fixture-header-secret",
            )

    def test_image_presence_is_explicit_for_each_turn_not_inferred_from_history(self):
        contexts = []

        def call(profile, messages, system, image, context):
            contexts.append((image, context["camera_image"], messages[-1]["content"]))
            return json.dumps(
                {"observation_id": "fresh", "action": "wait", "reply": "Observed"}
            )

        self.engine.call = call
        self.store.append(
            "camera", "assistant", "No image was provided in an earlier turn."
        )
        for include in (True, False):
            result = wait(
                self.engine,
                self.engine.submit(
                    "assistant",
                    {
                        "text": "What do you see?",
                        "session_id": "camera",
                        "include_image": include,
                    },
                ),
            )
            self.assertEqual(result["status"], "completed")
        self.assertEqual(contexts[0][0], "fixture-image")
        self.assertTrue(contexts[0][1]["attached"])
        self.assertIn('"attached": true', contexts[0][2])
        self.assertEqual(contexts[1][0], "fixture-image")
        self.assertTrue(contexts[1][1]["attached"])
        self.assertTrue(contexts[1][1]["requested"])
        self.assertEqual(len(contexts), 2)

    def test_requested_but_missing_frame_is_not_reported_as_attached(self):
        self.robot.state = {"active": True, "goal_id": "retained"}
        self.robot.snapshot = lambda _: {
            "id": "fresh",
            "candidates": [],
            "frame_age_s": 4.0,
        }
        contexts = []

        def call(profile, messages, system, image, context):
            contexts.append(context["camera_image"])
            return json.dumps(
                {"observation_id": "fresh", "action": "wait", "reply": "No fresh image"}
            )

        self.engine.call = call
        result = wait(
            self.engine,
            self.engine.submit(
                "assistant", {"text": "What do you see?", "include_image": True}
            ),
        )
        self.assertTrue(result["image_missing"])
        self.assertFalse(result["image_attached"])
        self.assertEqual(result["status"], "failed")
        self.assertIn("No fresh camera", result["error"])
        self.assertEqual(contexts, [])
        self.assertFalse(self.robot.sent)
        self.assertEqual(self.robot.goal()["goal_id"], "retained")

    def test_non_vision_connection_cannot_silently_answer_without_camera(self):
        profile = self.store.profile("test")
        profile["vision"] = False
        self.store.save_profile(profile)
        result = wait(
            self.engine, self.engine.submit("assistant", {"text": "What do you see?"})
        )
        self.assertEqual(result["status"], "failed")
        self.assertIn("vision-capable", result["error"])
        self.assertFalse(self.calls)

    def test_explicit_task_waits_without_background_inference_when_motion_unavailable(
        self,
    ):
        self.engine.call = lambda p, m, s, i, c: json.dumps(
            {
                "observation_id": c["id"],
                "action": "move",
                "candidate_id": "forward",
                "reply": "Next step",
                "mission": {"kind": "navigate", "complete": False},
            }
        )
        result = wait(
            self.engine,
            self.engine.submit("assistant", {"text": "Navigate out of the room"}),
        )
        self.assertEqual(result["status"], "completed")
        task = self.engine.missions.public()
        self.assertEqual(task["status"], "waiting_motion")
        self.assertEqual(task["calls"], 1)
        self.assertEqual(result["mission_id"], task["id"])
        self.engine.cancel_requests()
        self.assertEqual(self.engine.missions.public()["status"], "cancelled")

    def test_ordinary_question_cannot_start_an_autonomous_task_or_move(self):
        self.engine.call = lambda p, m, s, i, c: json.dumps(
            {
                "observation_id": c["id"],
                "action": "wait",
                "reply": "A room",
                "mission": {"kind": "find", "complete": False},
            }
        )
        result = wait(
            self.engine, self.engine.submit("assistant", {"text": "What do you see?"})
        )
        self.assertEqual(result["status"], "completed")
        self.assertFalse(self.engine.missions.public()["active"])
        self.assertFalse(self.robot.sent)
        self.action = "move"
        self.engine.call = lambda p, m, s, i, c: json.dumps(
            {"observation_id": c["id"], "action": "move", "candidate_id": "forward"}
        )
        result = wait(
            self.engine, self.engine.submit("assistant", {"text": "Where is the exit?"})
        )
        self.assertEqual(result["status"], "failed")
        self.assertFalse(self.robot.sent)

    def test_visible_find_task_gets_two_fresh_images_and_can_still_chat_while_running(
        self,
    ):
        frames = [0]
        original = self.robot.snapshot

        def snapshot(image=False):
            frames[0] += 1
            return {**original(image), "image_stamp_ns": frames[0]}

        self.robot.snapshot = snapshot

        def call(p, m, s, i, c):
            if "Find the bed" in m[-1]["content"]:
                return json.dumps(
                    {
                        "observation_id": c["id"],
                        "action": "wait",
                        "reply": "Bed visible",
                        "mission": {
                            "kind": "find",
                            "complete": True,
                            "evidence": "Bed with blue cover visible",
                        },
                    }
                )
            return json.dumps(
                {"observation_id": c["id"], "action": "wait", "reply": "A room"}
            )

        self.engine.call = call
        job = wait(
            self.engine,
            self.engine.submit(
                "assistant", {"text": "Find the bed", "session_id": "shared"}
            ),
        )
        self.assertEqual(job["status"], "completed")
        chat = wait(
            self.engine,
            self.engine.submit(
                "assistant", {"text": "What do you see?", "session_id": "shared"}
            ),
        )
        self.assertEqual(chat["status"], "completed")
        self.engine.missions.thread.join(2)
        self.assertEqual(self.engine.missions.public()["status"], "completed")
        self.assertEqual(self.engine.missions.public()["calls"], 2)
        self.assertFalse(self.robot.sent)

    def test_connection_test_never_issues_movement(self):
        self.engine.call = lambda *_: "OK"
        result = wait(
            self.engine, self.engine.submit("connection", {"text": "Reply OK"})
        )
        self.assertEqual(result["result"], "OK")
        self.assertFalse(self.robot.sent)

    def test_loop_rounds_are_persisted_with_scene_and_action_reason(self):
        action = {
            "action": "wait",
            "reply": "The door is visible",
            "observation": "A doorway ahead",
            "reason": "Need a second image",
            "mission": {"kind": "find", "complete": True, "evidence": "Doorway"},
        }
        text = self.engine._round_text(action, 2, "arrived")
        self.assertIn("Round 2", text)
        self.assertIn("Target reached", text)
        self.assertIn("View: A doorway ahead", text)
        self.assertIn("Why: Need a second image", text)
        task = {
            "session_id": "rounds",
            "_profile": self.store.profile(),
            "_cancel": threading.Event(),
            "calls": 2,
        }
        self.engine._mission_report(task, action, "arrived")
        self.assertEqual(self.store.history("rounds")[0]["content"], text)
        task["_cancel"].set()
        self.engine._mission_report(task, action, "timeout")
        self.assertEqual(len(self.store.history("rounds")), 1)
