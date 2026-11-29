import threading
import unittest
from tinynav.llm.missions import Missions


def decision(complete=False, action="wait"):
    return {
        "action": action,
        "candidate_id": "forward",
        "reply": "Observed the destination",
        "mission": {
            "kind": "navigate",
            "complete": complete,
            "evidence": "Destination visible in the current image" if complete else "",
        },
    }


class Robot:
    def __init__(self):
        self.state = {"id": "initial", "status": "arrived", "active": False}
        self.frames = 1
        self.image = "fixture"
        self.camera = True
        self.sent, self.cancelled = [], []
        self.holds = 0

    def snapshot(self, image=False):
        self.frames += 1
        return {
            "id": str(self.frames),
            "image_base64": self.image,
            "image_stamp_ns": self.frames,
            "execution_available": True,
        }

    def visual_ready(self):
        return self.camera

    def goal(self):
        return dict(self.state)

    def cancel_goal(self, identity=None):
        self.cancelled.append(identity)
        if identity is None or identity == self.state["id"]:
            self.state.update(status="cancelled", active=False)
        return self.goal()

    def hold(self, cancel):
        if cancel.is_set():
            raise ValueError("Cancelled")
        self.holds += 1

    def plan(self, action, obs, cancel, resume):
        if cancel.is_set():
            raise ValueError("Cancelled")
        identity = str(len(self.sent) + 1)
        self.sent.append(action)
        self.state = {"id": identity, "status": "arrived", "active": False}
        return {"goal_id": identity, "goal_active": False, "status": "arrived"}


class MissionTests(unittest.TestCase):
    def manager(self, replies=None, **kw):
        self.robot, self.calls, self.finished = Robot(), [], []
        replies = iter(replies or [decision(True), decision(True)])

        def decide(task, obs, outcome):
            self.calls.append((obs, outcome))
            return next(replies)

        self.m = Missions(
            self.robot,
            decide,
            lambda *v: self.finished.append(v),
            goal_timeout=0.05,
            max_calls=kw.get("max_calls", 10),
            duration=kw.get("duration", 2),
        )
        return self.m

    def start(self, first=None, execution=True, goal=True):
        return self.m.start(
            "Navigate out of this room",
            "navigate",
            {},
            "session",
            first or decision(action="move"),
            {"execution_available": execution, "image_stamp_ns": 1},
            {"goal_id": "initial"} if goal else None,
            threading.Event(),
        )

    def done(self):
        self.m.thread.join(2)
        self.assertFalse(self.m.thread.is_alive())
        return self.m.public()

    def tearDown(self):
        if hasattr(self, "m"):
            self.m.close()
            if self.m.thread:
                self.m.thread.join(2)

    def test_local_arrivals_trigger_new_steps_then_two_image_completion(self):
        self.manager([decision(action="move"), decision(True), decision(True)])
        self.start()
        state = self.done()
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["calls"], 4)
        self.assertEqual(state["steps"], 2)
        self.assertEqual(
            [o for _, o in self.calls], ["arrived", "arrived", "confirm_completion"]
        )
        self.assertEqual(len(self.robot.sent), 1)
        self.assertEqual(len(self.finished), 1)

    def test_finding_visible_object_stops_and_confirms_with_new_image_without_nav(self):
        self.manager([decision(True)])
        self.start(decision(True), execution=False, goal=False)
        self.assertEqual(self.done()["status"], "completed")
        self.assertFalse(self.robot.sent)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.robot.holds, 2)

    def test_unavailable_motion_keeps_one_preview_and_makes_no_background_calls(self):
        self.manager()
        state = self.start(execution=False)
        self.assertEqual(state["status"], "waiting_motion")
        self.assertFalse(state["active"])
        self.assertIsNone(self.m.thread)
        self.assertFalse(self.calls)
        self.assertFalse(self.robot.cancelled)

    def test_blocked_and_no_progress_stop_after_bounded_attempts(self):
        self.manager([decision(), decision()])
        self.robot.state.update(status="blocked", active=True)
        self.start()
        state = self.done()
        self.assertEqual(state["status"], "failed")
        self.assertIn("No progress", state["message"])
        self.assertEqual(len(self.calls), 2)
        self.assertIn("initial", self.robot.cancelled)

    def test_goal_timeout_is_a_redecision_event_and_budget_stops_calls(self):
        self.manager(max_calls=1)
        self.robot.state.update(status="planned", active=True)
        self.start()
        state = self.done()
        self.assertEqual(state["status"], "failed")
        self.assertIn("decision limit", state["message"])
        self.assertFalse(self.calls)
        self.assertIn("initial", self.robot.cancelled)

    def test_camera_loss_stops_movement_and_cancels_owned_target(self):
        self.manager()
        self.robot.state.update(status="planned", active=True)
        self.robot.camera = False
        self.start()
        self.assertIn("Camera became stale", self.done()["message"])
        self.assertIn("initial", self.robot.cancelled)
        self.assertFalse(self.calls)

    def test_same_frame_cannot_confirm_completion_twice(self):
        self.manager()
        self.robot.snapshot = lambda _: {"image_base64": "fixture", "image_stamp_ns": 1}
        self.start(decision(True), goal=False)
        self.assertIn("did not advance", self.done()["message"])
        self.assertFalse(self.calls)
        self.assertIn("Task failed", self.finished[-1][1])

    def test_operator_cancellation_discards_late_decision(self):
        self.manager()
        entered, release = threading.Event(), threading.Event()

        def delayed(*_):
            entered.set()
            release.wait(1)
            return decision(action="move")

        self.m.decide = delayed
        self.start()
        self.assertTrue(entered.wait(1))
        self.m.cancel("Manual takeover")
        release.set()
        state = self.done()
        self.assertEqual(state["status"], "cancelled")
        self.assertFalse(self.robot.sent)
        self.assertFalse(self.finished)

    def test_deadline_stops_task_without_unbounded_polling(self):
        self.manager(duration=0.025)
        self.robot.state.update(status="planned", active=True)
        self.start()
        self.assertIn("time limit", self.done()["message"])
        self.assertFalse(self.calls)

    def test_foreign_goal_ends_task_without_cancelling_new_owner(self):
        self.manager()
        self.robot.state["id"] = "manual"
        self.start()
        self.assertIn("ownership changed", self.done()["message"])
        self.assertEqual(self.robot.state["id"], "manual")
        self.assertEqual(self.robot.state["status"], "arrived")

    def test_reached_target_has_no_extra_periodic_wait(self):
        self.manager([decision(True), decision(True)])
        waits = []
        self.m.wait = lambda task, seconds: waits.append(seconds) or True
        self.start()
        self.assertEqual(self.done()["status"], "completed")
        self.assertEqual(waits, [])

    def test_blockage_uses_the_same_target_timeout(self):
        self.manager([decision(True), decision(True)])
        self.robot.state.update(status="blocked", active=True)
        self.start()
        self.assertEqual(self.done()["status"], "completed")
        self.assertEqual(self.calls[0][1], "timeout")

    def test_each_new_decision_is_reported_once_and_late_cancel_is_not_reported(self):
        self.manager([decision(action="move"), decision(True), decision(True)])
        events = []
        self.m.report = lambda task, action, outcome: events.append(
            (task["calls"], outcome)
        )
        self.start()
        self.done()
        self.assertEqual(
            events, [(2, "arrived"), (3, "arrived"), (4, "confirm_completion")]
        )


class SensorRecoveryTests(unittest.TestCase):
    manager = MissionTests.manager
    start = MissionTests.start
    done = MissionTests.done
    tearDown = MissionTests.tearDown

    def sensors(self, fresh=True):
        self.robot.state.update(
            status="failed", active=False, reason="depth/odometry stopped"
        )
        original = self.robot.snapshot

        def snapshot(image=False):
            obs = original(image)
            obs.update(
                pose={"x": 0, "y": 0, "yaw_deg": 0, "frame": "world"},
                odom_stamp_ns=self.robot.frames,
                planner_available=True,
                frame_age_s=0.1,
                pose_age_s=0.1 if fresh else 5.0,
                grid_age_s=0.1,
            )
            return obs

        self.robot.snapshot = snapshot
        # A terminal failed target is already disarmed, as in PlannerClient.
        self.robot.cancel_goal = lambda identity=None: (
            self.robot.cancelled.append(identity) or dict(self.robot.state)
        )
        self.m.sensor_timeout = 0.7 if fresh else 0.05

    def test_sensor_interruption_rechecks_and_replans_original_objective(self):
        self.manager([decision(action="move"), decision(True), decision(True)])
        self.sensors()
        self.start()
        state = self.done()
        self.assertEqual(state["status"], "completed")
        self.assertEqual(state["sensor_recoveries"], 1)
        self.assertEqual(self.calls[0][1], "sensor_recovered")
        self.assertEqual(len(self.robot.sent), 1)
        self.assertIn("initial", self.robot.cancelled)
        self.assertEqual(state["objective"], "Navigate out of this room")

    def test_persistent_sensor_loss_times_out_without_inference_or_movement(self):
        self.manager()
        self.sensors(fresh=False)
        self.start()
        state = self.done()
        self.assertEqual(state["status"], "failed")
        self.assertIn("Sensors did not recover", state["message"])
        self.assertIn("depth/odometry stopped", state["message"])
        self.assertFalse(self.calls)
        self.assertFalse(self.robot.sent)

    def test_operator_cancel_during_recovery_cannot_resume(self):
        self.manager()
        self.sensors(fresh=False)
        self.m.sensor_timeout = 1
        entered = threading.Event()
        original = self.robot.snapshot

        def snapshot(image=False):
            entered.set()
            return original(image)

        self.robot.snapshot = snapshot
        self.start()
        self.assertTrue(entered.wait(1))
        self.m.cancel("Operator took over")
        self.assertEqual(self.done()["status"], "cancelled")
        self.assertFalse(self.calls)
        self.assertFalse(self.robot.sent)

    def test_foreign_goal_during_recovery_is_never_cancelled_or_replaced(self):
        self.manager()
        self.sensors()
        original = self.robot.snapshot

        def snapshot(image=False):
            result = original(image)
            if image:
                self.robot.state.update(id="operator", status="planned")
            return result

        self.robot.snapshot = snapshot
        self.start()
        self.assertIn("ownership changed", self.done()["message"])
        self.assertEqual(self.robot.state["id"], "operator")
        self.assertNotIn("operator", self.robot.cancelled)
        self.assertFalse(self.robot.sent)

    def test_frame_reset_is_terminal_and_error_keeps_specific_reason(self):
        self.manager()
        self.robot.state.update(status="failed", reason="odometry frame restarted")
        self.start()
        state = self.done()
        self.assertIn("odometry frame restarted", state["message"])
        self.assertEqual(state["sensor_recoveries"], 0)
        self.assertFalse(self.calls)

    def test_recovery_budget_exhaustion_is_terminal(self):
        self.manager()
        self.sensors()
        self.m.max_sensor_recoveries = 0
        self.start()
        self.assertIn("Repeated sensor interruptions", self.done()["message"])
        self.assertFalse(self.calls)

    def test_frozen_sensor_timestamps_do_not_count_as_recovery(self):
        self.manager()
        self.sensors()
        self.m.sensor_timeout = 0.05
        original = self.robot.snapshot

        def snapshot(image=False):
            result = original(image)
            result.update(image_stamp_ns=7, odom_stamp_ns=7)
            return result

        self.robot.snapshot = snapshot
        self.start()
        self.assertIn("Sensors did not recover", self.done()["message"])
        self.assertFalse(self.calls)

    def test_failure_arriving_during_observation_still_recovers(self):
        self.manager([decision(True), decision(True)])
        self.sensors()
        self.robot.state.update(status="planned")
        original = self.robot.snapshot

        def snapshot(image=False):
            self.robot.state.update(status="failed")
            return original(image)

        self.robot.snapshot = snapshot
        self.start()
        self.assertEqual(self.done()["status"], "completed")
        self.assertEqual(self.calls[0][1], "sensor_recovered")


class BlockedTaskTests(unittest.TestCase):
    manager = MissionTests.manager
    done = MissionTests.done
    tearDown = MissionTests.tearDown

    def test_no_path_pauses_and_preserves_objective_without_repeated_inference(self):
        self.manager()
        self.m.start(
            "Find the printer and go beside it",
            "find",
            {},
            "session",
            decision(),
            {"execution_available": True, "candidates": [], "image_stamp_ns": 1},
            None,
            threading.Event(),
        )
        state = self.done()
        self.assertEqual(state["status"], "waiting_path")
        self.assertFalse(state["active"])
        self.assertIn("reposition", state["message"])
        self.assertEqual(state["objective"], "Find the printer and go beside it")
        self.assertFalse(self.calls)
        self.assertFalse(self.robot.sent)
        self.assertIn("Task paused", self.finished[-1][1])
        self.assertEqual(self.m.cancel()["status"], "cancelled")
