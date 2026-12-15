import unittest
from tinynav.llm.recovery import LocalizationHealth, MapAlignment, Recovery


def pose(x=0.0, y=0.0, yaw=0.0, frame="world"):
    return {"x": x, "y": y, "z": 0.0, "yaw_deg": yaw, "frame": frame}


class RecoveryTests(unittest.TestCase):
    def healthy(self, h, start=0.0, count=15):
        for i in range(count):
            t = start + i * 0.1
            h.imu(0.0, t)
            h.pose(pose(), int((t + 100) * 1e9), t)
        return start + (count - 1) * 0.1

    def test_stamped_stream_is_not_proof_against_inertial_drift(self):
        h = LocalizationHealth()
        t = self.healthy(h)
        self.assertTrue(h.fields(t)["stable"])
        for i in range(1, 16):
            now = t + i * 0.1
            h.imu(0.0, now)
            h.pose(pose(yaw=i * 2.0), int((now + 100) * 1e9), now)
        self.assertEqual(h.fields(now)["state"], "drift")
        self.assertGreater(h.epoch, 0)

    def test_loss_and_recovery_need_advancing_stable_samples(self):
        h = LocalizationHealth()
        t = self.healthy(h)
        h.tick(t + 1)
        self.assertEqual(h.fields(t + 1)["state"], "lost")
        h.pose(pose(), int((t + 101) * 1e9), t + 1)
        self.assertFalse(h.fields(t + 1)["stable"])
        self.healthy(h, start=t + 1.1)
        self.assertTrue(h.fields(t + 2.5)["stable"])

    def test_epoch_reset_cannot_be_hidden_by_tracking_status(self):
        h = LocalizationHealth()
        t = self.healthy(h)
        h.pose(pose(frame="reset"), int((t + 100.1) * 1e9), t + 0.1)
        self.assertEqual(h.fields(t + 0.1)["state"], "reset")
        self.assertEqual(h.epoch, 1)

    def test_quality_missing_is_reported_unknown_not_fabricated(self):
        h = LocalizationHealth()
        t = self.healthy(h)
        self.assertEqual(h.fields(t)["estimator_quality"], "unknown")
        h.estimator({"tracking_valid": False, "feature_count": 0}, t)
        h.pose(pose(), int((t + 100.1) * 1e9), t + 0.1)
        self.assertEqual(h.fields(t + 0.1)["state"], "degraded")

    def session(self, nav=False):
        self.time = [0.0]
        self.ctx = {
            "operator_epoch": "operator-1",
            "enabled": True,
            "nav_on": nav,
            "owner": "ai",
            "was_active": True,
        }
        self.commands = []
        self.held = []
        self.released = []
        self.invalidated = []
        self.h = LocalizationHealth(stable_s=0.2)
        self.r = Recovery(
            self.h,
            context=lambda: self.ctx,
            hold=lambda: self.held.append(True),
            drive=self.commands.append,
            release=lambda c: self.released.append(c),
            invalidate=lambda: self.invalidated.append(True),
            now=lambda: self.time[0],
            ros_ns=lambda: int((100 + self.time[0]) * 1e9),
            tracking_timeout=2,
            map_timeout=2,
        )
        self.healthy(self.h, count=6)
        self.time[0] = 1.5
        self.h.tick(1.5)
        self.assertTrue(self.r.begin())
        return self.r

    def test_observation_never_translates_and_requires_independent_clearance(self):
        r = self.session()
        self.time[0] = 1.6
        self.h.imu(0.1, 1.6)
        r.observation_step()
        self.assertEqual(self.commands[-1], 0.0)
        r.note_clearance(
            {
                "frame": "base_link",
                "source": "simulation_collision_volume",
                "level": True,
                "left_deg": 30,
                "right_deg": 30,
            },
            1.6,
        )
        r.observation_step()
        self.assertEqual(self.commands[-1], 0.22)
        self.time[0] = 2.0
        r.observation_step()
        self.assertEqual(self.commands[-1], 0.0)

    def test_operator_epoch_change_prevents_any_late_motion_or_resume(self):
        r = self.session()
        self.ctx["operator_epoch"] = "operator-2"
        before = len(self.commands)
        self.assertFalse(r.observation_step())
        self.assertEqual(len(self.commands), before)
        self.assertFalse(r.finish())
        self.assertFalse(self.released)

    def test_continuous_vio_recovery_does_not_force_global_relocalization(self):
        r = self.session(nav=True)
        self.assertFalse(r.needs_map)
        self.healthy(self.h, start=1.6, count=15)
        self.time[0] = 3.0
        self.assertTrue(r.tracking_step())
        self.assertTrue(r.map_step())
        self.assertTrue(r.finish())
        self.assertEqual(self.released[0]["owner"], "ai")

    def test_high_rate_map_fixes_accumulate_confirmation_time(self):
        a = MapAlignment()
        a.begin(100)
        for i in range(12):
            a.offer(pose(), pose(), 101 + i, 0.05 * i)
        self.assertTrue(a.verified)

    def test_cancel_invalidates_late_model_observation_advice(self):
        r = self.session()
        generation = r.generation
        r.cancel()
        with self.assertRaises(ValueError):
            r.request("left", generation)
        self.assertFalse(r.permitted())

    def test_cancel_keeps_motion_held_until_a_new_verified_recovery(self):
        r = self.session()
        r.cancel()
        self.assertTrue(r.fields()["motion_held"])
        r.request()
        self.assertTrue(r.begin())
        self.healthy(self.h, start=1.6, count=15)
        self.time[0] = 3.0
        self.assertTrue(r.tracking_step())
        self.assertTrue(r.map_step())
        self.assertTrue(r.finish())
        self.assertFalse(r.fields()["motion_held"])

    def test_second_reset_during_map_validation_is_rechecked_while_held(self):
        r = self.session(nav=True)
        r.phase = "relocalizing"
        r.stage_started = 1.6
        self.time[0] = 1.6
        self.h.pose(pose(frame="new-frame"), 101600000000, 1.6)
        self.assertIsNone(r.map_step())
        self.assertEqual(r.phase, "relocalizing")
        self.assertTrue(r.needs_map)
        self.assertFalse(self.released)
        self.assertTrue(r.fields()["motion_held"])

    def test_invalid_map_fix_and_clearance_never_authorize_motion(self):
        a = MapAlignment()
        a.begin(100)
        self.assertFalse(a.offer(pose(float("nan")), pose(), 101, 1.0))
        self.assertFalse(a.offer(pose(float("nan")), pose(), 102, 1.3))
        r = self.session()
        self.time[0] = 1.6
        self.h.imu(0.0, 1.6)
        r.note_clearance(
            {
                "frame": "base_link",
                "source": "range_scan",
                "level": True,
                "left_deg": float("nan"),
                "right_deg": 30.0,
            },
            1.6,
        )
        r.observation_step()
        self.assertEqual(self.commands[-1], 0.0)

    def test_map_consensus_rejects_stale_duplicate_and_inconsistent_fixes(self):
        a = MapAlignment()
        a.begin(100)
        self.assertFalse(a.offer(pose(), pose(), 90, 1.0))
        self.assertFalse(a.offer(pose(), pose(), 101, 1.0))
        self.assertFalse(a.offer(pose(), pose(), 101, 1.5))
        self.assertFalse(a.offer(pose(5), pose(), 102, 1.5))
        self.assertTrue(a.offer(pose(5), pose(), 103, 1.8))

    def test_reset_with_nav_requires_new_map_consensus_before_resume(self):
        r = self.session(nav=True)
        r.phase = "idle"
        self.time[0] = 1.6
        self.h.pose(pose(frame="reset"), 101600000000, 1.6)
        self.assertTrue(r.begin())
        self.assertTrue(r.needs_map)
        self.assertTrue(self.invalidated)
        for i in range(1, 16):
            t = 1.6 + i * 0.1
            self.h.imu(0.0, t)
            self.h.pose(pose(frame="reset"), int((100 + t) * 1e9), t)
        self.time[0] = 3.1
        r.stage_started = 3.1
        self.assertIsNone(r.map_step())
        self.assertFalse(self.released)
        r.alignment.offer(pose(), pose(), 103100000001, 3.1)
        r.alignment.offer(pose(), pose(), 103300000000, 3.3)
        self.time[0] = 3.3
        self.assertTrue(r.map_step())
        self.assertTrue(r.finish())

    def test_permanent_loss_retains_task_instead_of_resuming_blindly(self):
        r = self.session()
        self.time[0] = 7.0
        self.assertFalse(r.tracking_step())
        self.assertEqual(r.phase, "waiting_localization")
        self.assertFalse(self.released)


class TaskResumeTests(unittest.TestCase):
    def runner(self, side=False, correction=(10.0, 0.0, 0.0)):
        import threading
        from tinynav.llm.memory import ExplorationMemory
        from tinynav.llm.missions import Missions

        class Robot:
            def __init__(self):
                self.frames = 0
                self.requests = []

            def request_recovery(inner, obs, cancel, direction=None, generation=None):
                inner.requests.append((direction, generation))
                return {"phase": "observing", "generation": "r"}

            def snapshot(inner, image=False):
                inner.frames += 1
                phase = "ready" if inner.frames >= 3 else "observing"
                return {
                    "pose": pose(10.0),
                    "image_base64": "jpeg",
                    "image_stamp_ns": inner.frames,
                    "execution_available": True,
                    "candidates": [],
                    "localization": {
                        "phase": phase,
                        "generation": "r",
                        "active": phase != "ready",
                        "health": {"stable": phase == "ready", "epoch": 1},
                        "coordinate_correction": correction,
                    },
                }

        robot = Robot()
        notices = []
        manager = Missions(
            robot,
            lambda *args: None,
            lambda *args: notices.append(args),
            recovery_advice=lambda *args: {
                "look": "left",
                "reason": "Door frame has texture",
            },
        )
        initial = {
            "pose": pose(),
            "image_base64": "jpeg",
            "image_stamp_ns": 0,
            "candidates": [],
        }
        memory = ExplorationMemory(
            "Find printer on the left" if side else "Find printer and go beside",
            initial,
        )
        task = {
            "_cancel": threading.Event(),
            "_started": __import__("time").monotonic(),
            "_memory": memory,
            "_coordinate_epoch": 0,
            "localization_recoveries": 0,
            "status": "running",
            "stage": "approach",
            "objective": "Find printer and go beside",
        }
        manager.current = task
        return manager, robot, task, notices

    def test_verified_relocalization_reexpresses_coordinates_and_retains_stage(self):
        manager, robot, task, notices = self.runner(side=True)
        result = manager.recover_localization(task, None, {})
        self.assertEqual(result, "localization_recovered")
        self.assertEqual(task["stage"], "approach")
        self.assertEqual(task["objective"], "Find printer and go beside")
        self.assertEqual(task["_memory"].anchor["x"], 10.0)
        self.assertEqual(task["_coordinate_epoch"], 1)
        self.assertTrue(notices)

    def test_directional_task_without_map_anchor_pauses_after_reset(self):
        manager, robot, task, _ = self.runner(side=True, correction=None)
        self.assertEqual(manager.recover_localization(task, None, {}), "paused")
        self.assertEqual(task["status"], "waiting_localization")
        self.assertIn("Original direction", task["message"])

    def test_semantic_search_can_reanchor_without_reusing_old_coordinates(self):
        manager, robot, task, _ = self.runner(correction=None)
        task["_memory"].history = [
            {"start": pose(), "end": pose(1.0), "scene": "Previously searched doorway"}
        ]
        self.assertEqual(
            manager.recover_localization(task, None, {}), "localization_recovered"
        )
        entry = task["_memory"].history[0]
        self.assertIsNone(entry["start"])
        self.assertFalse(entry["coordinate_valid"])
        self.assertEqual(entry["scene"], "Previously searched doorway")


class FixtureProfileTests(unittest.TestCase):
    def test_unselected_fixture_does_not_replace_user_connection(self):
        import tempfile
        from tinynav.llm.store import Store

        with tempfile.TemporaryDirectory() as root:
            store = Store(root)
            selected = store.public()["selected"]
            store.save_profile(
                {
                    "id": "fixture",
                    "kind": "openai",
                    "base_url": "http://127.0.0.1:1234/v1",
                    "model": "fixture",
                    "api_key": "fixture-only",
                    "select": False,
                }
            )
            self.assertEqual(store.public()["selected"], selected)
            store.delete("fixture")
            self.assertEqual(store.public()["selected"], selected)
