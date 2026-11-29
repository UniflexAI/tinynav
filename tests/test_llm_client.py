import json
import threading
import time
import unittest
from types import SimpleNamespace as NS
from tinynav.llm.client import PlannerClient, target_for
from test_llm_engine import Robot as SimRobot


class ClientTests(unittest.TestCase):
    def client(self, status="planned"):
        c = PlannerClient.__new__(PlannerClient)
        c.lock = threading.Condition()
        c.states = {}
        c.at = time.monotonic()
        c.String = lambda **kw: NS(**kw)
        c.node = NS(get_clock=lambda: NS(now=lambda: NS(nanoseconds=10**9)))
        sent = []

        def publish(msg):
            d = json.loads(msg.data)
            sent.append(d)
            if d["op"] == "submit":
                c.note(
                    NS(
                        data=json.dumps(
                            {
                                "id": d["id"],
                                "status": status,
                                "reason": "test",
                                "trajectory": [[0, 0, 0], [0.6, 0, 0]],
                                "trajectory_points": 2,
                                "target": d["target"],
                                "robot_execution": False,
                            }
                        )
                    )
                )

        c.pub = NS(publish=publish, get_subscription_count=lambda: 1)
        return c, sent

    def test_first_path_finishes_request_without_cancelling_the_target(self):
        c, sent = self.client()
        resume = threading.Event()
        resume.set()
        result = c.plan(dict(x=0.6, y=0, z=0, frame="world"), threading.Event(), resume)
        self.assertTrue(result["goal_active"])
        self.assertEqual(result["status"], "planned")
        self.assertNotIn("ttl_s", sent[0])
        self.assertEqual([s["op"] for s in sent], ["submit"])
        self.assertTrue(c.goal()["active"])

    def test_delayed_unaccepted_packet_retries_without_releasing_the_goal(self):
        c, sent = self.client()
        publish = c.pub.publish
        first = [True]

        def delayed(msg):
            data = json.loads(msg.data)
            if data["op"] == "submit" and first[0]:
                first[0] = False
                sent.append(data)
                c.note(
                    NS(
                        data=json.dumps(
                            {
                                "id": data["id"],
                                "status": "rejected",
                                "reason": "stale or future target",
                            }
                        )
                    )
                )
            else:
                publish(msg)

        c.pub.publish = delayed
        resume = threading.Event()
        resume.set()
        result = c.plan(dict(x=0.6, y=0, z=0, frame="world"), threading.Event(), resume)
        self.assertTrue(result["goal_active"])
        self.assertEqual([d["op"] for d in sent], ["submit", "submit"])

    def test_arrival_is_not_reported_as_motion_execution(self):
        c, sent = self.client("arrived")
        resume = threading.Event()
        resume.set()
        result = c.plan(dict(x=0.6, y=0, z=0, frame="world"), threading.Event(), resume)
        self.assertFalse(result["goal_active"])
        self.assertFalse(result["executed"])

    def test_new_observer_adopts_owned_goal_and_planner_restart_clears_it(self):
        c, sent = self.client()
        c.note(
            NS(
                data=json.dumps(
                    {"id": "held", "owner": "native_llm", "status": "planned"}
                )
            )
        )
        self.assertTrue(c.goal()["active"])
        self.assertEqual(c.active_id, "held")
        c.note(NS(data=json.dumps({"id": None, "status": "idle"})))
        self.assertFalse(c.goal()["active"])
        self.assertEqual(c.goal()["status"], "failed")

    def test_rejection_is_not_reported_as_a_successful_plan(self):
        c, sent = self.client("rejected")
        pause = threading.Event()
        pause.set()
        with self.assertRaises(ValueError):
            c.plan(dict(x=0.6, y=0, z=0, frame="world"), threading.Event(), pause)
        self.assertEqual(sent[-1]["op"], "cancel")

    def test_pause_and_cancel_release_the_owned_target(self):
        for paused in (True, False):
            c, sent = self.client()
            cancel = threading.Event()
            resume = threading.Event()
            if not paused:
                cancel.set()
                resume.set()
            result = c.plan(dict(x=0.6, y=0, z=0, frame="world"), cancel, resume)
            self.assertEqual(result["status"], "paused" if paused else "cancelled")
            self.assertEqual(len(sent), 3 if paused else 0)

    def test_dead_planner_fails_before_publishing_anything(self):
        c, sent = self.client()
        c.at -= 5
        with self.assertRaises(ValueError):
            c.plan({}, threading.Event(), threading.Event())
        self.assertFalse(sent)

    def test_stale_moved_and_wrong_frame_observations_are_rejected(self):
        obs = SimRobot().snapshot()
        current = {**obs, "pose_age_s": 0, "grid_age_s": 0}
        for changed in [
            dict(pose_age_s=3),
            dict(pose={**obs["pose"], "x": 1}),
            dict(pose={**obs["pose"], "frame": "other"}),
        ]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                target_for(
                    {"action": "move", "candidate_id": "forward"},
                    obs,
                    {**current, **changed},
                    None,
                )


class CancellationOrderingTests(unittest.TestCase):
    def test_ack_waits_for_native_state_cleanup(self):
        c, _ = ClientTests().client()
        c.active_id = "pending"
        entered, release, done = threading.Event(), threading.Event(), threading.Event()

        def cleanup(_):
            entered.set()
            release.wait(2)

        c.on_status = cleanup

        def send(_):
            threading.Thread(
                target=lambda: c.note(
                    NS(
                        data=json.dumps(
                            {
                                "id": "pending",
                                "owner": "native_llm",
                                "status": "cancelled",
                            }
                        )
                    )
                )
            ).start()

        c.send = send
        t = threading.Thread(target=lambda: (c.cancel_active(), done.set()))
        t.start()
        self.assertTrue(entered.wait(1))
        self.assertFalse(done.wait(0.05))
        release.set()
        t.join(2)
        self.assertTrue(done.is_set())

    def test_late_terminal_ack_does_not_replace_new_goal_pointer(self):
        c, _ = ClientTests().client()
        c.active_id = "new"
        c.note(
            NS(
                data=json.dumps(
                    {"id": "old", "owner": "native_llm", "status": "cancelled"}
                )
            )
        )
        self.assertEqual(c.active_id, "new")
