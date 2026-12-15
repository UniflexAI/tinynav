import math
import unittest
from tinynav.llm.goals import LocalTarget


class LocalTargetTests(unittest.TestCase):
    def setUp(self):
        self.now = [0.0]
        self.m = LocalTarget(clock=lambda: self.now[0])
        self.kw = dict(
            now_ns=10**9, pose=[0, 0, 0], frame="world", ready=True, busy=False
        )
        self.cmd = dict(
            op="submit",
            id="one",
            stamp_ns=10**9,
            frame="world",
            target=dict(x=0.6, y=0, z=0),
            ttl_s=5,
        )

    def test_idle_planner_can_accept_a_plan_only_target_without_a_map(self):
        s = self.m.command(self.cmd, **self.kw)
        self.assertEqual(s["status"], "accepted")
        self.assertTrue(s["plan_only"])
        self.assertFalse(s["robot_execution"])

    def test_invalid_inputs_cannot_change_a_goal(self):
        changes = [
            dict(stamp_ns=-1),
            dict(stamp_ns=10**9 + 1),
            dict(frame="map"),
            dict(ttl_s=31),
            dict(target=dict(x=2, y=0, z=0)),
            dict(target=dict(x=math.nan, y=0, z=0)),
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.m.command({**self.cmd, **change}, **self.kw)
            self.assertFalse(self.m.active)

    def test_nav_passage_missing_depth_and_bad_odometry_refuse_targets(self):
        for change in [dict(busy=True), dict(ready=False), dict(pose=[math.nan, 0, 0])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.m.command(self.cmd, **{**self.kw, **change})

    def test_retries_do_not_extend_a_deadline_or_resurrect_a_cancel(self):
        self.m.command(self.cmd, **self.kw)
        self.now[0] = 4
        self.m.command(self.cmd, **self.kw)
        self.now[0] = 6
        self.assertEqual(self.m.tick()["status"], "expired")
        self.assertEqual(self.m.command(self.cmd, **self.kw)["status"], "expired")
        self.assertFalse(self.m.active)

    def test_foreign_cancel_and_busy_new_target_cannot_take_ownership(self):
        self.m.command(self.cmd, **self.kw)
        for data in [dict(op="cancel", id="other"), {**self.cmd, "id": "other"}]:
            with self.assertRaises(ValueError):
                self.m.command(data, **self.kw)
        self.assertTrue(self.m.active)
        self.assertEqual(
            self.m.command(dict(op="cancel", id="one"), **self.kw)["status"],
            "cancelled",
        )

    def test_feedback_distinguishes_a_real_trajectory_from_standstill(self):
        self.m.command(self.cmd, **self.kw)
        self.assertEqual(
            self.m.trajectory([[0, 0, 0], [0, 0, 0]], "world")["status"], "blocked"
        )
        result = self.m.trajectory(
            [[0, 0, 0], [0.3, 0, 0], [0.6, 0, 0]], "world", {"sel_vx": 0.1}
        )
        self.assertEqual(result["status"], "planned")
        self.assertEqual(result["trajectory_points"], 3)
        self.assertFalse(result["robot_execution"])

    def test_wrong_frame_and_expiry_do_not_accept_a_late_path(self):
        self.m.command(self.cmd, **self.kw)
        self.assertEqual(
            self.m.trajectory([[0, 0, 0], [0.6, 0, 0]], "map")["status"], "accepted"
        )
        self.now[0] = 6
        self.assertEqual(
            self.m.trajectory([[0, 0, 0], [0.6, 0, 0]], "world")["status"], "expired"
        )

    def test_a_late_old_id_cannot_resurrect_after_another_goal_finished(self):
        self.m.command(self.cmd, **self.kw)
        self.m.finish("cancelled")
        self.m.command({**self.cmd, "id": "two"}, **self.kw)
        self.m.finish("cancelled")
        with self.assertRaises(ValueError):
            self.m.command(self.cmd, **self.kw)
        self.assertFalse(self.m.active)

    def test_new_packet_cannot_submit_a_target_from_before_an_odom_boundary(self):
        with self.assertRaises(ValueError):
            self.m.command({**self.cmd, "observed_ns": 1}, **self.kw, boundary_ns=2)
        self.assertFalse(self.m.active)

    def test_a_valid_rotation_is_a_plan_even_when_xyz_stays_still(self):
        self.m.command(self.cmd, **self.kw)
        state = self.m.trajectory([[0, 0, 0], [0, 0, 0]], "world", {"sel_omega": 0.2})
        self.assertEqual(state["status"], "planned")

    def test_persistent_target_survives_time_and_only_measured_arrival_finishes_it(
        self,
    ):
        command = {k: v for k, v in self.cmd.items() if k != "ttl_s"}
        self.m.command(command, **self.kw)
        self.now[0] = 3600
        self.assertEqual(self.m.tick()["status"], "accepted")
        self.m.trajectory([[0, 0, 0], [0.6, 0, 0]], "world")
        self.assertTrue(self.m.active)
        self.m.observe_pose([0.6, 0, 0], "world")
        self.now[0] += 0.4
        self.assertEqual(self.m.observe_pose([0.6, 0, 0], "world")["status"], "arrived")
        self.assertFalse(self.m.active)
        self.assertEqual(self.m.command(command, **self.kw)["status"], "arrived")

    def test_briefly_passing_goal_does_not_mark_arrival(self):
        self.m.command(self.cmd, **self.kw)
        self.m.observe_pose([0.6, 0, 0], "world")
        self.now[0] += 0.2
        self.m.observe_pose([0, 0, 0], "world")
        self.now[0] += 0.5
        self.m.observe_pose([0.6, 0, 0], "world")
        self.assertTrue(self.m.active)
