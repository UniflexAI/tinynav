import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from std_msgs.msg import String
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from tinynav.llm.planning import PlanningBridge


class Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.clock = [10**9]
        self.node = NS(
            target_pose=None,
            last_param=(1, 1),
            reverse_engaged=False,
            occupancy_grid=np.zeros((2, 2, 2)),
            get_clock=lambda: NS(now=lambda: NS(nanoseconds=self.clock[0])),
            create_publisher=lambda *_: Publisher(),
            create_subscription=lambda *_: None,
            create_timer=lambda *_: None,
        )
        self.b = PlanningBridge(self.node)
        self.pose = np.eye(4)
        self.b.observe(self.pose, "world")

    def submit(self, navigation=False):
        self.b.command(
            String(
                data=json.dumps(
                    {
                        "op": "submit",
                        "id": "one",
                        "owner": "native_llm",
                        "frame": "world",
                        "stamp_ns": self.clock[0],
                        "target": {"x": 0.6, "y": 0, "z": 0},
                        "navigation": navigation,
                    }
                )
            )
        )

    def path(self):
        path = Path()
        path.header.frame_id = "world"
        for x in (0.0, 0.6):
            p = PoseStamped()
            p.pose.position.x = x
            path.poses.append(p)
        return path

    def test_cancel_before_submit_tombstones_id_without_erasing_normal_target(self):
        self.node.target_pose = np.array([2.0, 0.0, 0.0])
        self.b.command(String(data=json.dumps({"op": "cancel", "id": "one"})))
        np.testing.assert_equal(self.node.target_pose, [2.0, 0.0, 0.0])
        self.assertEqual(
            json.loads(self.b.status_pub.messages[-1].data)["status"], "cancelled"
        )
        self.submit()
        self.assertEqual(
            json.loads(self.b.status_pub.messages[-1].data)["status"], "rejected"
        )
        np.testing.assert_equal(self.node.target_pose, [2.0, 0.0, 0.0])

    def test_plan_only_is_isolated_from_controller_and_not_a_ttl(self):
        self.submit()
        self.assertTrue(self.b.route_path(self.path()))
        self.assertEqual(self.b.goals.status["status"], "planned")
        with patch.object(self.b.goals, "clock", return_value=3600.0):
            self.assertTrue(self.b.goals.tick()["target"])
        self.assertIsNone(self.b.goals.deadline)

    def test_navigation_intervention_routes_paths_and_blocks_old_target_updates(self):
        self.submit(navigation=True)
        msg = NS(header=NS(stamp=NS(sec=1, nanosec=0)))
        self.assertFalse(self.b.accepts_normal(msg))
        self.assertFalse(self.b.route_path(self.path()))
        status = json.loads(self.b.status_pub.messages[-1].data)
        self.assertTrue(status["navigation"])
        self.assertTrue(status["robot_execution"])

    def test_cancel_releases_goal_and_rejects_queued_old_inputs(self):
        self.submit()
        self.clock[0] = 2 * 10**9
        self.b.command(String(data=json.dumps({"op": "cancel", "id": "one"})))
        self.assertIsNone(self.node.target_pose)
        self.assertFalse(
            self.b.accepts_normal(NS(header=NS(stamp=NS(sec=1, nanosec=0))))
        )
        self.assertTrue(
            self.b.accepts_normal(NS(header=NS(stamp=NS(sec=2, nanosec=1))))
        )

    def test_only_measured_arrival_clears_target(self):
        self.submit()
        self.b.route_path(self.path())
        self.assertTrue(self.b.goals.active)
        pose = np.eye(4)
        pose[0, 3] = 0.6
        self.b.observe(pose, "world")
        with patch.object(
            self.b.goals, "clock", return_value=self.b.goals.arrival_since + 0.4
        ):
            self.b.observe(pose, "world")
        self.assertEqual(self.b.goals.status["status"], "arrived")
        self.assertIsNone(self.node.target_pose)

    def test_sensor_stall_clears_a_goal(self):
        self.submit()
        self.b.at -= 3
        self.b.tick()
        self.assertFalse(self.b.goals.active)
        self.assertEqual(self.b.goals.status["status"], "failed")

    def test_rotation_is_progress_even_when_path_positions_are_stationary(self):
        self.submit(navigation=True)
        path = self.path()
        for pose in path.poses:
            pose.pose.position.x = 0.0
        self.node.last_param = (0.0, 0.4)
        self.b.route_path(path)
        self.assertEqual(self.b.goals.status["status"], "planned")
        self.assertEqual(self.b.goals.status["gate"]["sel_omega"], 0.4)
        self.node.last_param = (0.0, 0.0)
        self.b.route_path(path)
        self.assertEqual(self.b.goals.status["status"], "blocked")

    def test_empty_native_path_is_explicitly_blocked_without_dropping_goal(self):
        self.submit()
        path = Path()
        path.header.frame_id = "world"
        self.assertTrue(self.b.route_path(path))
        self.assertEqual(self.b.goals.status["status"], "blocked")
        self.assertTrue(self.b.goals.active)

    def test_cold_compilation_drops_stale_path_without_expiring_target(self):
        self.submit()
        self.b.begin_sync()
        self.b.observe(self.pose, "world")
        with patch("tinynav.llm.planning.time.monotonic", return_value=self.b.at + 3):
            self.assertTrue(self.b.route_path(self.path()))
            self.assertFalse(self.b.path_pub.messages)
            self.b.end_sync()
            self.b.tick()
            self.assertTrue(self.b.goals.active)
