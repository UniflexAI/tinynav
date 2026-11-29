import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from app.backend.node_manager import BackendNode
from tinynav.llm.robot import LiveRobot


class HandoffTests(unittest.TestCase):
    def node(self):
        calls = []
        node = NS(
            _lock=threading.Lock(),
            _llm_dispatch_lock=threading.RLock(),
            _global_path=[1],
            _nav_target_pose=None,
            _trajectory=[],
            _nav_nodes_running=True,
            state="navigation",
            _set_nav_active=lambda v: calls.append(("active", v)),
            publish_cmd_vel=lambda *v: calls.append(("velocity", v)),
            _cmd_pois_pub=NS(publish=lambda msg: calls.append(("queue", msg.data))),
            _pub_state=lambda: calls.append(("state", None)),
        )
        node.prepare_llm_target = lambda: BackendNode.prepare_llm_target(node)
        return node, calls

    def test_navigation_handoff_clears_old_queue_before_arming_new_target(self):
        node, calls = self.node()
        robot = LiveRobot.__new__(LiveRobot)
        robot.node = node
        robot.lock = threading.RLock()
        robot._target_lock = threading.Lock()
        robot.grid = None
        obs = {"pose": {}, "candidates": []}
        robot.snapshot = lambda _: obs

        def plan(target, *args, **kw):
            self.assertEqual(
                calls[:3],
                [("active", False), ("velocity", (0.0, 0.0, 0.0)), ("queue", "{}")],
            )
            self.assertTrue(target["navigation"])
            return {"goal_active": True, "status": "planned"}

        robot.planner = NS(plan=plan, goal=lambda: {"active": False})
        with patch(
            "tinynav.llm.client.target_for",
            return_value={"x": 0.6, "y": 0.0, "z": 0.0, "frame": "world"},
        ):
            robot.plan({"action": "move"}, obs, threading.Event(), threading.Event())
        self.assertEqual(node._global_path, [])
        self.assertIn(("active", True), calls)

    def test_stale_handoff_cannot_clear_new_operator_target(self):
        node, calls = self.node()
        robot = LiveRobot.__new__(LiveRobot)
        robot.node, robot.lock, robot.grid = node, threading.RLock(), None
        robot._target_lock = threading.Lock()
        robot.snapshot = lambda _: {"pose": {}, "candidates": []}
        cancelled = threading.Event()
        cancelled.set()
        with patch("tinynav.llm.client.target_for", return_value={}):
            with self.assertRaisesRegex(ValueError, "stale target"):
                robot.plan({}, {}, cancelled, threading.Event())
        self.assertFalse(calls)
        self.assertEqual(node._global_path, [1])

    def test_operator_invalidation_without_owned_goal_keeps_native_queue(self):
        node, calls = self.node()
        robot = LiveRobot.__new__(LiveRobot)
        robot.node = node
        invalidated = []
        node.llm_engine = NS(invalidate_navigation=lambda: invalidated.append(True))
        robot.planner = NS(cancel_active=lambda _: {"active": False})
        robot.cancel_goal(operator=True)
        self.assertEqual(invalidated, [True])
        self.assertEqual(node._global_path, [1])
        self.assertFalse(calls)

    def test_nav_on_finishes_ai_before_starting_native_nodes(self):
        node, calls = self.node()
        node._nav_nodes_running = False
        node.llm_engine = NS(
            cancel_requests=lambda: calls.append(("cancel_requests", None))
        )
        node.cancel_llm_target = lambda: calls.append(("cancel_target", None))
        node.map_path = "/tmp/test-map"
        node._launch_proc = lambda name, *args, **kwargs: calls.append(("launch", name))
        node.get_logger = lambda: NS(info=lambda _: None)
        BackendNode.cmd_start_nav_nodes(node)
        self.assertEqual(
            calls[:2], [("cancel_requests", None), ("cancel_target", None)]
        )
        self.assertEqual(
            [v for k, v in calls if k == "launch"], ["map_node", "cmd_vel_control"]
        )
        self.assertTrue(node._nav_nodes_running)

    def test_nav_on_does_not_launch_nodes_if_ai_cancellation_is_unconfirmed(self):
        node, calls = self.node()
        node._nav_nodes_running = False

        def unconfirmed():
            raise ValueError("Cancellation not confirmed")

        node.cancel_llm_target = unconfirmed
        with self.assertRaisesRegex(ValueError, "not confirmed"):
            BackendNode.cmd_start_nav_nodes(node)
        self.assertFalse(node._nav_nodes_running)
        self.assertFalse(calls)

    def test_nav_on_api_reports_unconfirmed_cancel_as_conflict(self):
        from fastapi import HTTPException
        from app.backend.routers import nav

        node = NS(_nav_nodes_running=False)

        def unconfirmed():
            raise ValueError("Cancellation not confirmed")

        node.cmd_start_nav_nodes = unconfirmed
        with patch.object(nav, "_require_node", return_value=node):
            with self.assertRaises(HTTPException) as caught:
                nav.nav_nodes_enable()
        self.assertEqual(caught.exception.status_code, 409)
        self.assertIn("Cancellation not confirmed", caught.exception.detail)

    def test_joystick_takeover_disarms_task_before_publishing_manual_velocity(self):
        node, calls = self.node()
        node.llm_robot = NS(goal=lambda: {"active": True})
        node.llm_engine = NS(missions=NS(public=lambda: {"active": True}))
        node.cancel_llm_target = lambda: calls.append(("cancel_ai", None))
        BackendNode.cmd_teleop(node, 0.2, 0.0, 0.0)
        self.assertEqual(calls[:2], [("active", False), ("velocity", (0.0, 0.0, 0.0))])
        self.assertEqual(
            calls[-2:], [("cancel_ai", None), ("velocity", (0.2, 0.0, 0.0))]
        )

    def test_repeated_old_terminal_feedback_cannot_erase_a_new_manual_goal(self):
        node, _ = self.node()
        robot = LiveRobot.__new__(LiveRobot)
        robot.node = node
        robot._tracked_id = "old"
        state = {
            "owner": "native_llm",
            "id": "old",
            "status": "cancelled",
            "navigation": True,
        }
        robot.on_status(state)
        node._nav_target_pose = {"x": 1, "y": 2}
        robot.on_status(state)
        self.assertEqual(node._nav_target_pose, {"x": 1, "y": 2})
