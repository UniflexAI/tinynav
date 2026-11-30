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
            _nav_paused=False,
            _cmd_vel_proc=None,
            _pause_pub=NS(publish=lambda _: None),
            _launch_proc=lambda *a, **kw: NS(poll=lambda: None),
            state="navigation",
            _set_nav_active=lambda v: calls.append(("active", v)),
            publish_cmd_vel=lambda *v: calls.append(("velocity", v)),
            _cmd_pois_pub=NS(publish=lambda msg: calls.append(("queue", msg.data))),
            _pub_state=lambda: calls.append(("state", None)),
        )
        node.prepare_llm_target = lambda: BackendNode.prepare_llm_target(node)
        node.ensure_motion_control = lambda: BackendNode.ensure_motion_control(node)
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


class MotionControlTests(unittest.TestCase):
    node = HandoffTests.node

    def test_independent_ai_starts_only_controller_and_does_not_enable_map_nav(self):
        node, calls = self.node()
        node._nav_nodes_running = False
        launches = []
        node._launch_proc = lambda name, *a, **kw: (
            launches.append(name) or NS(poll=lambda: None)
        )
        node.ensure_motion_control()
        node.ensure_motion_control()
        self.assertEqual(launches, ["cmd_vel_control"])
        self.assertFalse(node._nav_nodes_running)
        self.assertNotIn(("active", True), calls)

    def test_map_nav_reuses_the_independent_controller(self):
        node, calls = self.node()
        node._nav_nodes_running = False
        existing = NS(poll=lambda: None)
        node._cmd_vel_proc = existing
        node.map_path = "/tmp/test-map"
        node.cancel_llm_target = lambda: None
        node.get_logger = lambda: NS(info=lambda _: None)
        launches = []
        node._launch_proc = lambda name, *a, **kw: launches.append(name)
        BackendNode.cmd_start_nav_nodes(node)
        self.assertEqual(launches, ["map_node"])
        self.assertIs(node._cmd_vel_proc, existing)
        self.assertTrue(node._nav_nodes_running)

    def test_dead_controller_can_restart_without_starting_map(self):
        node, calls = self.node()
        node._cmd_vel_proc = NS(poll=lambda: 1)
        launches = []
        node._launch_proc = lambda name, *a, **kw: launches.append(name)
        node.ensure_motion_control()
        self.assertEqual(launches, ["cmd_vel_control"])

    def test_paused_motion_never_launches_or_arms_a_controller(self):
        node, calls = self.node()
        node._nav_paused = True
        robot = LiveRobot.__new__(LiveRobot)
        robot.node, robot.lock, robot.grid = node, threading.RLock(), None
        robot._target_lock = threading.Lock()
        robot.snapshot = lambda _: {}
        robot.planner = NS(goal=lambda: {"active": False})
        with patch("tinynav.llm.client.target_for", return_value={}):
            with self.assertRaisesRegex(ValueError, "paused"):
                robot.plan({}, {}, threading.Event(), threading.Event())
        self.assertFalse(calls)
        self.assertIsNone(node._cmd_vel_proc)

    def test_nav_off_observation_allows_independent_motion_without_launching_it(self):
        node, calls = self.node()
        node.get_status = lambda: {
            "navNodesRunning": False,
            "rawState": "idle",
            "navPaused": False,
        }
        node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=10**9))
        robot = LiveRobot.__new__(LiveRobot)
        robot.node, robot.lock = node, threading.RLock()
        robot.frame = robot.pose = robot.grid = None
        robot.frame_at = robot.pose_at = robot.grid_at = 0.0
        robot.stamps = {}
        robot.planner = NS(available=lambda: True)
        robot.recovery = NS(
            inputs=NS(map_ack_ns=0),
            operator_epoch=0,
            core=NS(fields=lambda: {"health": {"stable": True, "epoch": 0}}),
            translation_allowed=lambda: True,
        )
        obs = robot.snapshot(False)
        self.assertTrue(obs["execution_available"])
        self.assertEqual(obs["execution_mode"], "local")
        self.assertIsNone(node._cmd_vel_proc)
        self.assertFalse(calls)

    def test_stop_endpoint_can_stop_independent_control_with_nav_off(self):
        from app.backend.routers import nav

        stopped = []
        node = NS(
            _nav_nodes_running=False,
            _cmd_vel_proc=object(),
            cmd_stop_nav_nodes=lambda: stopped.append(True),
        )
        with patch.object(nav, "_require_node", return_value=node):
            self.assertEqual(nav.nav_nodes_disable(), {"ok": True})
        self.assertEqual(stopped, [True])

    def test_new_controller_receives_current_pause_state_instead_of_old_latch(self):
        node, calls = self.node()
        flags = []
        node._pause_pub = NS(publish=lambda msg: flags.append(msg.data))
        node.ensure_motion_control()
        self.assertEqual(flags, [False])


class RecoveryShutdownTests(unittest.TestCase):
    def test_shutdown_disarms_and_fences_recovery_before_ros_teardown(self):
        from tinynav.llm.recovery_runtime import NativeRecovery
        from unittest.mock import Mock

        recovery = NativeRecovery.__new__(NativeRecovery)
        recovery.node = NS(
            _llm_dispatch_lock=threading.RLock(),
            _set_nav_active=Mock(),
            publish_cmd_vel=Mock(),
        )
        recovery.core = Mock()
        recovery.core.health.fault_seq = 3
        recovery.operator_epoch = 0
        recovery.stopping = False
        recovery.stop()
        recovery.core.cancel.assert_called_once()
        recovery.node._set_nav_active.assert_called_once_with(False)
        recovery.node.publish_cmd_vel.assert_called_once_with(0.0, 0.0, 0.0)
        recovery.tick()
        recovery.core.needs_recovery.assert_not_called()
        self.assertTrue(recovery.stopping)
