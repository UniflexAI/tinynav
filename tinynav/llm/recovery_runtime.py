"""Native recovery adapter; internal holds never impersonate operator Nav changes."""

import threading
import time
from .recovery import LocalizationHealth, Recovery
from .recovery_inputs import RecoveryInputs


class NativeRecovery:
    def __init__(self, node, robot):
        from std_msgs.msg import Empty

        self.node, self.robot = node, robot
        self.operator_epoch = 0
        self.stopping = False
        self.lock = threading.RLock()
        self.break_pub = node.create_publisher(Empty, "/nav/odom_break", 10)
        self.core = Recovery(
            LocalizationHealth(),
            context=self.context,
            hold=self.hold,
            drive=self.drive,
            release=self.release,
            invalidate=self.invalidate,
            now=time.monotonic,
            ros_ns=lambda: node.get_clock().now().nanoseconds,
        )
        self.inputs = RecoveryInputs(node, self.core)
        from nav_msgs.msg import Path

        self.path_at = 0
        self.restoring = False
        node.create_subscription(Path, "/planning/trajectory_path", self.path, 1)
        self.timer = node.create_timer(0.05, self.tick)

    def context(self):
        engine = getattr(self.node, "llm_engine", None)
        task = engine.missions.public() if engine else {}
        status = self.node.get_status()
        return {
            "operator_epoch": self.operator_epoch,
            "enabled": bool(
                status.get("navActive")
                or status.get("navNodesRunning")
                or task.get("active")
                or self.core.requested
                or self.core.phase in self.core.ACTIVE
            ),
            "operator_paused": status.get("navPaused")
            or status.get("rawState") not in ("idle", "navigation"),
            "nav_on": status.get("navNodesRunning"),
            "owner": "ai" if task.get("active") else "nav",
            "was_active": status.get("navActive"),
        }

    def path(self, message):
        if message.poses:
            self.path_at = (
                message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            )

    def translation_allowed(self):
        h = self.core.health.fields(time.monotonic())
        return (
            not self.stopping
            and h["stable"]
            and (self.restoring or self.core.phase not in self.core.ACTIVE)
            and self.core.phase != "waiting_localization"
            and (self.restoring or not self.core.motion_held)
            and (
                not self.node._nav_nodes_running
                or not getattr(self.core, "needs_map", False)
                or self.core.alignment.verified
            )
        )

    def hold(self):
        self.node._set_nav_active(False)
        goal = self.robot.goal()
        if goal.get("active"):
            self.robot.planner.send(
                {"op": "cancel", "id": goal.get("id", goal.get("goal_id"))}
            )
        self.node.publish_cmd_vel(0.0, 0.0, 0.0)
        with self.node._lock:
            self.node._trajectory = []
        self.held_at = self.node.get_clock().now().nanoseconds

    def drive(self, rate):
        with self.node._llm_dispatch_lock:
            if self.core.permitted() and (
                not rate or not self.robot.goal().get("active")
            ):
                self.node.publish_cmd_vel(0.0, 0.0, float(rate))

    def invalidate(self):
        from std_msgs.msg import Empty

        self.invalidated_at = time.monotonic()
        self.break_pub.publish(Empty())
        self.node._localized = False

    def release(self, saved):
        # AI task dispatches a new target itself after fresh-image reassessment.
        if (
            saved.get("owner") == "nav"
            and saved.get("was_active")
            and self.node.state == "navigation"
        ):
            if self.path_at <= self.held_at:
                return False
            self.restoring = True
            try:
                self.node._set_nav_active(True)
            finally:
                self.restoring = False
        return True

    def operator_changed(self):
        with self.node._llm_dispatch_lock:
            self.core.cancel()
            self.operator_epoch += 1
            self.core.handled = self.core.health.fault_seq

    def stop(self):
        with self.node._llm_dispatch_lock:
            self.stopping = True
            self.operator_changed()
            self.node._set_nav_active(False)
            self.node.publish_cmd_vel(0.0, 0.0, 0.0)

    def tick(self):
        if self.stopping:
            return
        if not self.node._llm_dispatch_lock.acquire(blocking=False):
            return
        try:
            if self.core.needs_recovery():
                self.core.begin()
            if (
                self.core.phase in self.core.ACTIVE
                and getattr(self.core, "needs_map", False)
                and self.inputs.map_ack_ns < self.core.alignment.boundary_ns
                and time.monotonic() - getattr(self, "invalidated_at", 0.0) > 0.5
            ):
                self.invalidate()
            phase = self.core.phase
            if phase == "observing":
                done = self.core.observation_step()
                if done:
                    self.core.event(
                        "verifying",
                        "Waiting for stable, advancing localization evidence",
                    )
            elif phase == "verifying":
                done = self.core.tracking_step()
                if done:
                    self.core.stage_started = time.monotonic()
                    self.core.event(
                        "relocalizing",
                        "Validating map alignment when coordinates changed",
                    )
            elif phase == "relocalizing":
                done = self.core.map_step()
                if done:
                    self.core.event("restoring", "Restoring the original task intent")
            elif phase == "restoring":
                self.core.finish()

        finally:
            self.node._llm_dispatch_lock.release()
