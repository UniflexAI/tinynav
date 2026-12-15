"""Native live observations and explicit planner target handoff."""

from __future__ import annotations
import base64
import math
import threading
import time
import uuid
from .corridors import candidates, clear_corridor as clear_corridor, retreat_candidates


class LiveRobot:
    def __init__(self, node):
        from nav_msgs.msg import Odometry, OccupancyGrid
        from sensor_msgs.msg import CompressedImage, Image
        from tinynav.llm.client import PlannerClient
        from cv_bridge import CvBridge

        self.bridge = CvBridge()
        self.node = node
        self.lock = threading.RLock()
        self._target_lock = threading.Lock()
        self.frame = self.pose = self.grid = None
        self.frame_at = self.pose_at = self.grid_at = 0.0
        self.stamps = {}
        self.known = None
        self.known_at = 0.0
        self._tracked_id = None
        self.planner = PlannerClient(node)
        self.planner.on_status = self.on_status
        from .recovery_runtime import NativeRecovery

        self.recovery = NativeRecovery(node, self)
        node.localization_recovery = self.recovery
        node.create_subscription(
            OccupancyGrid, "/planning/known_space", lambda m: self.note("known", m), 1
        )
        from nav_msgs.msg import Path
        from tinynav.llm.topics import PATH

        node.create_subscription(Path, PATH, self.on_path, 1)
        node.create_subscription(
            CompressedImage,
            "/camera/camera/color/image_rect_raw/compressed",
            lambda m: self.note("frame", m),
            1,
        )
        node.create_subscription(
            Image, "/camera/camera/color/image_raw", lambda m: self.note("frame", m), 1
        )
        node.create_subscription(
            Odometry, "/slam/odometry_visual", lambda m: self.note("pose", m), 1
        )
        node.create_subscription(
            OccupancyGrid, "/planning/obstacle_mask", lambda m: self.note("grid", m), 1
        )

    def on_status(self, state):
        if state.get("owner") != "native_llm":
            return
        active = state.get("status") in ("accepted", "planned", "blocked")
        if active:
            self._tracked_id = state["id"]
            with self.node._lock:
                self.node._nav_target_pose = {k: state["target"][k] for k in ("x", "y")}
        elif state.get("id") == self._tracked_id:
            self._tracked_id = None
            with self.node._lock:
                self.node._nav_target_pose = None
                self.node._trajectory = []
            if state.get("navigation"):
                self.node._set_nav_active(False)
                self.node.publish_cmd_vel(0.0, 0.0, 0.0)
                self.node.state = "idle"
                self.node._pub_state()

    def on_path(self, msg):
        if self.planner.goal().get("active"):
            self.node._on_trajectory_path(msg)

    def note(self, name, msg):
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        with self.lock:
            if self.stamps.get(name) == stamp:
                return
            self.stamps[name] = stamp
            setattr(self, name, msg)
            setattr(self, name + "_at", time.monotonic())

    def visual_ready(self):
        with self.lock:
            return self.frame is not None and time.monotonic() - self.frame_at <= 3.0

    def _jpeg_frame(self):
        import cv2
        import numpy as np

        with self.lock:
            frame, at, stamp = self.frame, self.frame_at, self.stamps.get("frame")
        if frame is None or time.monotonic() - at > 3:
            return None, None, None
        image = (
            cv2.imdecode(np.frombuffer(frame.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if hasattr(frame, "format")
            else self.bridge.imgmsg_to_cv2(frame, desired_encoding="bgr8")
        )
        if image is None:
            return None, None, None
        h, w = image.shape[:2]
        if max(w, h) > 768:
            image = cv2.resize(
                image,
                (
                    max(1, round(w * 768 / max(w, h))),
                    max(1, round(h * 768 / max(w, h))),
                ),
            )
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        stamp_ns = stamp[0] * 10**9 + stamp[1] if stamp else None
        return (data.tobytes() if ok else None), stamp_ns, time.monotonic() - at

    def jpeg(self):
        return self._jpeg_frame()[0]

    def snapshot(self, include_image=False):
        now = time.monotonic()
        capture_ns = self.node.get_clock().now().nanoseconds if self.node else None
        with self.lock:
            pose, grid = self.pose, self.grid
            ages = {
                k + "_age_s": round(now - getattr(self, k + "_at"), 2)
                if getattr(self, k) is not None
                else None
                for k in ("frame", "pose", "grid")
            }
        status = self.node.get_status()
        observed_ns = (
            (
                capture_ns
                - int(max(ages[k] or 0 for k in ("pose_age_s", "grid_age_s")) * 1e9)
            )
            if self.node
            else None
        )
        result = {
            "id": uuid.uuid4().hex,
            "observed_ns": observed_ns,
            "simulation": False,
            "device": status,
            **ages,
            "pose": None,
            "candidates": [],
            "execution_available": bool(
                status.get("rawState", "idle") in ("idle", "navigation")
                and not status.get("navPaused")
            ),
            "execution_mode": "nav_linked"
            if status.get("navNodesRunning")
            else "local",
            "planner_available": bool(self.planner and self.planner.available()),
        }
        geometry = (
            self.planner.geometry()
            if self.planner and hasattr(self.planner, "geometry")
            else None
        )
        result["robot_geometry"] = geometry
        with self.lock:
            known = (
                getattr(self, "known", None)
                if time.monotonic() - getattr(self, "known_at", 0) < 1
                else None
            )
        result["known_space_available"] = known is not None

        if pose is not None:
            stamp = getattr(pose.header, "stamp", None)
            result["odom_stamp_ns"] = (
                stamp.sec * 10**9 + stamp.nanosec if stamp is not None else None
            )
            p, q = pose.pose.pose.position, pose.pose.pose.orientation
            fx, fy = 2 * (q.x * q.z + q.w * q.y), 2 * (q.y * q.z - q.w * q.x)
            yaw = math.atan2(fy, fx)
            result["pose"] = {
                "x": p.x,
                "y": p.y,
                "z": p.z,
                "yaw_deg": math.degrees(yaw),
                "frame": pose.header.frame_id or "odom",
            }
            if (
                grid is not None
                and ages["pose_age_s"] < 2
                and ages["grid_age_s"] < 2
                and grid.header.frame_id == pose.header.frame_id
            ):
                result["candidates"] = candidates(result["pose"], grid, geometry, known)
        with self.lock:
            image_stamp = self.stamps.get("frame")
        result["image_stamp_ns"] = (
            (image_stamp[0] * 10**9 + image_stamp[1]) if image_stamp else None
        )
        if include_image:
            jpeg, image_stamp, image_age = self._jpeg_frame()
            result["image_stamp_ns"] = image_stamp
            result["frame_age_s"] = (
                round(image_age, 2) if image_age is not None else None
            )
            result["image_base64"] = base64.b64encode(jpeg).decode() if jpeg else None
        result["localization"] = self.localization_status()
        result["operator_available"] = result["execution_available"]
        if not self.recovery.translation_allowed():
            result["execution_available"] = False
            result["candidates"] = []
        return result

    def localization_status(self):
        return dict(
            self.recovery.core.fields(),
            current_operator_epoch=self.recovery.operator_epoch,
            map_epoch_ack_ns=self.recovery.inputs.map_ack_ns,
        )

    def request_recovery(self, observation, cancel, direction=None, generation=None):
        if cancel.is_set():
            raise ValueError("Operator cancelled recovery")
        if (
            observation.get("localization", {}).get("current_operator_epoch")
            != self.recovery.operator_epoch
        ):
            raise ValueError("Operator epoch changed; stale recovery ignored")
        state = self.recovery.core.fields()
        if (
            state.get("phase") == "ready"
            and state["health"]["stable"]
            and generation is None
        ):
            return state
        self.recovery.core.request(direction, generation)
        return self.recovery.core.fields()

    def cancel_recovery(self, operator=True):
        if operator:
            self.recovery.operator_changed()
        else:
            self.recovery.core.cancel()

    def recovery_candidates(self, observation, history, trail):
        with self.lock:
            grid = self.grid
        return retreat_candidates(observation, history, grid, trail)

    def goal(self):
        return (
            self.planner.goal()
            if self.planner
            else {"active": False, "connected": False}
        )

    def cancel_goal(self, identity=None, expected=None, operator=False):
        with self.node._llm_dispatch_lock:
            if expected is not None and expected.is_set():
                raise ValueError("Navigation changed; stale stop ignored")
            if identity is None:
                engine = getattr(self.node, "llm_engine", None)
                if engine:
                    engine.invalidate_navigation()
                if not operator:
                    self.node.prepare_llm_target()
            return (
                self.planner.cancel_active(identity)
                if self.planner
                else {"active": False}
            )

    def hold(self, cancel):
        with self.node._llm_dispatch_lock:
            if cancel.is_set():
                raise ValueError("Navigation changed; stale task ignored")
            self.node.prepare_llm_target()
            if self.planner:
                self.planner.cancel_active()

    def plan(self, action, observation, cancel, resume, on_update=None):
        from tinynav.llm.client import target_for

        if not self._target_lock.acquire(timeout=2.0):
            raise ValueError("Another navigation request is being handed to planning")
        try:
            current = self.snapshot(False)
            with self.lock:
                grid = self.grid
                known = (
                    getattr(self, "known", None)
                    if time.monotonic() - getattr(self, "known_at", 0) < 1
                    else None
                )
            target = target_for(action, observation, current, grid, known=known)
            with self.node._llm_dispatch_lock:
                if cancel.is_set():
                    raise ValueError("Navigation changed; stale target ignored")
                if (
                    hasattr(self, "recovery")
                    and observation.get("localization", {}).get(
                        "current_operator_epoch"
                    )
                    != self.recovery.operator_epoch
                ):
                    raise ValueError("Operator epoch changed; stale target ignored")
                if (
                    hasattr(self, "recovery")
                    and not self.recovery.translation_allowed()
                ):
                    raise ValueError(
                        "Localization is unverified; target held for recovery"
                    )
                if self.node.state not in ("idle", "navigation"):
                    raise ValueError(
                        "Cannot change target during recording or map building"
                    )
                if self.node._nav_paused:
                    raise ValueError(
                        "Motion is paused; resume before sending a movement task"
                    )
                if self.planner.goal().get("active"):
                    self.planner.cancel_active()
                boundary = self.planner.goal().get("boundary_ns", 0)
                deadline = time.monotonic() + 2.0
                while True:
                    current = self.snapshot(False)
                    if current.get("observed_ns", 0) >= boundary:
                        break
                    if cancel.is_set() or time.monotonic() >= deadline:
                        raise ValueError(
                            "Fresh sensors required after replacing the previous target"
                        )
                    time.sleep(0.05)
                with self.lock:
                    grid = self.grid
                    known = (
                        getattr(self, "known", None)
                        if time.monotonic() - getattr(self, "known_at", 0) < 1
                        else None
                    )
                target = target_for(action, observation, current, grid, known=known)
                target["observed_ns"] = current.get("observed_ns")
                self.node.prepare_llm_target()
                self.node.ensure_motion_control()
                target["navigation"] = True
            result = self.planner.plan(target, cancel, resume, on_update=on_update)
            with self.node._llm_dispatch_lock:
                if cancel.is_set():
                    self.planner.cancel_active(result.get("goal_id"))
                    raise ValueError("Navigation changed; stale target ignored")
                if result.get("goal_active") and target["navigation"]:
                    self.node._set_nav_active(True)
                    self.node.state = "navigation"
                    self.node._pub_state()
            return result
        finally:
            self._target_lock.release()
