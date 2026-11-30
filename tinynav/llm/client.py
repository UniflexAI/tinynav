"""ROS client for the resident planner's isolated, plan-only target protocol."""

from __future__ import annotations
import json
import math
import threading
import time
import uuid


def target_for(action, original, current, grid, *, known=None):
    if action["action"] != "move":
        raise ValueError("Choose a move candidate; in-place rotation is not supported")
    before, pose = original.get("pose"), current.get("pose")
    if (
        not before
        or not pose
        or before["frame"] != pose["frame"]
        or current.get("pose_age_s") is None
        or current["pose_age_s"] >= 2
        or current.get("grid_age_s") is None
        or current["grid_age_s"] >= 2
    ):
        raise ValueError(
            "Pose or local grid is stale, or the frame changed; observe again"
        )
    if (
        math.hypot(pose["x"] - before["x"], pose["y"] - before["y"]) > 0.2
        or abs((pose["yaw_deg"] - before["yaw_deg"] + 180) % 360 - 180) > 15
    ):
        raise ValueError(
            "Robot pose changed while the model was thinking; submit a new request"
        )
    point = next(
        (p for p in original["candidates"] if p["id"] == action.get("candidate_id")),
        None,
    )
    if point is None or point.get("frame") != pose["frame"]:
        raise ValueError("Invalid target candidate")
    from tinynav.llm.robot import clear_corridor

    if original.get("robot_geometry") != current.get("robot_geometry"):
        raise ValueError(
            "Robot geometry changed while the model was thinking; observe again"
        )
    if (
        grid is None
        or grid.header.frame_id != pose["frame"]
        or not clear_corridor(
            pose["x"],
            pose["y"],
            point["x"],
            point["y"],
            grid,
            egress=point.get("recovery") == "verified_backtrack",
            geometry=current.get("robot_geometry"),
            yaw_deg=pose["yaw_deg"],
        )
    ):
        raise ValueError(
            "The target corridor is blocked or unknown; target was not sent"
        )
    from tinynav.llm.corridors import known_corridor

    if point.get("forward_m", 0) > 0.6 and not known_corridor(
        pose, point, grid, known, current.get("robot_geometry")
    ):
        raise ValueError("Far target is outside current observed space; observe again")
    return {
        "x": point["x"],
        "y": point["y"],
        "z": pose["z"],
        "frame": pose["frame"],
        "observed_ns": original.get("observed_ns"),
    }


class PlannerClient:
    def __init__(self, node):
        from tinynav.llm.topics import (
            TARGET as LOCAL_TARGET_TOPIC,
            STATUS as LOCAL_TARGET_STATUS_TOPIC,
        )
        from std_msgs.msg import String

        self.node, self.String = node, String
        self.lock = threading.Condition()
        self.states = {}
        self.at = 0.0
        self.active_id = None
        self.ready = False
        self.pub = node.create_publisher(String, LOCAL_TARGET_TOPIC, 10)
        self.sub = node.create_subscription(
            String, LOCAL_TARGET_STATUS_TOPIC, self.note, 10
        )

    def note(self, msg):
        try:
            value = json.loads(msg.data)
            if not isinstance(value, dict):
                return
            with self.lock:
                self.at = time.monotonic()
                self.robot_geometry = value.get("robot_geometry")
                self.ready = value.get("ready", True)
                # Discovery/executor backlog can age an unaccepted packet. Keep
                # retrying fresh packet stamps within the bounded handshake.
                if (
                    value.get("status") == "rejected"
                    and value.get("reason") == "stale or future target"
                ):
                    self.lock.notify_all()
                    return
                self.states[value.get("id")] = value
                if value.get("owner") == "native_llm" and (
                    value.get("status") in ("accepted", "planned", "blocked")
                    or getattr(self, "active_id", None) in (None, value.get("id"))
                ):
                    self.active_id = value.get("id")
                elif (
                    getattr(self, "active_id", None) in self.states
                    and value.get("status")
                    in ("idle", "accepted", "planned", "blocked")
                    and value.get("id") != self.active_id
                ):
                    previous = self.states[self.active_id]
                    if previous.get("status") in ("accepted", "planned", "blocked"):
                        self.states[self.active_id] = {
                            **previous,
                            "status": "failed",
                            "reason": "planning restarted or ownership changed",
                        }
                while len(self.states) > 20:
                    self.states.pop(next(iter(self.states)))
                callback = getattr(self, "on_status", None)
                if callback:
                    callback(value)
                self.lock.notify_all()
        except (ValueError, TypeError):
            pass

    def available(self):
        with self.lock:
            return (
                getattr(self, "ready", True)
                and time.monotonic() - self.at < 3
                and self.pub.get_subscription_count() > 0
            )

    def geometry(self):
        with self.lock:
            value = getattr(self, "robot_geometry", None)
            return (
                dict(value)
                if isinstance(value, dict) and time.monotonic() - self.at < 3
                else None
            )

    def send(self, body):
        self.pub.publish(self.String(data=json.dumps(body, allow_nan=False)))

    def goal(self):
        with self.lock:
            state = dict(self.states.get(getattr(self, "active_id", None), {}))
            state["active"] = state.get("status") in ("accepted", "planned", "blocked")
            state["connected"] = time.monotonic() - self.at < 3
            # Keep ownership through an observer restart; a lost heartbeat is
            # unavailable, not evidence of arrival or cancellation.
            return state

    def cancel_active(self, identity=None):
        if identity is not None and identity != getattr(self, "active_id", None):
            return self.goal()
        identity = identity or getattr(self, "active_id", None)
        if not identity or self.states.get(identity, {}).get("status") in (
            "arrived",
            "cancelled",
            "failed",
            "rejected",
            "expired",
        ):
            return self.goal()
        for _ in range(20):
            self.send({"op": "cancel", "id": identity})
            with self.lock:
                if self.states.get(identity, {}).get("status") in (
                    "arrived",
                    "cancelled",
                    "failed",
                    "rejected",
                    "expired",
                ):
                    return self.goal()
                self.lock.wait(0.1)
        raise ValueError(
            "Planning has not confirmed cancellation; check the connection"
        )

    def plan(self, target, cancel, resume, on_update=None):
        if not self.available():
            raise ValueError("Native planning is not ready")
        if self.goal().get("active"):
            self.cancel_active()
        identity = uuid.uuid4().hex
        with self.lock:
            if cancel.is_set():
                return {"status": "cancelled", "goal_id": identity}
            self.active_id = identity
        body = {
            "op": "submit",
            "id": identity,
            "stamp_ns": self.node.get_clock().now().nanoseconds,
            "observed_ns": target.get("observed_ns")
            or self.node.get_clock().now().nanoseconds,
            "frame": target["frame"],
            "target": {k: target[k] for k in ("x", "y", "z")},
            "owner": "native_llm",
            "navigation": bool(target.get("navigation")),
        }
        started, sent = time.monotonic(), 0.0
        keep_goal = False
        try:
            while time.monotonic() - started < 35:
                if cancel.is_set():
                    return {"status": "cancelled", "goal_id": identity}
                if not resume.is_set():
                    return {"status": "paused", "goal_id": identity}
                with self.lock:
                    state = self.states.get(identity)
                    if state and state["status"] in ("planned", "blocked"):
                        result = {
                            **state,
                            "planning": True,
                            "goal_id": identity,
                            "executed": False,
                            "goal_active": True,
                        }
                        keep_goal = True
                        if on_update:
                            on_update(dict(result))
                        return result
                    if state and state["status"] == "arrived":
                        keep_goal = True
                        return {
                            **state,
                            "planning": True,
                            "goal_id": identity,
                            "executed": False,
                            "goal_active": False,
                        }
                    if state and state["status"] in (
                        "rejected",
                        "expired",
                        "failed",
                        "cancelled",
                    ):
                        raise ValueError(
                            "Planning: " + state.get("reason", state["status"])
                        )
                now = time.monotonic()
                if not state and now - sent > 0.2:
                    # Keep packet stamps fresh during DDS discovery. Repeated IDs
                    # cannot extend an accepted target's TTL or resurrect a cancel.
                    body["stamp_ns"] = self.node.get_clock().now().nanoseconds
                    self.send(body)
                    sent = now
                with self.lock:
                    self.lock.wait(0.1)
            raise ValueError("Planning did not return a path in time; target cancelled")
        finally:
            if not keep_goal or cancel.is_set() or not resume.is_set():
                for _ in range(3):
                    self.send({"op": "cancel", "id": identity})
                    time.sleep(0.03)
