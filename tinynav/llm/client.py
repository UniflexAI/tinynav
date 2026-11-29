"""ROS client for the resident planner's isolated, plan-only target protocol."""

from __future__ import annotations
import json
import math
import threading
import time
import uuid


def target_for(action, original, current, grid):
    if action["action"] != "move":
        raise ValueError(
            "\u89c4\u5212\u8054\u52a8\u76ee\u524d\u63a5\u6536\u4f4d\u7f6e\u76ee\u6807\uff1b\u8bf7\u9009 move \u5019\u9009\u70b9\uff0c\u539f\u5730\u8f6c\u5411\u6682\u4e0d\u652f\u6301"
        )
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
            "\u4f4d\u59ff/\u5c40\u90e8\u7f51\u683c\u8fc7\u671f\u6216\u5750\u6807\u7cfb\u53d8\u5316\uff0c\u8bf7\u91cd\u65b0\u89c2\u5bdf"
        )
    if (
        math.hypot(pose["x"] - before["x"], pose["y"] - before["y"]) > 0.2
        or abs((pose["yaw_deg"] - before["yaw_deg"] + 180) % 360 - 180) > 15
    ):
        raise ValueError(
            "\u6a21\u578b\u601d\u8003\u671f\u95f4\u673a\u5668\u4eba\u4f4d\u59ff\u5df2\u6539\u53d8\uff0c\u8bf7\u91cd\u65b0\u51b3\u7b56"
        )
    point = next(
        (p for p in original["candidates"] if p["id"] == action.get("candidate_id")),
        None,
    )
    if point is None or point.get("frame") != pose["frame"]:
        raise ValueError("\u76ee\u6807\u5019\u9009\u70b9\u65e0\u6548")
    from tinynav.llm.robot import clear_corridor

    if (
        grid is None
        or grid.header.frame_id != pose["frame"]
        or not clear_corridor(pose["x"], pose["y"], point["x"], point["y"], grid)
    ):
        raise ValueError(
            "\u76ee\u6807\u901a\u9053\u5df2\u51fa\u73b0\u969c\u788d\u6216\u672a\u77e5\u533a\u57df\uff0c\u5df2\u53d6\u6d88\u4e0b\u53d1"
        )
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
            "planning \u672a\u786e\u8ba4\u64a4\u9500\u76ee\u6807\uff0c\u8bf7\u68c0\u67e5\u8fde\u63a5"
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
                            "planning\uff1a" + state.get("reason", state["status"])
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
            raise ValueError(
                "planning \u672a\u5728\u671f\u9650\u5185\u8fd4\u56de\u8f68\u8ff9\uff0c\u5df2\u64a4\u9500\u76ee\u6807"
            )
        finally:
            if not keep_goal or cancel.is_set() or not resume.is_set():
                for _ in range(3):
                    self.send({"op": "cancel", "id": identity})
                    time.sleep(0.03)
