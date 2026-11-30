"""Bounded, plan-only local targets. No nav lease and no controller commands."""

from __future__ import annotations
import copy
import math
import time


class LocalTarget:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.goal = None
        self.closed = []
        self.deadline = None
        self.arrival_since = None
        self.status = {
            "id": None,
            "status": "idle",
            "plan_only": True,
            "robot_execution": False,
        }

    @property
    def active(self):
        return self.goal is not None

    def finish(self, state, reason=""):
        if self.goal is not None:
            self.status.update(status=state, reason=reason)
            self.closed.append(self.status["id"])
            self.closed = self.closed[-128:]
            self.goal = None
        return self.snapshot()

    def tick(self):
        if self.active and self.deadline is not None and self.clock() >= self.deadline:
            self.finish("expired", "local target expired")
        return self.snapshot()

    def snapshot(self):
        return copy.deepcopy(self.status)

    def command(self, data, *, now_ns, pose, frame, ready, busy, boundary_ns=0):
        identity = data.get("id")
        if not isinstance(identity, str) or not 1 <= len(identity) <= 100:
            raise ValueError("target id is required")
        if data.get("op") == "cancel":
            if identity == self.status["id"]:
                return self.finish("cancelled", "owner cancelled")
            raise ValueError("not the current local target")
        if data.get("op") != "submit":
            raise ValueError("unknown local target operation")
        if identity == self.status["id"]:
            return self.tick()  # retry never extends the deadline or resurrects a goal
        if identity in self.closed:
            raise ValueError("target id is already closed")
        if busy:
            raise ValueError("navigation or passage owns planning")
        self.tick()
        if self.active:
            raise ValueError("another local target is active")
        if (
            not ready
            or pose is None
            or len(pose) < 3
            or any(not math.isfinite(v) for v in pose[:3])
        ):
            raise ValueError("fresh depth and odometry are required")
        stamp = data.get("stamp_ns")
        if (
            isinstance(stamp, bool)
            or not isinstance(stamp, int)
            or not 0 <= now_ns - stamp <= 10**9
        ):
            raise ValueError("stale or future target")
        observed = data.get("observed_ns", stamp)
        if (
            isinstance(observed, bool)
            or not isinstance(observed, int)
            or observed < boundary_ns
            or not 0 <= now_ns - observed <= 30 * 10**9
        ):
            raise ValueError("observation predates a planning boundary or is too old")
        if not frame or data.get("frame") != frame:
            raise ValueError("target frame does not match current odometry")
        target = data.get("target")
        if not isinstance(target, dict):
            raise ValueError("target xyz is required")
        xyz = [target.get(k) for k in ("x", "y", "z")]
        if any(
            isinstance(v, bool)
            or not isinstance(v, (float, int))
            or not math.isfinite(v)
            for v in xyz
        ):
            raise ValueError("target xyz must be finite numbers")
        if math.dist(xyz[:2], pose[:2]) > 1.5 or abs(xyz[2] - pose[2]) > 0.5:
            raise ValueError("target is outside the local planning range")
        ttl = data.get("ttl_s")
        if ttl is not None and (
            isinstance(ttl, bool)
            or not isinstance(ttl, (int, float))
            or not math.isfinite(ttl)
            or not 2 <= ttl <= 30
        ):
            raise ValueError("target TTL must be 2\u201330 seconds")
        self.deadline = None if ttl is None else self.clock() + ttl
        self.arrival_since = None
        self.goal = {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}
        self.status = {
            "id": identity,
            "status": "accepted",
            "target": dict(self.goal),
            "frame": frame,
            "owner": str(data.get("owner", ""))[:100],
            "plan_only": True,
            "robot_execution": False,
            "trajectory": [],
            "trajectory_points": 0,
        }
        return self.snapshot()

    def observe_pose(self, pose, frame):
        """Arrival comes from measured VIO pose, never from a returned path."""
        if not self.active or frame != self.status["frame"]:
            return self.snapshot()
        if len(pose) < 3 or any(not math.isfinite(v) for v in pose[:3]):
            self.arrival_since = None
            return self.snapshot()
        close = (
            math.dist(pose[:2], [self.goal["x"], self.goal["y"]]) <= 0.15
            and abs(pose[2] - self.goal["z"]) <= 0.2
        )
        if not close:
            self.arrival_since = None
        elif self.arrival_since is None:
            self.arrival_since = self.clock()
        elif self.clock() - self.arrival_since >= 0.3:
            self.finish("arrived", "measured pose reached target")
        return self.snapshot()

    def trajectory(self, points, frame, gate=None):
        self.tick()
        if not self.active or frame != self.status["frame"] or not points:
            return self.snapshot()
        if any(len(p) < 3 or any(not math.isfinite(v) for v in p[:3]) for p in points):
            return self.finish("failed", "planner returned a non-finite path")
        moving = any(math.dist(points[0][:2], p[:2]) > 0.02 for p in points[1:])
        omega = (gate or {}).get("sel_omega", 0)
        rotating = (
            isinstance(omega, (int, float))
            and math.isfinite(omega)
            and abs(omega) > 0.01
        )
        self.status.update(
            status="planned" if moving or rotating else "blocked",
            trajectory=points[:: max(1, math.ceil(len(points) / 24))],
            trajectory_points=len(points),
            gate=gate or {},
        )
        return self.snapshot()
