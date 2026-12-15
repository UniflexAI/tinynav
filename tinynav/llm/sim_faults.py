"""Opt-in simulation-only pose corruption; never enabled by an HTTP request."""

import json
import math
import os
import time


class PoseFaults:
    def __init__(self, path=None):
        self.path = path
        self.key = None
        self.anchor = None
        self.control = {}
        self.at = 0.0

    @classmethod
    def from_environment(cls):
        if os.environ.get("TINYNAV_RECOVERY_SIMULATION") != "1":
            return cls()
        return cls(os.environ.get("TINYNAV_RECOVERY_FAULT_FILE"))

    def apply(self, transform, now=None):
        if not self.path:
            return transform
        import numpy as np

        now = time.time() if now is None else now
        if now - self.at > 0.04:
            self.at = now
            try:
                with open(self.path) as f:
                    self.control = json.load(f)
            except (OSError, ValueError):
                self.control = {}
        mode = self.control.get("mode", "none")
        key = (self.control.get("id"), mode)
        if key != self.key:
            self.key = key
            self.anchor = transform.copy()
        elapsed = max(0.0, now - float(self.control.get("started_at", now)))
        duration = max(0.1, min(12.0, float(self.control.get("duration_s", 4.0))))
        if mode == "loss":
            return None if elapsed < duration else transform
        if mode not in ("drift", "reset"):
            return transform
        delta = np.eye(4)
        if mode == "drift":
            elapsed = min(elapsed, duration)
            yaw = math.radians(25 * elapsed)
            c, s = math.cos(yaw), math.sin(yaw)
            delta[:2, :2] = [[c, -s], [s, c]]
            delta[:2, 3] = (
                self.anchor[:2, 3]
                - delta[:2, :2] @ self.anchor[:2, 3]
                + [0.15 * elapsed, 0.0]
            )
        else:
            yaw = -math.atan2(self.anchor[1, 2], self.anchor[0, 2])
            c, s = math.cos(yaw), math.sin(yaw)
            delta[:2, :2] = [[c, -s], [s, c]]
            delta[:2, 3] = -delta[:2, :2] @ self.anchor[:2, 3]
        return delta @ transform
