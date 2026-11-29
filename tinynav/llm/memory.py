"""Task-local measured exploration memory. Images live in bounded RAM only."""

import copy
import math


def distance(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def turn(a, b):
    return (b - a + 180) % 360 - 180


class ExplorationMemory:
    def __init__(self, objective, obs):
        self.anchor = copy.deepcopy(obs.get("pose"))
        text = objective.lower()
        self.side = (
            1
            if "left" in text or "\u5de6" in text
            else -1
            if "right" in text or "\u53f3" in text
            else 0
        )
        self.history, self.frames, self.visits = [], [], []
        self.rotation_origin = copy.deepcopy(self.anchor)
        self.last_pose = None
        self.travel = self.rotation = 0.0
        self.guard = ""
        self.recoveries = 0
        self.pending = None
        self.sample(obs)

    def sample(self, obs):
        pose = obs.get("pose")
        if not pose or not self.anchor:
            return
        if pose.get("frame") != self.anchor.get("frame"):
            raise ValueError("Odometry frame changed; start a new visual task")
        if self.last_pose:
            delta = distance(self.last_pose, pose)
            if delta > 2.0:
                raise ValueError("Odometry jumped; start a new visual task")
            self.travel += delta
            self.rotation += abs(turn(self.last_pose["yaw_deg"], pose["yaw_deg"]))
        if self.rotation_origin and distance(self.rotation_origin, pose) >= 0.75:
            self.rotation = 0
            self.rotation_origin = copy.deepcopy(pose)
        self.last_pose = copy.deepcopy(pose)
        if not self.visits or distance(self.visits[-1], pose) >= 0.18:
            self.visits.append(copy.deepcopy(pose))
            self.visits = self.visits[-160:]
        if (
            self.rotation >= 300
            and self.pending
            and distance(self.pending["start"], pose) < 0.6
        ):
            self.guard = "Repeated rotation without translation. Explore an unvisited corridor instead of turning again."

    def finish(self, obs, outcome):
        self.sample(obs)
        if not self.pending:
            return
        entry = self.pending
        entry.update(end=copy.deepcopy(obs.get("pose")), outcome=outcome)
        if entry["start"] and entry["end"]:
            entry["distance_m"] = round(distance(entry["start"], entry["end"]), 3)
            entry["yaw_change_deg"] = round(
                turn(entry["start"]["yaw_deg"], entry["end"]["yaw_deg"]), 1
            )
        if (
            self.guard
            and entry.get("distance_m", 0) >= 0.4
            and entry.get("candidate_id") in ("forward", "front_left", "front_right")
        ):
            self.guard = ""
            self.recoveries = 0
            self.rotation = 0
        self.history.append(entry)
        self.history = self.history[-12:]
        self.pending = None
        if len(self.history) >= 2 and all(
            e.get("candidate_id") in ("left", "right") for e in self.history[-2:]
        ):
            self.guard = "Two consecutive lateral actions. Advance into a new corridor instead of repeating body-relative turns."
        recent = self.history[-4:]
        if len(recent) == 4 and recent[0]["start"] and obs.get("pose"):
            path = sum(e.get("distance_m", 0) for e in recent)
            if path > 1.0 and distance(recent[0]["start"], obs["pose"]) < 0.55:
                self.guard = "Recent actions returned to the same area. Choose new space; do not repeat the circuit."

    def begin(self, action, obs):
        self.pending = {
            "candidate_id": action.get("candidate_id"),
            "start": copy.deepcopy(obs.get("pose")),
            "scene": str(action.get("observation", ""))[:500],
            "reason": str(action.get("reason", ""))[:500],
        }
        if self.guard:
            self.recoveries += 1
            self.rotation = 0
            if self.recoveries > 3:
                raise ValueError(
                    "Repeated exploration loops; task stopped without claiming success"
                )

    def prepare(self, obs):
        self.sample(obs)
        annotations = []
        for candidate in obs.get("candidates", []):
            if "x" not in candidate or "y" not in candidate or not self.anchor:
                continue
            visited = any(distance(candidate, p) < 0.28 for p in self.visits[:-2])
            dx, dy = (
                candidate["x"] - self.anchor["x"],
                candidate["y"] - self.anchor["y"],
            )
            yaw = math.radians(self.anchor["yaw_deg"])
            lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
            annotations.append(
                {
                    "id": candidate["id"],
                    "visited": visited,
                    "task_left_m": round(lateral, 2),
                }
            )
        self.allowed = {
            c["id"]
            for c in annotations
            if not c["visited"] and c["id"] in ("forward", "front_left", "front_right")
        }
        if self.guard and not self.allowed:
            self.allowed = set()
        metadata = [
            {k: v for k, v in f.items() if k != "image_base64"}
            for f in self.frames
            if f["stamp"] != obs.get("image_stamp_ns")
        ][-2:]
        images = [f for f in self.frames if f["stamp"] != obs.get("image_stamp_ns")][
            -2:
        ]
        current = {
            "stamp": obs.get("image_stamp_ns"),
            "pose": copy.deepcopy(obs.get("pose")),
            "image_base64": obs.get("image_base64"),
        }
        if current["image_base64"] and (
            not self.frames
            or (
                current["pose"]
                and self.frames[-1]["pose"]
                and (
                    distance(current["pose"], self.frames[-1]["pose"]) >= 0.65
                    or abs(
                        turn(
                            self.frames[-1]["pose"]["yaw_deg"],
                            current["pose"]["yaw_deg"],
                        )
                    )
                    >= 40
                )
            )
        ):
            self.frames.append(current)
            if len(self.frames) > 3:
                self.frames.pop(1)
        return {
            "task_start": self.anchor,
            "direction_reference": "Left/right in the objective refer to task-start heading, not repeated body-relative turns.",
            "requested_side": self.side,
            "actions": copy.deepcopy(self.history),
            "candidates": annotations,
            "guard": self.guard,
            "recovery_candidates": sorted(self.allowed) if self.guard else [],
            "historical_frames": metadata,
        }, images

    def validate(self, action):
        if (
            self.guard
            and action["action"] == "move"
            and action.get("candidate_id") not in self.allowed
        ):
            raise ValueError(
                "Exploration guard rejected a repeated turn or visited target; task stopped"
            )
        if self.guard and action["action"] == "move":
            action["reason"] = (
                "Exploration guard: " + self.guard + " " + str(action.get("reason", ""))
            )
        return action
