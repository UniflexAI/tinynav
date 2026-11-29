"""Bounded, event-driven visual tasks; never run inference on a ROS callback."""

import copy
import threading
import time
import uuid
from .memory import ExplorationMemory


class Missions:
    def __init__(
        self,
        robot,
        decide,
        finished,
        *,
        goal_timeout=25.0,
        max_calls=20,
        duration=600.0,
        report=lambda *args: None,
        sensor_timeout=10.0,
        max_sensor_recoveries=3,
    ):
        self.robot, self.decide, self.finished = robot, decide, finished
        self.goal_timeout, self.max_calls, self.duration = (
            goal_timeout,
            max_calls,
            duration,
        )
        self.report = report
        self.sensor_timeout = sensor_timeout
        self.max_sensor_recoveries = max_sensor_recoveries
        self.lock = threading.RLock()
        self.current = None
        self.thread = None

    def public(self):
        with self.lock:
            if not self.current:
                return {"active": False}
            state = copy.deepcopy(
                {k: v for k, v in self.current.items() if not k.startswith("_")}
            )
            state["active"] = state["status"] == "running"
            return state

    def cancel(self, reason="Task cancelled"):
        with self.lock:
            task = self.current
            if task and task["status"] in ("running", "waiting_motion", "waiting_path"):
                task["_cancel"].set()
                task.update(
                    status="cancelled",
                    phase="stopped",
                    message=reason,
                    updated_at=time.time(),
                )
            return self.public()

    def start(
        self,
        objective,
        kind,
        profile,
        session,
        decision,
        observation,
        goal,
        cancel,
        recheck_timeout_s=None,
        memory=None,
    ):
        self.cancel("Replaced by a new task")
        task = {
            "id": uuid.uuid4().hex,
            "objective": objective,
            "kind": kind,
            "session_id": session,
            "status": "running",
            "phase": "observing",
            "message": "Task started",
            "last_reply": decision.get("reply", ""),
            "calls": 1,
            "steps": int(bool(goal)),
            "goal_id": (goal or {}).get("goal_id"),
            "sensor_recoveries": 0,
            "recovery_reason": None,
            "started_at": time.time(),
            "updated_at": time.time(),
            "max_calls": self.max_calls,
            "duration_s": self.duration,
            "recheck_timeout_s": self.goal_timeout
            if recheck_timeout_s is None
            else recheck_timeout_s,
            "_memory": memory or ExplorationMemory(objective, observation),
            "_cancel": cancel,
            "_profile": profile,
            "_started": time.monotonic(),
        }
        task["_memory"].begin(decision, observation)
        with self.lock:
            if cancel.is_set():
                return {"active": False}
            self.current = task
        if not observation.get("execution_available") and not (
            decision.get("mission") or {}
        ).get("complete"):
            task.update(
                status="waiting_motion",
                phase="stopped",
                message="Motion is paused or unavailable. Resume motion, then send the task again.",
            )
            return self.public()
        self.thread = threading.Thread(
            target=self.run,
            args=(task, decision, observation, goal),
            name="native-visual-task",
            daemon=True,
        )
        self.thread.start()
        return self.public()

    def update(self, task, **values):
        with self.lock:
            if self.current is task and not task["_cancel"].is_set():
                task.update(**values, updated_at=time.time())

    def check(self, task):
        if task["_cancel"].is_set():
            return False
        if time.monotonic() - task["_started"] >= self.duration:
            raise ValueError("Task time limit reached; send a new request to continue")
        return True

    def wait(self, task, seconds):
        until = time.monotonic() + seconds
        while self.check(task) and time.monotonic() < until:
            task["_cancel"].wait(min(0.2, max(0.0, until - time.monotonic())))
        return self.check(task)

    def recover_sensors(self, task, identity, reason):
        # The planner has already disarmed this failed target. Never resubmit it.
        self.robot.cancel_goal(identity)
        attempts = task["sensor_recoveries"] + 1
        if attempts > self.max_sensor_recoveries:
            raise ValueError("Repeated sensor interruptions; task stopped: " + reason)
        self.update(
            task,
            sensor_recoveries=attempts,
            recovery_reason=reason,
            phase="recovering",
            message="Depth/odometry interrupted; holding while sensors recover",
        )
        deadline = time.monotonic() + self.sensor_timeout
        first = self.robot.snapshot(False)
        baseline = (first.get("image_stamp_ns"), first.get("odom_stamp_ns"))
        previous = None
        fresh_frames = 0
        while self.check(task):
            goal = self.robot.goal()
            if goal.get("id", goal.get("goal_id")) != identity:
                raise ValueError(
                    "Planner goal ownership changed during recovery; task stopped"
                )
            if goal.get("status") != "failed" or goal.get("reason") != reason:
                raise ValueError("Planner state changed during recovery; task stopped")
            obs = self.robot.snapshot(True)
            if not obs.get("execution_available"):
                raise ValueError(
                    "Motion was paused or disabled during sensor recovery; task stopped"
                )
            stamps = (obs.get("image_stamp_ns"), obs.get("odom_stamp_ns"))
            fresh = (
                obs.get("planner_available")
                and obs.get("pose")
                and obs.get("image_base64")
                and all(
                    isinstance(obs.get(key), (float, int)) and 0 <= obs[key] < 1.0
                    for key in ("frame_age_s", "pose_age_s", "grid_age_s")
                )
                and all(
                    stamp is not None and stamp != old
                    for stamp, old in zip(stamps, baseline)
                )
            )
            if fresh:
                task["_memory"].sample(obs)
                if previous is None or all(a != b for a, b in zip(stamps, previous)):
                    fresh_frames += 1
                    previous = stamps
                if fresh_frames >= 2:
                    self.update(
                        task,
                        phase="observing",
                        message="Sensors recovered; rechecking the original task",
                    )
                    return "sensor_recovered"
            else:
                fresh_frames = 0
                previous = None
            if time.monotonic() >= deadline:
                raise ValueError(
                    "Sensors did not recover within the recovery timeout; task stopped: "
                    + reason
                )
            task["_cancel"].wait(0.2)
        return "cancelled"

    def wait_goal(self, task, identity):
        started = time.monotonic()
        while self.check(task):
            goal = self.robot.goal()
            if goal.get("id", goal.get("goal_id")) != identity:
                raise ValueError("Planner goal ownership changed; task stopped")
            if (
                goal.get("status") == "failed"
                and goal.get("reason") == "depth/odometry stopped"
            ):
                return self.recover_sensors(task, identity, goal["reason"])
            if not self.robot.visual_ready():
                raise ValueError("Camera became stale while moving; task stopped")
            memory = task.get("_memory")
            if memory:
                memory.sample(self.robot.snapshot(False))
                if memory.guard and memory.rotation >= 300:
                    self.robot.cancel_goal(identity)
                    return "exploration_guard"
            goal = self.robot.goal()
            if goal.get("id", goal.get("goal_id")) != identity:
                raise ValueError("Planner goal ownership changed; task stopped")
            state = goal.get("status")
            if state == "failed" and goal.get("reason") == "depth/odometry stopped":
                return self.recover_sensors(task, identity, goal["reason"])
            if state == "arrived":
                return "arrived"
            if state not in ("accepted", "planned", "blocked"):
                raise ValueError(
                    "Planner ended this target: "
                    + str(state)
                    + ": "
                    + str(goal.get("reason") or "No details supplied")
                )
            self.update(
                task,
                phase="blocked" if state == "blocked" else "moving",
                message="Waiting for local target arrival"
                if state != "blocked"
                else "Local path blocked",
            )
            if time.monotonic() - started >= task["recheck_timeout_s"]:
                self.robot.cancel_goal(identity)
                return "timeout"
            task["_cancel"].wait(0.2)
        return "cancelled"

    def run(self, task, decision, obs, goal):
        confirmations, stalled, identity = 0, 0, task["goal_id"]
        outcome = "initial"
        previous_image = obs.get("image_stamp_ns")
        try:
            while self.check(task):
                mission = decision.get("mission") or {}
                complete = mission.get("complete") is True
                evidence = str(mission.get("evidence", "")).strip()
                if (
                    decision["action"] == "wait"
                    and not complete
                    and obs.get("candidates") == []
                ):
                    self.robot.hold(task["_cancel"])
                    message = "No verified movement or retreat path is available. Task paused; reposition, then send the task again."
                    self.update(
                        task, status="waiting_path", phase="blocked", message=message
                    )
                    self.finished(task, "Task paused: " + message)
                    return
                if complete:
                    if not evidence:
                        raise ValueError(
                            "Task completion needs evidence from the current image"
                        )
                    if identity:
                        self.robot.cancel_goal(identity)
                        identity = None
                    self.robot.hold(task["_cancel"])
                    confirmations += 1
                    self.update(
                        task,
                        phase="confirming",
                        message="Confirming visual completion",
                        last_reply=decision.get("reply", evidence),
                    )
                    if confirmations >= 2:
                        self.update(
                            task,
                            status="completed",
                            phase="done",
                            message=evidence,
                            last_reply=decision.get("reply", evidence),
                            goal_id=None,
                        )
                        self.finished(
                            task,
                            "Task complete: " + str(decision.get("reply") or evidence),
                        )
                        return
                    outcome = "confirm_completion"
                else:
                    confirmations = 0
                    if identity:
                        outcome = self.wait_goal(task, identity)
                        identity = None
                        self.update(task, goal_id=None)
                        if outcome == "cancelled":
                            return
                        stalled = (
                            stalled + 1 if outcome in ("blocked", "timeout") else 0
                        )
                    else:
                        self.robot.hold(task["_cancel"])
                        outcome = "no_local_target"
                        stalled += 1
                    if stalled >= 3:
                        raise ValueError(
                            "No progress after three attempts; task stopped"
                        )
                if not obs.get("execution_available") and not complete:
                    self.update(
                        task,
                        status="waiting_motion",
                        phase="stopped",
                        message="Motion is paused or unavailable. Resume motion, then send the task again.",
                    )
                    return
                if task["calls"] >= self.max_calls:
                    raise ValueError(
                        "Task decision limit reached; send a new request to continue"
                    )
                if outcome == "no_local_target":
                    self.update(
                        task,
                        phase="waiting",
                        message="Holding position until the recheck timeout",
                    )
                    if not self.wait(task, task["recheck_timeout_s"]):
                        return
                    outcome = "timeout"
                self.update(
                    task, phase="observing", message="Reading a fresh camera image"
                )
                deadline = time.monotonic() + 1.5
                while self.check(task):
                    obs = self.robot.snapshot(True)
                    if not obs.get("image_base64"):
                        raise ValueError("Camera image unavailable; task stopped")
                    stamp = obs.get("image_stamp_ns")
                    if stamp is None or stamp != previous_image:
                        break
                    if time.monotonic() >= deadline:
                        raise ValueError("Camera frame did not advance; task stopped")
                    if not self.wait(task, 0.05):
                        return
                else:
                    return
                previous_image = stamp
                task["_memory"].finish(obs, outcome)
                task["calls"] += 1
                self.update(
                    task,
                    phase="thinking",
                    message="Deciding the next step from the fresh image",
                )
                decision = self.decide(task, obs, outcome)
                if not self.check(task):
                    return
                self.report(task, decision, outcome)
                self.update(task, last_reply=decision.get("reply", ""))
                if decision["action"] == "stop":
                    self.robot.hold(task["_cancel"])
                    self.update(
                        task,
                        status="cancelled",
                        phase="stopped",
                        message="Model requested a stop",
                    )
                    return
                if (
                    not (decision.get("mission") or {}).get("complete")
                    and decision["action"] == "move"
                ):
                    resume = threading.Event()
                    resume.set()
                    task["_memory"].begin(decision, obs)
                    goal = self.robot.plan(decision, obs, task["_cancel"], resume)
                    identity = goal.get("goal_id")
                    self.update(
                        task, steps=task["steps"] + 1, goal_id=identity, phase="moving"
                    )
        except Exception as exc:
            message = (
                str(exc)
                if isinstance(exc, ValueError)
                else "Visual task failed; check the backend"
            )
            self.update(task, status="failed", phase="stopped", message=message[:1000])
            if not task["_cancel"].is_set():
                self.finished(task, "Task failed: " + message[:1000])
        finally:
            if identity:
                try:
                    self.robot.cancel_goal(identity)
                except ValueError:
                    self.update(
                        task,
                        status="failed",
                        message="Planner has not confirmed task cancellation",
                    )

    def close(self):
        self.cancel("Backend stopped")
