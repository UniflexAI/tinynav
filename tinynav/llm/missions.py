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
        recovery_advice=lambda *args: None,
    ):
        self.robot, self.decide, self.finished = robot, decide, finished
        self.goal_timeout, self.max_calls, self.duration = (
            goal_timeout,
            max_calls,
            duration,
        )
        self.report = report
        self.recovery_advice = recovery_advice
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
            if task and task["status"] in (
                "running",
                "waiting_motion",
                "waiting_path",
                "waiting_localization",
            ):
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
            "localization_recoveries": 0,
            "recovery_model_calls": 0,
            "stage": (decision.get("mission") or {}).get(
                "stage", "search" if kind == "find" else "navigate"
            ),
            "_coordinate_epoch": (
                (observation.get("localization") or {}).get("health") or {}
            ).get("epoch", 0),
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
        task["_coordinate_epoch"] = task["_memory"].coordinate_epoch
        task["_anchor_valid"] = task["_memory"].anchor_valid
        task["_memory"].begin(decision, observation)
        with self.lock:
            if cancel.is_set():
                return {"active": False}
            self.current = task
        if not observation.get(
            "operator_available", observation.get("execution_available")
        ) and not (decision.get("mission") or {}).get("complete"):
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
            if hasattr(self.robot, "localization_status") and self.localization_unready(
                {"localization": self.robot.localization_status()}
            ):
                return True
            task["_cancel"].wait(min(0.2, max(0.0, until - time.monotonic())))
        return self.check(task)

    @staticmethod
    def localization_unready(obs):
        state = obs.get("localization")
        return bool(
            state
            and (
                not (state.get("health") or {}).get("stable")
                or state.get("active")
                or state.get("motion_held")
                or state.get("phase") == "waiting_localization"
            )
        )

    def recover_localization(self, task, identity, observation):
        if identity:
            self.robot.cancel_goal(identity)
        if task["localization_recoveries"] >= 3:
            self.update(
                task,
                status="waiting_localization",
                phase="stopped",
                goal_id=None,
                message="Repeated localization faults; original task retained for assistance",
            )
            return "paused"
        self.update(
            task,
            localization_recoveries=task["localization_recoveries"] + 1,
            phase="recovering",
            goal_id=None,
            message="Localization unverified; original task held",
        )
        state = self.robot.request_recovery(observation, task["_cancel"])
        deadline = time.monotonic() + 60
        advised = False
        previous = None
        while self.check(task) and time.monotonic() < deadline:
            obs = self.robot.snapshot(True)
            state = obs.get("localization") or state
            phase = state.get("phase")
            if phase != previous:
                previous = phase
                self.update(
                    task,
                    phase="relocalizing" if phase == "relocalizing" else "recovering",
                    recovery_state=state,
                    message=state.get(
                        "reason", "Waiting for localization verification"
                    ),
                )
                self.finished(task, "Recovery: " + str(state.get("reason") or phase))
            if phase == "cancelled":
                self.update(
                    task,
                    status="cancelled",
                    phase="stopped",
                    message="Operator cancelled recovery",
                )
                return "paused"
            if phase == "waiting_localization":
                self.update(
                    task,
                    status="waiting_localization",
                    phase="stopped",
                    recovery_state=state,
                    message=state.get("reason", "Localization assistance required"),
                )
                return "paused"
            if phase == "ready" and (state.get("health") or {}).get("stable"):
                epoch = state["health"]["epoch"]
                if epoch != task["_coordinate_epoch"] or not task.get(
                    "_anchor_valid", True
                ):
                    correction = (
                        state.get("coordinate_correction")
                        if task.get("_anchor_valid", True)
                        else None
                    )
                    if (
                        state.get("correction_from_epoch", task["_coordinate_epoch"])
                        != task["_coordinate_epoch"]
                    ):
                        correction = None
                    if not correction and task["_memory"].side:
                        self.update(
                            task,
                            status="waiting_localization",
                            phase="stopped",
                            message="Original direction requires a verified map anchor after the coordinate reset",
                        )
                        return "paused"
                    task["_memory"].recover_coordinates(obs, correction)
                    task["_coordinate_epoch"] = epoch
                    task["_anchor_valid"] = True
                    task["_memory"].coordinate_epoch = epoch
                    task["_memory"].anchor_valid = True
                self.update(
                    task,
                    phase="observing",
                    recovery_state=state,
                    message="Localization verified; reassessing the original objective and stage",
                )
                return "localization_recovered"
            if not advised and phase == "observing" and obs.get("image_base64"):
                advised = True
                advice = self.recovery_advice(task, obs)
                if advice and self.check(task):
                    current = self.robot.snapshot(False).get("localization") or {}
                    if current.get("generation") == state.get(
                        "generation"
                    ) and current.get("active"):
                        try:
                            self.robot.request_recovery(
                                obs,
                                task["_cancel"],
                                advice["look"],
                                state.get("generation"),
                            )
                        except ValueError:
                            continue
                        self.finished(
                            task,
                            "Recovery observation: "
                            + advice["look"]
                            + "; "
                            + advice.get("reason", ""),
                        )
            task["_cancel"].wait(0.1)
        if not task["_cancel"].is_set():
            self.update(
                task,
                status="waiting_localization",
                phase="stopped",
                message="Localization recovery timed out; original task retained",
            )
        return "paused"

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
            current = self.robot.snapshot(False)
            if self.localization_unready(current):
                return self.recover_localization(task, identity, current)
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
            current = self.robot.snapshot(False)
            if self.localization_unready(current):
                return self.recover_localization(task, identity, current)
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
                recovered = False
                if self.localization_unready(obs):
                    outcome = self.recover_localization(task, identity, obs)
                    identity = None
                    if outcome == "paused":
                        return
                    obs = self.robot.snapshot(True)
                    recovered = True
                    confirmations = 0
                if not recovered and (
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
                if recovered:
                    complete = False
                elif complete:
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
                        if outcome in ("cancelled", "paused"):
                            return
                        if outcome == "localization_recovered":
                            obs = self.robot.snapshot(True)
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
                if (
                    task["calls"] + task.get("recovery_model_calls", 0)
                    >= self.max_calls
                ):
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
                if self.localization_unready(obs):
                    outcome = self.recover_localization(task, None, obs)
                    if outcome == "paused":
                        return
                    obs = self.robot.snapshot(True)
                    stamp = obs.get("image_stamp_ns")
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
                self.update(
                    task,
                    last_reply=decision.get("reply", ""),
                    stage=(decision.get("mission") or {}).get("stage", task["stage"]),
                )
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
                    current = self.robot.snapshot(False)
                    if self.localization_unready(current):
                        obs = current
                        continue
                    task["_memory"].begin(decision, obs)
                    try:
                        goal = self.robot.plan(decision, obs, task["_cancel"], resume)
                    except ValueError:
                        current = self.robot.snapshot(False)
                        if self.localization_unready(current):
                            obs = current
                            continue
                        raise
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
