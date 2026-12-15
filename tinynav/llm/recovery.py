"""Localization evidence, bounded observation, and task recovery primitives."""

from collections import deque
import copy
import math
import threading
import uuid


def angle(value):
    return (value + 180.0) % 360.0 - 180.0


def compose(a, b):
    yaw = math.radians(a[2])
    return (
        a[0] + math.cos(yaw) * b[0] - math.sin(yaw) * b[1],
        a[1] + math.sin(yaw) * b[0] + math.cos(yaw) * b[1],
        angle(a[2] + b[2]),
    )


def inverse(a):
    yaw = math.radians(a[2])
    return (
        -math.cos(yaw) * a[0] - math.sin(yaw) * a[1],
        math.sin(yaw) * a[0] - math.cos(yaw) * a[1],
        -a[2],
    )


class LocalizationHealth:
    """Header-stamp continuity plus optional independent IMU/estimator evidence."""

    def __init__(self, stable_s=1.0, max_speed=2.0):
        self.lock = threading.RLock()
        self.stable_s, self.max_speed = stable_s, max_speed
        self.samples = deque(maxlen=120)
        self.gyro_total = 0.0
        self.gyro_at = None
        self.level = False
        self.epoch = self.fault_seq = 0
        self.reason = "initializing"
        self.kind = "initializing"
        self.healthy_since = None
        self.good_samples = 0
        self.quality = {}
        self.quality_at = None
        self.last_fault = None
        self.last_tick = 0.0

    def _fault(self, kind, reason, invalidate=False):
        if self.kind != kind or self.reason != reason:
            self.fault_seq += 1
            if invalidate:
                self.epoch += 1
            self.last_fault = {
                "kind": kind,
                "reason": reason,
                "epoch": self.epoch,
                "sequence": self.fault_seq,
            }
        self.kind, self.reason = kind, reason
        self.healthy_since, self.good_samples = None, 0

    def imu(self, rate, now, level=True):
        if not math.isfinite(rate):
            return
        with self.lock:
            if self.gyro_at is not None:
                self.gyro_total += math.degrees(rate) * min(
                    0.15, max(0.0, now - self.gyro_at)
                )
            self.gyro_at, self.level = now, bool(level)

    def estimator(self, quality, now):
        with self.lock:
            self.quality, self.quality_at = dict(quality), now

    def pose(self, pose, stamp_ns, now, std_m=None):
        with self.lock:
            values = [pose.get(k) for k in ("x", "y", "yaw_deg")]
            if not all(
                isinstance(v, (float, int)) and math.isfinite(v) for v in values
            ):
                self._fault("lost", "non-finite pose", True)
                return
            sample = dict(pose, stamp_ns=stamp_ns, at=now, gyro=self.gyro_total)
            previous = self.samples[-1] if self.samples else None
            bad = None
            if previous:
                dt = (stamp_ns - previous["stamp_ns"]) / 1e9
                distance = math.hypot(
                    pose["x"] - previous["x"], pose["y"] - previous["y"]
                )
                if pose.get("frame") != previous.get("frame") or dt < 0:
                    bad = ("reset", "odometry coordinate epoch changed", True)
                elif dt == 0:
                    return
                elif dt < 2 and distance > 0.35 + self.max_speed * dt:
                    bad = ("reset", "pose jumped beyond physical motion bounds", True)
                elif dt > 0.5:
                    bad = ("lost", "odometry header gap", False)
                if bad and bad[2]:
                    self.samples.clear()
            self.samples.append(sample)
            if bad:
                self._fault(*bad)
                return
            if isinstance(std_m, (int, float)) and math.isfinite(std_m) and std_m > 0.5:
                self._fault("drift", "reported pose uncertainty exceeded bound", True)
                return
            if self.quality_at is not None and now - self.quality_at < 0.5:
                q = self.quality
                if q.get("tracking_valid") is False or (
                    isinstance(q.get("feature_count"), (int, float))
                    and q["feature_count"] < 12
                ):
                    self._fault(
                        "degraded", "estimator reports insufficient tracking evidence"
                    )
                    return
            motion_base = next(
                (s for s in reversed(self.samples) if 0.45 <= now - s["at"] <= 0.8),
                None,
            )
            if (
                motion_base
                and math.hypot(
                    pose["x"] - motion_base["x"], pose["y"] - motion_base["y"]
                )
                / (now - motion_base["at"])
                > self.max_speed
            ):
                self._fault("drift", "pose speed exceeded physical motion bounds", True)
                return
            if self.gyro_at is not None and now - self.gyro_at < 0.25:
                base = next(
                    (s for s in reversed(self.samples) if 0.7 <= now - s["at"] <= 1.2),
                    None,
                )
                if (
                    base
                    and abs(
                        angle(
                            pose["yaw_deg"]
                            - base["yaw_deg"]
                            - (self.gyro_total - base["gyro"])
                        )
                    )
                    > 12
                ):
                    self._fault(
                        "drift", "visual heading disagrees with independent gyro", True
                    )
                    return
            if self.healthy_since is None:
                self.healthy_since = now
            self.good_samples += 1
            self.kind, self.reason = "healthy", "pose continuity checks passed"

    def tick(self, now):
        with self.lock:
            self.last_tick = now
            if self.samples and now - self.samples[-1]["at"] > 0.65:
                self._fault("lost", "odometry stream stopped")

    def fields(self, now):
        with self.lock:
            stable = (
                self.kind == "healthy"
                and self.healthy_since is not None
                and now - self.healthy_since >= self.stable_s
                and self.good_samples >= 5
                and bool(self.samples)
                and now - self.samples[-1]["at"] < 0.5
            )
            return {
                "state": self.kind,
                "reason": self.reason,
                "stable": stable,
                "epoch": self.epoch,
                "fault_sequence": self.fault_seq,
                "last_fault": copy.deepcopy(self.last_fault),
                "independent_imu": self.gyro_at is not None
                and now - self.gyro_at < 0.25,
                "estimator_quality": "available"
                if self.quality_at is not None and now - self.quality_at < 0.5
                else "unknown",
            }


class MapAlignment:
    """Two distinct, temporally paired fixes must agree on map-to-odom."""

    def __init__(self):
        self.anchor = None
        self.old_anchor = None
        self.anchor_epoch = self.old_anchor_epoch = None
        self.votes = []
        self.boundary_ns = 0
        self.verified = False

    def begin(self, boundary_ns):
        self.old_anchor = self.anchor
        self.old_anchor_epoch = self.anchor_epoch
        self.votes = []
        self.boundary_ns = boundary_ns
        self.verified = False

    def offer(self, map_pose, odom_pose, stamp_ns, now, epoch=None):
        if stamp_ns <= self.boundary_ns or not all(
            isinstance(p.get(k), (int, float)) and math.isfinite(p[k])
            for p in (map_pose, odom_pose)
            for k in ("x", "y", "yaw_deg")
        ):
            return False
        a = compose(
            (odom_pose["x"], odom_pose["y"], odom_pose["yaw_deg"]),
            inverse((map_pose["x"], map_pose["y"], map_pose["yaw_deg"])),
        )
        if self.votes:
            last = self.votes[-1]
            if stamp_ns <= last[0]:
                return False
            if (
                math.hypot(a[0] - last[2][0], a[1] - last[2][1]) > 0.3
                or abs(angle(a[2] - last[2][2])) > 8
            ):
                self.votes = []
        self.votes = (
            [self.votes[0], (stamp_ns, now, a)] if self.votes else [(stamp_ns, now, a)]
        )
        if len(self.votes) == 2 and now - self.votes[0][1] >= 0.15:
            self.anchor, self.verified = a, True
            self.anchor_epoch = epoch
        return self.verified

    def correction(self):
        return (
            compose(self.anchor, inverse(self.old_anchor))
            if self.verified and self.old_anchor
            else None
        )


class Recovery:
    """Stage primitives; callers own ordering and operator-fenced motion callbacks."""

    ACTIVE = ("holding", "observing", "verifying", "relocalizing", "restoring")

    def __init__(
        self,
        health,
        *,
        context,
        hold,
        drive,
        release,
        invalidate,
        now,
        ros_ns,
        tracking_timeout=12.0,
        map_timeout=20.0,
    ):
        self.health, self.context, self.hold, self.drive = health, context, hold, drive
        self.release, self.invalidate, self.now, self.ros_ns = (
            release,
            invalidate,
            now,
            ros_ns,
        )
        self.tracking_timeout, self.map_timeout = tracking_timeout, map_timeout
        self.alignment = MapAlignment()
        self.lock = threading.RLock()
        self.phase = "idle"
        self.generation = None
        self.operator = None
        self.reason = ""
        self.handled = 0
        self.preferred = 1
        self.clearance = None
        self.clearance_at = None
        self.events = deque(maxlen=24)
        self.corrected = None
        self.saved = {}
        self.requested = False
        self.motion_held = False

    def event(self, phase, message):
        self.phase, self.reason = phase, message
        self.events.append({"phase": phase, "message": message, "at": self.now()})

    def fields(self):
        with self.lock:
            return {
                "generation": self.generation,
                "phase": self.phase,
                "active": self.phase in self.ACTIVE,
                "motion_held": self.motion_held,
                "reason": self.reason,
                "health": self.health.fields(self.now()),
                "operator_epoch": self.operator,
                "needs_relocalization": getattr(self, "needs_map", False),
                "coordinate_correction": self.corrected,
                "correction_from_epoch": self.alignment.old_anchor_epoch,
                "observation_direction": {1: "left", -1: "right", 0: "hold"}[
                    self.preferred
                ],
                "saved_owner": self.saved.get("owner"),
                "saved_epoch": self.saved.get("coordinate_epoch"),
                "events": list(self.events),
            }

    def needs_recovery(self):
        h = self.health.fields(self.now())
        ctx = self.context()
        new_operator = (
            self.phase == "cancelled"
            and ctx.get("operator_epoch") != self.operator
            and (
                not h["stable"]
                or (
                    ctx.get("nav_on")
                    and getattr(self, "needs_map", False)
                    and not self.alignment.verified
                )
            )
        )
        return (
            self.phase not in self.ACTIVE
            and (self.phase != "waiting_localization" or self.requested)
            and (
                self.requested
                or new_operator
                or (h["last_fault"] and h["fault_sequence"] > self.handled)
            )
            and ctx.get("enabled", False)
            and not ctx.get("operator_paused", False)
        )

    def request(self, direction=None, generation=None):
        with self.lock:
            if generation is not None and generation != self.generation:
                raise ValueError("Recovery generation changed; stale advice ignored")
            if generation is not None and self.phase not in self.ACTIVE:
                raise ValueError("Recovery already ended; stale advice ignored")
            if direction in ("left", "right", "hold"):
                if (
                    direction == "hold"
                    or self.phase != "observing"
                    or abs(
                        self.health.gyro_total
                        - getattr(self, "scan_start", self.health.gyro_total)
                    )
                    < 3
                ):
                    self.preferred = {"left": 1, "right": -1, "hold": 0}[direction]
                    if self.phase == "observing":
                        self.scan_target = 20.0 * self.preferred
            if self.phase not in self.ACTIVE:
                if self.phase == "cancelled":
                    self.phase = "idle"
                self.requested = True

    def permitted(self):
        ctx = self.context()
        return (
            self.phase in self.ACTIVE
            and ctx.get("operator_epoch") == self.operator
            and ctx.get("enabled", False)
            and not ctx.get("operator_paused", False)
        )

    def begin(self):
        with self.lock:
            ctx = self.context()
            h = self.health.fields(self.now())
            if not ctx.get("enabled") or ctx.get("operator_paused"):
                return False
            self.operator = ctx["operator_epoch"]
            self.generation = uuid.uuid4().hex
            self.saved = dict(ctx, coordinate_epoch=h["epoch"])
            self.observed_epoch = h["epoch"]
            self.started = self.now()
            self.stage_started = self.started
            self.scan_start = self.health.gyro_total
            self.last_scan = self.started
            self.scan_target = 20.0 * self.preferred
            self.scan_index = 0
            self.total_turn = 0.0
            self.previous_gyro = self.health.gyro_total
            self.handled = h["fault_sequence"]
            self.requested = False
            self.corrected = None
            self.invalidated = bool(
                (h["last_fault"] or {}).get("kind") in ("reset", "drift")
            )
            self.needs_map = bool(ctx.get("nav_on") and self.invalidated)
            self.alignment.begin(self.ros_ns())
            self.event("holding", "Original task held; withdrawing the previous target")
            self.motion_held = True
            self.hold()
            if self.invalidated:
                self.invalidate()
            self.event(
                "observing",
                "Translation stopped; checking a bounded observation direction",
            )
            return True

    def note_clearance(self, certificate, now):
        if certificate.get("frame") != "base_link" or certificate.get("source") not in (
            "range_scan",
            "simulation_collision_volume",
        ):
            return
        with self.lock:
            self.clearance, self.clearance_at = dict(certificate), now

    def reconcile_epoch(self):
        epoch = self.health.fields(self.now())["epoch"]
        if epoch != getattr(self, "observed_epoch", epoch):
            self.observed_epoch = epoch
            self.invalidated = True
            self.needs_map = bool(self.context().get("nav_on"))
            self.alignment.begin(self.ros_ns())
            self.invalidate()

    def observation_step(self):
        self.reconcile_epoch()
        if not self.permitted():
            self.cancel(stop=False)
            return False
        now = self.now()
        h = self.health.fields(now)
        if h["stable"]:
            self.drive(0.0)
            return True
        if now - self.started >= self.tracking_timeout:
            self.drive(0.0)
            return True
        cert = self.clearance or {}
        safe = (
            h["independent_imu"]
            and self.health.level
            and self.clearance_at is not None
            and now - self.clearance_at < 0.25
            and cert.get("level") is True
        )
        turned = self.health.gyro_total - self.scan_start
        direction = 1 if self.scan_target - turned > 0 else -1
        bound = cert.get("left_deg" if direction > 0 else "right_deg", 0)
        if (
            not safe
            or not isinstance(bound, (int, float))
            or not math.isfinite(bound)
            or bound < 22
            or self.preferred == 0
        ):
            self.drive(0.0)
            self.reason = (
                "Holding: independent IMU or rotation-clearance evidence unavailable"
            )
            return None
        if abs(turned) >= 42 or self.total_turn >= 62:
            self.drive(0.0)
            return True
        self.total_turn += abs(
            self.health.gyro_total
            - getattr(self, "previous_gyro", self.health.gyro_total)
        )
        self.previous_gyro = self.health.gyro_total
        if abs(self.scan_target - turned) < 3 or now - self.last_scan > 4.0:
            self.drive(0.0)
            self.scan_index += 1
            if self.scan_index >= 3:
                return True
            self.scan_target = 0.0 if self.scan_index == 1 else -20.0 * self.preferred
            self.last_scan = now
            return None
        self.drive(direction * 0.22)
        return None

    def tracking_step(self):
        self.reconcile_epoch()
        if not self.permitted():
            self.cancel(stop=False)
            return False
        self.drive(0.0)
        if self.health.fields(self.now())["stable"]:
            return True
        if self.now() - self.started > self.tracking_timeout + 3:
            self.event(
                "waiting_localization",
                "Tracking is not verified; task retained for operator assistance",
            )
            return False
        return None

    def map_step(self):
        self.reconcile_epoch()
        if not self.permitted():
            self.cancel(stop=False)
            return False
        if not self.health.fields(self.now())["stable"]:
            if self.now() - self.stage_started > self.map_timeout:
                self.event(
                    "waiting_localization",
                    "Tracking did not stabilize while validating localization",
                )
                return False
            self.reason = "Tracking changed during map validation; holding for fresh stable evidence"
            return None
        if not self.needs_map or self.alignment.verified:
            self.corrected = self.alignment.correction() if self.invalidated else None
            return True
        if self.now() - self.stage_started > self.map_timeout:
            self.event(
                "waiting_localization",
                "Fresh consistent map fixes required before restoring navigation",
            )
            return False
        return None

    def finish(self):
        self.reconcile_epoch()
        if not self.permitted():
            self.cancel(stop=False)
            return False
        if not self.health.fields(self.now())["stable"] or (
            self.needs_map and not self.alignment.verified
        ):
            self.event(
                "waiting_localization",
                "Localization changed before restore; original task retained",
            )
            return False
        self.drive(0.0)
        if self.release(self.saved) is False:
            if self.now() - self.stage_started > self.map_timeout:
                self.event(
                    "waiting_localization",
                    "Fresh replanned path required before restoring navigation",
                )
                return False
            return None
        self.motion_held = False
        self.handled = self.health.fault_seq
        self.event(
            "ready", "Localization verified; reassess and replan the original task"
        )
        return True

    def cancel(self, stop=True):
        with self.lock:
            if stop and self.phase in self.ACTIVE and self.permitted():
                self.drive(0.0)
            self.requested = False
            self.generation = uuid.uuid4().hex
            self.event(
                "cancelled", "Operator changed control; old recovery cannot resume"
            )
