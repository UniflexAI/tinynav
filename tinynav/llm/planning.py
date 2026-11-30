"""Planner-owned persistent targets; inference never runs on the planning thread."""

import json
import time
import numpy as np
from std_msgs.msg import String, Empty
from nav_msgs.msg import Path, OccupancyGrid
from .goals import LocalTarget
from .footprint import planner_geometry, known_space_message
from .topics import TARGET, STATUS, PATH


class PlanningBridge:
    def __init__(self, node):
        self.node = node
        self.robot_geometry = planner_geometry(node)
        self.goals = LocalTarget()
        self.pose = None
        self.frame = None
        self.at = 0.0
        self.boundary = 0
        self.navigation = False
        self.observed_in_sync = False
        self.status_pub = node.create_publisher(String, STATUS, 1)
        self.path_pub = node.create_publisher(Path, PATH, 1)
        self.known_pub = node.create_publisher(
            OccupancyGrid, "/planning/known_space", 1
        )
        node.create_subscription(String, TARGET, self.command, 10)
        node.create_timer(0.2, self.tick)
        node.create_subscription(
            Empty, "/nav/odom_break", self.invalidate_coordinates, 10
        )

    def known(self, obstacles):
        message = known_space_message(self.node, obstacles)
        if message is not None:
            self.known_pub.publish(message)

    def invalidate_coordinates(self, _msg):
        self.clear("failed", "localization coordinate epoch invalidated")
        self.node.occupancy_grid.fill(0)
        self.pose = None
        self.at = 0.0

    def clear(self, state, reason):
        if self.goals.active:
            self.goals.finish(state, reason)
            self.node.target_pose = None
            self.node.last_param = (0.0, 0.0)
            self.node.reverse_engaged = False
            self.boundary = self.node.get_clock().now().nanoseconds
        self.say()

    def say(self):
        state = self.goals.snapshot()
        state.update(
            robot_geometry=self.robot_geometry,
            stamp_ns=self.node.get_clock().now().nanoseconds,
            navigation=self.navigation,
            boundary_ns=self.boundary,
            plan_only=not self.navigation,
            robot_execution=self.navigation,
            ready=self.pose is not None and time.monotonic() - self.at < 2.0,
        )
        self.status_pub.publish(String(data=json.dumps(state, allow_nan=False)))

    def tick(self):
        was_active = self.goals.active
        self.goals.tick()
        if was_active and not self.goals.active:
            self.node.target_pose = None
            self.node.last_param = (0.0, 0.0)
            self.boundary = self.node.get_clock().now().nanoseconds
        if self.goals.active and time.monotonic() - self.at > 2.0:
            self.clear("failed", "depth/odometry stopped")
        self.say()

    def begin_sync(self):
        self.observed_in_sync = False

    def end_sync(self):
        # A cold Numba call blocks this executor; its queue delay is not sensor loss.
        if self.observed_in_sync:
            self.at = time.monotonic()

    def observe(self, pose, frame):
        self.observed_in_sync = True
        xyz = pose[:3, 3].tolist()
        if (
            self.frame is not None
            and self.frame != frame
            or self.pose is not None
            and np.linalg.norm(self.pose[:3, 3]) > 0.3
            and np.linalg.norm(pose[:3, 3]) < 0.05
        ):
            self.clear("failed", "odometry frame restarted")
            self.node.occupancy_grid.fill(0)
        self.pose, self.frame, self.at = pose.copy(), frame, time.monotonic()
        was_active = self.goals.active
        self.goals.observe_pose(xyz, frame)
        if was_active and not self.goals.active:
            self.node.target_pose = None
            self.node.last_param = (0.0, 0.0)
            self.boundary = self.node.get_clock().now().nanoseconds
            self.say()

    def command(self, msg):
        body = {}
        try:
            body = json.loads(msg.data)
            if not isinstance(body, dict):
                raise ValueError("target command must be an object")
            identity = body.get("id")
            if (
                body.get("op") == "cancel"
                and isinstance(identity, str)
                and 1 <= len(identity) <= 100
                and identity != self.goals.status["id"]
            ):
                self.goals.closed = (self.goals.closed + [identity])[-128:]
                self.status_pub.publish(
                    String(
                        data=json.dumps(
                            {
                                "id": identity,
                                "owner": "native_llm",
                                "status": "cancelled",
                                "reason": "cancelled before submission",
                                "navigation": False,
                            }
                        )
                    )
                )
                return
            previous, was_active = self.goals.status["id"], self.goals.active
            state = self.goals.command(
                body,
                now_ns=self.node.get_clock().now().nanoseconds,
                pose=None if self.pose is None else self.pose[:3, 3].tolist(),
                frame=self.frame,
                ready=self.pose is not None and time.monotonic() - self.at < 2.0,
                busy=False,
                boundary_ns=self.boundary,
            )
            if self.goals.active and previous != state["id"]:
                self.navigation = body.get("navigation") is True
                self.node.target_pose = np.array(
                    [state["target"][k] for k in ("x", "y", "z")]
                )
                self.node.last_param = (0.0, 0.0)
                self.node.reverse_engaged = False
            elif was_active and not self.goals.active:
                self.node.target_pose = None
                self.node.last_param = (0.0, 0.0)
                self.boundary = self.node.get_clock().now().nanoseconds
            self.say()
        except (ValueError, TypeError, KeyError) as exc:
            self.status_pub.publish(
                String(
                    data=json.dumps(
                        {
                            "id": body.get("id") if isinstance(body, dict) else None,
                            "status": "rejected",
                            "reason": str(exc),
                            "plan_only": True,
                            "robot_execution": False,
                        }
                    )
                )
            )

    def accepts_normal(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        return not self.goals.active and stamp >= self.boundary

    def route_path(self, path):
        if not self.goals.active:
            return False
        if time.monotonic() - self.at > 2.0:
            return True
        points = [
            [p.pose.position.x, p.pose.position.y, p.pose.position.z]
            for p in path.poses
        ]
        if not points:
            self.goals.status.update(
                status="blocked", trajectory=[], trajectory_points=0
            )
        else:
            self.goals.trajectory(
                points,
                path.header.frame_id,
                {"sel_omega": float(self.node.last_param[1])},
            )
        if not self.goals.active:
            self.node.target_pose = None
            self.node.last_param = (0.0, 0.0)
            self.boundary = self.node.get_clock().now().nanoseconds
            self.say()
            return True
        self.path_pub.publish(path)
        self.say()
        return not self.navigation
