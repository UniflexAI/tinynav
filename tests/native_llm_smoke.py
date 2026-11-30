"""Synthetic sensors -> HTTP model -> native planner, on an isolated ROS domain."""

import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import String

from app.backend.node_manager import BackendNode
from tinynav.core.planning_node import PlanningNode
from tinynav.llm.robot import LiveRobot
from tinynav.llm.engine import Engine
from tinynav.llm.store import Store


def until(check, seconds=45):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition timed out")


class Model(BaseHTTPRequestHandler):
    calls = 0
    task_calls = 0
    task_choices = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][-1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        obs = json.loads(text.split("\nObservation: ", 1)[1])
        type(self).calls += 1
        task = "Navigate to the test destination" in text
        question = "What can you see?" in text
        if task:
            type(self).task_calls += 1
            type(self).task_choices.append((obs.get("candidates") or [{}])[0].get("id"))
        complete = task and type(self).task_calls >= 3
        decision = json.dumps(
            {
                "observation_id": obs["id"],
                "action": "wait" if complete or question else "move",
                "candidate_id": obs["candidates"][0]["id"]
                if obs["candidates"]
                else None,
                "reply": "Destination visible"
                if complete
                else "Go to the local point.",
                "mission": {
                    "kind": "navigate" if task else "none",
                    "complete": complete,
                    "evidence": "Test destination visible in current synthetic frame"
                    if complete
                    else "",
                },
            }
        )
        data = json.dumps({"choices": [{"message": {"content": decision}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


def main():
    if int(os.environ.get("ROS_DOMAIN_ID", "0")) == 0:
        raise SystemExit(
            "Set a nonzero isolated ROS_DOMAIN_ID; no test on the live domain"
        )
    rclpy.init()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()
    temp = tempfile.TemporaryDirectory()
    with (
        patch.object(BackendNode, "_detect_and_init_sensor"),
        patch.object(BackendNode, "_start_unitree_if_configured"),
    ):
        backend = BackendNode(tinynav_db_path=temp.name)
    planner = PlanningNode()
    source = rclpy.create_node("native_llm_synthetic_sensors")
    robot = LiveRobot(backend)
    backend.llm_robot = robot
    store = Store(temp.name + "/llm")
    store.save_profile(
        {
            "id": "loopback",
            "kind": "openai",
            "model": "example-model",
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "api_key": "fixture-only",
        }
    )
    launches = []
    backend._launch_proc = lambda name, *a, **kw: (
        launches.append(name) or type("TestProcess", (), {"poll": lambda _: None})()
    )
    backend._kill_proc = lambda _: None
    backtrack_test = os.environ.get("TINYNAV_TEST_BACKTRACK") == "1"
    original_snapshot = robot.snapshot
    blocked_once = [False]

    def task_snapshot(include_image=False):
        obs = original_snapshot(include_image)
        if (
            backtrack_test
            and include_image
            and Model.task_calls == 1
            and not blocked_once[0]
            and robot.goal().get("status") == "arrived"
        ):
            obs["candidates"] = []
            blocked_once[0] = True
        return obs

    robot.snapshot = task_snapshot
    engine = Engine(store, robot)
    backend.llm_engine = engine
    pubs = [
        source.create_publisher(cls, topic, 10)
        for cls, topic in (
            (CameraInfo, "/camera/camera/infra2/camera_info"),
            (Image, "/slam/depth"),
            (Odometry, "/slam/odometry_visual"),
            (CompressedImage, "/camera/camera/color/image_rect_raw/compressed"),
        )
    ]
    position = [0.0, 0.0, 0.0]
    q = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]).as_quat()
    _, jpg = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))

    pause_depth = threading.Event()

    def sensors():
        stamp = source.get_clock().now().to_msg()
        info = CameraInfo()
        info.header.stamp = stamp
        info.k = [40.0, 0.0, 4.0, 0.0, 40.0, 4.0, 0.0, 0.0, 1.0]
        info.p = [40.0, 0.0, 4.0, -4.0, 0.0, 40.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        depth = Image()
        depth.header.stamp, depth.header.frame_id = stamp, "world"
        depth.height, depth.width, depth.encoding, depth.step = 8, 8, "32FC1", 32
        depth.data = np.full((8, 8), 6.0, dtype=np.float32).tobytes()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = stamp, "world"
        p, orient = odom.pose.pose.position, odom.pose.pose.orientation
        p.x, p.y, p.z = position
        orient.x, orient.y, orient.z, orient.w = q.tolist()
        image = CompressedImage()
        image.header.stamp, image.format, image.data = stamp, "jpeg", jpg.tobytes()
        for pub, message in zip(pubs, (info, depth, odom, image)):
            if message is depth and pause_depth.is_set():
                continue
            pub.publish(message)

    source.create_timer(0.1, sensors)
    counts = {"local": 0, "controller": 0, "queue_clears": 0}

    def count(key):
        def cb(msg):
            if msg.poses:
                counts[key] += 1

        return cb

    source.create_subscription(Path, "/llm/trajectory", count("local"), 10)
    source.create_subscription(
        Path, "/planning/trajectory_path", count("controller"), 10
    )

    def queue(msg):
        if msg.data == "{}":
            counts["queue_clears"] += 1

    source.create_subscription(String, "/mapping/cmd_pois", queue, 10)
    executor = MultiThreadedExecutor(num_threads=3)
    for node in (backend, planner, source):
        executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        until(lambda: robot.snapshot().get("candidates") and robot.planner.available())
        until(lambda: robot.snapshot().get("robot_geometry") and robot.snapshot().get("known_space_available"))

        def request(session):
            job = engine.submit(
                "assistant",
                {"session_id": session, "text": "Go forward", "include_image": True},
            )
            result = until(
                lambda: (
                    j
                    if (j := engine.get(job["id"]))["status"]
                    not in ("queued", "running")
                    else None
                )
            )
            assert result["status"] == "completed", result
            assert result["goal"]["goal_active"], result
            return result

        question = engine.submit(
            "assistant", {"text": "What can you see?", "session_id": "question"}
        )
        until(lambda: engine.get(question["id"])["status"] not in ("queued", "running"))
        assert engine.get(question["id"])["status"] == "completed"
        assert not launches and backend._cmd_vel_proc is None
        assert not backend._nav_nodes_running
        request("independent")
        until(lambda: counts["local"] > 0 and counts["controller"] > 0)
        assert not backend._nav_nodes_running
        assert backend._nav_active
        assert launches == ["cmd_vel_control"], launches
        backend.cmd_start_nav_nodes()
        assert launches == ["cmd_vel_control", "map_node"], launches
        assert backend._nav_nodes_running
        assert robot.goal()["status"] == "cancelled" and not robot.goal()["active"]
        assert planner.target_pose is None
        assert not backend._nav_active
        backend._set_nav_active(True)
        backend._global_path = [{"x": 9, "y": 9}]
        request("replace-navigation")
        until(lambda: backend._nav_active and counts["controller"] > 0)
        assert backend._global_path == []
        assert counts["queue_clears"] >= 2
        target = robot.goal()["target"]
        assert np.allclose(planner.target_pose, [target[k] for k in ("x", "y", "z")])
        destination=np.array([target[k] for k in ("x","y","z")])
        while np.linalg.norm(destination-position)>.01:
            delta=destination-position
            position[:]=np.array(position)+delta*min(.04/np.linalg.norm(delta),1.)
            time.sleep(.1)
        until(lambda: robot.goal().get("status") == "arrived")
        until(lambda: not backend._nav_active)
        assert planner.target_pose is None
        time.sleep(0.5)
        assert Model.calls == 3, Model.calls
        backend.cmd_stop_nav_nodes()
        assert not backend._nav_nodes_running
        engine.missions.goal_timeout = 10.0
        task_job = engine.submit(
            "assistant",
            {"text": "Navigate to the test destination", "session_id": "loop"},
        )
        until(lambda: engine.get(task_job["id"])["status"] not in ("queued", "running"))
        assert engine.get(task_job["id"])["status"] == "completed", engine.get(
            task_job["id"]
        )
        seen = set()
        inject_sensor_loss = os.environ.get("TINYNAV_TEST_SENSOR_RECOVERY") == "1"
        if inject_sensor_loss:
            seen.add(robot.goal()["id"])
            pause_depth.set()
            until(lambda: engine.missions.public().get("phase") == "recovering")
            assert engine.missions.public()["status"] == "running"
            assert Model.task_calls == 1
            assert not robot.goal().get("active") and planner.target_pose is None
            pause_depth.clear()

        def task_done():
            task = engine.missions.public()
            goal = robot.goal()
            if (
                goal.get("active")
                and goal.get("status") == "planned"
                and goal["id"] not in seen
            ):
                seen.add(goal["id"])
            if goal.get("active") and goal.get("status") == "planned":
                delta = np.array([goal["target"][k] for k in ("x", "y", "z")]) - np.array(position)
                length = np.linalg.norm(delta)
                if length > 0:
                    position[:] = np.array(position) + delta * min(0.02 / length, 1.0)
            if task.get("status") in ("failed", "cancelled"):
                raise AssertionError(task)
            return task if task.get("status") == "completed" else None

        task_state = until(task_done)
        assert task_state["calls"] == 4 and task_state["steps"] == 2, task_state
        assert len(seen) == 2, seen
        rounds = [m for m in store.history("loop") if m["content"].startswith("Round ")]
        assert len(rounds) == 4, rounds
        if backtrack_test:
            assert blocked_once[0] and Model.task_choices[1].startswith("retreat_"), (
                Model.task_choices
            )
            assert engine.missions.current["_memory"].retreats == 1
        if inject_sensor_loss:
            assert task_state["sensor_recoveries"] == 1, task_state
            assert "Sensors recovered" in rounds[1]["content"], rounds
        assert (
            "Sensors recovered" if inject_sensor_loss else "Target reached"
        ) in rounds[1]["content"]
        assert "Completion check" in rounds[3]["content"]
        assert not backend._nav_active and not robot.goal().get("active")
        time.sleep(0.5)
        assert Model.calls == 7 and Model.task_calls == 4, Model.calls
        print(
            "NATIVE_SMOKE_PASS="
            + json.dumps(
                {
                    "model_calls": Model.calls,
                    "independent_navigation": True,
                    "shared_controller": True,
                    "question_starts_no_controller": True,
                    "task_without_nav": not backend._nav_nodes_running,
                    "navigation_replaced": True,
                    "nav_on_cancelled_ai": True,
                    "measured_arrival": True,
                    "task_local_goals": len(seen),
                    "task_decisions": task_state["calls"],
                    "persisted_round_messages": len(rounds),
                    "two_frame_completion": True,
                    "sensor_recovery": inject_sensor_loss,
                    "backtrack_recovery": backtrack_test,
                    "channels": counts,
                }
            ),
            flush=True,
        )
    finally:
        engine.close()
        executor.shutdown(timeout_sec=5)
        spin.join(5)
        for node in (source, planner, backend):
            node.destroy_node()
        rclpy.shutdown()
        server.shutdown()
        server.server_close()
        http_thread.join(2)
        temp.cleanup()


if __name__ == "__main__":
    main()
