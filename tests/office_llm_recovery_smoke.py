"""Office-only sensor injection with a loopback model and real camera/planner.

Requires an explicitly enabled fault bridge and independent simulation sensors.
This validates recovery orchestration, not real VIO or image relocalization.
"""

import argparse
import json
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

import rclpy
from geometry_msgs.msg import Twist


def until(check, seconds=45):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("Condition timed out")


class Model(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][-1]["content"]
        assert any(c.get("type") == "image_url" for c in content), (
            "Fresh image required"
        )
        text = next(c["text"] for c in content if c.get("type") == "text")
        advice = "bounded observation direction" in body["messages"][0]["content"]
        if advice:
            answer = {
                "look": "left",
                "reason": "Inspect the doorway edge in this simulation image",
            }
            obs = None
        else:
            obs = json.loads(text.split("\nObservation: ", 1)[1])
            candidates = obs.get("candidates") or []
            answer = {
                "observation_id": obs["id"],
                "action": "move" if candidates else "wait",
                "candidate_id": candidates[0]["id"] if candidates else None,
                "reply": "Continue searching the validation marker",
                "observation": "Office camera frame received",
                "reason": "Follow a checked local corridor",
                "mission": {
                    "kind": "find",
                    "stage": "approach",
                    "complete": False,
                    "evidence": "",
                },
            }
        type(self).calls.append(
            {
                "at": time.monotonic(),
                "advice": advice,
                "context": (obs or {}).get("task_context"),
                "health": (obs or {}).get("localization"),
            }
        )
        data = json.dumps(
            {"choices": [{"message": {"content": json.dumps(answer)}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8269")
    p.add_argument("--fault-file", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    fault = Path(args.fault_file)

    def api(path, body=None):
        request = Request(
            args.url + "/llm/" + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=8) as response:
            return json.load(response)

    def ready():
        try:
            return bool(api("config"))
        except OSError:
            return False

    until(ready)

    def inject(mode, duration=3.5, fix=False, **extra):
        value = {
            "id": str(time.time_ns()),
            "mode": mode,
            "duration_s": duration,
            "started_at": time.time(),
            "publish_map_fix": fix,
        }
        value.update(extra)
        tmp = fault.with_suffix(".tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(fault)

    def save_fault(value):
        tmp = fault.with_suffix(".control.tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(fault)

    rclpy.init()
    node = rclpy.create_node("office_recovery_validation")
    commands = []
    node.create_subscription(
        Twist,
        "/cmd_vel",
        lambda m: commands.append(
            (time.monotonic(), m.linear.x, m.linear.y, m.angular.z)
        ),
        100,
    )
    stop = threading.Event()

    def spin():
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)

    thread = threading.Thread(target=spin)
    thread.start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = "recovery-fixture-" + str(time.time_ns())
    selected = api("config")["selected"]
    reports = []
    nav_enabled = False
    assert not api("mission").get("active"), "Do not replace a user task"
    try:
        api(
            "profiles/save",
            {
                "id": profile,
                "name": "Temporary recovery fixture",
                "kind": "openai",
                "model": "fixture",
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "api_key": "fixture-only",
                "select": False,
            },
        )
        assert api("config")["selected"] == selected
        for mode in ("loss", "drift", "reset"):
            until(lambda: api("recovery")["health"]["stable"])
            until(lambda: (o if (o:=api('observation')).get('execution_available') and o.get('planner_available') and o.get('candidates') else None))
            before = len(Model.calls)
            job = api(
                "messages",
                {
                    "text": "Find the recovery validation marker and go beside it",
                    "session_id": "recovery-validation-" + mode,
                    "profile_id": profile,
                },
            )
            result = until(
                lambda: (
                    j
                    if (j := api("jobs/" + job["id"]))["status"]
                    not in ("queued", "running")
                    else None
                )
            )
            assert result["status"] == "completed", result
            task = until(lambda: t if (t := api("mission")).get("active") else None)
            original = task["id"]
            old_goal = api("goal").get("id")
            inject(mode)
            states = []
            held_at = None
            resumed = None
            end = time.monotonic() + 50
            while time.monotonic() < end:
                state = api("recovery")
                task = api("mission")
                states.append(state["phase"])
                assert task["id"] == original, task
                if state["active"] and held_at is None:
                    held_at = time.monotonic() + 0.3
                if task.get("status") in (
                    "failed",
                    "cancelled",
                    "waiting_localization",
                    "waiting_motion",
                    "waiting_path",
                ):
                    raise AssertionError(
                        {"mode": mode, "task": task, "recovery": state}
                    )
                if (
                    state["phase"] == "ready"
                    and task.get("localization_recoveries", 0) > 0
                    and task.get("phase") == "moving"
                    and api("goal").get("id") != old_goal
                ):
                    resumed = task
                    break
                time.sleep(0.05)
            assert resumed, {"mode": mode, "task": task, "recovery": state}
            assert (
                task["stage"] == "approach"
                and task["objective"]
                == "Find the recovery validation marker and go beside it"
            )
            assert not state["needs_relocalization"], (
                "Nav-off recovery should not need global map alignment"
            )
            # Ignore terminal replan commands after the Ready boundary.
            ready_at = next(
                e["at"] for e in reversed(state["events"]) if e["phase"] == "ready"
            )
            held = [
                c
                for c in commands
                if held_at is not None and held_at <= c[0] < ready_at
            ]
            assert held and max(abs(c[1]) + abs(c[2]) for c in held) < 1e-6, held
            assert max(abs(c[3]) for c in held) <= 0.220001, held
            calls = Model.calls[before:]
            assert sum(c["advice"] for c in calls) <= 1, calls
            assert all(
                (c["health"] or {}).get("health", {}).get("stable", True)
                for c in calls
                if not c["advice"]
            ), calls
            reports.append(
                {
                    "mode": mode,
                    "task_preserved": True,
                    "stage": task["stage"],
                    "old_goal": old_goal,
                    "new_goal": api("goal").get("id"),
                    "phases": list(dict.fromkeys(states)),
                    "held_samples": len(held),
                    "max_angular": max(abs(c[3]) for c in held),
                    "epoch": state["health"]["epoch"],
                    "model_calls": len(calls),
                    "observation_calls": sum(c["advice"] for c in calls),
                }
            )
            api("mission/cancel", {})
            time.sleep(0.3)

        # Exercise a real map node epoch ACK, with explicitly labelled oracle fixes.
        def nav_api(path):
            request = Request(
                args.url + "/nav/" + path,
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=15) as response:
                return json.load(response)

        inject("none")
        time.sleep(.2)
        until(lambda: api("recovery")["health"]["stable"])
        cfg = json.loads(fault.read_text())
        cfg["drop_keyframes"] = True
        save_fault(cfg)
        nav_api("nodes/enable")
        nav_enabled = True
        until(lambda: api("recovery").get("map_epoch_ack_ns", 0) > 0, 90)
        job = api(
            "messages",
            {
                "text": "Find the recovery validation marker and go beside it",
                "session_id": "recovery-validation-map",
                "profile_id": profile,
            },
        )
        result = until(
            lambda: (
                j
                if (j := api("jobs/" + job["id"]))["status"]
                not in ("queued", "running")
                else None
            )
        )
        assert result["status"] == "completed", result
        original = api("mission")
        old = api("goal").get("id")
        inject("reset", offset_m=[4.0, -2.0], drop_keyframes=True)
        cfg = json.loads(fault.read_text())
        state = until(
            lambda: r if (r := api("recovery"))["phase"] == "relocalizing" else None, 60
        )
        assert state["needs_relocalization"]
        time.sleep(0.7)
        assert api("recovery")["phase"] == "relocalizing", api("recovery")
        assert not api("observation")["device"]["navActive"]
        cfg["publish_map_fix"] = True
        save_fault(cfg)
        state = until(lambda: r if (r := api("recovery"))["phase"] == "ready" else None)
        until(lambda: api("goal").get("active") and api("goal").get("id") != old)
        task = api("mission")
        assert task["id"] == original["id"] and task["stage"] == "approach", task
        reports.append(
            {
                "mode": "nav_on_reset",
                "held_without_fixes": True,
                "real_map_epoch_ack": True,
                "map_fixes": "simulation oracle",
                "task_preserved": True,
                "new_goal": api("goal").get("id"),
            }
        )
        api("mission/cancel", {})
        nav_api("nodes/disable")
        nav_enabled = False
        inject("none")
        time.sleep(.2)
        until(lambda: api("recovery")["health"]["stable"])
        # Keep loss active beyond the bounded observation/verification deadline.
        inject("loss", 12)
        until(lambda: api("recovery")["health"]["state"] == "lost")
        api("recovery", {"op": "start"})
        until(lambda: api("recovery")["active"])
        started = time.monotonic()
        while (
            time.monotonic() - started < 18
            and api("recovery")["phase"] != "waiting_localization"
        ):
            cfg = json.loads(fault.read_text())
            cfg["started_at"] = time.time()
            save_fault(cfg)
            time.sleep(0.3)
        assert api("recovery")["phase"] == "waiting_localization"
        reports.append(
            {
                "mode": "persistent_loss",
                "result": "waiting_localization",
                "blind_resume": False,
            }
        )
        api("mission/cancel", {})
        inject("none")
        time.sleep(.2)
        until(lambda: api("recovery")["health"]["stable"])
        # An operator stop during loss must fence all delayed recovery work.
        inject("loss", 12)
        until(lambda: api("recovery")["health"]["state"] == "lost")
        api("recovery", {"op": "start"})
        until(lambda: api("recovery")["active"])
        api("mission/cancel", {})
        boundary = time.monotonic() + 0.3
        time.sleep(2)
        assert api("recovery")["phase"] == "cancelled"
        assert all(
            abs(x) + abs(y) + abs(w) < 1e-6 for at, x, y, w in commands if at > boundary
        )
        reports.append({"mode": "operator_cancel", "late_motion": False})
    finally:
        try:
            api("mission/cancel", {})
            if nav_enabled:
                nav_api("nodes/disable")
            inject("none")
            api("profiles/delete", {"id": profile})
            assert api("config")["selected"] == selected
        finally:
            stop.set()
            thread.join(timeout=3)
            node.destroy_node()
            rclpy.shutdown()
            server.shutdown()
            Path(args.output).write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
