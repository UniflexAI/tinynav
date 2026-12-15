"""Single bounded 1.2 m local goal on the real Office simulator; no external API."""

import json
import math
import os
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen


def api(path, body=None):
    req = Request(
        "http://127.0.0.1:8269/llm/" + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as response:
        return json.load(response)


class Model(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        parts = value["messages"][-1]["content"]
        assert any(p.get("type") == "image_url" for p in parts)
        text = next(p["text"] for p in parts if p.get("type") == "text")
        obs = json.loads(text.split("\nObservation: ", 1)[1])
        assert any(p["id"] == "forward_medium" for p in obs["candidates"]), obs[
            "candidates"
        ]
        type(self).calls += 1
        answer = dict(
            observation_id=obs["id"],
            action="move",
            candidate_id="forward_medium",
            observation="Fixture received the current Office camera image",
            reply="Perform the checked 1.2 m local step",
            reason="A single bounded corridor validation step",
            mission=dict(kind="none", complete=False),
        )
        payload = json.dumps(
            {"choices": [{"message": {"content": json.dumps(answer)}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def main():
    if os.environ.get("TINYNAV_RECOVERY_SIMULATION") != "1":
        raise SystemExit("Office simulation only")
    assert not api("mission")["active"] and not api("goal")["active"], (
        "Do not replace a user task"
    )
    original = api("observation")
    start = original["pose"]
    assert any(c["id"] == "forward_medium" for c in original["candidates"])
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    selected = api("config")["selected"]
    profile = "corridor-fixture-" + str(time.time_ns())
    report = {}
    try:
        api(
            "profiles/save",
            dict(
                id=profile,
                name="Temporary corridor validation",
                kind="openai",
                model="fixture",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                api_key="fixture-only",
                select=False,
            ),
        )
        job = api(
            "messages",
            dict(
                profile_id=profile,
                session_id="corridor-validation",
                text="Move forward as a single local step; do not start an ongoing task.",
            ),
        )
        end = time.monotonic() + 35
        while time.monotonic() < end:
            state = api("jobs/" + job["id"])
            if state["status"] in ("failed", "cancelled"):
                raise AssertionError(state)
            goal = api("goal")
            if state["status"] == "completed" and goal.get("status") == "arrived":
                break
            time.sleep(0.1)
        else:
            raise AssertionError(
                {"job": state, "goal": goal, "pose": api("observation")["pose"]}
            )
        after = api("observation")["pose"]
        distance = math.hypot(after["x"] - start["x"], after["y"] - start["y"])
        assert 1.0 <= distance <= 1.5, (start, after, distance)
        assert Model.calls == 1 and not api("mission")["active"]
        report = dict(
            arrived=True,
            requested_distance_m=1.2,
            measured_displacement_m=round(distance, 3),
            model_calls=Model.calls,
            start=start,
            end=after,
            geometry=original["robot_geometry"],
            depth_coverage=original["known_space_available"],
        )
        print(json.dumps(report))
    finally:
        api("goal/cancel", {})
        api("profiles/delete", dict(id=profile))
        assert api("config")["selected"] == selected
        server.shutdown()
        server.server_close()
        Path("/scene/pr269-office/office-run/corridor-smoke.json").write_text(
            json.dumps(report, indent=2)
        )


if __name__ == "__main__":
    main()
