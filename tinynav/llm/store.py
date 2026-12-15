"""Atomic local configuration and bounded text history; secrets never leave GETs."""

from __future__ import annotations
import copy
import json
import math
import os
from pathlib import Path
import threading
import uuid
from . import providers

MASK = "******** (saved)"
_LEGACY_MASK = (
    "\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022\uff08\u5df2\u4fdd\u5b58\uff09"
)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self.lock = threading.RLock()
        path = self.root / "profiles.json"
        self.data = (
            json.loads(path.read_text())
            if path.exists()
            else {
                "selected": "demo",
                "profiles": [
                    {
                        "id": "demo",
                        "name": "Built-in demo - no external requests",
                        "kind": "demo",
                        "model": "demo",
                        "base_url": "",
                        "api_key": "",
                        "vision": True,
                        "headers": {},
                        "extra_body": {},
                        "timeout_s": 45,
                        "max_tokens": 1024,
                    }
                ],
            }
        )
        self.histories = self.read("history.json", {})
        self.task_settings = self.read(
            "task-settings.json", {"recheck_timeout_s": 25.0}
        )

    def read(self, name, default):
        p = self.root / name
        return json.loads(p.read_text()) if p.exists() else default

    def write(self, name, data):
        target = self.root / name
        tmp = self.root / (name + "." + uuid.uuid4().hex + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()

    def public(self):
        with self.lock:
            data = copy.deepcopy(self.data)
            data["task_settings"] = copy.deepcopy(self.task_settings)
        for p in data["profiles"]:
            if p["id"] == "demo":
                p["name"] = "Built-in demo - no external requests"
            p["has_api_key"] = bool(p.pop("api_key", ""))
            if not isinstance(p.get("headers") or {}, dict):
                raise ValueError(
                    "Custom headers must be a JSON object with string keys and values"
                )
            p["headers"] = {
                k: v if "{{" in v else MASK for k, v in p.get("headers", {}).items()
            }
        return data

    def save_task_settings(self, body):
        value = body.get("recheck_timeout_s")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 5 <= value <= 120
        ):
            raise ValueError("Recheck timeout must be between 5 and 120 seconds")
        with self.lock:
            self.task_settings = {"recheck_timeout_s": float(value)}
            self.write("task-settings.json", self.task_settings)
        return self.public()

    def profile(self, identity=None):
        with self.lock:
            identity = identity or self.data["selected"]
            for p in self.data["profiles"]:
                if p["id"] == identity:
                    return copy.deepcopy(p)
        raise ValueError("Model connection not found")

    def save_profile(self, body):
        with self.lock:
            identity = str(body.get("id") or uuid.uuid4().hex)
            old = next((p for p in self.data["profiles"] if p["id"] == identity), {})
            if identity == "demo":
                raise ValueError("The demo is reserved; create a new model connection")
            p = copy.deepcopy(body)
            select = p.pop("select", True)
            if not isinstance(select, bool):
                raise ValueError("select must be a boolean")
            p["id"] = identity
            if not p.get("api_key"):
                p["api_key"] = old.get("api_key", "")
            if p.pop("clear_api_key", False):
                p["api_key"] = ""
            if not isinstance(p.get("headers") or {}, dict):
                raise ValueError(
                    "Custom headers must be a JSON object with string keys and values"
                )
            p["headers"] = {
                k: old.get("headers", {}).get(k, "") if v in (MASK, _LEGACY_MASK) else v
                for k, v in (p.get("headers") or {}).items()
            }
            p = providers.validate(p)
            p.pop("has_api_key", None)
            self.data["profiles"] = [
                x for x in self.data["profiles"] if x["id"] != identity
            ] + [p]
            if select:
                self.data["selected"] = identity
            self.write("profiles.json", self.data)
        return self.public()

    def select(self, identity):
        self.profile(identity)
        with self.lock:
            self.data["selected"] = identity
            self.write("profiles.json", self.data)
        return self.public()

    def delete(self, identity):
        if identity == "demo":
            raise ValueError("The built-in demo cannot be deleted")
        with self.lock:
            self.data["profiles"] = [
                p for p in self.data["profiles"] if p["id"] != identity
            ]
            if self.data["selected"] == identity:
                self.data["selected"] = "demo"
            self.write("profiles.json", self.data)
        return self.public()

    def history(self, session):
        with self.lock:
            return copy.deepcopy(self.histories.get(session, []))

    def append(self, session, role, text):
        with self.lock:
            messages = self.histories.setdefault(session, [])
            messages.append({"role": role, "content": text[:32000]})
            self.histories[session] = messages[-60:]
            # At most 30 sessions survive; image bytes and API keys are never history.
            while len(self.histories) > 30:
                self.histories.pop(next(iter(self.histories)))
            self.write("history.json", self.histories)
