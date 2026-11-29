"""Atomic local configuration and bounded text history; secrets never leave GETs."""

from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import threading
import uuid
from tinynav.llm import providers

MASK = "\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022\uff08\u5df2\u4fdd\u5b58\uff09"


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
                        "name": "\u5185\u7f6e\u6f14\u793a \xb7 \u65e0\u5916\u90e8\u8bf7\u6c42",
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
        for p in data["profiles"]:
            p["has_api_key"] = bool(p.pop("api_key", ""))
            if not isinstance(p.get("headers") or {}, dict):
                raise ValueError(
                    "\u81ea\u5b9a\u4e49\u8bf7\u6c42\u5934\u5fc5\u987b\u662f JSON \u5b57\u7b26\u4e32\u952e\u503c\u5bf9\u8c61"
                )
            p["headers"] = {
                k: v if "{{" in v else MASK for k, v in p.get("headers", {}).items()
            }
        return data

    def profile(self, identity=None):
        with self.lock:
            identity = identity or self.data["selected"]
            for p in self.data["profiles"]:
                if p["id"] == identity:
                    return copy.deepcopy(p)
        raise ValueError("\u6a21\u578b\u8fde\u63a5\u4e0d\u5b58\u5728")

    def save_profile(self, body):
        with self.lock:
            identity = str(body.get("id") or uuid.uuid4().hex)
            old = next((p for p in self.data["profiles"] if p["id"] == identity), {})
            if identity == "demo":
                raise ValueError(
                    "\u6f14\u793a\u914d\u7f6e\u4fdd\u7559\uff0c\u8bf7\u65b0\u5efa\u6a21\u578b\u8fde\u63a5"
                )
            p = copy.deepcopy(body)
            p["id"] = identity
            if not p.get("api_key"):
                p["api_key"] = old.get("api_key", "")
            if p.pop("clear_api_key", False):
                p["api_key"] = ""
            if not isinstance(p.get("headers") or {}, dict):
                raise ValueError(
                    "\u81ea\u5b9a\u4e49\u8bf7\u6c42\u5934\u5fc5\u987b\u662f JSON \u5b57\u7b26\u4e32\u952e\u503c\u5bf9\u8c61"
                )
            p["headers"] = {
                k: old.get("headers", {}).get(k, "") if v == MASK else v
                for k, v in (p.get("headers") or {}).items()
            }
            p = providers.validate(p)
            p.pop("has_api_key", None)
            self.data["profiles"] = [
                x for x in self.data["profiles"] if x["id"] != identity
            ] + [p]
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
            raise ValueError("\u4e0d\u80fd\u5220\u9664\u5185\u7f6e\u6f14\u793a")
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
