"""Loopback-only protocol fixture. Never contacts a real provider."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def prompt_and_image(body):
    messages = body.get("messages") or body.get("input") or body.get("contents")
    if messages:
        content = messages[-1].get("content", messages[-1].get("parts"))
        if isinstance(content, str):
            return content, bool(body.get("image"))
        text = "\n".join(p.get("text", "") for p in content)
        image = any(
            p.get("type") in ("image", "image_url", "input_image") or "inlineData" in p
            for p in content
        )
        return text, image
    return str(body.get("question", body.get("prompt", ""))), bool(body.get("image"))


class Fixture(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=0):
        self.requests = []
        super().__init__(("127.0.0.1", port), Handler)
        self.url = "http://127.0.0.1:" + str(self.server_port)

    def start(self):
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.shutdown()
        self.server_close()
        self.thread.join(2)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(
            {"path": self.path, "body": body, "headers": dict(self.headers)}
        )
        if "unauthorized" in self.path:
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error":"fixture-secret-key"}')
            return
        if "redirect" in self.path:
            self.send_response(302)
            self.send_header("Location", self.server.url + "/sink")
            self.end_headers()
            return
        prompt, image = prompt_and_image(body)
        text = (
            "\u6a21\u62df API\uff1a\u5df2\u6536\u5230"
            + ("\u753b\u9762\u548c" if image else "")
            + "\u6d88\u606f\u3002"
        )
        if "\u5f53\u524d\u89c2\u5bdf\uff1a" in prompt:
            state, _ = json.JSONDecoder().raw_decode(
                prompt.split("\u5f53\u524d\u89c2\u5bdf\uff1a", 1)[1]
            )
            action = (
                "done"
                if state.get("moves", 0) >= 2
                else "move"
                if state["candidates"]
                else "wait"
            )
            text = json.dumps(
                {
                    "observation_id": state["id"],
                    "action": action,
                    "candidate_id": state["candidates"][0]["id"]
                    if state["candidates"]
                    else None,
                    "reason": "\u56de\u73af API \u6a21\u62df\u51b3\u7b56",
                },
                ensure_ascii=False,
            )
        if "malformed" in self.path:
            result = {"unexpected": []}
        elif "responses" in self.path:
            result = {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": text}],
                    }
                ]
            }
        elif "messages" in self.path:
            result = {"content": [{"type": "text", "text": text}]}
        elif "generateContent" in self.path:
            result = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
        elif "custom" in self.path:
            result = {"result": {"answer": text}, "received_image": image}
        else:
            result = {"choices": [{"message": {"content": text}}]}
        data = json.dumps(result, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8158)
    args = parser.parse_args()
    server = Fixture(args.port)
    print("Loopback API fixture:", server.url, flush=True)
    server.serve_forever()
