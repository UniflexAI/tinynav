import tempfile
import unittest
from types import SimpleNamespace
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tinynav.llm.api import router
from tinynav.llm.engine import Engine
from tinynav.llm.store import Store
from test_llm_engine import Robot


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(self.tmp.name)
        self.robot = Robot()
        self.engine = Engine(self.store, self.robot)
        app = FastAPI()
        app.include_router(router)
        app.state.llm = SimpleNamespace(
            store=self.store, robot=self.robot, engine=self.engine
        )
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.engine.close()
        self.tmp.cleanup()

    def test_native_endpoint_works_without_plugin_host(self):
        self.assertEqual(self.client.get("/llm/config").status_code, 200)
        result = self.client.post(
            "/llm/messages", json={"text": "hello", "include_image": False}
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["kind"], "assistant")
        self.assertEqual(
            self.client.get("/plugins/llm_nav/api/config").status_code, 404
        )

    def test_direct_cancel_does_not_create_a_model_job(self):
        self.robot.state = {"active": True}
        result = self.client.post("/llm/goal/cancel", json={})
        self.assertFalse(result.json()["active"])
        self.assertTrue(self.robot.recovery_cancelled)
        self.assertFalse(self.engine.jobs)

    def test_mission_status_and_cancel_do_not_invoke_a_model(self):
        self.assertFalse(self.client.get("/llm/mission").json()["active"])
        self.assertEqual(
            self.client.post("/llm/mission/cancel", json={}).status_code, 200
        )
        self.assertFalse(self.engine.jobs)

    def test_saved_secret_is_device_local(self):
        result = self.client.post(
            "/llm/profiles/save",
            json={
                "id": "generic",
                "name": "Example",
                "kind": "openai",
                "model": "example-model",
                "base_url": "https://example.test/v1",
                "api_key": "fixture-secret",
            },
        )
        self.assertEqual(result.status_code, 200)
        self.assertNotIn("fixture-secret", result.text)
        self.assertNotIn("fixture-secret", self.client.get("/llm/config").text)

    def test_recheck_timeout_is_validated_and_saved_without_model_calls(self):
        response = self.client.post(
            "/llm/task/settings", json={"recheck_timeout_s": 40}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["task_settings"]["recheck_timeout_s"], 40)
        self.assertEqual(
            Store(self.tmp.name).public()["task_settings"]["recheck_timeout_s"], 40
        )
        for value in (0, 121, True, "fast"):
            self.assertEqual(
                self.client.post(
                    "/llm/task/settings", json={"recheck_timeout_s": value}
                ).status_code,
                400,
            )
        self.assertFalse(self.engine.jobs)
