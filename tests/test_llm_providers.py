import unittest
from tinynav.llm import providers
from llm_mock_api import Fixture


class ProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Fixture().start()

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def profile(self, kind, suffix=""):
        p = {
            "kind": kind,
            "name": kind,
            "model": "fixture-model",
            "base_url": self.server.url + suffix,
            "api_key": "fixture-secret-key",
            "vision": True,
            "headers": {},
            "extra_body": {},
        }
        if kind == "custom":
            p.update(
                request_template={
                    "question": "{{prompt}}",
                    "image": "{{image_base64}}",
                    "robot": "{{state}}",
                },
                response_path="result.answer",
            )
        return providers.validate(p)

    def test_all_five_protocols_make_real_loopback_http_requests_with_images(self):
        for kind in ("openai", "responses", "anthropic", "gemini", "custom"):
            with self.subTest(kind=kind):
                p = self.profile(kind, "/custom" if kind == "custom" else "")
                answer = providers.call(
                    p,
                    [{"role": "user", "content": "hello"}],
                    "system",
                    "YWJj",
                    {"pose": {"x": 1}},
                )
                self.assertIn("\u753b\u9762", answer)
                request = self.server.requests[-1]
                h, b = (
                    {k.lower(): v for k, v in request["headers"].items()},
                    request["body"],
                )
                if kind in ("openai", "responses", "custom"):
                    self.assertEqual(
                        h.get("authorization"), "Bearer fixture-secret-key"
                    )
                elif kind == "anthropic":
                    self.assertEqual(h.get("x-api-key"), "fixture-secret-key")
                    self.assertIn("anthropic-version", h)
                elif kind == "gemini":
                    self.assertEqual(h.get("x-goog-api-key"), "fixture-secret-key")
                if kind == "custom":
                    self.assertEqual(b["robot"], {"pose": {"x": 1}})
                if kind == "responses":
                    self.assertFalse(b["store"])

    def test_responses_assistant_history_is_text_not_an_output_object(self):
        p = self.profile("responses")
        _, _, body = providers.request(
            p,
            [
                {"role": "assistant", "content": "previous"},
                {"role": "user", "content": "next"},
            ],
            "sys",
        )
        self.assertEqual(body["input"][0]["content"], "previous")

    def test_custom_templates_preserve_json_types_and_escape_user_strings(self):
        p = self.profile("custom", "/custom")
        _, h, body = providers.request(
            p,
            [{"role": "user", "content": '"\\ ${not-code}'}],
            "sys",
            "abc",
            {"x": [1, 2]},
        )
        self.assertEqual(body["question"], '"\\ ${not-code}')
        self.assertEqual(body["robot"], {"x": [1, 2]})
        self.assertEqual(body["image"], "abc")
        self.assertEqual(providers.render("{{messages}}", {"messages": [1, 2]}), [1, 2])
        with self.assertRaises(ValueError):
            providers.render("{{unknown}}", {})

    def test_non_vision_connection_rejects_an_image(self):
        p = self.profile("openai")
        p["vision"] = False
        with self.assertRaises(providers.ProviderError):
            providers.call(p, [{"role": "user", "content": "hi"}], "sys", "abc")

    def test_auth_errors_do_not_echo_provider_bodies_or_keys(self):
        with self.assertRaises(providers.ProviderError) as caught:
            providers.call(
                self.profile("openai", "/unauthorized"),
                [{"role": "user", "content": "hi"}],
                "sys",
            )
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("fixture-secret-key", str(caught.exception))

    def test_redirects_never_forward_credentials(self):
        before = len(self.server.requests)
        with self.assertRaises(providers.ProviderError):
            providers.call(
                self.profile("openai", "/redirect"),
                [{"role": "user", "content": "hi"}],
                "sys",
            )
        self.assertEqual(len(self.server.requests), before + 1)

    def test_bad_response_is_a_readable_error(self):
        with self.assertRaises(providers.ProviderError):
            providers.call(
                self.profile("openai", "/malformed"),
                [{"role": "user", "content": "hi"}],
                "sys",
            )

    def test_bad_url_and_raw_query_secrets_are_refused(self):
        for base in (
            "file:///tmp/a",
            "https://user:pw@example.com",
            "https://example.com?api_key=secret",
        ):
            with self.subTest(base=base), self.assertRaises(ValueError):
                providers.validate({"kind": "openai", "model": "m", "base_url": base})

    def test_custom_auth_header_is_rendered_without_changing_the_key(self):
        p = self.profile("custom")
        p["headers"] = {"X-Custom-Auth": "Token {{api_key}}"}
        _, h, _ = providers.request(p, [{"role": "user", "content": "hi"}], "sys")
        self.assertEqual(h["X-Custom-Auth"], "Token fixture-secret-key")

    def test_completion_token_parameter_is_configurable(self):
        p = self.profile("openai")
        p["token_field"] = "max_completion_tokens"
        body = providers.request(p, [{"role": "user", "content": "hi"}], "sys")[2]
        self.assertIn("max_completion_tokens", body)
        self.assertNotIn("max_tokens", body)

    def test_custom_header_auth_can_disable_automatic_bearer(self):
        p = self.profile("custom")
        p.update(custom_auth="none", headers={"X-API-Key": "{{api_key}}"})
        _, headers, _ = providers.request(p, [{"role": "user", "content": "hi"}], "sys")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(headers["X-API-Key"], "fixture-secret-key")

    def test_literal_template_credentials_are_refused(self):
        p = self.profile("custom")
        p["request_template"]["auth"] = {"api_key": "secret"}
        with self.assertRaises(ValueError):
            providers.validate(p)

    def test_custom_vision_request_cannot_omit_or_override_image(self):
        p = self.profile("custom", "/custom")
        for body in (
            {"request_template": {"question": "{{prompt}}"}},
            {"extra_body": {"image": None}},
        ):
            with self.subTest(body=body), self.assertRaises(providers.ProviderError):
                providers.request(
                    {**p, **body},
                    [{"role": "user", "content": "Look"}],
                    "system",
                    "YWJj",
                )

    def test_endpoint_suffix_preserves_gateway_query_parameters(self):
        for kind, suffix in [
            ("openai", "chat/completions"),
            ("responses", "responses"),
            ("anthropic", "messages"),
            ("gemini", "models/fixture-model:generateContent"),
        ]:
            for full in (False, True):
                with self.subTest(kind=kind, full=full):
                    p = self.profile(kind)
                    p["base_url"] = (
                        self.server.url
                        + "/v1"
                        + ("/" + suffix if full else "")
                        + "?api-version=example"
                    )
                    url, _, _ = providers.request(
                        p, [{"role": "user", "content": "hi"}], "sys"
                    )
                    self.assertEqual(
                        url, self.server.url + "/v1/" + suffix + "?api-version=example"
                    )
