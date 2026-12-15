"""HTTP protocol adapters. No vendor SDK or executable request templates."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request

KINDS = ("demo", "openai", "responses", "anthropic", "gemini", "custom")
DEFAULTS = {
    "openai": "https://api.openai.com/v1",
    "responses": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}
MAX_RESPONSE = 4 * 1024 * 1024
VARIABLE = re.compile(r"\{\{([a-z_][a-z_0-9]*)\}\}")


class ProviderError(ValueError):
    pass


def validate(profile):
    p = dict(profile)
    if p.get("kind") not in KINDS:
        raise ValueError("Select a supported API protocol")
    p["name"] = str(p.get("name", "")).strip()[:80] or p["kind"]
    p["model"] = str(p.get("model", "")).strip()[:200]
    p["base_url"] = (
        str(p.get("base_url") or DEFAULTS.get(p["kind"], "")).strip().rstrip("/")
    )
    if p["kind"] != "demo":
        url = urllib.parse.urlsplit(p["base_url"])
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username
            or url.password
        ):
            raise ValueError(
                "API URL must use HTTP(S); enter credentials in the separate key field"
            )
        if url.fragment:
            raise ValueError("API URL cannot contain a #fragment")
        for key, value in urllib.parse.parse_qsl(url.query):
            if (
                re.search(r"key|token|secret|password|credential", key, re.I)
                and value
                and "{{api_key}}" not in value
            ):
                raise ValueError(
                    "Use {{api_key}} in the URL and enter the key in the separate field"
                )
        if not p["model"] and p["kind"] != "custom":
            raise ValueError("Enter a model ID")
    p["timeout_s"] = float(p.get("timeout_s", 45))
    p["max_tokens"] = int(p.get("max_tokens", 1024))
    if not 2 <= p["timeout_s"] <= 120 or not 64 <= p["max_tokens"] <= 8192:
        raise ValueError(
            "Timeout must be 2-120 seconds; output limit must be 64-8192 tokens"
        )
    p["token_field"] = p.get("token_field", "max_tokens")
    if p["token_field"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("Unsupported output token limit field")
    p["vision"] = bool(p.get("vision", True))
    p["api_key"] = str(p.get("api_key") or "")
    p["custom_auth"] = p.get("custom_auth", "bearer")
    if p["custom_auth"] not in ("bearer", "none"):
        raise ValueError("Unsupported custom authentication method")
    p["headers"] = p.get("headers") or {}
    if not isinstance(p["headers"], dict) or any(
        not isinstance(k, str) or not isinstance(v, str)
        for k, v in p["headers"].items()
    ):
        raise ValueError(
            "Custom headers must be a JSON object with string keys and values"
        )
    if any("\n" in k + v or "\r" in k + v for k, v in p["headers"].items()):
        raise ValueError("Headers cannot contain newlines")
    p["extra_body"] = p.get("extra_body") or {}
    if not isinstance(p["extra_body"], dict):
        raise ValueError("Extra request parameters must be a JSON object")
    if set(p["extra_body"]) & {"model", "messages", "input", "contents", "stream"}:
        raise ValueError(
            "Extra parameters cannot override model, messages or streaming"
        )
    if p["kind"] == "custom":
        if not isinstance(p.get("request_template"), dict):
            raise ValueError("Custom APIs require a JSON request template")
        if not isinstance(p.get("response_path"), str) or not p["response_path"]:
            raise ValueError(
                "Enter a response text path, such as result.answer or choices.0.message.content"
            )

    def check_secrets(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if (
                    re.fullmatch(
                        r"api[_-]?key|authorization|password|secret|access[_-]?token|auth[_-]?token|token",
                        k,
                        re.I,
                    )
                    and isinstance(v, str)
                    and v
                    and "{{api_key}}" not in v
                ):
                    raise ValueError(
                        "Use {{api_key}} for credentials in request templates"
                    )
                check_secrets(v)
        elif isinstance(value, list):
            for item in value:
                check_secrets(item)

    check_secrets(p.get("request_template"))
    check_secrets(p["extra_body"])
    return p


def render(value, variables):
    if isinstance(value, dict):
        return {k: render(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [render(v, variables) for v in value]
    if not isinstance(value, str):
        return value
    match = VARIABLE.fullmatch(value)
    if match:
        if match[1] not in variables:
            raise ValueError(f"Unknown template variable: {match[1]}")
        return variables[match[1]]

    def replace(m):
        if m[1] not in variables:
            raise ValueError(f"Unknown template variable: {m[1]}")
        v = variables[m[1]]
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

    return VARIABLE.sub(replace, value)


def at_path(value, path):
    if path == "$":
        return value
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def text_parts(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            v.get("text", "")
            for v in value
            if isinstance(v, dict) and isinstance(v.get("text"), str)
        )
    raise ProviderError("No recognizable text in the response")


def endpoint(base, suffix, marker=None):
    parts = urllib.parse.urlsplit(base)
    path = parts.path.rstrip("/")
    if not (marker and marker in path) and not path.endswith("/" + suffix):
        path += "/" + suffix
    return urllib.parse.urlunsplit(parts._replace(path=path))


def request(p, messages, system, image=None, context=None):
    """Return URL, headers and JSON; image is a base64 JPEG, not a remote URL."""
    kind, model, base = p["kind"], p["model"], p["base_url"]
    headers = {"Content-Type": "application/json"}
    msgs = [dict(m) for m in messages]
    historical = (context or {}).get("_memory_images", [])[-2:] if image else []
    # Keep binary frames out of the custom state/Observation JSON.
    public_context = {k: v for k, v in (context or {}).items() if k != "_memory_images"}
    frames = [
        {
            "label": "Historical view "
            + str(i + 1)
            + ": "
            + json.dumps({k: v for k, v in f.items() if k != "image_base64"}),
            "image_base64": f["image_base64"],
        }
        for i, f in enumerate(historical)
    ]
    if image:
        frames.append(
            {
                "label": "Current camera view (use for completion evidence)",
                "image_base64": image,
            }
        )
    if image and not p["vision"]:
        raise ProviderError(
            "Images are disabled for this connection; disable image attachment or enable vision"
        )
    if kind in ("openai", "responses"):
        if p["api_key"]:
            headers["Authorization"] = "Bearer " + p["api_key"]
        if kind == "openai":
            if image:
                msgs[-1]["content"] = [
                    {"type": "text", "text": msgs[-1]["content"]},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + image},
                    },
                ]
            if historical:
                msgs[-1]["content"] = [
                    {"type": "text", "text": messages[-1]["content"]}
                ] + [
                    part
                    for frame in frames
                    for part in (
                        {"type": "text", "text": frame["label"]},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + frame["image_base64"]
                            },
                        },
                    )
                ]
            body = {
                "model": model,
                "messages": [{"role": "system", "content": system}, *msgs],
                p.get("token_field", "max_tokens"): p["max_tokens"],
                "stream": False,
            }
            url = endpoint(base, "chat/completions")
        else:
            inputs = []
            for m in msgs:
                content = (
                    [{"type": "input_text", "text": m["content"]}]
                    if m["role"] == "user"
                    else m["content"]
                )
                inputs.append({"role": m["role"], "content": content})
            if image:
                inputs[-1]["content"].append(
                    {
                        "type": "input_image",
                        "image_url": "data:image/jpeg;base64," + image,
                    }
                )
            if historical:
                inputs[-1]["content"] = [
                    {"type": "input_text", "text": messages[-1]["content"]}
                ] + [
                    part
                    for frame in frames
                    for part in (
                        {"type": "input_text", "text": frame["label"]},
                        {
                            "type": "input_image",
                            "image_url": "data:image/jpeg;base64,"
                            + frame["image_base64"],
                        },
                    )
                ]
            body = {
                "model": model,
                "instructions": system,
                "input": inputs,
                "max_output_tokens": p["max_tokens"],
                "stream": False,
                "store": False,
            }
            url = endpoint(base, "responses")
    elif kind == "anthropic":
        headers.update({"x-api-key": p["api_key"], "anthropic-version": "2023-06-01"})
        if image:
            msgs[-1]["content"] = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image,
                    },
                },
                {"type": "text", "text": msgs[-1]["content"]},
            ]
        if historical:
            msgs[-1]["content"] = [
                {"type": "text", "text": messages[-1]["content"]}
            ] + [
                part
                for frame in frames
                for part in (
                    {"type": "text", "text": frame["label"]},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": frame["image_base64"],
                        },
                    },
                )
            ]
        body = {
            "model": model,
            "system": system,
            "messages": msgs,
            "max_tokens": p["max_tokens"],
        }
        url = endpoint(base, "messages")
    elif kind == "gemini":
        headers["x-goog-api-key"] = p["api_key"]
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in msgs
        ]
        if image:
            contents[-1]["parts"].append(
                {"inlineData": {"mimeType": "image/jpeg", "data": image}}
            )
        if historical:
            contents[-1]["parts"] = [{"text": messages[-1]["content"]}] + [
                part
                for frame in frames
                for part in (
                    {"text": frame["label"]},
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": frame["image_base64"],
                        }
                    },
                )
            ]
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": {"maxOutputTokens": p["max_tokens"]},
        }
        url = endpoint(
            base,
            "models/" + urllib.parse.quote(model, safe="") + ":generateContent",
            ":generateContent",
        )
    elif kind == "custom":
        variables = {
            "model": model,
            "messages": msgs,
            "system": system,
            "prompt": msgs[-1]["content"],
            "image_base64": image or "",
            "image_data_url": "data:image/jpeg;base64," + image if image else "",
            "history_images": frames[:-1] if image else [],
            "images": frames,
            "state": public_context,
            "api_key": p["api_key"],
        }
        body = render(p["request_template"], variables)
        url = render(base, variables)
        if p["api_key"] and p.get("custom_auth", "bearer") == "bearer":
            headers["Authorization"] = "Bearer " + p["api_key"]
    else:
        raise ProviderError("Demo connections do not make HTTP requests")
    variables = {"api_key": p["api_key"], "model": model}
    headers.update(render(p["headers"], variables))
    if any(
        "\n" in str(k) + str(v) or "\r" in str(k) + str(v) for k, v in headers.items()
    ):
        raise ProviderError("Headers cannot contain newlines")
    body.update(p["extra_body"])
    if image and kind == "custom":

        def carries_image(value):
            if isinstance(value, dict):
                return any(carries_image(v) for v in value.values())
            if isinstance(value, list):
                return any(carries_image(v) for v in value)
            return isinstance(value, str) and image in value

        if not carries_image(body):
            raise ProviderError(
                "Custom vision requests must include {{image_base64}} or {{image_data_url}} in the request body"
            )
    return url, headers, body


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # An API key must not follow a redirect to a different destination.
        return None


def call(p, messages, system, image=None, context=None):
    url, headers, body = request(p, messages, system, image, context)
    req = urllib.request.Request(
        url, json.dumps(body, ensure_ascii=False).encode(), headers
    )
    try:
        with urllib.request.build_opener(NoRedirect).open(
            req, timeout=p["timeout_s"]
        ) as response:
            raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise ProviderError("API response exceeds 4 MB")
        kind = p["kind"]
        try:
            result = json.loads(raw)
        except ValueError:
            if kind == "custom" and p["response_path"] == "$":
                result = raw.decode("utf-8")
            else:
                raise
        if kind == "openai":
            text = text_parts(result["choices"][0]["message"]["content"])
        elif kind == "responses":
            text = result.get("output_text") or "\n".join(
                text_parts(o.get("content", []))
                for o in result.get("output", [])
                if o.get("type") == "message"
            )
        elif kind == "anthropic":
            text = text_parts(result["content"])
        elif kind == "gemini":
            text = text_parts(result["candidates"][0]["content"]["parts"])
        else:
            text = text_parts(at_path(result, p["response_path"]))
        if not text.strip():
            raise ProviderError(
                "API returned no text; check the model, response path or content filtering"
            )
        return text[:32000]
    except urllib.error.HTTPError as e:
        # Provider error bodies may echo credentials, requests or private images.
        detail = {
            401: "Authentication failed; check the API key",
            403: "Permission denied",
            404: "Endpoint or model not found",
            429: "Rate limit or quota exceeded",
        }.get(e.code, "Request failed")
        code = e.code
        e.close()
        raise ProviderError(f"API HTTP {code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ProviderError(
            "API connection failed or timed out; check the URL, network and timeout settings"
        ) from None
    except (KeyError, IndexError, TypeError, ValueError) as e:
        if isinstance(e, ProviderError):
            raise
        raise ProviderError(
            "Unexpected API response format; check the protocol and response text path"
        ) from None
