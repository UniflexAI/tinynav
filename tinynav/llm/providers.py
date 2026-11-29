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
VARIABLE = re.compile(r"\{\{([a-z_]+)\}\}")


class ProviderError(ValueError):
    pass


def validate(profile):
    p = dict(profile)
    if p.get("kind") not in KINDS:
        raise ValueError("\u8bf7\u9009\u62e9\u652f\u6301\u7684 API \u534f\u8bae")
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
                "API \u5730\u5740\u5e94\u4e3a HTTP(S) \u5730\u5740\uff1b\u5bc6\u94a5\u8bf7\u653e\u5728\u72ec\u7acb\u5b57\u6bb5"
            )
        if url.fragment:
            raise ValueError("API \u5730\u5740\u4e0d\u80fd\u5305\u542b #fragment")
        for key, value in urllib.parse.parse_qsl(url.query):
            if (
                re.search(r"key|token|secret|password|credential", key, re.I)
                and value
                and "{{api_key}}" not in value
            ):
                raise ValueError(
                    "URL \u4e2d\u8bf7\u4f7f\u7528 {{api_key}} \u5360\u4f4d\u7b26\uff0c\u5bc6\u94a5\u653e\u5728\u72ec\u7acb\u5b57\u6bb5"
                )
        if not p["model"] and p["kind"] != "custom":
            raise ValueError("\u8bf7\u586b\u5199\u6a21\u578b\u540d")
    p["timeout_s"] = float(p.get("timeout_s", 45))
    p["max_tokens"] = int(p.get("max_tokens", 1024))
    if not 2 <= p["timeout_s"] <= 120 or not 64 <= p["max_tokens"] <= 8192:
        raise ValueError(
            "\u8d85\u65f6\u8303\u56f4 2\u2013120 \u79d2\uff0c\u8f93\u51fa\u957f\u5ea6\u8303\u56f4 64\u20138192 tokens"
        )
    p["token_field"] = p.get("token_field", "max_tokens")
    if p["token_field"] not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("\u8f93\u51fa\u957f\u5ea6\u5b57\u6bb5\u4e0d\u53d7\u652f\u6301")
    p["vision"] = bool(p.get("vision", True))
    p["api_key"] = str(p.get("api_key") or "")
    p["custom_auth"] = p.get("custom_auth", "bearer")
    if p["custom_auth"] not in ("bearer", "none"):
        raise ValueError(
            "\u81ea\u5b9a\u4e49\u8ba4\u8bc1\u65b9\u5f0f\u4e0d\u53d7\u652f\u6301"
        )
    p["headers"] = p.get("headers") or {}
    if not isinstance(p["headers"], dict) or any(
        not isinstance(k, str) or not isinstance(v, str)
        for k, v in p["headers"].items()
    ):
        raise ValueError(
            "\u81ea\u5b9a\u4e49\u8bf7\u6c42\u5934\u5fc5\u987b\u662f JSON \u5b57\u7b26\u4e32\u952e\u503c\u5bf9\u8c61"
        )
    if any("\n" in k + v or "\r" in k + v for k, v in p["headers"].items()):
        raise ValueError("\u8bf7\u6c42\u5934\u4e0d\u80fd\u542b\u6362\u884c\u7b26")
    p["extra_body"] = p.get("extra_body") or {}
    if not isinstance(p["extra_body"], dict):
        raise ValueError(
            "\u9644\u52a0\u8bf7\u6c42\u53c2\u6570\u5fc5\u987b\u4e3a JSON \u5bf9\u8c61"
        )
    if set(p["extra_body"]) & {"model", "messages", "input", "contents", "stream"}:
        raise ValueError(
            "\u9644\u52a0\u53c2\u6570\u4e0d\u80fd\u8986\u76d6\u6a21\u578b\u3001\u6d88\u606f\u6216\u6d41\u5f0f\u5f00\u5173"
        )
    if p["kind"] == "custom":
        if not isinstance(p.get("request_template"), dict):
            raise ValueError(
                "\u81ea\u5b9a\u4e49 API \u9700\u8981 JSON \u8bf7\u6c42\u6a21\u677f"
            )
        if not isinstance(p.get("response_path"), str) or not p["response_path"]:
            raise ValueError(
                "\u8bf7\u586b\u5199\u54cd\u5e94\u6587\u672c\u8def\u5f84\uff0c\u5982 result.answer \u6216 choices.0.message.content"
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
                        "\u8bf7\u6c42\u6a21\u677f\u4e2d\u7684\u8ba4\u8bc1\u503c\u8bf7\u4f7f\u7528 {{api_key}} \u5360\u4f4d\u7b26"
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
            raise ValueError(f"\u672a\u77e5\u6a21\u677f\u53d8\u91cf\uff1a{match[1]}")
        return variables[match[1]]

    def replace(m):
        if m[1] not in variables:
            raise ValueError(f"\u672a\u77e5\u6a21\u677f\u53d8\u91cf\uff1a{m[1]}")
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
    raise ProviderError(
        "\u54cd\u5e94\u4e2d\u6ca1\u6709\u53ef\u8bc6\u522b\u7684\u6587\u672c"
    )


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
    if image and not p["vision"]:
        raise ProviderError(
            "\u6b64\u8fde\u63a5\u672a\u542f\u7528\u56fe\u7247\u80fd\u529b\uff0c\u8bf7\u5173\u95ed\u9644\u5e26\u753b\u9762\u6216\u542f\u7528\u56fe\u7247\u80fd\u529b"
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
            "state": context or {},
            "api_key": p["api_key"],
        }
        body = render(p["request_template"], variables)
        url = render(base, variables)
        if p["api_key"] and p.get("custom_auth", "bearer") == "bearer":
            headers["Authorization"] = "Bearer " + p["api_key"]
    else:
        raise ProviderError(
            "\u6f14\u793a\u8fde\u63a5\u4e0d\u53d1\u9001 HTTP \u8bf7\u6c42"
        )
    variables = {"api_key": p["api_key"], "model": model}
    headers.update(render(p["headers"], variables))
    if any(
        "\n" in str(k) + str(v) or "\r" in str(k) + str(v) for k, v in headers.items()
    ):
        raise ProviderError("\u8bf7\u6c42\u5934\u4e0d\u80fd\u542b\u6362\u884c\u7b26")
    body.update(p["extra_body"])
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
            raise ProviderError("API \u54cd\u5e94\u8d85\u8fc7 4MB")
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
                "API \u672a\u8fd4\u56de\u6587\u672c\uff1b\u68c0\u67e5\u6a21\u578b\u3001\u54cd\u5e94\u8def\u5f84\u6216\u5185\u5bb9\u62e6\u622a\u72b6\u6001"
            )
        return text[:32000]
    except urllib.error.HTTPError as e:
        # Provider error bodies may echo credentials, requests or private images.
        detail = {
            401: "\u8ba4\u8bc1\u5931\u8d25\uff0c\u8bf7\u68c0\u67e5\u5bc6\u94a5",
            403: "\u6ca1\u6709\u6743\u9650",
            404: "\u5730\u5740\u6216\u6a21\u578b\u4e0d\u5b58\u5728",
            429: "\u9650\u6d41\u6216\u989d\u5ea6\u4e0d\u8db3",
        }.get(e.code, "\u8bf7\u6c42\u5931\u8d25")
        code = e.code
        e.close()
        raise ProviderError(f"API HTTP {code}\uff1a{detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ProviderError(
            "API \u8fde\u63a5\u5931\u8d25\u6216\u8d85\u65f6\uff1b\u8bf7\u68c0\u67e5\u5730\u5740\u3001\u7f51\u7edc\u53ca\u8d85\u65f6\u8bbe\u7f6e"
        ) from None
    except (KeyError, IndexError, TypeError, ValueError) as e:
        if isinstance(e, ProviderError):
            raise
        raise ProviderError(
            "API \u54cd\u5e94\u683c\u5f0f\u4e0d\u5339\u914d\uff0c\u8bf7\u68c0\u67e5\u534f\u8bae\u548c\u54cd\u5e94\u6587\u672c\u8def\u5f84"
        ) from None
