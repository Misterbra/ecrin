"""Minimal text adapter for an existing OpenAI-compatible server on this machine."""

from http.client import HTTPConnection, HTTPException
import json


class EngineError(Exception):
    """Stable failure code. The upstream response and prompt are never attached."""


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _reject(_):
    raise ValueError("nonfinite")


def _text(value, limit):
    if not isinstance(value, str) or not 1 <= len(value) <= limit or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return "\0" not in value


def _model(value):
    return _text(value, 256) and value.isprintable() and value.strip() == value


class Engine:
    """No auto-discovery, proxies, redirects, file access or model downloads."""

    def __init__(self, port, *, require_loaded=False):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("port")
        self.port = port
        self.require_loaded = require_loaded

    def _request(self, path, body=None):
        limit = 1024 * 1024
        connection = HTTPConnection(
            "127.0.0.1", self.port, timeout=5 if body is None else 120
        )
        try:
            headers = {"Accept": "application/json", "Connection": "close"}
            if body is None:
                connection.request("GET", path, headers=headers)
            else:
                headers["Content-Type"] = "application/json"
                connection.request("POST", path, json.dumps(body).encode(), headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise EngineError("rejected")
                if response.length is not None and response.length > limit:
                    raise EngineError("invalid")
                raw = response.read(limit + 1)
                if len(raw) > limit or response.length not in (0, None):
                    raise EngineError("invalid")
                obj = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_unique,
                    parse_constant=_reject,
                )
                if not isinstance(obj, dict) or obj.get("error"):
                    raise EngineError("invalid")
                return obj
        except TimeoutError:
            raise EngineError("timeout") from None
        except (HTTPException, OSError):
            raise EngineError("offline") from None
        except (ValueError, RecursionError):
            raise EngineError("invalid") from None
        finally:
            connection.close()

    def models(self):
        rows = self._request("/v1/models").get("data")
        if not isinstance(rows, list) or len(rows) > 4096:
            raise EngineError("invalid")
        result = []
        for row in rows:
            if not isinstance(row, dict) or not _model(row.get("id")):
                continue
            if self.require_loaded or "status" in row:
                status = row.get("status")
                if (
                    not isinstance(status, dict)
                    or status.get("value") != "loaded"
                    or status.get("failed")
                ):
                    continue
            if self.require_loaded and row.get("model_type", "llm") not in (
                "llm",
                "vlm",
            ):
                continue
            capabilities = row.get("capabilities")
            if isinstance(capabilities, dict) and capabilities.get("text") is False:
                continue
            result.append(row["id"])
        return list(dict.fromkeys(result))

    def ask(self, model, question):
        """One user message. Check the exact ID again immediately before sending."""
        if not _model(model) or not _text(question, 8192):
            raise EngineError("input")
        if model not in self.models():
            raise EngineError("unavailable")
        result = self._request(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": question}],
                "temperature": 0,
                "max_tokens": 512,
                "stream": False,
            },
        )
        if result.get("model", model) != model:
            raise EngineError("invalid")
        choices = result.get("choices")
        if (
            not isinstance(choices, list)
            or not choices
            or not isinstance(choices[0], dict)
        ):
            raise EngineError("invalid")
        message = choices[0].get("message")
        if (
            not isinstance(message, dict)
            or message.get("role", "assistant") != "assistant"
        ):
            raise EngineError("invalid")
        answer = message.get("content")
        if not _text(answer, 65536):
            raise EngineError("invalid")
        reply = {
            "model": model,
            "answer": answer,
            "truncated": choices[0].get("finish_reason") == "length",
        }
        # Some compatible services omit the ID. Keep the requested ID for
        # routing, but let a caller distinguish it from a reported one.
        if "model" not in result:
            reply["model_confirmed"] = False
        return reply


class TransformersServer(Engine):
    """Use the same explicit revision for listing, sending and verifying an ID."""

    def models(self):
        # Transformers Serve 5.5 lists a default branch as "org/name" but
        # reports "org/name@main" on completion. Never relax the reply check.
        result = []
        for raw in super().models():
            name, marker, revision = raw.partition("@")
            if not _model(name) or (marker and not _model(revision)):
                continue
            canonical = raw if marker else raw + "@main"
            if _model(canonical):
                result.append(canonical)
        return list(dict.fromkeys(result))
