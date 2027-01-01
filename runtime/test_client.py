"""Exercise the local protocol through real sockets on the loopback interface."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest

from runtime.local import Engine, EngineError


def inventory(*rows):
    return {"object": "list", "data": list(rows)}


LOADED = {"id": "test/model", "model_type": "llm", "status": {"value": "loaded"}}
READY = inventory(LOADED)
ANSWER = {
    "model": "test/model",
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": "Ça marche.",
                "reasoning_content": "ignore",
            },
            "finish_reason": "stop",
        }
    ],
}


@contextmanager
def endpoint(*responses):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            calls.append((self.command, self.path, json.loads(raw) if raw else None))
            index = len(calls) - 1
            reply = responses[index] if index < len(responses) else (500, b"")
            status, body = reply if isinstance(reply, tuple) else (200, reply)
            content = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/wrong")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            try:
                self.wfile.write(content)
            except OSError:
                pass

        do_POST = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        try:
            yield httpd.server_port, calls
        finally:
            httpd.shutdown()
            worker.join(2)


class TestLocalEngine(unittest.TestCase):
    def test_strict_selection(self):
        rows = [
            LOADED,
            LOADED,
            {"id": "unknown"},
            {"id": "broken", "status": "loaded"},
            dict(LOADED, id="asr", model_type="asr"),
            dict(LOADED, id="cold", status={"value": "unloaded"}),
        ]
        with endpoint(inventory(*rows)) as (port, calls):
            self.assertEqual(Engine(port, require_loaded=True).models(), ["test/model"])
            self.assertEqual(calls, [("GET", "/v1/models", None)])

    def test_external_engine(self):
        with endpoint(READY, ANSWER) as (port, calls):
            result = Engine(port, require_loaded=True).ask("test/model", "Bonjour !")
            self.assertEqual(
                result,
                {"model": "test/model", "answer": "Ça marche.", "truncated": False},
            )
            self.assertEqual(
                calls[1],
                (
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": "test/model",
                        "messages": [{"role": "user", "content": "Bonjour !"}],
                        "temperature": 0,
                        "max_tokens": 512,
                        "stream": False,
                    },
                ),
            )
            self.assertEqual(len(calls), 2)

    def test_generic_local_server(self):
        simple = inventory({"id": "test/model"})
        answer = {
            "choices": [{"message": {"content": "Hello"}, "finish_reason": "length"}]
        }
        with endpoint(simple, answer) as (port, _):
            response = Engine(port).ask("test/model", "hi")
            self.assertTrue(response["truncated"])
            self.assertIs(response["model_confirmed"], False)

    def test_no_fallback_or_implicit_load(self):
        cold = inventory(dict(LOADED, status={"value": "loading"}))
        for listing, requested, strict in [
            (READY, "test", False),
            (cold, "test/model", False),
            (inventory({"id": "test/model"}), "test/model", True),
        ]:
            with endpoint(listing) as (port, calls):
                with self.assertRaisesRegex(EngineError, "unavailable"):
                    Engine(port, require_loaded=strict).ask(requested, "a")
                self.assertEqual(len(calls), 1)

    def test_no_private_reasoning_or_wrong_answer(self):
        for result in [
            dict(ANSWER, model="wrong"),
            {"choices": []},
            {"choices": [None]},
            {"choices": [{"message": {"reasoning_content": "ignore"}}]},
            {"choices": [{"message": {"content": "  "}}]},
            {"choices": [{"message": {"content": "secret", "role": "tool"}}]},
            {"choices": [{"message": {"content": "\ud800"}}]},
        ]:
            with endpoint(READY, result) as (port, _):
                with self.assertRaisesRegex(EngineError, "invalid"):
                    Engine(port).ask("test/model", "a")

    def test_no_redirect_no_diagnostics_from_server(self):
        for reply in [
            (302, b""),
            (500, b"sensitive error"),
            b"{",
            b"[]",
            b"x" * 1_048_577,
            {"data": {}},
            b'{"data":[],"data":[]}',
            b'{"data":[NaN]}',
        ]:
            with endpoint(reply) as (port, calls):
                with self.assertRaises(EngineError) as failure:
                    Engine(port).models()
                self.assertNotIn("sensitive", str(failure.exception))
                self.assertEqual(len(calls), 1)

    def test_limits_before_sending(self):
        for port in [-1, True, 0, 65536, "8080", "hostname"]:
            with self.assertRaises(ValueError):
                Engine(port)
        with endpoint(READY) as (port, calls):
            for name, question in [
                ("", "q"),
                ("a\nb", "q"),
                ("a", ""),
                ("a", " " * 3),
                ("a", "\ud800"),
                ("a", "aa" * 4097),
                ("a", 9),
            ]:
                with self.assertRaisesRegex(EngineError, "input"):
                    Engine(port).ask(name, question)
            self.assertEqual(calls, [])

    def test_unreachable(self):
        with endpoint() as (port, _):
            engine = Engine(port)
        with self.assertRaisesRegex(EngineError, "offline"):
            engine.models()


if __name__ == "__main__":
    unittest.main()
