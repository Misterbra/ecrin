"""The CLI can use the same local server as a larger application."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

from runtime.test_client import endpoint, READY, ANSWER, inventory
from runtime.local import Engine


def execute(*args, question=""):
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "runtime", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        input=question,
        encoding="utf-8",
        timeout=10,
    )


class Commands(unittest.TestCase):
    def test_list(self):
        with endpoint(READY) as (port, _):
            result = execute("--port", str(port))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"models": ["test/model"]})

    def test_ask_with_stdin(self):
        with endpoint(READY, ANSWER) as (port, calls):
            result = execute(
                "--port", str(port), "--loaded", "--ask", "test/model", question="Privé"
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["answer"], "Ça marche.")
        self.assertEqual(calls[-1][-1]["messages"][0]["content"], "Privé")
        self.assertNotIn("Priv", result.stdout)

    def test_incomplete(self):
        with endpoint(inventory()) as (port, _):
            result = execute("--port", str(port), "--ask", "missing", question="secret")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout), {"error": "unavailable"})
        self.assertNotIn("secret", result.stderr)

    def test_requires_an_explicit_engine(self):
        self.assertEqual(execute().returncode, 2)
        self.assertEqual(execute("--port", "85", "--cpu", "a", "path").returncode, 2)
        self.assertEqual(execute("--cpu", "a", "path", "--loaded").returncode, 2)

    def test_exclude_non_text_models(self):
        with endpoint(
            inventory(
                {
                    "id": "a",
                    "status": {"value": "loaded"},
                    "capabilities": {"text": False},
                },
                {
                    "id": "b",
                    "status": {"value": "loaded"},
                    "capabilities": {"text": True},
                },
                {"id": "c", "status": {"value": "loaded", "failed": True}},
            )
        ) as (port, _):
            self.assertEqual(Engine(port, require_loaded=True).models(), ["b"])


if __name__ == "__main__":
    unittest.main()
