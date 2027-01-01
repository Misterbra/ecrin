"""The CLI can use the same local server as a larger application."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from runtime.test_client import endpoint, READY, ANSWER, LOADED, inventory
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
    def test_partition_is_explicit_and_native_only(self):
        for args in (("--cpu", "a", "path"), ("--port", "8000")):
            result = execute(*args, "--partition", "block", "0", "12")
            self.assertEqual(result.returncode, 2)
            self.assertIn("requires --native", result.stderr)
        for plan in (("bad", "1", "2"), ("ffn", "a", "2"), ("block", "0", "-1")):
            result = execute("--native", "test", "path", "--partition", *plan)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)

    def test_prompt_batch_requires_partition_and_supported_size(self):
        no_split = execute("--native", "model", "unused", "--prompt-batch", "8")
        self.assertEqual(no_split.returncode, 2)
        self.assertIn("requires --partition", no_split.stderr)
        split = ("--native", "model", "unused", "--partition", "block", "0", "1")
        for size in ("0", "1", "3", "12", "17"):
            result = execute(*split, "--prompt-batch", size)
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid choice", result.stderr)
        result = execute(*split, "--prompt-batch", "16")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Check the port", result.stderr)

    def test_native_mode_requires_a_valid_local_checkpoint(self):
        for other in (
            ("--cpu", "other", "path"),
            ("--loaded",),
            ("--transformers-server",),
            ("--port", "8000"),
            (),
        ):
            result = execute("--native", "model", "absent", *other)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("unrecognized arguments", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_list(self):
        with endpoint(READY) as (port, _):
            result = execute("--port", str(port))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"models": ["test/model"]})

    def test_transformers_lists_canonical_revisions_only_when_requested(self):
        default = "org/a"
        other = "org/b@release-1"
        rows = inventory({"id": default}, {"id": other})
        with endpoint(rows, rows) as (port, _):
            standard = execute("--port", str(port))
            result = execute("--port", str(port), "--transformers-server")
        self.assertEqual(json.loads(standard.stdout)["models"], [default, other])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["models"], [default + "@main", other]
        )

    def test_transformers_requests_the_exact_returned_revision(self):
        ids = ("org/a@main", "org/b@release-1")
        rows = inventory({"id": "org/a"}, {"id": ids[1]})
        first, second = [dict(ANSWER, model=name) for name in ids]
        with endpoint(rows, rows, first, rows, second, rows, first) as (port, calls):
            result = execute(
                "--port", str(port), "--transformers-server", "--check-switch", *ids
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["identity"], "server_reported")
        sent = [body["model"] for method, _, body in calls if method == "POST"]
        self.assertEqual(sent, [*ids, ids[0]])

    def test_transformers_does_not_accept_a_revision_switch(self):
        rows = inventory({"id": "org/a"}, {"id": "org/b"})
        for name in ("org/a", "org/b@main", "org/a@other"):
            with endpoint(rows, dict(ANSWER, model=name)) as (port, _):
                result = execute(
                    "--port",
                    str(port),
                    "--transformers-server",
                    "--ask",
                    "org/a@main",
                    question="Test",
                )
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(result.stdout), {"error": "invalid"})
        with endpoint(rows, dict(ANSWER, model="org/a@main")) as (port, _):
            result = execute("--port", str(port), "--ask", "org/a", question="Test")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout), {"error": "invalid"})

    def test_transformers_canonical_list_is_bounded_and_unique(self):
        rows = inventory(
            *(
                {"id": name}
                for name in (
                    "org/a",
                    "org/a@main",
                    "@main",
                    "org/b@",
                    "x" * 256,
                    "org/c@dev",
                )
            )
        )
        with endpoint(rows) as (port, _):
            result = execute("--port", str(port), "--transformers-server")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["models"], ["org/a@main", "org/c@dev"]
        )

    def test_transformers_requires_server_mode(self):
        for args in (["--cpu", "a", "path"], ["--port", "85", "--loaded"]):
            self.assertEqual(execute(*args, "--transformers-server").returncode, 2)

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

    def test_round_trip_hides_prompt_answers_and_identifiers(self):
        names = ("private-a", "private-b")
        both = inventory(*({"id": key} for key in names))
        first = dict(ANSWER, model=names[0])
        second = dict(ANSWER, model=names[1])
        with endpoint(both, both, first, both, second, both, first) as (port, calls):
            result = execute("--port", str(port), "--check-switch", *names)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["sequence"], ["A", "B", "A"])
        self.assertEqual(report["identity"], "server_reported")
        self.assertIs(report["repeat_equal"], True)
        self.assertEqual(report["truncated"], [False, False, False])
        sent = [body for method, _, body in calls if method == "POST"]
        self.assertEqual([body["model"] for body in sent], [*names, names[0]])
        self.assertEqual(len({body["messages"][0]["content"] for body in sent}), 1)
        for private in (*names, "marche", sent[0]["messages"][0]["content"]):
            self.assertNotIn(private, result.stdout + result.stderr)

    def test_round_trip_requires_an_explicit_server_id(self):
        both = inventory({"id": "a"}, {"id": "b"})
        for answer, code in [
            ({"choices": ANSWER["choices"]}, "unconfirmed"),
            (dict(ANSWER, model="b"), "invalid"),
        ]:
            with endpoint(both, both, answer) as (port, calls):
                result = execute("--port", str(port), "--check-switch", "a", "b")
                self.assertEqual(result.returncode, 1)
                self.assertEqual(
                    json.loads(result.stdout), {"error": code, "step": "A1"}
                )
                self.assertEqual(len(calls), 3)

    def test_round_trip_stops_if_a_model_disappears(self):
        both = inventory(LOADED, dict(LOADED, id="b"))
        with endpoint(both, both, ANSWER, READY) as (port, calls):
            result = execute(
                "--port", str(port), "--loaded", "--check-switch", "test/model", "b"
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            json.loads(result.stdout), {"error": "unavailable", "step": "B"}
        )
        self.assertEqual([m for m, _, _ in calls], ["GET", "GET", "POST", "GET"])

    def test_preflight_sends_no_prompt_to_an_incomplete_pair(self):
        with endpoint(READY) as (port, calls):
            result = execute(
                "--port", str(port), "--check-switch", "test/model", "missing"
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            json.loads(result.stdout), {"error": "unavailable", "step": "inventory"}
        )
        self.assertEqual(calls, [("GET", "/v1/models", None)])

    def test_duplicate_ids_and_duplicate_files_are_rejected(self):
        with endpoint() as (port, calls):
            result = execute("--port", str(port), "--check-switch", "a", "a")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])
        with tempfile.TemporaryDirectory() as root:
            for name in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            ):
                (Path(root) / name).write_bytes(b"{}")
            result = execute(
                "--cpu", "a", root, "--cpu", "b", root, "--check-switch", "a", "b"
            )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            json.loads(result.stdout), {"error": "same_file", "step": "inventory"}
        )
        self.assertNotIn(root, result.stdout + result.stderr)

    def test_round_trip_marks_truncation_and_changed_text(self):
        both = inventory({"id": "a"}, {"id": "b"})
        first = dict(ANSWER, model="a")
        second = dict(ANSWER, model="b")
        last = {
            "model": "a",
            "choices": [
                {"message": {"content": "something else"}, "finish_reason": "length"}
            ],
        }
        with endpoint(both, both, first, both, second, both, last) as (port, _):
            result = execute("--port", str(port), "--check-switch", "a", "b")
        self.assertEqual(result.returncode, 0)
        data = json.loads(result.stdout)
        self.assertIs(data["repeat_equal"], False)
        self.assertEqual(data["truncated"], [False, False, True])
        self.assertNotIn("something else", result.stdout)

    def test_switch_and_question_are_mutually_exclusive(self):
        result = execute("--port", "8000", "--ask", "a", "--check-switch", "a", "b")
        self.assertEqual(result.returncode, 2)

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
