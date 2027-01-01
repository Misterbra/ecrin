"""Sanity checks for local model selection. No optional library required."""

from pathlib import Path
import tempfile
import unittest

from runtime.cpu import LocalCPU
from runtime.local import EngineError


class TestCPU(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def test_only_explicit_local_folders(self):
        for config in (
            {},
            {"x": self.directory / "missing"},
            {"a": self.directory},
            {"test": "https://example.org/model"},
            {"a\nb": self.directory},
        ):
            with self.assertRaises(ValueError):
                LocalCPU(config)

    def test_no_model_substitution(self):
        for file in (
            "model.safetensors",
            "tokenizer.json",
            "config.json",
            "tokenizer_config.json",
        ):
            (self.directory / file).write_bytes(b"{}")
        cpu = LocalCPU({"alpha": self.directory, "beta": self.directory})
        self.assertEqual(cpu.models(), ["alpha", "beta"])
        with self.assertRaisesRegex(EngineError, "unavailable"):
            cpu.ask("alph", "hello")
        with self.assertRaisesRegex(EngineError, "input"):
            cpu.ask("alpha", "  ")

    def test_weight_budget_is_explicit(self):
        for file in (
            "model.safetensors",
            "tokenizer.json",
            "config.json",
            "tokenizer_config.json",
        ):
            (self.directory / file).write_bytes(b"{}")
        with self.assertRaises(ValueError):
            LocalCPU({"alpha": self.directory}, max_bytes=1)

    def test_torch_pickle_is_never_an_alternative(self):
        for file in (
            "pytorch_model.bin",
            "tokenizer.json",
            "config.json",
            "tokenizer_config.json",
        ):
            (self.directory / file).write_bytes(b"{}")
        with self.assertRaises(ValueError):
            LocalCPU({"alpha": self.directory})


if __name__ == "__main__":
    unittest.main()
