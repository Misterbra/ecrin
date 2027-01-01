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

    def test_dropped_worker_cleanup_cannot_hide_original_error(self):
        from runtime.dense import DenseCPU
        from unittest.mock import patch, Mock
        import threading

        worker = Mock()
        worker.generate.side_effect = EOFError("closed worker")
        worker.close.side_effect = OSError("closed pipe")
        engine = object.__new__(DenseCPU)
        engine._active = ("x", worker)
        engine._lock = threading.Lock()
        engine.paths = {"x": self.directory}
        engine.plan = object()
        with patch.object(LocalCPU, "_activate", side_effect=AssertionError):
            with self.assertRaisesRegex(EngineError, "split"):
                engine.ask("x", "Test")
        self.assertIsNone(engine._active)
        worker.close.assert_called_once()
        engine.close()

    def test_native_config_only_accepts_supported_models(self):
        from runtime.dense import profile_for

        config = dict(
            model_type="qwen2",
            vocab_size=151936,
            hidden_size=896,
            num_hidden_layers=24,
            num_attention_heads=14,
            num_key_value_heads=2,
            intermediate_size=4864,
            rope_theta=1000000.0,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=True,
            use_sliding_window=False,
            eos_token_id=151645,
            max_position_embeddings=32768,
            architectures=["Qwen2ForCausalLM"],
        )
        self.assertEqual(profile_for(config).code, 2)
        for option in (
            dict(rope_scaling={"factor": 8}),
            dict(hidden_size=123),
            dict(hidden_act="relu"),
            dict(use_sliding_window=True),
            dict(mlp_bias=True),
            dict(rope_theta=-1),
            dict(model_type="unknown"),
            dict(tie_word_embeddings=False),
            dict(head_dim=128),
            dict(attention_bias=False),
            dict(num_key_value_heads=4),
            dict(eos_token_id=1),
            dict(max_position_embeddings=32),
        ):
            with self.assertRaises(ValueError):
                profile_for(config | option)

    def test_native_never_delegates_to_transformers(self):
        from runtime.dense import DenseCPU
        from unittest.mock import patch

        for file in (
            "model.safetensors",
            "tokenizer.json",
            "config.json",
            "tokenizer_config.json",
        ):
            (self.directory / file).write_bytes(b"{}")
        with patch.object(LocalCPU, "_activate", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                DenseCPU({"bad": self.directory})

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
