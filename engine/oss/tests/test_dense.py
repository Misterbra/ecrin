"""Exercise the native BF16 decoder without downloading a model."""

import ctypes as c
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from runtime.dense import (  # noqa: E402
    Blob,
    DenseSession,
    PROFILES,
    load_library,
    available_variants,
)


def fixture(spec):
    rng = np.random.default_rng(952)
    values, raw = {}, {}
    for key, shape in spec.shapes().items():
        data = rng.standard_normal(shape).astype(np.float32) * np.float32(0.06)
        if "norm" in key:
            data += 1
        raw[key] = (data.view(np.uint32) >> 16).astype("<u2")
        values[key] = (raw[key].astype(np.uint32) << 16).view(np.float32)
    return raw, values


def inputs(raw):
    return {key: Blob(value.ctypes.data, value.nbytes) for key, value in raw.items()}


def reference(spec, weights, tokens):
    """Independent, full-sequence attention in NumPy. No native KV cache."""
    d, t = spec.width, len(tokens)
    assert d == 128 and spec.groups == 1
    x = weights["model.embed_tokens.weight"][tokens].astype(np.float64)
    angle = np.outer(np.arange(t), spec.theta ** (-np.arange(32) / 32))
    cosine, sine = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]

    def norm(a, scale):
        return a * scale / np.sqrt((a * a).mean(axis=-1, keepdims=True) + spec.eps)

    def rotate(a):
        u, v = np.split(a.reshape(t, -1, 64), 2, axis=-1)
        return np.concatenate([u * cosine - v * sine, v * cosine + u * sine], axis=-1)

    for layer in range(spec.layers):
        prefix = f"model.layers.{layer}."
        params = {
            k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)
        }
        h = norm(x, params["input_layernorm.weight"])

        def proj(kind):
            key = "self_attn." + kind + "_proj."
            return h @ params[key + "weight"].T + params.get(key + "bias", 0)

        q, k, v = rotate(proj("q")), rotate(proj("k")), proj("v")
        scores = np.einsum("ihd,jd->hij", q, k[:, 0]) / 8.0
        scores[:, np.triu_indices(t, k=1)[0], np.triu_indices(t, k=1)[1]] = -np.inf
        prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        a = (prob @ v).transpose(1, 0, 2).reshape(t, d)
        x += a @ params["self_attn.o_proj.weight"].T
        h = norm(x, params["post_attention_layernorm.weight"])
        gate = h @ params["mlp.gate_proj.weight"].T
        up = h @ params["mlp.up_proj.weight"].T
        x += (gate / (1 + np.exp(-gate)) * up) @ params["mlp.down_proj.weight"].T
    return (
        norm(x, weights["model.norm.weight"]) @ weights["model.embed_tokens.weight"].T
    )


class Dense(unittest.TestCase):
    def test_comparison_requires_exact_prompt_and_output(self):
        from check_trained import matches

        row = {"prompt": [0, 1], "generated": [3, 2], "answer": "Example"}
        self.assertTrue(matches([row], [row]))
        self.assertFalse(matches([], []))
        for change in ({"prompt": [1]}, {"generated": [3]}, {"answer": "Different"}):
            self.assertFalse(matches([row], [row | change]))
        self.assertFalse(matches([row], [row, row]))

    def test_prefill_cached_decode_and_reset(self):
        for variant in available_variants():
            lib = load_library(variant=variant)
            for profile in (3, 4):
                spec = PROFILES[profile]
                raw, weights = fixture(spec)
                ids = [8, 24, 77, 9, 8, 140, 0, 255, 18, 19, 20, 10, 76]
                expected = reference(spec, weights, ids)
                for sizes in ([1] * 13, [13], [4, 5, 3, 1]):
                    with self.subTest(variant=variant, profile=profile, sizes=sizes):
                        session = DenseSession(lib, spec, inputs(raw), len(ids), 1.1)
                        self.assertEqual(session.position, 0)
                        start = 0
                        for size in sizes:
                            end = start + size
                            token = session.evaluate(ids[start:end])
                            self.assertEqual(session.position, end)
                            logits = session.scores()
                            np.testing.assert_allclose(
                                logits, expected[end - 1], atol=2e-5, rtol=3e-5
                            )
                            penalized = expected[end - 1].copy()
                            for prev in set(ids[:end]):
                                penalized[prev] *= (
                                    1.1 if penalized[prev] < 0 else 1 / 1.1
                                )
                            self.assertEqual(token, int(np.argmax(penalized)))
                            start = end
                        with self.assertRaises(ValueError):
                            session.evaluate([1])
                        self.assertEqual(session.position, len(ids))
                        session.reset()
                        self.assertEqual(session.position, 0)
                        session.evaluate([ids[0]])
                        np.testing.assert_allclose(
                            session.scores(), expected[0], atol=2e-5, rtol=3e-5
                        )

    def test_native_boundaries(self):
        lib = load_library()
        spec = PROFILES[4]
        raw, _ = fixture(spec)
        table = inputs(raw)
        for key in (
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.k_proj.bias",
        ):
            broken = table.copy()
            part = broken[key]
            broken[key] = Blob(part.data, part.size - 2)
            with self.assertRaises(ValueError):
                DenseSession(lib, spec, broken, 3)
        for cap in (0, 2049):
            with self.assertRaises(ValueError):
                DenseSession(lib, spec, table, cap)
        live = DenseSession(lib, spec, table, 3)
        for tokens in ([], [-1], [True], [256], [0, 1, 2, 3], [2**32]):
            with self.assertRaises(ValueError):
                live.evaluate(tokens)
        self.assertEqual(live.position, 0)
        self.assertLess(lib.oss_dense_eval(live.space, (c.c_uint32 * 2)(0, 256), 2), 0)
        self.assertEqual(live.position, 0)
        self.assertGreaterEqual(live.evaluate([1, 2, 3]), 0)
        self.assertLess(lib.oss_dense_eval(live.space, (c.c_uint32 * 1)(1), 1), 0)
        self.assertEqual(live.position, 3)

    def test_nonfinite_data_invalidates_session(self):
        spec = PROFILES[3]
        raw, _ = fixture(spec)
        raw["model.layers.0.mlp.up_proj.weight"][0, 0] = 0x7FC0
        live = DenseSession(load_library(), spec, inputs(raw), 16)
        with self.assertRaises(ArithmeticError):
            live.evaluate([1])
        with self.assertRaises(ArithmeticError):
            live.reset()


if __name__ == "__main__":
    unittest.main()
