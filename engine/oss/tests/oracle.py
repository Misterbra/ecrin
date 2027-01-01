"""Témoin indépendant, NumPy f64, séquence entière recalculée par couche."""

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Shape:
    width: int
    layers: int
    vocab: int
    heads: int
    groups: int
    head: int
    inner: int
    experts: int
    selected: int
    window: int
    capacity: int


TINY = Shape(32, 4, 256, 4, 2, 16, 64, 4, 2, 8, 128)
FULL = Shape(2880, 36, 201088, 64, 8, 64, 2880, 128, 4, 128, 131072)


def shapes(g):
    d, q, k = g.width, g.heads * g.head, g.groups * g.head
    e, h = g.experts, g.inner
    yield "embedding.weight", "BF16", (g.vocab, d)
    yield "norm.scale", "F32", (d,)
    yield "unembedding.weight", "BF16", (g.vocab, d)
    for i in range(g.layers):
        p = f"block.{i}."
        yield p + "attn.norm.scale", "F32", (d,)
        yield p + "attn.sinks", "BF16", (g.heads,)
        yield p + "attn.qkv.weight", "BF16", (q + 2 * k, d)
        yield p + "attn.qkv.bias", "BF16", (q + 2 * k,)
        yield p + "attn.out.weight", "BF16", (d, q)
        yield p + "attn.out.bias", "BF16", (d,)
        yield p + "mlp.norm.scale", "F32", (d,)
        yield p + "mlp.gate.weight", "BF16", (e, d)
        yield p + "mlp.gate.bias", "BF16", (e,)
        for n, rows, cols in [(1, 2 * h, d), (2, d, h)]:
            yield p + f"mlp.mlp{n}_weight.blocks", "U8", (e, rows, cols // 32, 16)
            yield p + f"mlp.mlp{n}_weight.scales", "U8", (e, rows, cols // 32)
            yield p + f"mlp.mlp{n}_bias", "BF16", (e, rows)


def sample(seed=966, shape=TINY):
    assert shape == TINY
    rng = np.random.default_rng(seed)
    tensors = {}
    for name, ty, dims in shapes(shape):
        if ty == "F32":
            data = rng.uniform(0.9, 1.1, dims).astype("<f4")
        elif ty == "U8":
            lo, hi = (120, 124) if name.endswith("scales") else (0, 256)
            data = rng.integers(lo, hi, dims, dtype=np.uint8)
        else:
            width = 0.35 if name.endswith(("weight", "sinks")) else 0.12
            bits = rng.uniform(-width, width, dims).astype("<f4").view("<u4")
            data = (bits >> 16).astype("<u2")
        tensors[name] = data
    return tensors


def rope(x):
    length, _, width = x.shape
    f = width // 2
    i = np.arange(f)
    base = 150000

    def cutoff(c):
        return f * math.log(4096 / (math.tau * c)) / math.log(base)

    blend = np.clip((i - cutoff(32)) / (cutoff(1) - cutoff(32)), 0, 1)
    w = np.power(float(base), -i / f) * (1 - blend + blend / 32)
    phase = np.outer(np.arange(length), w)[:, None, :]
    z = (x[:, :, :f] + 1j * x[:, :, f:]) * np.exp(1j * phase) * (1 + math.log(32) / 10)
    return np.concatenate([z.real, z.imag], axis=2)


def assess(raw, prompt, g=TINY):
    t = {}
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for key, val in raw.items():
        if val.dtype == np.uint16:
            t[key] = (val.astype("<u4") << 16).view("<f4").astype(float)
        elif key.endswith(".blocks"):
            scale = raw[key[:-7] + ".scales"].astype(np.int32) - 127
            codes = np.stack((val & 15, val >> 4), -1).reshape(*val.shape[:-1], 32)
            mag = np.ldexp(lut[codes & 7], scale[..., None])
            t[key[:-7]] = np.where(codes < 8, mag, -mag).reshape(*codes.shape[:2], -1)
        elif val.dtype != np.uint8:
            t[key] = val.astype(float)

    def norm(x, name):
        return (x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)) * t[name + ".scale"]

    def linear(x, p):
        return x @ t[p + ".weight"].T + t[p + ".bias"]

    def soft(x):
        val = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return val / val.sum(-1, keepdims=True)

    seq = t["embedding.weight"][list(prompt)]
    count = len(prompt)
    routes = []
    for layer in range(g.layers):
        a = f"block.{layer}.attn."
        m = f"block.{layer}.mlp."
        row = linear(norm(seq, a + "norm"), a + "qkv")
        split = g.heads * g.head
        q, k, v = np.split(row, [split, split + g.head * g.groups], axis=-1)
        q = rope(q.reshape(count, g.heads, g.head))
        k = rope(k.reshape(count, g.groups, g.head)).repeat(g.heads // g.groups, 1)
        v = v.reshape(count, g.groups, g.head).repeat(g.heads // g.groups, 1)
        similarity = np.einsum("qhd,khd->qhk", q, k) / math.sqrt(g.head)
        lag = np.arange(count)[:, None] - np.arange(count)[None, :]
        visible = (lag >= 0) & ((layer % 2 == 1) | (lag < g.window))
        masked = np.where(visible[:, None, :], similarity, -np.inf)
        penalty = np.broadcast_to(t[a + "sinks"][None, :, None], (count, g.heads, 1))
        weights = soft(np.concatenate([masked, penalty], axis=-1))[:, :, :-1]
        grouped = np.einsum("qhk,khd->qhd", weights, v).reshape(count, -1)
        seq = seq + linear(grouped, a + "out")
        x = norm(seq, m + "norm")
        scores = linear(x, m + "gate")
        ids = np.argsort(-scores, kind="stable")[:, : g.selected]
        routes.append(ids)
        coeffs = soft(np.take_along_axis(scores, ids, axis=1))
        for expert in range(g.experts):
            intermediates = x @ t[m + "mlp1_weight"][expert].T + t[m + "mlp1_bias"][expert]
            gate = intermediates[:, 0::2].clip(max=7)
            up = intermediates[:, 1::2].clip(-7, 7)
            out = gate * (up + 1) / (1 + np.exp(-1.702 * gate))
            contribution = out @ t[m + "mlp2_weight"][expert].T + t[m + "mlp2_bias"][expert]
            seq += contribution * (coeffs * (ids == expert)).sum(1, keepdims=True)
    return norm(seq, "norm") @ t["unembedding.weight"].T, np.stack(routes, 1)


if __name__ == "__main__":
    for dims in (TINY, FULL):
        tab = list(shapes(dims))
        sz = sum(math.prod(d) * {"U8": 1, "BF16": 2, "F32": 4}[ty] for _, ty, d in tab)
        print(dims.width, len(tab), sz)
    for r in (966, 21, 591):
        data = sample(r)
        scores, routes = assess(data, [1, 2, 3])
        print(r, scores.argmax(-1).tolist(), routes[-1].tolist())
