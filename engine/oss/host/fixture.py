"""Écrit deux parties Safetensors synthétiques pour le témoin du moteur C."""

import json
from pathlib import Path
import struct
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "target/oss-reader"
if not __package__:
    sys.path.insert(0, str(HERE.parents[2]))
from engine.oss.tests.oracle import sample  # noqa: E402


MINI_CONFIG = {
    "num_hidden_layers": 4,
    "num_experts": 4,
    "experts_per_token": 2,
    "vocab_size": 256,
    "hidden_size": 32,
    "intermediate_size": 64,
    "swiglu_limit": 7.0,
    "head_dim": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "sliding_window": 8,
    "initial_context_length": 4096,
    "rope_theta": 150000,
    "rope_scaling_factor": 32.0,
    "rope_ntk_alpha": 1,
    "rope_ntk_beta": 32,
}


def packed(header, payload):
    header = header + b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + payload


def make_fixture(directory, seed=966):
    tensors = sample(seed)
    dtypes, index = {}, {}
    total = 0
    for part in range(2):
        filename = f"model--{part + 1:05d}-of-00002.safetensors"
        header = {"__metadata__": {"format": "pt"}}
        payload = bytearray()
        # L'ordre physique diffère du JSON, de l'index et du tableau C.
        for name in sorted(tensors, reverse=True)[part::2]:
            data = tensors[name]
            if name.endswith("norm.scale"):
                data = tensors[name] = (data.view("<u4") >> 16).astype("<u2")
            dtype = "U8" if data.itemsize == 1 else "BF16"
            dtypes[name] = (
                "FP4" if name.endswith(".blocks") else "UE8" if name.endswith(".scales") else dtype
            )
            index[name] = filename
            start = len(payload)
            payload.extend(data.tobytes())
            header[name] = dict(dtype=dtype, shape=data.shape, data_offsets=[start, len(payload)])
        total += len(payload)
        with (directory / filename).open("xb") as f:
            f.write(packed(json.dumps(header, sort_keys=True).encode(), payload))
    for filename, obj in [
        ("config.json", MINI_CONFIG),
        ("dtypes.json", dtypes),
        ("model.safetensors.index.json", dict(metadata=dict(total_size=total), weight_map=index)),
    ]:
        with (directory / filename).open("x", encoding="utf-8") as f:
            json.dump(obj, f, sort_keys=True)
    return tensors


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(dir=WORK, prefix="mini-"))
    make_fixture(folder)
    print(folder)
