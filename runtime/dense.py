"""Native BF16 decoder. Python owns the mapped file and the session arena."""

from contextlib import ExitStack, suppress
import ctypes as c
import mmap
import os
from dataclasses import dataclass
from pathlib import Path
import sys

from engine.oss.dylib import BUILD, native
from engine.oss.host.checkpoint import local_file, local_root, read_header, read_json
from .cpu import LocalCheckpoints
from .local import EngineError, _model, _text


@dataclass(frozen=True)
class Profile:
    code: int
    width: int
    layers: int
    vocab: int
    groups: int
    hidden: int
    bias: bool

    @property
    def theta(self):
        return 1_000_000 if self.bias else 100_000

    @property
    def eps(self):
        return 1e-6 if self.bias else 1e-5

    def shapes(self):
        d, k, h = self.width, self.groups * 64, self.hidden
        table = {
            "model.embed_tokens.weight": (self.vocab, d),
            "model.norm.weight": (d,),
        }
        for i in range(self.layers):
            layer = f"model.layers.{i}."
            attn = layer + "self_attn."
            table[layer + "input_layernorm.weight"] = (d,)
            table[attn + "q_proj.weight"] = (d, d)
            table[attn + "k_proj.weight"] = (k, d)
            table[attn + "v_proj.weight"] = (k, d)
            table[attn + "o_proj.weight"] = (d, d)
            table[layer + "post_attention_layernorm.weight"] = (d,)
            table[layer + "mlp.gate_proj.weight"] = (h, d)
            table[layer + "mlp.up_proj.weight"] = (h, d)
            table[layer + "mlp.down_proj.weight"] = (d, h)
            if self.bias:
                table[attn + "q_proj.bias"] = (d,)
                table[attn + "k_proj.bias"] = (k,)
                table[attn + "v_proj.bias"] = (k,)
        return table


# Codes match dense_shapes in engine/oss/dense.h. The last two profiles
# are small deterministic fixtures, never selected by the checkpoint loader.
PROFILES = {
    1: Profile(1, 576, 30, 49152, 3, 1536, False),
    2: Profile(2, 896, 24, 151936, 2, 4864, True),
    3: Profile(3, 128, 2, 256, 1, 192, False),
    4: Profile(4, 128, 2, 256, 1, 192, True),
}


class Blob(c.Structure):
    _fields_ = [("data", c.c_void_p), ("size", c.c_uint64)]


def available_variants(directory=BUILD):
    variants = ["scalar"]
    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:
        return variants
    if (
        __cpu_features__.get("AVX2")
        and (Path(directory) / native("ecrin_oss_avx2")).is_file()
    ):
        variants.append("avx2")
    return variants


def load_library(directory=BUILD, variant=None):
    if sys.byteorder != "little" or c.sizeof(c.c_void_p) != 8:
        raise RuntimeError("The native backend requires little-endian 64-bit Python")
    choices = available_variants(directory)
    variant = variant or choices[-1]
    if variant not in choices:
        raise ValueError("Unsupported CPU variant")
    suffix = "_avx2" if variant == "avx2" else ""
    file = Path(directory).resolve(strict=True) / native("ecrin_oss" + suffix)
    if not file.is_file() or file.is_symlink():
        raise OSError("Build the native library first")
    lib = c.CDLL(str(file))
    u, z, p = c.c_uint32, c.c_uint64, c.c_void_p
    for name, args, result in (
        ("memory", [u, u], z),
        ("open", [p, z, u, u, c.POINTER(Blob), u, c.c_float], c.c_int),
        ("position", [p], u),
        ("reset", [p], c.c_int),
        ("eval", [p, c.POINTER(u), u], c.c_int),
        ("logits", [p], c.POINTER(c.c_float)),
    ):
        fn = getattr(lib, "oss_dense_" + name)
        fn.argtypes = args
        fn.restype = result
    return lib


class DenseSession:
    """Single sequence. The caller must own the buffers for its entire life."""

    def __init__(self, lib, spec, parts, capacity, penalty=1.0):
        if type(capacity) is not int or not 1 <= capacity <= 2048:
            raise ValueError("Context out of range")
        shapes = spec.shapes()
        if spec != PROFILES.get(spec.code) or parts.keys() != shapes.keys():
            raise ValueError("Unexpected tensor layout")
        self.lib = lib
        self.spec = spec
        self.capacity = capacity
        needed = lib.oss_dense_memory(spec.code, capacity)
        if not 0 < needed <= 128 * 1024**2:
            raise ValueError("Invalid arena size")
        self.space = (c.c_uint64 * ((needed + 7) // 8))()
        table = (Blob * len(shapes))(*(parts[key] for key in shapes))
        rc = lib.oss_dense_open(
            self.space, needed, spec.code, capacity, table, len(table), penalty
        )
        if rc:
            raise ValueError("The native library rejected the weight table")

    @property
    def position(self):
        return self.lib.oss_dense_position(self.space)

    def evaluate(self, ids):
        if (
            not ids
            or len(ids) > self.capacity - self.position
            or any(
                type(idx) is not int or not 0 <= idx < self.spec.vocab for idx in ids
            )
        ):
            raise ValueError("Bad token or context length")
        tokens = (c.c_uint32 * len(ids))(*ids)
        best = self._step(tokens)
        if best < 0:
            raise ArithmeticError("Native inference failed")
        return best

    def _step(self, tokens):
        return self.lib.oss_dense_eval(self.space, tokens, len(tokens))

    def scores(self):
        import numpy as np

        data = self.lib.oss_dense_logits(self.space)
        if not data:
            raise ArithmeticError("No current logits")
        return np.ctypeslib.as_array(data, shape=(self.spec.vocab,)).copy()

    def reset(self):
        if self.lib.oss_dense_reset(self.space) != 0:
            raise ArithmeticError("No usable native session")


def profile_for(config):
    """Match the two tested architectures. A file size is not a model identity."""
    arch = config.get("model_type")
    if arch not in ("llama", "qwen2"):
        raise ValueError("Unsupported architecture")
    spec = PROFILES[1 if arch == "llama" else 2]
    required = dict(
        architectures=["Qwen2ForCausalLM" if spec.bias else "LlamaForCausalLM"],
        vocab_size=spec.vocab,
        hidden_size=spec.width,
        num_hidden_layers=spec.layers,
        num_attention_heads=spec.width // 64,
        num_key_value_heads=spec.groups,
        intermediate_size=spec.hidden,
        rope_theta=spec.theta,
        rms_norm_eps=spec.eps,
        hidden_act="silu",
        tie_word_embeddings=True,
        eos_token_id=151645 if spec.bias else 2,
    )
    for k, v in required.items():
        if config.get(k) != v or (type(v) is bool and config[k] is not v):
            raise ValueError("Unsupported architecture or token layout")
    context = config.get("max_position_embeddings")
    if (
        type(context) is not int
        or context < 2048
        or config.get("head_dim", 64) != 64
        or config.get("attention_bias", spec.bias) is not spec.bias
        or config.get("mlp_bias", False) is not False
        or config.get("rope_interleaved", False) is not False
        or config.get("use_sliding_window", False) is not False
        or config.get("rope_scaling") is not None
        or config.get("quantization_config") is not None
    ):
        raise ValueError("Unsupported attention or weight configuration")
    return spec


def inspect_weights(folder, stream):
    spec = profile_for(read_json(folder / "config.json"))
    size = os.fstat(stream.fileno()).st_size
    if not 0 < size <= 1024**3:
        raise ValueError("Weight budget exceeded")
    parts = read_header(stream, 0, spec.shapes(), size)
    return spec, parts


def get_tokenizer(folder, spec):
    from tokenizers import Tokenizer

    cfg = read_json(folder / "tokenizer_config.json")
    if cfg.get("eos_token") != "<|im_end|>":
        raise ValueError("Unexpected end token")
    limit = 32 * 1024**2
    with local_file(folder / "tokenizer.json") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Tokenizer too large")
    try:
        tokenizer = Tokenizer.from_buffer(raw)
    except Exception as exc:
        raise ValueError("Unsupported tokenizer") from exc
    start = 151644 if spec.bias else 1
    if (
        tokenizer.token_to_id("<|im_start|>") != start
        or tokenizer.token_to_id("<|im_end|>") != start + 1
        or tokenizer.get_vocab_size() > spec.vocab
    ):
        raise ValueError("Tokenizer does not match model")
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


class NativeModel:
    """Map one immutable checkpoint and keep its file alive until close()."""

    def __init__(self, path, lib, *, plan=None):
        import numpy as np

        self.path = path
        with ExitStack() as stack:
            f = stack.enter_context(local_file(path / "model.safetensors"))
            self.spec, parts = inspect_weights(path, f)
            self.tokenizer = get_tokenizer(path, self.spec)
            self.stop_ids = (151645, 151643) if self.spec.bias else (2,)
            penalty = 1.1 if self.spec.bias else 1.0
            if plan is not None:
                from .peer import partitioned

                self.session = stack.enter_context(
                    partitioned(path, f, self.spec, parts, lib, plan, 2048, penalty)
                )
            else:
                mapping = stack.enter_context(
                    mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                )
                address = np.frombuffer(mapping, dtype=np.uint8).ctypes.data
                blobs = {
                    part.name: Blob(address + part.offset, part.size) for part in parts
                }
                self.session = DenseSession(lib, self.spec, blobs, 2048, penalty)
            self._resources = stack.pop_all()

    def close(self):
        self.session.space = None
        self._resources.close()

    def prompt(self, question):
        # Reproduce the two checkpoints' default single-turn chat formats.
        # Never execute code or template expressions from a model directory.
        system = (
            "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
            if self.spec.bias
            else "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
        )
        text = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        )
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def generate(self, question, limit=96):
        ids = self.prompt(question)
        if not ids or not 1 <= limit <= 96 or len(ids) + limit > self.session.capacity:
            raise EngineError("input")
        self.session.reset()
        tokens = []
        for _ in range(limit):
            token = self.session.evaluate(ids)
            tokens.append(token)
            if token in self.stop_ids:
                break
            ids = [token]
        return tokens


class DenseCPU(LocalCheckpoints):
    """C inference only. No fallback to a framework or network service."""

    def __init__(self, models, *, directory=BUILD, variant=None, plan=None):
        super().__init__(models)
        for folder in self.paths.values():
            with local_file(local_root(folder) / "model.safetensors") as f:
                spec, _ = inspect_weights(folder, f)
                if plan is not None:
                    plan.validate(spec)
        self.plan = plan
        self.lib = load_library(directory, variant)

    def _release(self):
        if self._active is not None:
            active = self._active
            self._active = None
            active[1].close()

    def close(self):
        with self._lock:
            self._release()

    def _activate(self, name):
        if self._active is None or self._active[0] != name:
            self._release()
            self._active = (
                name,
                NativeModel(self.paths[name], self.lib, plan=self.plan),
            )
        return self._active[1]

    def ask(self, model, question):
        if not _model(model) or not _text(question, 8192):
            raise EngineError("input")
        if model not in self.paths:
            raise EngineError("unavailable")
        with self._lock:
            try:
                native_model = self._activate(model)
                tokens = native_model.generate(question)
                answer = native_model.tokenizer.decode(tokens, skip_special_tokens=True)
                truncated = tokens[-1] not in native_model.stop_ids
            except EngineError:
                raise
            except (
                ArithmeticError,
                EOFError,
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
            ):
                # A dead peer can fail again while closing a broken pipe.
                # Always discard its state and expose only a stable error.
                with suppress(EOFError, OSError, RuntimeError):
                    self._release()
                raise EngineError(
                    "split" if self.plan is not None else "unsupported"
                ) from None
        if not _text(answer, 65536):
            raise EngineError("invalid")
        return {"model": model, "answer": answer, "truncated": truncated}
