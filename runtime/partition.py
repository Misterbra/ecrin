"""Two ways to divide a dense model. No subprocess or device is required here."""

import ctypes as c
from dataclasses import dataclass

from .dense import Blob, PROFILES, DenseSession

U, Z, P = c.c_uint32, c.c_uint64, c.c_void_p
PROMPT_BATCHES = (4, 8, 16)
Callback = c.CFUNCTYPE(c.c_int, U, U, U, U, P, P)


@dataclass(frozen=True)
class Plan:
    mode: str
    first: int
    layers: int
    prompt_batch: int = 4

    @property
    def code(self):
        return {"ffn": 1, "block": 2}[self.mode]

    @property
    def calls_per_tile(self):
        return 1 if self.mode == "block" else self.layers

    def validate(self, spec):
        if (
            self.mode not in ("ffn", "block")
            or type(self.first) is not int
            or type(self.layers) is not int
            or self.first < 0
            or self.layers < 1
            or self.first + self.layers > spec.layers
        ):
            raise ValueError("Invalid layer assignment")
        if (
            type(self.prompt_batch) is not int
            or self.prompt_batch not in PROMPT_BATCHES
        ):
            raise ValueError("Invalid prompt batch")
        return self

    def remote(self, key):
        if not key.startswith("model.layers."):
            return False
        index = int(key.split(".", 3)[2])
        return self.first <= index < self.first + self.layers and (
            self.mode == "block" or ".mlp." in key
        )


def bind_slices(lib):
    for name, args, result in (
        ("memory", [U, U, U, U, U, U], Z),
        ("open", [P, Z, U, U, c.POINTER(Blob), U, c.c_float, U, U, U, U], c.c_int),
        ("eval", [P, c.POINTER(U), U, Callback], c.c_int),
        ("run", [P, U, U, U, U, P, P], c.c_int),
    ):
        fn = getattr(lib, "oss_dense_slice_" + name)
        fn.argtypes = args
        fn.restype = result
        if name in ("memory", "open"):
            wider = getattr(lib, "oss_dense_slice_" + name + "_batched", None)
            if wider is not None:
                wider.argtypes = [*args, U]
                wider.restype = result
    return lib


def _configured(lib, name, plan, *args):
    # Existing libraries and callers retain the original four-position ABI.
    if plan.prompt_batch == 4:
        return getattr(lib, "oss_dense_slice_" + name)(*args)
    wider = getattr(lib, "oss_dense_slice_" + name + "_batched", None)
    if wider is None:
        raise ValueError("Rebuild the native library for wider prompts")
    return wider(*args, plan.prompt_batch)


def arena_bytes(lib, spec, capacity, plan, worker):
    if (
        spec != PROFILES.get(spec.code)
        or type(capacity) is not int
        or not 1 <= capacity <= 2048
        or type(worker) is not bool
    ):
        raise ValueError("Invalid partition settings")
    plan.validate(spec)
    n = _configured(
        lib,
        "memory",
        plan,
        spec.code,
        capacity,
        plan.code,
        plan.first,
        plan.layers,
        worker,
    )
    if not 0 < n <= 128 * 1024**2:
        raise ValueError("Invalid slice size")
    return n


class Slice(DenseSession):
    """Own only assigned tensors. The caller keeps their storage alive."""

    def __init__(
        self,
        lib,
        spec,
        parts,
        capacity,
        plan,
        *,
        worker=False,
        penalty=1.0,
        exchange=None,
    ):
        needed = arena_bytes(lib, spec, capacity, plan, worker)
        names = spec.shapes()
        if parts.keys() != {k for k in names if plan.remote(k) == worker}:
            raise ValueError("Missing or duplicated weights")
        if (worker and exchange is not None) or (not worker and not callable(exchange)):
            raise ValueError("A host requires one synchronous peer")
        self.lib = lib
        self.spec = spec
        self.capacity = capacity
        self.worker = worker
        self.plan = plan
        self.exchange = exchange
        self.space = (c.c_uint64 * ((needed + 7) // 8))()
        table = (Blob * len(names))(*(parts.get(name, Blob()) for name in names))
        rc = _configured(
            lib,
            "open",
            plan,
            self.space,
            needed,
            spec.code,
            capacity,
            table,
            len(table),
            penalty,
            plan.code,
            plan.first,
            plan.layers,
            worker,
        )
        if rc:
            raise ValueError("Native weight ownership check failed")

    def _step(self, tokens):
        if self.worker:
            raise ValueError("Only the host accepts token IDs")

        def forward(pos, layer, batch, elements, src, dst):
            try:
                if (
                    not 1 <= batch <= self.plan.prompt_batch
                    or elements != self.spec.width * batch
                ):
                    return 1
                size = elements * c.sizeof(c.c_float)
                output = self.exchange(pos, layer, batch, c.string_at(src, size))
                if not isinstance(output, bytes) or len(output) != size:
                    return 1
                c.memmove(dst, output, size)
                return 0
            except BaseException:
                # Exceptions cannot cross a C callback. The native caller
                # invalidates the partial sequence on every nonzero return.
                return 1

        return self.lib.oss_dense_slice_eval(
            self.space, tokens, len(tokens), Callback(forward)
        )

    def run(self, pos, layer, batch, data):
        if (
            not self.worker
            or not all(type(v) is int for v in (pos, layer, batch))
            or not 0 <= pos < self.capacity
            or not 0 <= layer < self.spec.layers
            or not 1 <= batch <= self.plan.prompt_batch
            or not isinstance(data, bytes)
            or len(data) != batch * self.spec.width * 4
        ):
            raise ValueError("Invalid input frame")
        count = batch * self.spec.width
        vector = c.c_float * count
        src, dst = vector.from_buffer_copy(data), vector()
        if self.lib.oss_dense_slice_run(self.space, pos, layer, batch, count, src, dst):
            raise ArithmeticError("Worker rejected the input")
        return bytes(dst)
