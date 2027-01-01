"""Private local pipes for BF16 partition tests. No network or weight transfer."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.dense import Blob, inspect_weights, load_library
from runtime.partition import Plan, Slice, arena_bytes, bind_slices
from engine.oss.host.checkpoint import local_file, local_root

HELLO = struct.Struct("<4sIIIIIIIQQ32s")
HEADER = struct.Struct("<4sIIIII")


def receive(stream, n, *, allow_eof=False):
    data = bytearray()
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            if allow_eof and not data:
                return None
            raise EOFError("Incomplete frame")
        data.extend(chunk)
    return bytes(data)


def send(stream, data):
    remaining = memoryview(data)
    while remaining:
        sent = stream.write(remaining)
        if not sent:
            raise OSError("Incomplete write")
        remaining = remaining[sent:]
    stream.flush()


def stamp(f):
    """Bind the two open local handles to the same file snapshot, not just its name."""
    st = os.fstat(f.fileno())
    if not st.st_ino:
        raise ValueError("A local filesystem with file identities is required")
    identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return hashlib.sha256(repr(identity).encode("ascii")).digest()


def identity(f, lib):
    # The model is trusted local input. Both sides independently validate the
    # whole header, and the launcher can additionally verify a release checksum.
    return hashlib.sha256(stamp(f) + Path(lib._name).read_bytes()).digest()


def read_parts(f, parts, plan, worker):
    """Read exactly our tensors into one owned buffer after validating the header."""
    import numpy as np

    selected = sorted(
        (p for p in parts if plan.remote(p.name) == worker), key=lambda p: p.offset
    )
    total = sum(p.size for p in selected)
    if not 0 < total <= 1024**3:
        raise ValueError("Invalid weight budget")
    backing = np.empty(total, dtype=np.uint8)
    view = memoryview(backing)
    offset = 0
    table = {}
    for part in selected:
        f.seek(part.offset)
        if f.readinto(view[offset : offset + part.size]) != part.size:
            raise EOFError("Incomplete tensor")
        table[part.name] = Blob(backing.ctypes.data + offset, part.size)
        offset += part.size
    return backing, table


class Guard:
    """One reader. Bound each blocking transfer, with no expiry during idle time."""

    def __init__(self, process, timeout):
        self.process = process
        self.timeout = timeout
        self.lock = threading.Condition()
        self.until = None
        self.done = False
        self.timer = threading.Thread(target=self._watch, daemon=True)
        self.timer.start()

    def _watch(self):
        with self.lock:
            while not self.done:
                left = None if self.until is None else self.until - time.monotonic()
                if left is not None and left <= 0:
                    self.process.kill()
                    self.done = True
                    return
                self.lock.wait(left)

    @contextmanager
    def waiting(self):
        with self.lock:
            if self.done:
                raise TimeoutError("Worker unavailable")
            self.until = time.monotonic() + self.timeout
            self.lock.notify()
        try:
            yield
        finally:
            with self.lock:
                self.until = None
                self.lock.notify()

    def close(self):
        with self.lock:
            self.done = True
            self.lock.notify()
        self.timer.join()


@contextmanager
def guarded_process(cmd, timeout=60):
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
    ) as proc:
        guard = Guard(proc, timeout)
        try:
            yield guard
            proc.stdin.close()
            try:
                status = proc.wait(timeout=5)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Worker shutdown timeout") from exc
            if status:
                raise RuntimeError("Worker failed")
        finally:
            guard.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def hello(pid, spec, cap, plan, nbytes, scratch, fingerprint):
    return HELLO.pack(
        b"ECP1",
        pid,
        spec.code,
        cap,
        plan.code,
        plan.first,
        plan.layers,
        spec.width,
        nbytes,
        scratch,
        fingerprint,
    )


def greeting(unit, nbytes, fingerprint):
    size = arena_bytes(unit.lib, unit.spec, unit.capacity, unit.plan, True)
    return hello(
        os.getpid(), unit.spec, unit.capacity, unit.plan, nbytes, size, fingerprint
    )


def run_worker(unit, incoming, outgoing):
    seq = 0
    while True:
        frame = receive(incoming, HEADER.size, allow_eof=True)
        if frame is None:
            return
        tag, index, pos, layer, batch, length = HEADER.unpack(frame)
        if index != seq:
            raise ValueError("Wrong sequence")
        if tag == b"RSET" and not (pos or layer or batch or length):
            unit.reset()
            output = b""
        elif (
            tag == b"DATA"
            and 1 <= batch <= unit.plan.prompt_batch
            and length == batch * unit.spec.width * 4
        ):
            output = unit.run(pos, layer, batch, receive(incoming, length))
        else:
            raise ValueError("Invalid request")
        send(outgoing, b"DONE" + frame[4:] + output)
        seq += 1


class Channel:
    def __init__(self, guard, lib, spec, capacity, plan, nbytes, fingerprint):
        self.guard = guard
        self.seq = self.calls = self.resets = self.vector_bytes = 0
        self.width = spec.width
        self.prompt_batch = plan.prompt_batch
        self.worker_weights = nbytes
        # The greeting includes arena size, which differs for every batch limit.
        self.worker_arena = arena_bytes(lib, spec, capacity, plan, True)
        proc = guard.process
        expected = hello(
            proc.pid, spec, capacity, plan, nbytes, self.worker_arena, fingerprint
        )
        with guard.waiting():
            if proc.pid == os.getpid() or receive(proc.stdout, HELLO.size) != expected:
                raise ValueError("Incompatible checkpoint, library or partition")

    def _call(self, tag, pos, layer, batch, data):
        head = HEADER.pack(tag, self.seq, pos, layer, batch, len(data))
        proc = self.guard.process
        with self.guard.waiting():
            send(proc.stdin, head + data)
            echo = receive(proc.stdout, HEADER.size)
            if echo != b"DONE" + head[4:]:
                raise ValueError("Unexpected response frame")
            result = receive(proc.stdout, len(data))
        self.seq += 1
        return result

    def reset(self):
        self._call(b"RSET", 0, 0, 0, b"")
        self.resets += 1

    def exchange(self, pos, layer, batch, vector):
        if (
            type(batch) is not int
            or not 1 <= batch <= self.prompt_batch
            or len(vector) != self.width * batch * 4
        ):
            raise ValueError("Unexpected activation size")
        result = self._call(b"DATA", pos, layer, batch, vector)
        self.calls += 1
        self.vector_bytes += len(vector) + len(result)
        return result

    def counts(self):
        control = HELLO.size + self.resets * HEADER.size * 2
        data = self.vector_bytes + self.calls * HEADER.size * 2
        return dict(
            calls=self.calls,
            resets=self.resets,
            vector_bytes=self.vector_bytes,
            data_bytes=data,
            control_bytes=control,
            wire_bytes=data + control,
        )


class HostSlice(Slice):
    def __init__(self, lib, spec, blobs, capacity, plan, channel, nbytes, penalty):
        super().__init__(
            lib, spec, blobs, capacity, plan, penalty=penalty, exchange=channel.exchange
        )
        self.channel = channel
        self.host_weights = nbytes
        self.host_arena = arena_bytes(lib, spec, capacity, plan, False)

    def reset(self):
        super().reset()
        self.channel.reset()


@contextmanager
def partitioned(path, f, spec, parts, lib, plan, capacity, penalty):
    bind_slices(lib)
    plan.validate(spec)
    variant = "avx2" if "_avx2" in Path(lib._name).stem else "scalar"
    key = identity(f, lib)
    remote = sum(p.size for p in parts if plan.remote(p.name))
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        str(path),
        str(Path(lib._name).parent),
        variant,
        plan.mode,
        str(plan.first),
        str(plan.layers),
        str(capacity),
        str(plan.prompt_batch),
    ]
    with guarded_process(cmd) as guard:
        backing, blobs = read_parts(f, parts, plan, False)
        if (
            len(backing) + remote != sum(p.size for p in parts)
            or identity(f, lib) != key
        ):
            raise ValueError("Checkpoint changed during load")
        channel = Channel(guard, lib, spec, capacity, plan, remote, key)
        session = HostSlice(
            lib, spec, blobs, capacity, plan, channel, len(backing), penalty
        )
        try:
            yield session
        finally:
            session.space = None


def worker(path, directory, variant, mode, first, layers, capacity, prompt_batch):
    root = local_root(path)
    plan = Plan(mode, int(first), int(layers), prompt_batch=int(prompt_batch))
    lib = bind_slices(load_library(directory, variant))
    with local_file(root / "model.safetensors") as f:
        key = identity(f, lib)
        spec, parts = inspect_weights(root, f)
        plan.validate(spec)
        backing, blobs = read_parts(f, parts, plan, True)
        if key != identity(f, lib):
            raise ValueError("Checkpoint changed during load")
    unit = Slice(lib, spec, blobs, int(capacity), plan, worker=True)
    send(sys.stdout.buffer, greeting(unit, len(backing), key))
    run_worker(unit, sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    try:
        worker(*sys.argv[1:])
    except Exception:
        # Keep the protocol binary and avoid leaking runtime paths through errors.
        raise SystemExit(2)
