"""Référence NumPy FP64 et poids de test à la géométrie des experts 120B."""

from contextlib import contextmanager
import ctypes as c
import math
import mmap
import sys

import numpy as np


def project(x, blocks, scales, bias):
    """Décompresse 64 lignes à la fois, puis effectue une contraction dense en FP64."""
    if np.any(scales == 255):
        raise ValueError("Échelle E8M0 non finie")
    positive = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    fp4 = np.concatenate((positive, -positive))
    result = np.empty((len(x), len(bias)), dtype=np.float64)
    for start in range(0, len(bias), 64):
        rows = slice(start, start + 64)
        packed = blocks[rows]
        codes = np.empty((*packed.shape[:-1], 32), dtype=np.uint8)
        codes[..., ::2] = packed & 15
        codes[..., 1::2] = packed >> 4
        dense = fp4[codes]
        np.ldexp(dense, scales[rows, :, None].astype(np.int16) - 127, out=dense)
        result[:, rows] = np.einsum("nd,rd->nr", x, dense.reshape(len(packed), -1))
    return result + (bias.astype("<u4") << 16).view("<f4")


def activation(z):
    gate = np.minimum(z[:, ::2], 7.0)
    up = np.clip(z[:, 1::2], -7.0, 7.0)
    decay = np.exp(-1.702 * np.abs(gate))
    sigmoid = np.where(gate < 0.0, decay, 1.0) / (1.0 + decay)
    return gate * sigmoid * (1.0 + up)


def fill_tensor(data, rng):
    """Populate one expert tensor in-place. The draw order is part of fixture v1."""
    if data.ndim == 3:
        data[:] = rng.integers(0, 256, data.shape, dtype=np.uint8)
    elif data.ndim == 2:
        data[:] = rng.integers(116, 121, data.shape, dtype=np.uint8)
    else:
        values = rng.uniform(-0.25, 0.25, data.shape).astype("<f4")
        data[:] = values.view("<u4") >> 16
    data.flags.writeable = False
    return data


@contextmanager
def synthetic_layer(fields, ids):
    """Réserve les six tableaux contigus. Seules les vues actives sont accessibles."""
    page = mmap.PAGESIZE
    ids = sorted(set(ids))
    layout = []
    for kind, (count, *shape) in fields:
        if not ids or not 0 <= ids[0] <= ids[-1] < count:
            raise ValueError("Expert hors du tableau")
        dtype = np.dtype({"BF16": "<u2", "U8": "u1"}[kind])
        layout.append((count, shape, dtype, math.prod(shape) * dtype.itemsize))

    if sys.platform != "win32":
        # Private anonymous mappings only materialize pages touched by the test.
        total = sum(count * stride for count, _, _, stride in layout)
        region = mmap.mmap(-1, total, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        base = c.addressof(c.c_ubyte.from_buffer(region))
        descriptors, experts = [], {e: [] for e in ids}
        offset, last, touched = 0, 0, 0
        rng = np.random.default_rng(20270101)
        for count, shape, dtype, stride in layout:
            descriptors.append((base + offset, count * stride))
            for expert in ids:
                start = offset + expert * stride
                end = ((start + stride + page - 1) // page) * page
                touched += end - max(last, start // page * page)
                last = end
                data = np.frombuffer(region, dtype=dtype, count=math.prod(shape), offset=start)
                experts[expert].append(fill_tensor(data.reshape(shape), rng))
            offset += count * stride
        # The arrays keep the mmap alive while any caller still holds a view.
        yield descriptors, experts, touched
        return

    win = c.WinDLL("kernel32", use_last_error=True)
    win.VirtualAlloc.argtypes = [c.c_void_p, c.c_size_t, c.c_ulong, c.c_ulong]
    win.VirtualAlloc.restype = c.c_void_p
    win.VirtualFree.argtypes = [c.c_void_p, c.c_size_t, c.c_ulong]
    win.VirtualFree.restype = c.c_int
    reserve, commit, release, read_write = 0x2000, 0x1000, 0x8000, 0x04
    total = sum(count * stride for count, _, _, stride in layout)
    base = win.VirtualAlloc(None, total, reserve, read_write)
    if not base:
        raise c.WinError(c.get_last_error())
    try:
        rng = np.random.default_rng(20270101)
        descriptors = []
        experts = {e: [] for e in ids}
        cursor = last = base
        committed = 0
        for count, shape, dtype, stride in layout:
            descriptors.append((cursor, count * stride))
            for expert in ids:
                address = cursor + expert * stride
                # Deux experts consécutifs peuvent partager une page de biais.
                lo = max(last, address // page * page)
                hi = (address + stride + page - 1) // page * page
                if hi > lo:
                    if not win.VirtualAlloc(lo, hi - lo, commit, read_write):
                        raise c.WinError(c.get_last_error())
                    committed += hi - lo
                    last = hi
                buffer = (c.c_ubyte * stride).from_address(address)
                data = np.frombuffer(buffer, dtype=dtype).reshape(shape)
                fill_tensor(data, rng)
                experts[expert].append(data)
            cursor += count * stride
        yield descriptors, experts, committed
    finally:
        if not win.VirtualFree(base, 0, release):
            raise c.WinError(c.get_last_error())
