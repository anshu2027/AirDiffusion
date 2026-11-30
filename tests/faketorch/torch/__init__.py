"""A small numpy-backed stand-in for the parts of PyTorch that airdiffusion uses.

Test-only. It exists so the torch-dependent layer (hooks, weight binding, backend, manager) can be
*executed* in environments without PyTorch. It is deliberately strict where real PyTorch is strict
(copying out of meta tensors, mixing devices in an op, mismatched matmul dtypes, misaligned dtype
views, ambiguous tensor truthiness) so binding bugs show up as errors, and it tracks fake-CUDA
memory through storage lifetimes, so leaked views show up as leaked VRAM.

Compute is synchronous and deterministic: a streamed model must reproduce the reference bit-exactly.
"""

from __future__ import annotations

import builtins
import contextlib
import itertools
import math
import weakref
from collections import OrderedDict

import numpy as np

__version__ = "2.99.0+fake"
_bool, _int, _float, _slice = builtins.bool, builtins.int, builtins.float, builtins.slice


# ----------------------------------------------------------------------------- dtypes
class dtype:
    def __init__(self, name, itemsize, is_floating_point, np_dtype):
        self.name = name
        self.itemsize = itemsize
        self.is_floating_point = is_floating_point
        self._np = np_dtype

    def __repr__(self):
        return f"torch.{self.name}"


float64 = dtype("float64", 8, True, np.float64)
float32 = dtype("float32", 4, True, np.float32)
float16 = dtype("float16", 2, True, np.float16)
bfloat16 = dtype("bfloat16", 2, True, np.uint16)  # stored as raw bf16 bit patterns
int64 = dtype("int64", 8, False, np.int64)
int32 = dtype("int32", 4, False, np.int32)
int16 = dtype("int16", 2, False, np.int16)
int8 = dtype("int8", 1, False, np.int8)
uint8 = dtype("uint8", 1, False, np.uint8)
uint16 = dtype("uint16", 2, False, np.uint16)
uint32 = dtype("uint32", 4, False, np.uint32)
uint64 = dtype("uint64", 8, False, np.uint64)
_booldt = dtype("bool", 1, False, np.bool_)
half, double, long = float16, float64, int64
_FLOATS = (float16, bfloat16, float32, float64)
_RANK = {float16: 1, bfloat16: 1, float32: 2, float64: 3}
_default_dtype = [float32]


def get_default_dtype():
    return _default_dtype[0]


def set_default_dtype(d):
    if not d.is_floating_point:
        raise TypeError("only floating-point types are supported as the default type")
    _default_dtype[0] = d


def _bf16_to_f32(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    out = ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    if nan.any():
        out[nan] = 0x7FC0
    return out


def _promote(a, b):
    if a is b:
        return a
    fa, fb = a.is_floating_point, b.is_floating_point
    if fa and fb:
        if {a, b} == {float16, bfloat16}:
            return float32
        return a if _RANK[a] >= _RANK[b] else b
    if fa:
        return a
    if fb:
        return b
    return int64


# ----------------------------------------------------------------------------- devices
class device:
    def __init__(self, type, index=None):  # noqa: A002 - mirrors torch.device
        if isinstance(type, device):
            self.type, self.index = type.type, type.index
            return
        s = str(type)
        if ":" in s:
            t, i = s.split(":", 1)
            self.type, self.index = t, _int(i)
        else:
            self.type, self.index = s, index
        if self.type not in ("cpu", "cuda", "meta", "mps", "xpu"):
            raise RuntimeError(f"Expected one of cpu, cuda, meta device type at start of device string: {s}")

    def __eq__(self, other):
        if isinstance(other, str):
            other = device(other)
        return isinstance(other, device) and (self.type, self.index) == (other.type, other.index)

    def __hash__(self):
        return hash((self.type, self.index))

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"

    def __repr__(self):
        return f"device(type='{self.type}'" + ("" if self.index is None else f", index={self.index}") + ")"


def _dev(d):
    if d is None:
        return device("cpu")
    d = device(d) if not isinstance(d, device) else d
    if d.type == "cuda" and d.index is None:
        d = device("cuda", 0)
    return d


# ----------------------------------------------------------------------------- storage
class UntypedStorage:
    _ids = itertools.count(1)

    def __init__(self, nbytes, dev, pinned=False):
        self.device = dev
        self._nbytes = _int(nbytes)
        self.pinned = pinned
        self.id = next(UntypedStorage._ids)
        if dev.type == "meta":
            self.buf = None
            return
        if dev.type == "cuda":
            from . import cuda as _cuda

            _cuda._alloc(self._nbytes)
            weakref.finalize(self, _cuda._free, self._nbytes)
        # garbage, like real uninitialised memory (huge floats if anything reads it unwritten)
        self.buf = np.full(self._nbytes + 64, 0x7F, dtype=np.uint8)
        off = (-self.buf.ctypes.data) % 64  # allocator alignment
        self.buf = self.buf[off : off + self._nbytes]

    def data_ptr(self):
        return 0 if self.buf is None else _int(self.buf.ctypes.data)

    def nbytes(self):
        return self._nbytes

    def size(self):
        return self._nbytes


class Size(tuple):
    def numel(self):
        return _int(np.prod(self, dtype=np.int64)) if len(self) else 1


# ----------------------------------------------------------------------------- tensors
class Tensor:
    """Contiguous tensor = (storage, byte offset, dtype, shape)."""

    def __init__(self, storage, offset, dt, shape):
        self._storage = storage
        self._offset = _int(offset)
        self.dtype = dt
        self._shape = Size(_int(s) for s in shape)
        self.requires_grad = False

    # ---- metadata
    @property
    def shape(self):
        return self._shape

    def size(self, i=None):
        return self._shape if i is None else self._shape[i]

    @property
    def device(self):
        return self._storage.device

    @property
    def is_meta(self):
        return self.device.type == "meta"

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    @property
    def ndim(self):
        return len(self._shape)

    def dim(self):
        return len(self._shape)

    def numel(self):
        return self._shape.numel()

    def element_size(self):
        return self.dtype.itemsize

    @property
    def nbytes(self):
        return self.numel() * self.dtype.itemsize

    def is_floating_point(self):
        return self.dtype.is_floating_point

    def is_contiguous(self):
        return True

    def stride(self, dim=None):
        st, acc = [], 1
        for n in reversed(self._shape):
            st.append(acc)
            acc *= n
        st = tuple(reversed(st))
        return st if dim is None else st[dim]

    def is_pinned(self):
        return self._storage.pinned

    def data_ptr(self):
        return 0 if self._storage.buf is None else self._storage.data_ptr() + self._offset

    def untyped_storage(self):
        return self._storage

    def storage_offset(self):
        return self._offset // self.dtype.itemsize

    def __len__(self):
        if not self._shape:
            raise TypeError("len() of a 0-d tensor")
        return self._shape[0]

    def __repr__(self):
        if self.is_meta:
            return f"tensor(..., device='meta', size={tuple(self._shape)}, dtype={self.dtype})"
        return f"tensor({self._values()!r}, device='{self.device}', dtype={self.dtype})"

    def __hash__(self):
        return id(self)

    def __bool__(self):
        if self.numel() != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        return _bool(self._values().reshape(-1)[0])

    # ---- raw access
    def _need_data(self, what="read"):
        if self.is_meta:
            raise NotImplementedError(f"Cannot {what} a meta tensor; no data!")

    def _bytes(self):
        self._need_data()
        return self._storage.buf[self._offset : self._offset + self.nbytes]

    def _raw(self):
        return self._bytes().view(self.dtype._np).reshape(self._shape)

    def _values(self):
        """numpy values in a compute-friendly representation (bf16 -> float32)."""
        r = self._raw()
        return _bf16_to_f32(r).reshape(self._shape) if self.dtype is bfloat16 else r

    # ---- views
    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], dtype):
            nd = args[0]
            if nd.itemsize != self.dtype.itemsize:
                if self.ndim == 0:
                    raise RuntimeError("view(dtype): tensor must have at least one dimension")
                last = self._shape[-1] * self.dtype.itemsize
                if last % nd.itemsize:
                    raise RuntimeError("view(dtype): the last dimension's size must be divisible by the element size ratio")
                if nd.itemsize > self.dtype.itemsize and self._offset % nd.itemsize:
                    raise RuntimeError("view(dtype): storage_offset must be divisible by the element size ratio")
                shape = tuple(self._shape[:-1]) + (last // nd.itemsize,)
            else:
                shape = tuple(self._shape)
            return Tensor(self._storage, self._offset, nd, shape)
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list, Size)) else args
        shape = [_int(s) for s in shape]
        if -1 in shape:
            known = _int(np.prod([s for s in shape if s != -1], dtype=np.int64)) or 1
            shape[shape.index(-1)] = self.numel() // known
        if _int(np.prod(shape, dtype=np.int64)) != self.numel():
            raise RuntimeError(f"shape '{list(shape)}' is invalid for input of size {self.numel()}")
        return Tensor(self._storage, self._offset, self.dtype, shape)

    reshape = view

    def _dim0_pieces(self, sizes, dim):
        dim = dim + self.ndim if dim < 0 else dim
        out, start = [], 0
        for n in sizes:
            if dim == 0:
                out.append(self[start : start + n])
            else:
                idx = [_slice(None)] * self.ndim
                idx[dim] = _slice(start, start + n)
                out.append(_from_np(np.ascontiguousarray(self._raw()[tuple(idx)]), self.dtype, self.device, raw=True))
            start += n
        return tuple(out)

    def chunk(self, chunks, dim=0):
        n = self._shape[dim]
        size = -(-n // chunks) if n else 0
        sizes = [min(size, n - i) for i in range(0, n, size)] if size else [0]
        return self._dim0_pieces(sizes, dim)

    def split(self, split_size, dim=0):
        n = self._shape[dim]
        if isinstance(split_size, (list, tuple)):
            if sum(split_size) != n:
                raise RuntimeError("split_with_sizes expects split_sizes to sum exactly to the dimension size")
            sizes = list(split_size)
        else:
            sizes = [min(split_size, n - i) for i in range(0, n, split_size)] or [0]
        return self._dim0_pieces(sizes, dim)

    def flatten(self):
        return self.view(-1)

    def contiguous(self):
        return self

    def detach(self):
        return Tensor(self._storage, self._offset, self.dtype, self._shape)

    def __getitem__(self, idx):
        if isinstance(idx, _int) and self.ndim >= 1:
            n = self._shape[0]
            if idx < 0:
                idx += n
            if not 0 <= idx < n:
                raise IndexError("index out of range")
            row = (self.numel() // n) * self.dtype.itemsize
            return Tensor(self._storage, self._offset + idx * row, self.dtype, self._shape[1:])
        if isinstance(idx, _slice) and self.ndim >= 1 and idx.step in (None, 1):
            n = self._shape[0]
            a, b, _ = idx.indices(n)
            b = max(a, b)
            row = (self.numel() // n) * self.dtype.itemsize if n else 0
            return Tensor(self._storage, self._offset + a * row, self.dtype, (b - a,) + tuple(self._shape[1:]))
        if isinstance(idx, Tensor):
            idx = idx._values()
        return _from_np(np.ascontiguousarray(self._values()[idx]), self.dtype, self.device)

    def __setitem__(self, idx, value):
        target = self[idx]
        if isinstance(value, Tensor):
            target.copy_(value)
        else:
            target.fill_(value)

    # ---- copies / conversion
    def copy_(self, src, non_blocking=False):
        if not isinstance(src, Tensor):
            raise TypeError("copy_(): argument 'src' must be Tensor")
        if src.is_meta and not self.is_meta:
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")
        if self.is_meta:
            return self
        if src.numel() != self.numel():
            if src.numel() != 1:
                raise RuntimeError(f"The size of tensor a ({self.numel()}) must match the size of tensor b ({src.numel()})")
        if src.dtype is self.dtype:
            if src.numel() == self.numel():
                self._bytes()[:] = src._bytes()
            else:
                self._raw()[...] = src._raw().reshape(-1)[0]
            return self
        self._write_values(src._values())
        return self

    def _write_values(self, vals):
        vals = np.broadcast_to(np.asarray(vals), self._shape) if np.asarray(vals).size != self.numel() else np.asarray(vals).reshape(self._shape)
        r = self._raw()
        if self.dtype is bfloat16:
            r[...] = _f32_to_bf16(vals.astype(np.float32)).reshape(self._shape)
        elif self.dtype is _booldt:
            r[...] = vals.astype(np.bool_)
        elif self.dtype.is_floating_point:
            r[...] = vals.astype(self.dtype._np)
        else:
            r[...] = (np.trunc(vals) if np.asarray(vals).dtype.kind == "f" else vals).astype(self.dtype._np)

    def fill_(self, v):
        self._write_values(np.full(self._shape, v, dtype=np.float64))
        return self

    def zero_(self):
        return self.fill_(0)

    def clone(self):
        if self.is_meta:
            return empty(self._shape, dtype=self.dtype, device="meta")
        out = empty(self._shape, dtype=self.dtype, device=self.device)
        out._bytes()[:] = self._bytes()
        return out

    def to(self, *args, **kwargs):
        dev, dt = kwargs.get("device"), kwargs.get("dtype")
        for a in args:
            if isinstance(a, dtype):
                dt = a
            elif isinstance(a, (str, device)):
                dev = a
            elif isinstance(a, Tensor):
                dev, dt = a.device, a.dtype
        dev = self.device if dev is None else _dev(dev)
        dt = self.dtype if dt is None else dt
        if dev == self.device and dt is self.dtype:
            return self
        if dev.type == "meta":
            return empty(self._shape, dtype=dt, device="meta")
        self._need_data("copy out of")
        out = empty(self._shape, dtype=dt, device=dev)
        return out.copy_(self)

    def cpu(self):
        return self.to("cpu")

    def cuda(self, device=None):
        return self.to(device or "cuda")

    def float(self):
        return self.to(float32)

    def half(self):
        return self.to(float16)

    def bfloat16(self):
        return self.to(bfloat16)

    def double(self):
        return self.to(float64)

    def long(self):
        return self.to(int64)

    def numpy(self):
        if self.device.type != "cpu":
            raise TypeError(f"can't convert {self.device} device type tensor to numpy. Use Tensor.cpu() first")
        if self.dtype is bfloat16:
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._raw()

    def tolist(self):
        return self._values().tolist()

    def item(self):
        if self.numel() != 1:
            raise RuntimeError("a Tensor with more than one element cannot be converted to Scalar")
        v = self._values().reshape(-1)[0]
        return _float(v) if self.dtype.is_floating_point else _int(v)

    def pin_memory(self, device=None):
        out = empty(self._shape, dtype=self.dtype, pin_memory=True)
        out._bytes()[:] = self._bytes()
        return out

    def requires_grad_(self, flag=True):
        self.requires_grad = flag
        return self

    def new_zeros(self, *shape, dtype=None, device=None):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list, Size)) else shape
        return zeros(shape, dtype=dtype or self.dtype, device=device or self.device)

    def new_empty(self, *shape, dtype=None, device=None):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list, Size)) else shape
        return empty(shape, dtype=dtype or self.dtype, device=device or self.device)

    def normal_(self, mean=0.0, std=1.0, generator=None):
        rng = (generator or _global_gen)._rng
        self._write_values(rng.standard_normal(self._shape) * std + mean)
        return self

    def uniform_(self, a=0.0, b=1.0, generator=None):
        rng = (generator or _global_gen)._rng
        self._write_values(rng.uniform(a, b, self._shape))
        return self

    # ---- math (computed in float32/float64, rounded to the result dtype)
    def _binary(self, other, fn, out_dtype=None):
        if self.is_meta or (isinstance(other, Tensor) and other.is_meta):
            # like torch: shapes-only math on meta tensors (mixing meta with real data is an error)
            if isinstance(other, Tensor) and other.is_meta != self.is_meta:
                raise RuntimeError("Expected all tensors to be on the same device, but found at least two devices, cpu and meta!")
            oshape = tuple(other.shape) if isinstance(other, Tensor) else ()
            shape = np.broadcast_shapes(tuple(self.shape), oshape)
            dt = out_dtype or (_promote(self.dtype, other.dtype) if isinstance(other, Tensor) else self.dtype)
            return empty(shape, dtype=dt, device="meta")
        if isinstance(other, Tensor):
            _same_device(self, other)
            dt = _promote(self.dtype, other.dtype)
            ov = other._values()
        else:
            dt = self.dtype if (self.dtype.is_floating_point or isinstance(other, (_int, _bool))) else get_default_dtype()
            ov = other
        res = fn(_compute(self._values(), dt), _compute(ov, dt) if isinstance(other, Tensor) else ov)
        return _from_np(res, out_dtype or dt, self.device)

    def __add__(self, o):
        return self._binary(o, np.add)

    __radd__ = __add__

    def __sub__(self, o):
        return self._binary(o, np.subtract)

    def __rsub__(self, o):
        return self._binary(o, lambda a, b: b - a)

    def __mul__(self, o):
        return self._binary(o, np.multiply)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self._binary(o, np.divide)

    def __neg__(self):
        return _from_np(-_compute(self._values(), self.dtype), self.dtype, self.device)

    def __eq__(self, o):
        return self._binary(o, np.equal, out_dtype=_booldt)

    def __matmul__(self, o):
        _same_device(self, o)
        if self.dtype is not o.dtype:
            raise RuntimeError(f"expected m1 and m2 to have the same dtype, but got: {self.dtype} != {o.dtype}")
        return _from_np(np.matmul(_compute(self._values(), self.dtype), _compute(o._values(), o.dtype)), self.dtype, self.device)

    def abs(self):
        return _from_np(np.abs(self._values()), self.dtype, self.device)

    def max(self):
        return _from_np(np.asarray(self._values().max()), self.dtype, self.device)

    def min(self):
        return _from_np(np.asarray(self._values().min()), self.dtype, self.device)

    def sum(self, dim=None, keepdim=False):
        v = _compute(self._values(), self.dtype) if self.dtype.is_floating_point else self._values()
        return _from_np(np.asarray(v.sum(axis=dim, keepdims=keepdim)), self.dtype if self.dtype.is_floating_point else int64, self.device)

    def mean(self, dim=None, keepdim=False):
        v = _compute(self._values(), self.dtype)
        return _from_np(np.asarray(v.mean(axis=dim, keepdims=keepdim)), self.dtype, self.device)

    def tanh(self):
        return _from_np(np.tanh(_compute(self._values(), self.dtype)), self.dtype, self.device)

    def t(self):
        if self.ndim != 2:
            raise RuntimeError("t() expects a 2-D tensor")
        return _from_np(np.ascontiguousarray(self._raw().T), self.dtype, self.device, raw=True)


def _compute(v, dt):
    return np.asarray(v, dtype=np.float64 if dt is float64 else np.float32) if dt.is_floating_point else np.asarray(v)


def _same_device(*ts):
    real = [t for t in ts if isinstance(t, Tensor)]
    if any(t.is_meta for t in real):
        raise NotImplementedError("fake torch: compute on meta tensors (weights were not bound before use)")
    devs = {t.device for t in real if not (t.device.type == "cpu" and t.ndim == 0)}
    if len(devs) > 1:
        raise RuntimeError(f"Expected all tensors to be on the same device, but found at least two devices, {sorted(map(str, devs))}!")


def _from_np(arr, dt, dev, raw=False):
    arr = np.asarray(arr)
    out = empty(arr.shape, dtype=dt, device=dev)
    if raw:
        out._raw()[...] = arr
    else:
        out._write_values(arr)
    return out


# ----------------------------------------------------------------------------- factories
def _shape_of(size):
    if len(size) == 1 and isinstance(size[0], (tuple, list, Size)):
        return tuple(size[0])
    return tuple(size)


def empty(*size, dtype=None, device=None, pin_memory=False, requires_grad=False):
    shape = _shape_of(size)
    dt = dtype or get_default_dtype()
    dev = _dev(device)
    if pin_memory:
        from . import cuda as _cuda

        if dev.type != "cpu":
            raise RuntimeError("Only dense CPU tensors can be pinned")
        if not _cuda.is_available():
            raise RuntimeError("Cannot pin memory without a CUDA device")
    n = _int(np.prod(shape, dtype=np.int64)) if shape else 1
    st = UntypedStorage(n * dt.itemsize, dev, pinned=pin_memory)
    t = Tensor(st, 0, dt, shape)
    t.requires_grad = requires_grad
    return t


def zeros(*size, dtype=None, device=None):
    t = empty(*size, dtype=dtype, device=device)
    if not t.is_meta:
        t._bytes()[:] = 0
    return t


def ones(*size, dtype=None, device=None):
    t = empty(*size, dtype=dtype, device=device)
    if not t.is_meta:
        t.fill_(1)
    return t


def full(size, value, dtype=None, device=None):
    t = empty(size, dtype=dtype, device=device)
    return t.fill_(value)


def arange(*args, dtype=None, device=None):
    vals = np.arange(*args)
    dt = dtype or (int64 if vals.dtype.kind in "iu" else get_default_dtype())
    return _from_np(vals, dt, _dev(device))


def tensor(data, dtype=None, device=None):
    arr = np.asarray(data)
    dt = dtype or (int64 if arr.dtype.kind in "iu" else _booldt if arr.dtype.kind == "b" else get_default_dtype())
    return _from_np(arr, dt, _dev(device))


def from_numpy(arr):
    arr = np.ascontiguousarray(arr)
    rev = {np.dtype(d._np): d for d in (float64, float32, float16, int64, int32, int16, int8, uint8, _booldt)}
    dt = rev[arr.dtype]
    st = UntypedStorage.__new__(UntypedStorage)
    st.device, st._nbytes, st.pinned, st.id = device("cpu"), arr.nbytes, False, next(UntypedStorage._ids)
    st.buf = arr.reshape(-1).view(np.uint8)
    return Tensor(st, 0, dt, arr.shape)


def equal(a, b):
    return tuple(a.shape) == tuple(b.shape) and _bool(np.array_equal(a._values(), b._values()))


def cat(ts, dim=0, axis=None):
    ts = list(ts)
    dim = axis if axis is not None else dim
    if ts and all(t.is_meta for t in ts):
        shape = list(ts[0].shape)
        d = dim + len(shape) if dim < 0 else dim
        shape[d] = sum(t.shape[d] for t in ts)
        dt = ts[0].dtype
        for t in ts[1:]:
            dt = _promote(dt, t.dtype)
        return empty(tuple(shape), dtype=dt, device="meta")
    _same_device(*ts)
    dt = ts[0].dtype
    for t in ts[1:]:
        dt = _promote(dt, t.dtype)
    if all(t.dtype is dt for t in ts):
        return _from_np(np.concatenate([t._raw() for t in ts], axis=dim), dt, ts[0].device, raw=True)
    return _from_np(np.concatenate([t._values() for t in ts], axis=dim), dt, ts[0].device)


concat = concatenate = cat


def chunk(t, chunks, dim=0):
    return t.chunk(chunks, dim)


def split(t, split_size, dim=0):
    return t.split(split_size, dim)


def is_tensor(x):
    return isinstance(x, Tensor)


# ----------------------------------------------------------------------------- RNG
class Generator:
    def __init__(self, device="cpu"):
        self.device = _dev(device)
        self._rng = np.random.default_rng(0)
        self._seed = 0

    def manual_seed(self, seed):
        self._seed = _int(seed)
        self._rng = np.random.default_rng(self._seed)
        return self

    def get_state(self):
        return self._rng.bit_generator.state

    def set_state(self, s):
        self._rng.bit_generator.state = s


_global_gen = Generator()


def manual_seed(seed):
    return _global_gen.manual_seed(seed)


def randn(*size, generator=None, dtype=None, device=None):
    shape = _shape_of(size)
    rng = (generator or _global_gen)._rng
    return _from_np(rng.standard_normal(shape), dtype or get_default_dtype(), _dev(device))


def rand(*size, generator=None, dtype=None, device=None):
    shape = _shape_of(size)
    rng = (generator or _global_gen)._rng
    return _from_np(rng.random(shape), dtype or get_default_dtype(), _dev(device))


# ----------------------------------------------------------------------------- grad modes
@contextlib.contextmanager
def no_grad():
    yield


inference_mode = no_grad


# ----------------------------------------------------------------------------- submodules
from . import cuda  # noqa: E402
from . import nn  # noqa: E402
from . import backends  # noqa: E402

bool = _booldt  # noqa: A001 - torch.bool (defined last so module code keeps the builtin)
