"""Fake CUDA: synchronous, numpy memory, but with real-looking accounting, streams and events.

Controls for tests: ``_configure(available=..., capacity=..., register_ok=..., bf16=...)``.
"""

from __future__ import annotations

import contextlib
import types

_state = {
    "available": False,
    "capacity": 8 << 30,
    "allocated": 0,
    "peak": 0,
    "register_ok": True,
    "registered": {},
    "bf16": True,
    "alloc_calls": 0,
    "oom_after": None,
}


class OutOfMemoryError(RuntimeError):
    pass


def _configure(**kw):
    for k, v in kw.items():
        if k not in _state:
            raise KeyError(k)
        _state[k] = v


def _alloc(n):
    _state["alloc_calls"] += 1
    oa = _state["oom_after"]
    if oa is not None:
        if oa <= 0:
            _state["oom_after"] = None  # one-shot: the next allocation succeeds again
            raise OutOfMemoryError(f"CUDA out of memory. Tried to allocate {n} bytes (injected)")
        _state["oom_after"] = oa - 1
    if _state["allocated"] + n > _state["capacity"]:
        raise OutOfMemoryError(
            f"CUDA out of memory. Tried to allocate {n} bytes; {_state['capacity'] - _state['allocated']} bytes free"
        )
    _state["allocated"] += n
    _state["peak"] = max(_state["peak"], _state["allocated"])


def _free(n):
    _state["allocated"] -= n


def is_available():
    return bool(_state["available"])


def device_count():
    return 1 if is_available() else 0


def current_device():
    if not is_available():
        raise RuntimeError("No CUDA GPUs are available")
    return 0


def is_bf16_supported(including_emulation=True):
    return bool(_state["bf16"]) or bool(including_emulation)


def mem_get_info(device=None):
    return (_state["capacity"] - _state["allocated"], _state["capacity"])


def memory_allocated(device=None):
    return _state["allocated"]


def memory_reserved(device=None):
    return _state["allocated"]


def max_memory_allocated(device=None):
    return _state["peak"]


def reset_peak_memory_stats(device=None):
    _state["peak"] = _state["allocated"]


def empty_cache():
    pass


def synchronize(device=None):
    pass


def get_device_properties(device=None):
    return types.SimpleNamespace(name="FakeGPU", total_memory=_state["capacity"], major=8, minor=6, multi_processor_count=68)


def get_device_name(device=None):
    return "FakeGPU"


class Stream:
    def __init__(self, device=None, priority=0):
        self.device = device
        self.waited = []

    def wait_event(self, ev):
        self.waited.append(ev)

    def wait_stream(self, s):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


_default_stream = Stream()
_current = [_default_stream]


def current_stream(device=None):
    return _current[-1]


def default_stream(device=None):
    return _default_stream


@contextlib.contextmanager
def stream(s):
    _current.append(s)
    try:
        yield s
    finally:
        _current.pop()


class Event:
    def __init__(self, enable_timing=False, blocking=False):
        self.recorded_on = None

    def record(self, s=None):
        self.recorded_on = s or current_stream()

    def query(self):
        return True

    def synchronize(self):
        pass

    def wait(self, s=None):
        pass


class _CudaError:
    success = 0


class _Cudart:
    cudaError = _CudaError

    def cudaHostRegister(self, ptr, n, flags):
        if not _state["register_ok"]:
            return 2  # cudaErrorMemoryAllocation
        if ptr in _state["registered"]:
            return 712  # cudaErrorHostMemoryAlreadyRegistered
        _state["registered"][ptr] = n
        return 0

    def cudaHostUnregister(self, ptr):
        if ptr not in _state["registered"]:
            return 713  # cudaErrorHostMemoryNotRegistered
        del _state["registered"][ptr]
        return 0

    def cudaGetLastError(self):
        return 0


_rt = _Cudart()


def cudart():
    return _rt
