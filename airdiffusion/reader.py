"""Parallel disk reader (torch-free).

Reads raw byte ranges straight into a destination buffer (normally page-locked host memory) on a
small thread pool. File reads release the GIL, so disk I/O overlaps GPU compute.

Two modes per read:

* buffered  - ordinary reads through the OS page cache (best when spare RAM can cache data)
* direct    - unbuffered reads (Linux ``O_DIRECT``, Windows ``FILE_FLAG_NO_BUFFERING``): the SSD
              DMAs straight into our buffer, so the CPU copies nothing and the page cache is not
              flooded with model weights. Requires page-aligned buffers and the file-phase
              aligned host layout produced by :mod:`layout`.

Direct mode is verified per file (the first reads are compared with a buffered read) and falls
back to buffered reads permanently for any file where it fails or is unsupported.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as _wait_futures
from typing import Dict, List, Optional, Sequence

import numpy as np

from .layout import HOST_ALIGN, ReadOp

_VERIFY_READS = 3  # direct reads per file that are double-checked against a buffered read
_VERIFY_BYTES = 256 * 1024


class ReadJob:
    """Handle for one submitted unit read."""

    __slots__ = ("futures", "nbytes", "t_submit", "t_done", "label")

    def __init__(self, futures: List[Future], nbytes: int, label: str = ""):
        self.futures = futures
        self.nbytes = nbytes
        self.t_submit = time.perf_counter()
        self.t_done: Optional[float] = None
        self.label = label

    def done(self) -> bool:
        if all(f.done() for f in self.futures):
            if self.t_done is None:
                self.t_done = time.perf_counter()
            return True
        return False

    def wait(self) -> float:
        """Block until finished; re-raise any I/O error. Returns seconds spent waiting."""
        t0 = time.perf_counter()
        _wait_futures(self.futures)
        for f in self.futures:
            exc = f.exception()
            if exc is not None:
                raise exc
        if self.t_done is None:
            self.t_done = time.perf_counter()
        return time.perf_counter() - t0


# ------------------------------------------------------------------------------ direct I/O backends
class _DirectFile:
    """Unbuffered positional reads into aligned memory. Raises OSError when unsupported."""

    def __init__(self, path: str):
        self.path = path
        self.size = os.path.getsize(path)
        if sys.platform.startswith("linux") and hasattr(os, "O_DIRECT") and hasattr(os, "preadv"):
            self.kind = "linux"
            self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT | getattr(os, "O_CLOEXEC", 0))
        elif sys.platform == "win32":
            self.kind = "win"
            self.h = _win_open_unbuffered(path)
        else:
            raise OSError("unbuffered reads are not available on this platform")

    def pread_into(self, mv: memoryview, offset: int) -> int:
        """Read len(mv) bytes at offset (both aligned). Returns bytes read (short at EOF)."""
        got = 0
        total = len(mv)
        while got < total:
            if self.kind == "linux":
                n = os.preadv(self.fd, [mv[got:]], offset + got)
            else:
                n = _win_read_at(self.h, mv[got:], offset + got)
            if n <= 0:
                break
            got += n
            if (offset + got) >= self.size:
                break
            if got % HOST_ALIGN:  # a short, unaligned read only happens at EOF
                break
        return got

    def close(self) -> None:
        try:
            if self.kind == "linux":
                os.close(self.fd)
            else:
                _win_close(self.h)
        except Exception:  # noqa: BLE001
            pass


if sys.platform == "win32":  # pragma: no cover - exercised on Windows only
    import ctypes
    from ctypes import wintypes as _wt

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", _wt.DWORD),
            ("OffsetHigh", _wt.DWORD),
            ("hEvent", _wt.HANDLE),
        ]

    _CreateFileW = _k32.CreateFileW
    _CreateFileW.argtypes = [_wt.LPCWSTR, _wt.DWORD, _wt.DWORD, ctypes.c_void_p, _wt.DWORD, _wt.DWORD, _wt.HANDLE]
    _CreateFileW.restype = _wt.HANDLE
    _ReadFile = _k32.ReadFile
    _ReadFile.argtypes = [_wt.HANDLE, ctypes.c_void_p, _wt.DWORD, ctypes.POINTER(_wt.DWORD), ctypes.POINTER(_OVERLAPPED)]
    _ReadFile.restype = _wt.BOOL
    _CloseHandle = _k32.CloseHandle
    _CloseHandle.argtypes = [_wt.HANDLE]
    _INVALID = ctypes.c_void_p(-1).value

    def _win_open_unbuffered(path):
        GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 0x00000001, 3
        FILE_FLAG_NO_BUFFERING, FILE_FLAG_SEQUENTIAL_SCAN = 0x20000000, 0x08000000
        h = _CreateFileW(os.path.abspath(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, None)
        if h is None or h == _INVALID:
            raise OSError(ctypes.get_last_error(), "CreateFileW(FILE_FLAG_NO_BUFFERING) failed")
        return h

    def _win_read_at(h, mv, offset):
        n = len(mv)
        if n == 0:
            return 0
        buf = (ctypes.c_char * n).from_buffer(mv)
        got = _wt.DWORD(0)
        ov = _OVERLAPPED()
        ov.Offset = offset & 0xFFFFFFFF
        ov.OffsetHigh = (offset >> 32) & 0xFFFFFFFF
        ok = _ReadFile(h, ctypes.addressof(buf), min(n, 0x7FFFF000), ctypes.byref(got), ctypes.byref(ov))
        if not ok:
            err = ctypes.get_last_error()
            if err == 38:  # ERROR_HANDLE_EOF
                return 0
            raise OSError(err, "ReadFile failed")
        return int(got.value)

    def _win_close(h):
        _CloseHandle(h)

else:

    def _win_open_unbuffered(path):  # pragma: no cover
        raise OSError("not windows")

    def _win_read_at(h, mv, offset):  # pragma: no cover
        raise OSError("not windows")

    def _win_close(h):  # pragma: no cover
        pass


def _aligned(arr: np.ndarray) -> bool:
    return arr.ctypes.data % HOST_ALIGN == 0


# ------------------------------------------------------------------------------ reader
class RangeReader:
    def __init__(self, threads: int = 4, direct: str = "auto", name: str = "airdiffusion-io"):
        self.threads = max(1, int(threads))
        self.direct_mode = direct  # "auto" | "on" | "off"
        self._pool = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix=name)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_handles: List[object] = []
        self._direct_ok: Dict[str, bool] = {}  # path -> verified usable
        self._verify_left: Dict[str, int] = {}
        self.bytes_read = 0
        self.direct_bytes = 0
        self.direct_failures = 0
        self._closed = False

    # -- worker side -------------------------------------------------------------------------
    def _buffered(self, path: str):
        handles = getattr(self._local, "handles", None)
        if handles is None:
            handles = self._local.handles = {}
        f = handles.get(path)
        if f is None:
            f = open(path, "rb", buffering=0)
            handles[path] = f
            with self._lock:
                self._all_handles.append(f)
        return f

    def _direct(self, path: str) -> Optional[_DirectFile]:
        if self._direct_ok.get(path) is False:
            return None
        handles = getattr(self._local, "direct", None)
        if handles is None:
            handles = self._local.direct = {}
        f = handles.get(path)
        if f is None:
            try:
                f = _DirectFile(path)
            except OSError:
                self._direct_ok[path] = False
                return None
            handles[path] = f
            with self._lock:
                self._all_handles.append(f)
        return f

    def _read_exact(self, path: str, offset: int, mv: memoryview) -> None:
        f = self._buffered(path)
        f.seek(offset)
        got = 0
        total = len(mv)
        while got < total:
            n = f.readinto(mv[got:])
            if not n:
                raise EOFError(f"unexpected end of file reading {path} at {offset + got}")
            got += n

    def _read_direct(self, op: ReadOp, dest: np.ndarray) -> bool:
        """Unbuffered read of the page-aligned superset of ``op``; False = caller must fall back."""
        f = self._direct(op.path)
        if f is None:
            return False
        phase = op.file_offset % HOST_ALIGN
        if phase != op.dst_offset % HOST_ALIGN:
            return False
        a_file = op.file_offset - phase
        a_dst = op.dst_offset - phase
        a_len = (phase + op.nbytes + HOST_ALIGN - 1) // HOST_ALIGN * HOST_ALIGN
        if a_dst < 0 or a_dst + a_len > dest.shape[0]:
            return False
        try:
            got = f.pread_into(memoryview(dest[a_dst : a_dst + a_len]), a_file)
        except OSError:
            self._direct_ok[op.path] = False
            self.direct_failures += 1
            return False
        if got < phase + op.nbytes:
            self._direct_ok[op.path] = False
            self.direct_failures += 1
            return False
        left = self._verify_left.get(op.path, _VERIFY_READS)
        if left > 0:
            n = min(op.nbytes, _VERIFY_BYTES)
            check = np.empty(n, dtype=np.uint8)
            self._read_exact(op.path, op.file_offset, memoryview(check))
            if not np.array_equal(check, dest[op.dst_offset : op.dst_offset + n]):
                self._direct_ok[op.path] = False
                self.direct_failures += 1
                return False
            self._verify_left[op.path] = left - 1
            if left - 1 == 0:
                self._direct_ok[op.path] = True
        self.direct_bytes += op.nbytes
        return True

    def _run_op(self, op: ReadOp, dest: np.ndarray, direct: bool) -> int:
        end = op.dst_offset + op.nbytes
        if op.dst_offset < 0 or end > dest.shape[0]:
            raise ValueError(f"read of {op.nbytes} bytes at {op.dst_offset} does not fit a {dest.shape[0]}-byte buffer")
        if direct and self._read_direct(op, dest):
            return op.nbytes
        self._read_exact(op.path, op.file_offset, memoryview(dest[op.dst_offset : end]))
        return op.nbytes

    # -- caller side -------------------------------------------------------------------------
    def can_direct(self, dest: np.ndarray) -> bool:
        if self.direct_mode == "off":
            return False
        return _aligned(dest)

    def submit(self, ops: Sequence[ReadOp], dest: np.ndarray, label: str = "", direct: bool = False) -> ReadJob:
        if self._closed:
            raise RuntimeError("reader is closed")
        if dest.dtype != np.uint8 or dest.ndim != 1:
            raise TypeError("dest must be a 1-D uint8 array")
        use_direct = bool(direct) and self.can_direct(dest)
        futures = [self._pool.submit(self._run_op, op, dest, use_direct) for op in ops]
        nbytes = sum(op.nbytes for op in ops)
        self.bytes_read += nbytes
        return ReadJob(futures, nbytes, label)

    def read_now(self, ops: Sequence[ReadOp], dest: np.ndarray, direct: bool = False) -> None:
        self.submit(ops, dest, direct=direct).wait()

    def set_threads(self, n: int) -> None:
        """Change the number of parallel reads (e.g. 1 for a spinning disk). Waits for running reads."""
        n = max(1, int(n))
        if n == self.threads or self._closed:
            return
        old, self._pool = self._pool, ThreadPoolExecutor(max_workers=n, thread_name_prefix="airdiffusion-io")
        self.threads = n
        old.shutdown(wait=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=True)
        with self._lock:
            for f in self._all_handles:
                try:
                    f.close()
                except Exception:  # noqa: BLE001
                    pass
            self._all_handles.clear()
