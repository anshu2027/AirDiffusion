"""PyTorch implementation of the scheduler backend.

* device buffers: flat ``uint8`` tensors on the compute device (one per VRAM-resident block, plus a
  few streaming slots and one small scratch buffer for dtype conversions)
* host buffers: exact-size, page-aligned CPU tensors. On CUDA they are page-locked with
  ``cudaHostRegister`` so copies are true async DMA (PyTorch's own pinned allocator rounds every
  request up to a power of two, which would waste ~40% of RAM for 0.7 GB blocks). Page alignment
  also lets the reader use unbuffered (O_DIRECT) disk reads straight into these buffers.
* CUDA (NVIDIA, and AMD through ROCm): copies and dtype conversions run on a dedicated stream;
  ordering against compute uses events. Other devices (CPU, Apple MPS, Intel XPU) use plain
  blocking copies, which are always correct.
"""

from __future__ import annotations

import itertools
from typing import Optional

import torch

from .scheduler import DeviceOOM
from .utils import logger

_ids = itertools.count(1)

ST_TO_TORCH = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
for _name, _st in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2"), ("uint16", "U16"), ("uint32", "U32"), ("uint64", "U64")):
    if hasattr(torch, _name):
        ST_TO_TORCH[_st] = getattr(torch, _name)
TORCH_TO_ST = {v: k for k, v in ST_TO_TORCH.items()}


def st_dtype(dt: torch.dtype) -> str:
    try:
        return TORCH_TO_ST[dt]
    except KeyError:
        raise TypeError(f"unsupported dtype {dt}") from None


def torch_dtype(st: str) -> torch.dtype:
    try:
        return ST_TO_TORCH[st]
    except KeyError:
        raise TypeError(f"unsupported safetensors dtype {st}") from None


class DevBuf:
    __slots__ = ("t", "nbytes", "id")

    def __init__(self, t: torch.Tensor, nbytes: int):
        self.t = t
        self.nbytes = nbytes
        self.id = next(_ids)


class HostBuf:
    __slots__ = ("t", "np", "nbytes", "pinned", "registered", "base", "id")

    def __init__(self, t: torch.Tensor, nbytes: int, pinned: bool, registered: bool, base: Optional[torch.Tensor] = None):
        self.t = t
        self.np = t.numpy()
        self.nbytes = nbytes
        self.pinned = pinned
        self.registered = registered
        self.base = base
        self.id = next(_ids)


def is_oom(e: BaseException) -> bool:
    if isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    msg = str(e).lower()
    return "out of memory" in msg or "can't allocate" in msg or "cannot allocate" in msg or "failed to allocate" in msg


_is_oom = is_oom  # backwards compatible name


def default_device() -> str:
    """Best available compute device: CUDA (NVIDIA / AMD ROCm) > Intel XPU > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    try:
        if xpu is not None and xpu.is_available():
            return "xpu"
    except Exception:  # noqa: BLE001
        pass
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    try:
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


class TorchBackend:
    PAGE = 4096

    def __init__(self, device="cuda", pin_memory: bool = True):
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        # unified memory: the "device" is system RAM, so a separate RAM tier would be a second copy
        self.unified = self.device.type in ("cpu", "mps")
        if self.is_cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            self.copy_stream = torch.cuda.Stream(device=self.device)
        else:
            self.copy_stream = None
        self.pin = bool(pin_memory) and self.is_cuda
        self._cudart = None
        self._register_broken = False
        self.pinned_bytes = 0
        self.pageable_bytes = 0
        self.pin_failures = 0
        self._scratch: Optional[torch.Tensor] = None
        self._dtypes = {}

    # ------------------------------------------------------------------ memory info
    def mem_free(self) -> int:
        """Bytes we can still put weights in: driver-free + already reserved by torch but unused."""
        t = self.device.type
        if t == "cuda":
            free, _total = torch.cuda.mem_get_info(self.device)
            reserved_unused = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            return int(free + max(0, reserved_unused))
        if t == "xpu":
            try:
                free, _total = torch.xpu.mem_get_info(self.device)
                reserved_unused = torch.xpu.memory_reserved(self.device) - torch.xpu.memory_allocated(self.device)
                return int(free + max(0, reserved_unused))
            except Exception:  # noqa: BLE001
                return max(0, self.mem_total() - int(torch.xpu.memory_allocated(self.device)))
        if t == "mps":
            try:
                return max(0, self.mem_total() - int(torch.mps.driver_allocated_memory()))
            except Exception:  # noqa: BLE001
                pass
        from .utils import host_memory

        return host_memory()[1]

    def mem_total(self) -> int:
        t = self.device.type
        if t == "cuda":
            return int(torch.cuda.get_device_properties(self.device).total_memory)
        if t == "xpu":
            return int(torch.xpu.get_device_properties(self.device).total_memory)
        if t == "mps":
            try:
                return int(torch.mps.recommended_max_memory())
            except Exception:  # noqa: BLE001
                pass
        from .utils import host_memory

        return host_memory()[0]

    def peak_allocated(self) -> Optional[int]:
        """Peak bytes allocated by PyTorch since the last reset (CUDA only)."""
        if not self.is_cuda:
            return None
        return int(torch.cuda.max_memory_allocated(self.device))

    def allocated(self) -> Optional[int]:
        if not self.is_cuda:
            return None
        return int(torch.cuda.memory_allocated(self.device))

    def reset_peak(self) -> None:
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def empty_cache(self) -> None:
        t = self.device.type
        try:
            if t == "cuda":
                torch.cuda.empty_cache()
            elif t == "xpu":
                torch.xpu.empty_cache()
            elif t == "mps":
                torch.mps.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ device buffers
    def alloc_device(self, nbytes: int) -> DevBuf:
        try:
            t = torch.empty(int(nbytes), dtype=torch.uint8, device=self.device)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise DeviceOOM(str(e)) from e
            raise
        return DevBuf(t, int(nbytes))

    def free_device(self, buf: DevBuf) -> None:
        buf.t = None

    def free_scratch(self) -> None:
        if self._scratch is not None:
            self.synchronize()
            self._scratch = None

    def _scratch_for(self, nbytes: int) -> torch.Tensor:
        s = self._scratch
        if s is None or s.numel() < nbytes:
            # only ever used on the copy stream (stream-ordered), so dropping the old one is safe
            self._scratch = None
            try:
                s = torch.empty(int(nbytes), dtype=torch.uint8, device=self.device)
            except Exception as e:  # noqa: BLE001
                if is_oom(e):
                    raise DeviceOOM(str(e)) from e
                raise
            self._scratch = s
        return s

    def reserve_scratch(self, nbytes: int) -> None:
        """Allocate the conversion scratch up front (on the copy stream, where it is used)."""
        if nbytes <= 0 or self.scratch_bytes >= nbytes:
            return
        if self.is_cuda:
            with torch.cuda.stream(self.copy_stream):
                self._scratch_for(nbytes)
        else:
            self._scratch_for(nbytes)

    @property
    def scratch_bytes(self) -> int:
        return 0 if self._scratch is None else int(self._scratch.numel())

    # ------------------------------------------------------------------ host buffers
    def _get_cudart(self):
        if self._cudart is None and not self._register_broken:
            try:
                rt = torch.cuda.cudart()
                if hasattr(rt, "cudaHostRegister") and hasattr(rt, "cudaHostUnregister"):
                    self._cudart = rt
                else:
                    self._register_broken = True
            except Exception:  # noqa: BLE001
                self._register_broken = True
        return self._cudart

    @staticmethod
    def _ok(rt, err) -> bool:
        success = getattr(getattr(rt, "cudaError", None), "success", None)
        if success is not None and err == success:
            return True
        try:
            return int(err) == 0
        except Exception:  # noqa: BLE001
            return "success" in str(err).lower()

    def _clear_cuda_error(self) -> None:
        """A failed runtime call leaves a 'last error' that the next kernel launch would report."""
        rt = self._cudart
        if rt is not None and hasattr(rt, "cudaGetLastError"):
            try:
                rt.cudaGetLastError()
                return
            except Exception:  # noqa: BLE001
                pass
        try:  # PyTorch clears the sticky error while raising it; swallow that one exception
            torch.zeros(1, device=self.device).add_(1)
            torch.cuda.synchronize(self.device)
        except Exception:  # noqa: BLE001
            pass

    def _aligned_cpu(self, nbytes: int, pin_memory: bool = False):
        """(base, page-aligned view of nbytes)."""
        try:
            base = torch.empty(nbytes + self.PAGE, dtype=torch.uint8, pin_memory=pin_memory)
        except Exception as e:  # noqa: BLE001
            if pin_memory:
                raise
            raise MemoryError(f"cannot allocate {nbytes} bytes of host memory: {e}") from e
        off = (-base.data_ptr()) % self.PAGE
        return base, base[off : off + nbytes]

    def _alloc_registered(self, nbytes: int) -> Optional[HostBuf]:
        rt = self._get_cudart()
        if rt is None:
            return None
        base, t = self._aligned_cpu(nbytes)
        try:
            err = rt.cudaHostRegister(t.data_ptr(), nbytes, 0)
            ok = self._ok(rt, err)
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            self.pin_failures += 1
            self._clear_cuda_error()
            if self.pin_failures == 1:
                logger.warning("could not page-lock more RAM; continuing with ordinary memory (slower copies)")
            self.pageable_bytes += nbytes  # keep the allocation, just unpinned
            return HostBuf(t, nbytes, pinned=False, registered=False, base=base)
        self.pinned_bytes += nbytes
        return HostBuf(t, nbytes, pinned=True, registered=True, base=base)

    def alloc_host(self, nbytes: int, pinned: bool = True) -> HostBuf:
        nbytes = max(1, int(nbytes))
        if pinned and self.pin and self.pin_failures < 3:
            hb = self._alloc_registered(nbytes)
            if hb is not None:
                return hb
            if nbytes <= 64 * 1024 * 1024:  # small: torch's pinned allocator wastes little
                try:
                    base, t = self._aligned_cpu(nbytes, pin_memory=True)
                    self.pinned_bytes += nbytes
                    return HostBuf(t, nbytes, pinned=True, registered=False, base=base)
                except Exception:  # noqa: BLE001
                    pass
        base, t = self._aligned_cpu(nbytes)
        self.pageable_bytes += nbytes
        return HostBuf(t, nbytes, pinned=False, registered=False, base=base)

    def free_host(self, buf: HostBuf) -> None:
        if buf.t is None:
            return
        if buf.registered and self._cudart is not None:
            try:
                err = self._cudart.cudaHostUnregister(buf.t.data_ptr())
                if not self._ok(self._cudart, err):
                    self._clear_cuda_error()
            except Exception:  # noqa: BLE001
                pass
            self.pinned_bytes -= buf.nbytes
        elif buf.pinned:
            self.pinned_bytes -= buf.nbytes
        else:
            self.pageable_bytes -= buf.nbytes
        buf.t = None
        buf.np = None
        buf.base = None

    # ------------------------------------------------------------------ copies & sync
    def _tdt(self, st: str) -> torch.dtype:
        d = self._dtypes.get(st)
        if d is None:
            d = self._dtypes[st] = torch_dtype(st)
        return d

    def _transfer(self, d: torch.Tensor, h: torch.Tensor, layout, non_blocking: bool) -> None:
        """Host image -> device image: plain copies, then raw upload + on-device dtype conversion."""
        for c in layout.copies:
            d[c.dev_offset : c.dev_offset + c.nbytes].copy_(h[c.host_offset : c.host_offset + c.nbytes], non_blocking=non_blocking)
        if layout.cast_groups:
            scratch = self._scratch_for(layout.scratch_bytes)
            for g in layout.cast_groups:
                raw = scratch[: g.nbytes]
                raw.copy_(h[g.host_offset : g.host_offset + g.nbytes], non_blocking=non_blocking)
                for k in g.casts:
                    src = raw[k.rel_offset : k.rel_offset + k.src_nbytes].view(self._tdt(k.src_dtype))
                    dst = d[k.dev_offset : k.dev_offset + k.dst_nbytes].view(self._tdt(k.dst_dtype))
                    dst.copy_(src)

    def h2d(self, dst: DevBuf, src: HostBuf, layout, wait_event=None):
        if dst.t is None or src.t is None:
            raise RuntimeError("h2d on a freed buffer")
        if dst.nbytes < layout.nbytes or src.nbytes < layout.host_nbytes:
            raise RuntimeError(f"buffer too small for {layout.name}")
        if not self.is_cuda:
            self._transfer(dst.t, src.t, layout, non_blocking=False)
            return None
        with torch.cuda.stream(self.copy_stream):
            if wait_event is not None:
                self.copy_stream.wait_event(wait_event)
            self._transfer(dst.t, src.t, layout, non_blocking=src.pinned)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        return ev

    def record_compute(self):
        if not self.is_cuda:
            return None
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(self.device))
        return ev

    def compute_wait(self, ev) -> None:
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)

    def event_done(self, ev) -> bool:
        return True if ev is None else bool(ev.query())

    def event_sync(self, ev) -> None:
        if ev is not None:
            ev.synchronize()

    def synchronize(self) -> None:
        t = self.device.type
        if t == "cuda":
            torch.cuda.synchronize(self.device)
        elif t == "xpu":
            torch.xpu.synchronize(self.device)
        elif t == "mps":
            torch.mps.synchronize()
