"""Backend-agnostic block streaming scheduler (torch-free).

The scheduler decides *when* each unit's bytes move disk -> host -> device. It knows nothing
about PyTorch; a backend object performs allocations, copies and synchronisation. The torch
backend lives in ``torch_backend.py``; the test-suite drives this file with a simulated
asynchronous GPU to verify the ordering rules below.

Rules it guarantees
-------------------
1. A unit is only bound for compute after the transfer that filled its device buffer has completed
   (the compute stream waits on the transfer event).
2. A streaming slot is only overwritten after compute has finished reading it (transfers wait on the
   slot's ``free_event`` recorded when the unit's forward returned).
3. A host staging buffer is only reused once the transfer reading from it has completed, and a
   buffer is never handed to the GPU (or reused) while reader threads are still writing into it.
4. Reads are issued ahead of time in the predicted execution order, learned from the previous
   pass (diffusion re-runs the same sequence of blocks every denoising step).

Backend interface
-----------------
``alloc_device(n) / free_device(b)``          device byte buffers
``alloc_host(n, pinned) / free_host(b)``        host byte buffers, ``b.np`` is a writable uint8 array
``h2d(dst, src, layout, wait_event) -> event``  async transfer (copies + dtype casts) on the copy stream
``record_compute() -> event``                   marks the point where compute finished with a slot
``compute_wait(event)``                         compute stream waits for ``event``
``event_done(event) -> bool``, ``event_sync(event)``, ``synchronize()``
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

from .layout import UnitLayout, apply_on_host, compact_worthwhile, raw_layout
from .planner import TIER_DISK, TIER_GPU, TIER_RAM
from .utils import logger

EMPTY, LOADING, READY = 0, 1, 2


class DeviceOOM(RuntimeError):
    """Raised by backends when a device allocation fails."""


class Unit:
    __slots__ = (
        "idx",
        "name",
        "layout",
        "nbytes",
        "host_nbytes",
        "tier",
        "dev_buf",
        "dev_state",
        "dev_event",
        "ram_buf",
        "ram_state",
        "ram_job",
        "ram_raw",
        "ram_compact",
        "ram_layout",
        "ram_nbytes",
        "calls",
        "payload",
    )

    def __init__(self, idx: int, name: str, layout: UnitLayout, payload=None):
        self.idx = idx
        self.name = name
        self.layout = layout
        self.nbytes = layout.nbytes  # device bytes
        self.host_nbytes = layout.host_nbytes  # host (raw image) bytes
        self.tier = TIER_DISK
        self.dev_buf = None
        self.dev_state = EMPTY
        self.dev_event = None
        self.ram_buf = None
        self.ram_state = EMPTY
        self.ram_job = None
        self.ram_raw = None  # raw file bytes while a compact RAM copy is being converted
        self.set_compact(compact_worthwhile(layout))
        self.calls = 0
        self.payload = payload  # owner-specific data (the torch layer stores binding info here)

    def set_compact(self, on: bool) -> None:
        """Compact RAM copy: store the converted device image (e.g. bf16 from an fp32 file) in RAM,
        converted once, instead of the raw file bytes - less RAM and less PCIe traffic per pass."""
        self.ram_compact = bool(on)
        self.ram_layout = raw_layout(self.layout.nbytes, self.layout.name) if on else self.layout
        self.ram_nbytes = self.layout.nbytes if on else self.layout.host_nbytes

    def __repr__(self) -> str:  # pragma: no cover
        return f"Unit({self.idx}, {self.name}, {self.tier})"


class Slot:
    __slots__ = ("id", "buf", "nbytes", "owner", "copy_event", "free_event", "in_use", "last_use")

    def __init__(self, sid: int, buf, nbytes: int):
        self.id = sid
        self.buf = buf
        self.nbytes = nbytes
        self.owner: Optional[Unit] = None
        self.copy_event = None
        self.free_event = None
        self.in_use = False
        self.last_use = 0


class Staging:
    __slots__ = ("id", "buf", "nbytes", "owner", "job", "copy_event")

    def __init__(self, sid: int, buf, nbytes: int):
        self.id = sid
        self.buf = buf
        self.nbytes = nbytes
        self.owner: Optional[Unit] = None
        self.job = None
        self.copy_event = None


@dataclass
class StreamStats:
    passes: int = 0
    unit_calls: int = 0
    resident_hits: int = 0
    prefetch_hits: int = 0
    sync_loads: int = 0
    disk_bytes: int = 0
    h2d_bytes: int = 0
    read_stall_s: float = 0.0
    copy_stall_s: float = 0.0
    staging_steals: int = 0

    def snapshot(self) -> dict:
        return asdict(self)

    def reset(self) -> None:
        for k in asdict(self):
            setattr(self, k, type(getattr(self, k))())


class _ConvertJob:
    """A RAM fill that converts after reading: same done()/wait() interface as a read job."""

    def __init__(self, pool, read_job, fn):
        self.read_job, self.fn, self.pool, self.fut, self.stall = read_job, fn, pool, None, 0.0

    def _kick(self) -> None:
        if self.fut is None and self.read_job.done():
            self.read_job.wait()  # raises the I/O error, if any
            self.fut = self.pool.submit(self.fn)

    def done(self) -> bool:
        self._kick()
        return self.fut is not None and self.fut.done()

    def wait(self) -> float:
        t0 = time.perf_counter()
        if self.fut is None:
            self.read_job.wait()
            self.fut = self.pool.submit(self.fn)
        self.fut.result()
        return time.perf_counter() - t0


def _safe_wait(job) -> bool:
    try:
        job.wait()
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning(f"background read failed: {e}")
        return False


class StreamScheduler:
    def __init__(
        self,
        units: Sequence[Unit],
        backend,
        reader,
        *,
        num_slots: int = 2,
        num_staging: int = 3,
        read_ahead: int = 4,
        h2d_ahead: int = 1,
        read_ahead_bytes: Optional[int] = None,
        name: str = "",
    ):
        self.units: List[Unit] = list(units)
        self.N = len(self.units)
        self.be = backend
        self.reader = reader
        self.name = name
        self.num_slots = max(1, int(num_slots))
        self.num_staging = max(1, int(num_staging))
        self.read_ahead = max(0, int(read_ahead))
        self.read_ahead_bytes = read_ahead_bytes
        self.h2d_ahead = max(0, min(int(h2d_ahead), self.num_slots - 1))
        self.direct_disk = False  # unbuffered reads for per-pass disk-tier reads
        self.slots: List[Slot] = []
        self.staging: List[Staging] = []
        self.slot_bytes = 0
        self.staging_bytes = 0
        self.succ = {}
        self.prev: Optional[Unit] = None
        self.tick = 0
        self.stats = StreamStats()
        self.prepared = False
        self.slots_changed = False
        self.max_compacting = 2  # conversions in flight (each holds a raw buffer)
        self._pool = None

    def _convert_pool(self):
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="airdiffusion-convert")
        return self._pool

    def _ram_job_done(self, u: Unit) -> None:
        u.ram_job = None
        if u.ram_raw is not None:
            self.be.free_host(u.ram_raw)
            u.ram_raw = None

    def _start_ram_fill(self, u: Unit) -> bool:
        """Start reading u into its RAM copy (converting it once if compact). False = try later."""
        if not u.ram_compact:
            u.ram_job = self.reader.submit(u.layout.ops, u.ram_buf.np, label=u.name, direct=True)
            return True
        try:
            raw = self.be.alloc_host(u.host_nbytes, pinned=False)
        except MemoryError:
            return False
        dest, src, lay = u.ram_buf.np, raw.np, u.layout
        job = self.reader.submit(lay.ops, src, label=u.name, direct=True)
        u.ram_raw = raw
        u.ram_job = _ConvertJob(self._convert_pool(), job, lambda: apply_on_host(dest, src, lay))
        return True

    # ------------------------------------------------------------------ configuration
    def configure(self, *, num_slots=None, num_staging=None, h2d_ahead=None, read_ahead=None, read_ahead_bytes=None) -> None:
        """Change pipelining depth; only allowed while nothing is allocated (after suspend/release)."""
        if self.slots or self.staging:
            raise RuntimeError("configure() requires a suspended scheduler")
        if num_slots is not None:
            self.num_slots = max(1, int(num_slots))
        if num_staging is not None:
            self.num_staging = max(1, int(num_staging))
        if read_ahead is not None:
            self.read_ahead = max(0, int(read_ahead))
        if read_ahead_bytes is not None:
            self.read_ahead_bytes = read_ahead_bytes
        if h2d_ahead is not None:
            self.h2d_ahead = max(0, int(h2d_ahead))
        self.h2d_ahead = max(0, min(self.h2d_ahead, self.num_slots - 1))

    # ------------------------------------------------------------------ lifecycle
    def assign_tiers(self, tiers: Sequence[str]) -> None:
        if len(tiers) != self.N:
            raise ValueError("tiers length mismatch")
        for u, t in zip(self.units, tiers):
            self.set_tier(u, t)

    def set_tier(self, u: Unit, t: str) -> None:
        """Move one unit to another tier. The caller must have unbound it from the model."""
        if u.tier == t:
            return
        frees_ram = t != TIER_RAM and t != TIER_GPU and u.ram_buf is not None
        if self.prepared and (u.dev_buf is not None or frees_ram):
            # at runtime (auto-tuning, RAM watchdog) queued copies and kernels may still read the
            # buffers freed below; a freed block can be handed to the copy stream immediately
            self.be.synchronize()
        if u.dev_buf is not None:
            if u.dev_state == LOADING and u.dev_event is not None:
                self.be.event_sync(u.dev_event)
            self.be.free_device(u.dev_buf)
            u.dev_buf = None
        u.dev_state, u.dev_event = EMPTY, None
        if frees_ram:
            if u.ram_job is not None:
                _safe_wait(u.ram_job)
            self._ram_job_done(u)
            self.be.free_host(u.ram_buf)
            u.ram_buf = None
            u.ram_state = EMPTY
        if t == TIER_GPU and self.prepared:
            u.dev_buf = self.be.alloc_device(u.nbytes)  # may raise DeviceOOM; caller handles
        u.tier = t
        if t != TIER_GPU and self.prepared:
            if not self.slots:
                self.slot_bytes = u.nbytes
                for i in range(self.num_slots):
                    self.slots.append(Slot(i, self.be.alloc_device(self.slot_bytes), self.slot_bytes))
                self.slots_changed = True
            elif u.nbytes > self.slot_bytes:
                self._resize_slots(u.nbytes)

    def _resize_slots(self, nbytes: int) -> None:
        """Grow the streaming slots (rare: a unit larger than all streamed ones left VRAM)."""
        self.be.synchronize()
        for s in self.slots:
            if s.in_use:
                raise RuntimeError("cannot resize slots while a unit is bound")
            self.be.free_device(s.buf)
        old = len(self.slots)
        self.slots = []
        self.slot_bytes = nbytes
        for i in range(old):
            self.slots.append(Slot(i, self.be.alloc_device(nbytes), nbytes))
        self.slots_changed = True  # owners must drop cached views of the old slot buffers

    @property
    def tiers(self) -> List[str]:
        return [u.tier for u in self.units]

    def prepare(self) -> None:
        """Allocate VRAM for gpu-tier units and the streaming slots."""
        for u in self.units:
            if u.tier == TIER_GPU and u.dev_buf is None:
                u.dev_buf = self.be.alloc_device(u.nbytes)
                u.dev_state, u.dev_event = EMPTY, None
        streamed = [u for u in self.units if u.tier != TIER_GPU]
        if streamed and not self.slots:
            self.slot_bytes = max(u.nbytes for u in streamed)
            for i in range(self.num_slots):
                self.slots.append(Slot(i, self.be.alloc_device(self.slot_bytes), self.slot_bytes))
        self.prepared = True

    def _ensure_staging(self) -> None:
        if self.staging:
            return
        self.staging_bytes = max(u.host_nbytes for u in self.units)
        for i in range(self.num_staging):
            try:
                buf = self.be.alloc_host(self.staging_bytes, pinned=True)
            except MemoryError:
                if not self.staging:
                    raise
                logger.warning(f"{self.name}: low on RAM, using {len(self.staging)} staging buffer(s)")
                break
            self.staging.append(Staging(i, buf, self.staging_bytes))

    def _quiesce(self) -> None:
        for st in self.staging:
            if st.job is not None:
                _safe_wait(st.job)
        for u in self.units:
            if u.ram_job is not None:
                ok = _safe_wait(u.ram_job)
                self._ram_job_done(u)
                u.ram_state = READY if ok else EMPTY
        self.be.synchronize()
        for u in self.units:
            if u.dev_state == LOADING:
                u.dev_state, u.dev_event = READY, None
        for s in self.slots:
            s.in_use = False
            s.copy_event = None
            s.free_event = None
        for st in self.staging:
            st.job = None
            st.owner = None
            st.copy_event = None

    def suspend(self) -> None:
        """Free streaming slots and staging buffers; keep the VRAM/RAM caches."""
        self._quiesce()
        for s in self.slots:
            self.be.free_device(s.buf)
        self.slots = []
        for st in self.staging:
            self.be.free_host(st.buf)
        self.staging = []
        self.prev = None
        self.prepared = False

    def release(self) -> None:
        """Free everything this scheduler holds."""
        self.suspend()
        for u in self.units:
            if u.dev_buf is not None:
                self.be.free_device(u.dev_buf)
                u.dev_buf = None
            u.dev_state, u.dev_event = EMPTY, None
            self._ram_job_done(u)
            if u.ram_buf is not None:
                self.be.free_host(u.ram_buf)
                u.ram_buf = None
            u.ram_state = EMPTY

    def resident_bytes(self) -> Tuple[int, int]:
        """(VRAM bytes, RAM bytes) currently held."""
        v = sum(u.nbytes for u in self.units if u.dev_buf is not None) + sum(s.nbytes for s in self.slots)
        r = sum(u.ram_nbytes for u in self.units if u.ram_buf is not None) + sum(st.nbytes for st in self.staging)
        return v, r

    def drop_ram_copies_of_gpu_units(self) -> None:
        """After a unit was promoted RAM->GPU and has loaded, its RAM copy is redundant."""
        for u in self.units:
            if u.tier == TIER_GPU and u.dev_state == READY and u.ram_buf is not None and u.ram_job is None:
                if u.dev_event is not None:
                    if not self.be.event_done(u.dev_event):
                        continue  # the upload from this RAM copy is still queued
                    u.dev_event = None
                self.be.free_host(u.ram_buf)
                u.ram_buf = None
                u.ram_state = EMPTY

    # ------------------------------------------------------------------ hook entry points
    def on_pass_start(self) -> None:
        stale = [s for s in self.slots if s.in_use]
        if stale:  # a previous forward was interrupted (exception / Ctrl+C)
            self.be.synchronize()
            for s in stale:
                s.in_use = False
                s.free_event = None
        self.stats.passes += 1
        self.drop_ram_copies_of_gpu_units()
        self._maybe_free_staging()

    def begin(self, u: Unit):
        """Make ``u``'s bytes available on the device; return the device buffer to bind."""
        if not self.prepared:
            self.prepare()
        self.tick += 1
        u.calls += 1
        self.stats.unit_calls += 1
        if self.prev is not None and self.prev is not u:
            self.succ[self.prev.idx] = u.idx
        self.prev = u
        buf = self._ensure_device(u)
        self._pump(u)
        return buf

    def end(self, u: Unit) -> None:
        if u.tier == TIER_GPU:
            return
        s = self._slot_of(u)
        if s is not None and s.in_use:
            s.free_event = self.be.record_compute()
            s.in_use = False
            s.last_use = self.tick

    def preload(self) -> None:
        """Fill the VRAM and RAM tiers now instead of during the first pass."""
        if not self.prepared:
            self.prepare()
        for u in self.units:
            if u.tier == TIER_RAM and u.ram_state == EMPTY:
                self._host_data(u, block=False)
        for u in self.units:
            if u.tier == TIER_GPU and u.dev_state == EMPTY:
                src = self._host_data(u, block=True)
                u.dev_event = self._h2d(src, u.dev_buf, u, wait=None)
                u.dev_state = LOADING
        for u in self.units:
            if u.tier == TIER_RAM and u.ram_state == EMPTY:
                self._host_data(u, block=True)  # ones deferred while conversions were in flight
        for u in self.units:
            if u.tier == TIER_RAM and u.ram_state == LOADING and not self._finish_ram(u, block=False):
                logger.warning(f"{self.name}: reading {u.name} failed; it will be read again when needed")
        self.be.synchronize()
        for u in self.units:
            if u.dev_state == LOADING:
                u.dev_state, u.dev_event = READY, None
        self.drop_ram_copies_of_gpu_units()
        self._maybe_free_staging()

    # ------------------------------------------------------------------ internals
    def _slot_of(self, u: Unit) -> Optional[Slot]:
        for s in self.slots:
            if s.owner is u:
                return s
        return None

    def _staging_of(self, u: Unit) -> Optional[Staging]:
        for st in self.staging:
            if st.owner is u:
                return st
        return None

    def _predict(self, u: Unit, n: int) -> List[Unit]:
        out: List[Unit] = []
        if n <= 0 or self.N <= 1:
            return out
        seen = {u.idx}
        cur = u.idx
        for _ in range(n):
            nxt = self.succ.get(cur, (cur + 1) % self.N)
            if nxt in seen:
                break
            out.append(self.units[nxt])
            seen.add(nxt)
            cur = nxt
        return out

    def _distance(self, v: Optional[Unit]) -> int:
        if v is None or self.prev is None:
            return self.N + 1
        for d, w in enumerate(self._predict(self.prev, self.N), start=1):
            if w is v:
                return d
        return self.N + 1

    def _wait_read(self, job) -> None:
        if job.done():
            job.wait()  # surfaces I/O errors, returns immediately
            return
        self.stats.read_stall_s += job.wait()

    def _maybe_free_staging(self) -> None:
        if not self.staging:
            return
        if any(u.tier == TIER_DISK for u in self.units):
            return
        if any(u.tier == TIER_GPU and u.dev_state == EMPTY for u in self.units):
            return
        for st in self.staging:  # data staged for a block that is no longer read from disk
            if st.owner is not None and st.owner.tier != TIER_DISK:
                if st.job is not None:
                    _safe_wait(st.job)  # a read-ahead nobody will consume now
                    st.job = None
                st.owner = None
        if any(st.owner is not None or st.job is not None for st in self.staging):
            return
        for st in self.staging:
            if st.copy_event is not None:
                self.be.event_sync(st.copy_event)
            self.be.free_host(st.buf)
        self.staging = []

    def _h2d(self, src, dst_buf, u: Unit, wait):
        kind, obj = src
        if kind == "ram":
            ev = self.be.h2d(dst_buf, u.ram_buf, u.ram_layout, wait)
        else:
            ev = self.be.h2d(dst_buf, obj.buf, u.layout, wait)
        if kind == "stg":
            obj.owner = None
            obj.job = None
            obj.copy_event = ev
        self.stats.h2d_bytes += u.nbytes
        return ev

    def _take_slot(self, protect: Tuple[Unit, ...]) -> Optional[Slot]:
        cands = [s for s in self.slots if not s.in_use and not any(s.owner is p for p in protect)]
        if not cands:
            return None
        for s in cands:
            if s.owner is None:
                return s
        return min(cands, key=lambda s: s.last_use)

    def _take_staging(self, block: bool, protect: Tuple[Unit, ...]) -> Optional[Staging]:
        self._ensure_staging()
        for st in self.staging:
            if st.owner is None and st.job is None and st.copy_event is None:
                return st
        for st in self.staging:
            if st.owner is None and st.copy_event is not None and self.be.event_done(st.copy_event):
                st.copy_event = None
                return st
        if not block:
            return None
        for st in self.staging:
            if st.owner is None and st.copy_event is not None:
                t0 = time.perf_counter()
                self.be.event_sync(st.copy_event)
                self.stats.copy_stall_s += time.perf_counter() - t0
                st.copy_event = None
                return st
        cands = [st for st in self.staging if not any(st.owner is p for p in protect)]
        if not cands:
            return None
        victim = max(cands, key=lambda st: self._distance(st.owner))
        if victim.job is not None:
            _safe_wait(victim.job)  # never reuse a buffer that reader threads still write into
        victim.job = None
        victim.owner = None
        self.stats.staging_steals += 1
        return victim

    def _start_staging_read(self, st: Staging, u: Unit) -> None:
        st.owner = u
        st.copy_event = None
        # one-time fills of the VRAM tier use unbuffered reads; per-pass disk reads only if told to
        direct = self.direct_disk if u.tier == TIER_DISK else True
        st.job = self.reader.submit(u.layout.ops, st.buf.np, label=u.name, direct=direct)
        self.stats.disk_bytes += u.host_nbytes

    def _host_data(self, u: Unit, block: bool):
        """Return ("ram", u) / ("stg", staging) once u's bytes are in host memory, else None."""
        if u.tier == TIER_RAM or (u.tier == TIER_GPU and u.ram_buf is not None):
            if u.ram_state == READY:
                return ("ram", u)
            if u.ram_state == LOADING:
                if not block and not u.ram_job.done():
                    return None
                if self._finish_ram(u, block=False):
                    return ("ram", u)
                if not block:
                    return None
                # the read failed (flaky disk?): read it again right now, raise only if that fails too
            if u.tier == TIER_RAM:
                if u.ram_compact and not block and sum(1 for v in self.units if v.ram_raw is not None) >= self.max_compacting:
                    return None  # bound the raw buffers held by conversions in flight
                if u.ram_buf is None:
                    try:
                        u.ram_buf = self.be.alloc_host(u.ram_nbytes, pinned=True)
                    except MemoryError as e:
                        logger.warning(f"{self.name}: could not cache {u.name} in RAM ({e}); streaming it from disk")
                        u.tier = TIER_DISK
                if u.tier == TIER_RAM and not self._start_ram_fill(u):
                    logger.warning(f"{self.name}: no RAM to convert {u.name}; streaming it from disk")
                    self.be.free_host(u.ram_buf)
                    u.ram_buf = None
                    u.tier = TIER_DISK
                if u.tier == TIER_RAM:
                    self.stats.disk_bytes += u.host_nbytes
                    u.ram_state = LOADING
                    if not block:
                        return None
                    self._finish_ram(u, block=True)
                    return ("ram", u)
        st = self._staging_of(u)
        if st is not None:
            if st.job is None:
                return ("stg", st)
            if not block and not st.job.done():
                return None
            if self._finish_staging(st, block=False):
                return ("stg", st)
            if not block:
                return None
            # the read failed: one fresh read below, which raises if the error persists
        st = self._take_staging(block=block, protect=(u,))
        if st is None:
            if block:
                raise RuntimeError(f"{self.name}: no staging buffer available for {u.name}")
            return None
        self._start_staging_read(st, u)
        if not block:
            return None
        self._finish_staging(st, block=True)
        return ("stg", st)

    def _finish_ram(self, u: Unit, block: bool) -> bool:
        """Collect a finished RAM fill. A failed read resets the copy so it is read again later:
        a read-ahead failure stays silent (block=False), a needed one raises."""
        try:
            self._wait_read(u.ram_job)
        except Exception:
            self._ram_job_done(u)
            u.ram_state = EMPTY
            if not block:
                return False
            raise
        self._ram_job_done(u)
        u.ram_state = READY
        return True

    def _finish_staging(self, st, block: bool) -> bool:
        try:
            self._wait_read(st.job)
        except Exception:
            st.job = None
            st.owner = None  # its bytes are garbage: never hand them out
            if not block:
                return False
            raise
        st.job = None
        return True

    def _ensure_device(self, u: Unit):
        if u.tier == TIER_GPU:
            if u.dev_buf is None:  # promoted while suspended
                u.dev_buf = self.be.alloc_device(u.nbytes)
                u.dev_state = EMPTY
            if u.dev_state == READY:
                self.stats.resident_hits += 1
                return u.dev_buf
            if u.dev_state == LOADING:
                self.be.compute_wait(u.dev_event)
                u.dev_state = READY  # keep dev_event: the host copy may only go once it has fired
                self.stats.prefetch_hits += 1
                return u.dev_buf
            self.stats.sync_loads += 1
            src = self._host_data(u, block=True)
            ev = self._h2d(src, u.dev_buf, u, wait=None)
            self.be.compute_wait(ev)
            u.dev_state, u.dev_event = READY, ev
            return u.dev_buf
        s = self._slot_of(u)
        if s is not None:
            if s.copy_event is not None:
                self.be.compute_wait(s.copy_event)
                s.copy_event = None
            s.in_use = True
            self.stats.prefetch_hits += 1
            return s.buf
        self.stats.sync_loads += 1
        src = self._host_data(u, block=True)
        upcoming = tuple(self._predict(u, self.h2d_ahead))
        s = self._take_slot(protect=(u,) + upcoming) or self._take_slot(protect=(u,))
        if s is None:
            raise RuntimeError(f"{self.name}: no free streaming slot for {u.name} (nested streamed modules?)")
        ev = self._h2d(src, s.buf, u, wait=s.free_event)
        s.owner, s.copy_event = u, None
        self.be.compute_wait(ev)
        s.in_use = True
        return s.buf

    def _pump(self, u: Unit) -> None:
        horizon = max(self.h2d_ahead, self.read_ahead)
        if horizon <= 0:
            return
        upcoming = self._predict(u, horizon)
        if not upcoming:
            return
        window = upcoming[: self.h2d_ahead]
        protect = (u,) + tuple(window)
        # 1) start device transfers for the next unit(s) whose bytes are already in host memory
        for v in window:
            if v.tier == TIER_GPU:
                if v.dev_buf is None or v.dev_state != EMPTY:
                    continue
                src = self._host_data(v, block=False)
                if src is None:
                    continue
                v.dev_event = self._h2d(src, v.dev_buf, v, wait=None)
                v.dev_state = LOADING
                continue
            if self._slot_of(v) is not None:
                continue
            src = self._host_data(v, block=False)
            if src is None:
                continue
            s = self._take_slot(protect=protect)
            if s is None:
                break
            s.copy_event = self._h2d(src, s.buf, v, wait=s.free_event)
            s.owner = v
        # 2) start disk reads further ahead (bounded by count and bytes)
        budget = self.read_ahead_bytes
        spent = 0
        for v in upcoming[: self.read_ahead]:
            if budget is not None and spent >= budget:
                break
            if v.tier == TIER_GPU:
                if v.dev_state != EMPTY or self._staging_of(v) is not None:
                    continue
                if v.ram_buf is not None:  # promoted from RAM: the RAM copy is the source
                    continue
            elif v.tier == TIER_RAM:
                if v.ram_state == EMPTY:
                    self._host_data(v, block=False)
                    spent += v.host_nbytes
                continue
            else:
                if self._slot_of(v) is not None or self._staging_of(v) is not None:
                    continue
            st = self._take_staging(block=False, protect=())
            if st is None:
                break
            self._start_staging_read(st, v)
            spent += v.host_nbytes
