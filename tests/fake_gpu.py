"""A simulated asynchronous GPU for testing the scheduler without CUDA.

Two in-order queues (copy stream, compute stream) execute lazily and in a random interleaving,
respecting event dependencies, exactly like real CUDA streams. Copies read their source *when they
execute*, and compute "checks" read the bound buffer when they execute, so any ordering bug in the
scheduler (missing wait, premature slot or staging reuse) shows up as corrupted data.
"""

from __future__ import annotations

import itertools
import random
from collections import deque

import numpy as np


def apply_transfer(dev: np.ndarray, host: np.ndarray, layout) -> None:
    """Reference implementation of a unit transfer: copy runs + dtype casts (what the GPU does)."""
    from airdiffusion.casting import convert_into

    for c in layout.copies:
        dev[c.dev_offset : c.dev_offset + c.nbytes] = host[c.host_offset : c.host_offset + c.nbytes]
    for g in layout.cast_groups:
        raw = host[g.host_offset : g.host_offset + g.nbytes].copy()  # the GPU scratch buffer
        for k in g.casts:
            convert_into(raw[k.rel_offset : k.rel_offset + k.src_nbytes], k.src_dtype, dev[k.dev_offset : k.dev_offset + k.dst_nbytes], k.dst_dtype)


class Ev:
    _ids = itertools.count()

    def __init__(self, kind):
        self.kind = kind
        self.done = False
        self.id = next(Ev._ids)


class Buf:
    _ids = itertools.count()

    def __init__(self, n, pinned=False):
        self.np = np.zeros(n, dtype=np.uint8)
        self.n = n
        self.pinned = pinned
        self.freed = False
        self.id = next(Buf._ids)


class FakeGPU:
    def __init__(self, seed=0, laziness=0.6, vram=None, host=None, compute_first=False):
        self.rng = random.Random(seed)
        self.compute_first = compute_first  # adversarial: run compute before pending copies when allowed
        self.copy_q = deque()
        self.comp_q = deque()
        self.errors = []
        self.laziness = laziness  # probability of NOT advancing on each opportunity
        self.vram_limit = vram
        self.host_limit = host
        self.vram_used = 0
        self.host_used = 0
        self.n_copies = 0

    # allocation ------------------------------------------------------------
    def alloc_device(self, n):
        if self.vram_limit is not None and self.vram_used + n > self.vram_limit:
            from airdiffusion.scheduler import DeviceOOM

            raise DeviceOOM(f"fake OOM allocating {n}")
        self.vram_used += n
        return Buf(n)

    def free_device(self, b):
        assert not b.freed, "double free (device)"
        b.freed = True
        self.vram_used -= b.n

    def alloc_host(self, n, pinned=True):
        if self.host_limit is not None and self.host_used + n > self.host_limit:
            raise MemoryError("fake host OOM")
        self.host_used += n
        return Buf(n, pinned)

    def free_host(self, b):
        assert not b.freed, "double free (host)"
        b.freed = True
        self.host_used -= b.n

    # streams ---------------------------------------------------------------
    def h2d(self, dst, src, layout, wait_event):
        assert not dst.freed and not src.freed, "copy with freed buffer"
        assert layout.nbytes <= dst.n and layout.host_nbytes <= src.n, "buffer too small for unit"
        ev = Ev("copy")
        self.copy_q.append(("copy", dst, src, layout, wait_event, ev))
        self._progress()
        return ev

    def record_compute(self):
        ev = Ev("compute")
        self.comp_q.append(("record", ev))
        self._progress()
        return ev

    def compute_wait(self, ev):
        if ev is not None:
            self.comp_q.append(("wait", ev))

    def check(self, buf, expected, tag):
        self.comp_q.append(("check", buf, expected, tag))
        self._progress()

    def event_done(self, ev):
        self._progress()
        return ev.done

    def event_sync(self, ev):
        guard = 0
        while not ev.done:
            if not self._step(force=True):
                raise RuntimeError("deadlock: event can never complete")
            guard += 1
            assert guard < 10_000_000

    def synchronize(self):
        while self.copy_q or self.comp_q:
            if not self._step(force=True):
                raise RuntimeError("deadlock in synchronize")

    # execution -------------------------------------------------------------
    def _exec_head(self, q):
        if not q:
            return False
        op = q[0]
        if op[0] == "copy":
            _, dst, src, layout, wait_ev, ev = op
            if wait_ev is not None and not wait_ev.done:
                return False
            assert not dst.freed and not src.freed, "copy executed on freed buffer"
            apply_transfer(dst.np, src.np, layout)
            ev.done = True
            self.n_copies += 1
        elif op[0] == "record":
            op[1].done = True
        elif op[0] == "wait":
            if not op[1].done:
                return False
        elif op[0] == "check":
            _, buf, expected, tag = op
            exp, mask = expected if isinstance(expected, tuple) else (expected, None)
            if buf.freed:
                self.errors.append(f"{tag}: compute read a freed buffer")
            else:
                got = buf.np[: len(exp)]
                ok = np.array_equal(got, exp) if mask is None else np.array_equal(got[mask], exp[mask])
                if not ok:
                    self.errors.append(f"{tag}: wrong bytes bound for compute")
        q.popleft()
        return True

    def _step(self, force=False):
        order = [self.copy_q, self.comp_q]
        if self.compute_first:
            order = [self.comp_q, self.copy_q]
        else:
            self.rng.shuffle(order)
        for q in order:
            if self._exec_head(q):
                return True
        return False

    def _progress(self):
        while self.rng.random() > self.laziness:
            if not self._step():
                break


class FakeJob:
    def __init__(self, reader, dest, data, rng, laziness):
        self.reader = reader
        self.dest = dest
        self.data = data
        self.rng = rng
        self.laziness = laziness
        self.completed = False

    def _complete(self):
        if not self.completed:
            self.failed = self.rng.random() < self.reader.fail_rate
            if self.failed:  # a flaky disk / USB hiccup: garbage in the buffer, an error on wait
                self.dest[: len(self.data)] = 0xEE
                self.reader.failures += 1
            else:
                self.dest[: len(self.data)] = self.data
            self.completed = True

    def done(self):
        if not self.completed and self.rng.random() > self.laziness:
            self._complete()
        return self.completed

    def wait(self):
        self._complete()
        if self.failed:
            raise OSError(5, "Input/output error (injected)")
        return 0.0


class FakeReader:
    """Writes the expected bytes of a unit into the destination at a random later time."""

    def __init__(self, data_by_label, seed=0, laziness=0.5):
        self.data = data_by_label
        self.rng = random.Random(seed + 1)
        self.laziness = laziness
        self.jobs = []
        self.submitted = 0
        self.fail_rate = 0.0
        self.failures = 0

    def submit(self, ops, dest, label="", direct=False):
        job = FakeJob(self, dest, self.data[label], self.rng, self.laziness)
        self.jobs.append(job)
        self.submitted += 1
        # a buffer must never receive two outstanding reads at once
        for other in self.jobs:
            if other is not job and not other.completed and other.dest.__array_interface__["data"][0] == dest.__array_interface__["data"][0]:
                raise AssertionError("two reads in flight into the same buffer")
        return job
