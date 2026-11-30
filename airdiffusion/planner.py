"""Tier placement (torch-free).

Every streamed unit is assigned to one of three tiers:

* ``gpu``  - kept in VRAM for the whole run (no transfer cost per step)
* ``ram``  - cached in pinned system RAM after the first read; copied to the GPU each pass
              over a separate CUDA stream while the previous block computes
* ``disk`` - read from the SSD each pass, ahead of time, by background threads

Diffusion runs the same blocks 20-50 times per image, so anything that fits in VRAM or RAM should
stay there. What is left for disk is *spread evenly* through the block order (instead of being the
last N blocks), so every disk read has several RAM/VRAM-resident blocks of compute in front of it to
hide behind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0

TIER_GPU = "gpu"
TIER_RAM = "ram"
TIER_DISK = "disk"


def spread_order(n: int) -> List[int]:
    """A permutation of range(n) whose every prefix is spread evenly over 0..n-1."""
    if n <= 0:
        return []
    keyed = sorted(range(n), key=lambda i: ((i * GOLDEN) % 1.0, i))
    return keyed


def plan_tiers(
    sizes: Sequence[int],
    gpu_budget: int,
    ram_budget: int,
    allow_gpu: bool = True,
    allow_ram: bool = True,
    host_sizes: Optional[Sequence[int]] = None,
    never_called: Optional[Sequence[bool]] = None,
) -> List[str]:
    """Assign tiers. ``sizes`` are device bytes (VRAM tier), ``host_sizes`` raw host bytes (RAM tier).

    Units flagged in ``never_called`` (known not to run, e.g. an unused vision tower) stay on disk.
    """
    n = len(sizes)
    hs = list(host_sizes) if host_sizes is not None else list(sizes)
    skip = list(never_called) if never_called is not None else [False] * n
    tiers = [TIER_DISK] * n
    gpu_left = max(0, int(gpu_budget)) if allow_gpu else 0
    for i in spread_order(n):
        if not skip[i] and sizes[i] <= gpu_left:
            tiers[i] = TIER_GPU
            gpu_left -= sizes[i]
    rest = [i for i in range(n) if tiers[i] != TIER_GPU and not skip[i]]
    ram_left = max(0, int(ram_budget)) if allow_ram else 0
    for j in spread_order(len(rest)):
        i = rest[j]
        if hs[i] <= ram_left:
            tiers[i] = TIER_RAM
            ram_left -= hs[i]
    return tiers


@dataclass
class PlanSummary:
    n_units: int
    total: int
    gpu_bytes: int
    ram_bytes: int
    disk_bytes: int
    n_gpu: int
    n_ram: int
    n_disk: int
    max_unit: int

    def describe(self, fmt) -> str:
        return (
            f"{self.n_units} blocks ({fmt(self.total)}): "
            f"{self.n_gpu} in VRAM ({fmt(self.gpu_bytes)}), "
            f"{self.n_ram} in RAM ({fmt(self.ram_bytes)}), "
            f"{self.n_disk} streamed from disk ({fmt(self.disk_bytes)} per pass)"
        )


def summarize(sizes: Sequence[int], tiers: Sequence[str]) -> PlanSummary:
    g = [s for s, t in zip(sizes, tiers) if t == TIER_GPU]
    r = [s for s, t in zip(sizes, tiers) if t == TIER_RAM]
    d = [s for s, t in zip(sizes, tiers) if t == TIER_DISK]
    return PlanSummary(
        n_units=len(sizes),
        total=sum(sizes),
        gpu_bytes=sum(g),
        ram_bytes=sum(r),
        disk_bytes=sum(d),
        n_gpu=len(g),
        n_ram=len(r),
        n_disk=len(d),
        max_unit=max(sizes) if sizes else 0,
    )


@dataclass
class Budgets:
    gpu_weights: int  # bytes of VRAM for resident (gpu-tier) blocks
    ram_cache: int  # bytes of pinned RAM for ram-tier blocks
    slots: int  # number of GPU streaming slots
    staging: int  # number of pinned staging buffers


def auto_budgets(
    *,
    vram_free: int,
    ram_total: int,
    ram_available: int,
    max_stream_unit: int,
    resident_bytes: int,
    vram_reserve: int,
    ram_reserve: int,
    num_slots: int,
    num_staging: int,
    vram_cap: Optional[int] = None,
    ram_cap: Optional[int] = None,
    ram_fraction: float = 0.6,
    max_host_unit: Optional[int] = None,
    scratch_bytes: int = 0,
) -> Budgets:
    """Turn free memory into weight budgets.

    VRAM: free - activation reserve - resident (non-block) weights - streaming slots.
    RAM : min(available - reserve, fraction * total) - staging buffers.
    Explicit caps (user settings) are honoured as upper bounds.
    """
    slots_bytes = num_slots * max_stream_unit + max(0, int(scratch_bytes))
    host_unit = max_stream_unit if max_host_unit is None else max_host_unit
    gpu = vram_free - vram_reserve - resident_bytes - slots_bytes
    if vram_cap is not None:
        gpu = min(gpu, vram_cap)
    if ram_cap is not None:
        # an explicit setting may exceed the automatic fraction, but never what is actually free
        ram = min(ram_cap, ram_available - 2 * 1024 ** 3) if ram_available > 0 else ram_cap
    else:
        ram = min(ram_available - ram_reserve, int(ram_fraction * ram_total)) if ram_total > 0 else 0
    ram -= num_staging * host_unit
    return Budgets(gpu_weights=max(0, int(gpu)), ram_cache=max(0, int(ram)), slots=num_slots, staging=num_staging)
