import random

import numpy as np
import pytest

from airdiffusion.layout import CopyOp, TensorSlot, UnitLayout, build_layout
from airdiffusion.planner import TIER_DISK, TIER_GPU, TIER_RAM
from airdiffusion.scheduler import StreamScheduler, Unit
from airdiffusion.st_index import DTYPE_SIZES, TensorRecord

from fake_gpu import FakeGPU, FakeReader, apply_transfer


def make_units(n, rng, min_kb=4, max_kb=64, mixed=False, fp32_file=False):
    """Units plus {label: host image bytes} and {label: expected device image bytes}."""
    units, host, dev = [], {}, {}
    for i in range(n):
        if not mixed:
            size = rng.randint(min_kb, max_kb) * 1024
            lay = UnitLayout(name=f"u{i}", tensors=[], nbytes=size, host_nbytes=size, ops=[], copies=[CopyOp(0, 0, size)])
            raw = np.frombuffer(rng.randbytes(size), dtype=np.uint8).copy()
            host[f"u{i}"], dev[f"u{i}"] = raw, raw
        else:
            # real layouts: several tensors, some converted to another dtype on the "GPU"
            slots, off = [], rng.randint(0, 3) * 8
            for t in range(rng.randint(1, 6)):
                src = rng.choice(["BF16", "F32", "F16"])
                dst = src if rng.random() < 0.5 else rng.choice(["BF16", "F32", "F16"])
                numel = rng.randint(1, 3000)
                if fp32_file:  # an fp32 checkpoint computed in bf16/fp16: the compact-RAM case
                    src, dst, numel = "F32", rng.choice(["BF16", "F16"]), rng.randint(1000, 9000)
                rec = TensorRecord(f"w{t}", "f.safetensors", src, (numel,), off, numel * DTYPE_SIZES[src])
                off += rec.nbytes if rng.random() < 0.8 else rec.nbytes + 8
                slots.append(TensorSlot(f"w{t}", rec, dst, (numel,)))
            lay = build_layout(f"u{i}", slots)
            raw = np.zeros(lay.host_nbytes, dtype=np.uint8)
            for s in lay.tensors:
                # finite values so float conversions are well defined
                vals = np.array([rng.uniform(-4, 4) for _ in range(s.record.numel)], dtype=np.float32)
                from airdiffusion.casting import convert_into
                convert_into(vals.view(np.uint8), "F32", raw[s.host_offset : s.host_offset + s.host_nbytes], s.record.dtype)
            out = np.zeros(lay.nbytes, dtype=np.uint8)
            apply_transfer(out, raw, lay)
            mask = np.zeros(lay.nbytes, dtype=bool)  # padding between tensors is never read
            for s in lay.tensors:
                mask[s.offset : s.offset + s.nbytes] = True
            host[f"u{i}"], dev[f"u{i}"] = raw, (out, mask)
        units.append(Unit(i, f"u{i}", lay))
    return units, host, dev


def run_sequence(sched, gpu, devdata, seq, sync=True):
    for u in seq:
        buf = sched.begin(u)
        gpu.check(buf, devdata[u.name], f"begin {u.name} call {u.calls}")
        gpu._progress()
        gpu.check(buf, devdata[u.name], f"end {u.name} call {u.calls}")
        sched.end(u)
    if sync:
        gpu.synchronize()


@pytest.mark.parametrize("seed", range(40))
def test_random_tiers_steps(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 14)
    units, data, devdata = make_units(n, rng)
    tiers = [rng.choice([TIER_GPU, TIER_RAM, TIER_DISK]) for _ in range(n)]
    gpu = FakeGPU(seed=seed, laziness=rng.choice([0.2, 0.6, 0.9]), compute_first=rng.random() < 0.5)
    reader = FakeReader(data, seed=seed, laziness=rng.choice([0.2, 0.7, 0.95]))
    sched = StreamScheduler(
        units,
        gpu,
        reader,
        num_slots=rng.choice([1, 2, 3]),
        num_staging=rng.choice([1, 2, 3, 4]),
        read_ahead=rng.choice([0, 1, 3, 6]),
        h2d_ahead=rng.choice([0, 1, 2]),
        name="t",
    )
    sched.assign_tiers(tiers)
    steps = rng.randint(1, 6)
    seq = []
    for _ in range(steps):
        sched.on_pass_start()
        seq = list(units)
        run_sequence(sched, gpu, devdata, seq)
    assert not gpu.errors, gpu.errors[:5]


@pytest.mark.parametrize("seed", range(25))
def test_unpredictable_order(seed):
    """Conditional blocks, repeats and order changes must still bind the right bytes."""
    rng = random.Random(1000 + seed)
    n = rng.randint(2, 10)
    units, data, devdata = make_units(n, rng)
    tiers = [rng.choice([TIER_GPU, TIER_RAM, TIER_DISK]) for _ in range(n)]
    gpu = FakeGPU(seed=seed, laziness=0.5)
    reader = FakeReader(data, seed=seed, laziness=0.6)
    sched = StreamScheduler(units, gpu, reader, num_slots=rng.choice([2, 3]), num_staging=rng.choice([1, 2, 3]), read_ahead=3, h2d_ahead=rng.choice([1, 2]))
    sched.assign_tiers(tiers)
    seq = [rng.choice(units) for _ in range(rng.randint(5, 60))]
    run_sequence(sched, gpu, devdata, seq)
    assert not gpu.errors, gpu.errors[:5]


@pytest.mark.parametrize("seed", range(10))
def test_suspend_release_cycles(seed):
    rng = random.Random(77 + seed)
    units, data, devdata = make_units(8, rng)
    gpu = FakeGPU(seed=seed)
    reader = FakeReader(data, seed=seed)
    sched = StreamScheduler(units, gpu, reader, num_slots=2, num_staging=2, read_ahead=3, h2d_ahead=1)
    sched.assign_tiers([TIER_GPU, TIER_RAM, TIER_DISK, TIER_RAM, TIER_GPU, TIER_DISK, TIER_DISK, TIER_RAM])
    for cycle in range(4):
        for _ in range(2):
            sched.on_pass_start()
            run_sequence(sched, gpu, devdata, units)
        if cycle % 2 == 0:
            sched.suspend()
            assert sched.slots == [] and sched.staging == []
        else:
            sched.release()
            assert gpu.vram_used == 0 and gpu.host_used == 0
    sched.release()
    assert gpu.vram_used == 0 and gpu.host_used == 0
    assert not gpu.errors


def test_steady_state_has_no_sync_loads_and_reads_only_disk_tier():
    rng = random.Random(5)
    units, data, devdata = make_units(12, rng, 16, 16)
    tiers = [TIER_GPU, TIER_RAM, TIER_DISK] * 4
    gpu = FakeGPU(seed=1, laziness=0.0)  # GPU executes immediately
    reader = FakeReader(data, seed=1, laziness=0.0)  # reads complete immediately
    sched = StreamScheduler(units, gpu, reader, num_slots=2, num_staging=3, read_ahead=4, h2d_ahead=1)
    sched.assign_tiers(tiers)
    sched.on_pass_start()
    run_sequence(sched, gpu, devdata, units)  # warm-up pass learns order / fills caches
    sched.stats.reset()
    for _ in range(3):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units)
    st = sched.stats
    assert st.sync_loads == 0, st
    n_disk = tiers.count(TIER_DISK)
    assert st.disk_bytes == 3 * n_disk * 16 * 1024
    # only ram + disk tier units cross the bus each pass
    assert st.h2d_bytes == 3 * (n_disk + tiers.count(TIER_RAM)) * 16 * 1024
    assert not gpu.errors


def test_preload_then_run():
    rng = random.Random(9)
    units, data, devdata = make_units(6, rng)
    gpu = FakeGPU(seed=3)
    reader = FakeReader(data, seed=3)
    sched = StreamScheduler(units, gpu, reader, num_slots=2, num_staging=2)
    sched.assign_tiers([TIER_GPU, TIER_GPU, TIER_RAM, TIER_RAM, TIER_GPU, TIER_RAM])
    sched.preload()
    assert sched.staging == []  # nothing left to stream from disk -> staging released
    disk_before = sched.stats.disk_bytes
    for _ in range(3):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units)
    assert sched.stats.disk_bytes == disk_before
    assert not gpu.errors


def test_ram_alloc_failure_demotes_to_disk():
    rng = random.Random(11)
    units, data, devdata = make_units(5, rng, 32, 32)
    gpu = FakeGPU(seed=2, host=32 * 1024 * 4)  # 2 staging buffers + 2 ram units fit, nothing more
    reader = FakeReader(data, seed=2)
    sched = StreamScheduler(units, gpu, reader, num_slots=2, num_staging=2, read_ahead=0, h2d_ahead=0)
    sched.assign_tiers([TIER_DISK] + [TIER_RAM] * 4)
    for _ in range(3):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units)
    assert sched.tiers == [TIER_DISK, TIER_RAM, TIER_RAM, TIER_DISK, TIER_DISK]
    assert not gpu.errors


@pytest.mark.parametrize("seed", range(30))
def test_mixed_dtype_layouts_and_gpu_casts(seed):
    """Real layouts with dtype conversions: device bytes must equal the reference transfer."""
    rng = random.Random(500 + seed)
    n = rng.randint(1, 9)
    units, data, devdata = make_units(n, rng, mixed=True)
    tiers = [rng.choice([TIER_GPU, TIER_RAM, TIER_DISK]) for _ in range(n)]
    gpu = FakeGPU(seed=seed, laziness=rng.choice([0.3, 0.8]), compute_first=rng.random() < 0.5)
    reader = FakeReader(data, seed=seed, laziness=rng.choice([0.3, 0.9]))
    sched = StreamScheduler(units, gpu, reader, num_slots=rng.choice([2, 3, 5]), num_staging=rng.choice([1, 2, 4]),
                            read_ahead=rng.choice([1, 4, 16]), h2d_ahead=rng.choice([1, 2, 4]),
                            read_ahead_bytes=rng.choice([None, 4096, 1 << 20]))
    sched.assign_tiers(tiers)
    for _ in range(rng.randint(1, 4)):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units)
    assert not gpu.errors, gpu.errors[:5]


@pytest.mark.parametrize("seed", range(25))
def test_runtime_retiering(seed):
    """Promote / demote units between passes (what VRAM auto-tuning does)."""
    rng = random.Random(900 + seed)
    n = rng.randint(2, 10)
    units, data, devdata = make_units(n, rng, mixed=rng.random() < 0.5)
    gpu = FakeGPU(seed=seed, laziness=0.5)
    reader = FakeReader(data, seed=seed, laziness=0.6)
    sched = StreamScheduler(units, gpu, reader, num_slots=2, num_staging=2, read_ahead=3, h2d_ahead=1)
    sched.assign_tiers([rng.choice([TIER_GPU, TIER_RAM, TIER_DISK]) for _ in range(n)])
    for p in range(6):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units, sync=False)  # retier while copies are in flight
        for u in rng.sample(units, rng.randint(0, n)):
            sched.set_tier(u, rng.choice([TIER_GPU, TIER_RAM, TIER_DISK]))
    sched.release()
    assert gpu.vram_used == 0 and gpu.host_used == 0
    assert not gpu.errors, gpu.errors[:5]


@pytest.mark.parametrize("seed", range(20))
def test_gpu_tier_prefetch_waits(seed):
    """Cold VRAM-tier units are prefetched while the previous unit runs; compute must wait for them."""
    rng = random.Random(4000 + seed)
    n = rng.randint(3, 10)
    units, data, devdata = make_units(n, rng, mixed=rng.random() < 0.5)
    gpu = FakeGPU(seed=seed, laziness=0.97, compute_first=True)  # compute races ahead of copies
    reader = FakeReader(data, seed=seed, laziness=0.0)  # reads finish immediately -> copies get issued early
    sched = StreamScheduler(units, gpu, reader, num_slots=3, num_staging=3, read_ahead=4, h2d_ahead=2)
    sched.assign_tiers([TIER_GPU] * n)
    sched.on_pass_start()
    run_sequence(sched, gpu, devdata, units)
    assert sched.stats.prefetch_hits > 0
    assert not gpu.errors, gpu.errors[:5]


@pytest.mark.parametrize("seed", range(20))
def test_promoted_ram_copy_kept_until_upload_finishes(seed):
    """RAM->VRAM promotion: the RAM copy may only be dropped once its upload has really finished."""
    rng = random.Random(7000 + seed)
    n = rng.randint(2, 8)
    units, data, devdata = make_units(n, rng, mixed=rng.random() < 0.5)
    gpu = FakeGPU(seed=seed, laziness=0.98, compute_first=rng.random() < 0.5)  # GPU lags far behind
    reader = FakeReader(data, seed=seed, laziness=0.3)
    sched = StreamScheduler(units, gpu, reader, num_slots=2, num_staging=2, read_ahead=3, h2d_ahead=1)
    sched.assign_tiers([TIER_RAM] * n)
    sched.on_pass_start()
    run_sequence(sched, gpu, devdata, units)
    for u in units:  # autotune found spare VRAM
        sched.set_tier(u, TIER_GPU)
    for p in range(3):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units, sync=False)
    gpu.synchronize()
    sched.release()
    assert gpu.vram_used == 0 and gpu.host_used == 0
    assert not gpu.errors, gpu.errors[:5]


@pytest.mark.parametrize("seed", range(20))
def test_staging_freed_only_after_its_last_copy(seed):
    """Disk blocks become RAM blocks between passes: the staging buffers go, but not mid-copy."""
    rng = random.Random(8000 + seed)
    n = rng.randint(2, 8)
    units, data, devdata = make_units(n, rng, mixed=rng.random() < 0.5)
    gpu = FakeGPU(seed=seed, laziness=0.97, compute_first=rng.random() < 0.5)
    reader = FakeReader(data, seed=seed, laziness=0.2)
    sched = StreamScheduler(units, gpu, reader, num_slots=2, num_staging=2, read_ahead=3, h2d_ahead=1)
    sched.assign_tiers([TIER_DISK] * n)
    sched.on_pass_start()
    run_sequence(sched, gpu, devdata, units, sync=False)
    for u in units:
        sched.set_tier(u, TIER_RAM)
    for p in range(2):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units, sync=False)
    gpu.synchronize()
    assert not sched.staging
    sched.release()
    assert gpu.vram_used == 0 and gpu.host_used == 0
    assert not gpu.errors, gpu.errors[:5]



@pytest.mark.parametrize("seed", range(30))
def test_fp32_file_ram_copy_is_converted_once(seed):
    """fp32 checkpoint, bf16/fp16 compute: RAM keeps the converted image (about half the bytes),
    converted once on the CPU; every pass uploads it as-is and must match the GPU-converted bytes."""
    rng = random.Random(9000 + seed)
    n = rng.randint(2, 9)
    units, data, devdata = make_units(n, rng, mixed=True, fp32_file=True)
    assert any(u.ram_compact for u in units)  # (tiny units whose pages don't shrink stay raw)
    assert all(u.ram_nbytes < u.host_nbytes for u in units if u.ram_compact)
    gpu = FakeGPU(seed=seed, laziness=rng.choice([0.3, 0.9]), compute_first=rng.random() < 0.5)
    reader = FakeReader(data, seed=seed, laziness=rng.choice([0.2, 0.9]))
    sched = StreamScheduler(units, gpu, reader, num_slots=rng.choice([1, 2, 3]), num_staging=rng.choice([1, 2]), read_ahead=rng.choice([0, 2, 5]), h2d_ahead=rng.choice([0, 1]))
    tiers = [rng.choice([TIER_RAM, TIER_RAM, TIER_GPU, TIER_DISK]) for _ in range(n)]
    sched.assign_tiers(tiers)
    for p in range(4):
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units, sync=rng.random() < 0.5)
        if p == 1:  # runtime retier: some RAM copies get promoted / dropped
            for u in rng.sample(units, rng.randint(0, n)):
                sched.set_tier(u, rng.choice([TIER_RAM, TIER_GPU, TIER_DISK]))
    gpu.synchronize()
    in_flight = sum(1 for u in units if u.ram_raw is not None)
    assert in_flight <= sched.max_compacting  # read-aheads for the next pass may be converting
    sched.suspend()  # waits for them and frees their raw buffers; RAM copies stay
    held = sum(u.ram_buf.n for u in units if u.ram_buf is not None)
    assert held == sum(u.ram_nbytes for u in units if u.ram_buf is not None)
    assert all(u.ram_raw is None for u in units), "raw buffers must be freed once converted"
    assert gpu.host_used == held
    sched.release()
    assert gpu.vram_used == 0 and gpu.host_used == 0
    assert not gpu.errors, gpu.errors[:5]



@pytest.mark.parametrize("seed", range(40))
def test_failed_reads_do_not_poison_buffers(seed):
    """A read error fails that call only: the next pass re-reads and everything is correct again."""
    rng = random.Random(11000 + seed)
    n = rng.randint(2, 9)
    units, data, devdata = make_units(n, rng, mixed=rng.random() < 0.5, fp32_file=rng.random() < 0.3)
    gpu = FakeGPU(seed=seed, laziness=rng.choice([0.2, 0.8]), compute_first=rng.random() < 0.5)
    reader = FakeReader(data, seed=seed, laziness=rng.choice([0.2, 0.8]))
    sched = StreamScheduler(units, gpu, reader, num_slots=rng.choice([1, 2, 3]), num_staging=rng.choice([1, 2, 3]), read_ahead=rng.choice([0, 2, 5]), h2d_ahead=rng.choice([0, 1]))
    sched.assign_tiers([rng.choice([TIER_GPU, TIER_RAM, TIER_DISK, TIER_DISK]) for _ in range(n)])
    errors = 0
    for p in range(8):
        reader.fail_rate = 0.25 if p < 5 else 0.0  # flaky first, healthy afterwards
        sched.on_pass_start()
        try:
            run_sequence(sched, gpu, devdata, units, sync=False)
        except OSError:
            errors += 1  # the pipeline call fails; the next one starts a new pass
    for p in range(2):  # healthy passes must be fully correct
        sched.on_pass_start()
        run_sequence(sched, gpu, devdata, units)
    gpu.synchronize()
    sched.release()
    assert gpu.vram_used == 0 and gpu.host_used == 0
    assert not gpu.errors, gpu.errors[:5]
