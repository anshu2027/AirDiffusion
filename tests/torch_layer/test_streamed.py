"""Execute the torch layer (StreamedComponent, TorchBackend, StreamManager) on the fake torch.

Every streamed forward must reproduce the reference model *bit-exactly*: the fake computes
deterministically, so any difference means wrong bytes were bound (bad offsets, stale slot, wrong
dtype conversion, missed wait, unbound placeholder ...).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from airdiffusion.loader import empty_weights
from airdiffusion.planner import TIER_DISK, TIER_GPU, TIER_RAM
from airdiffusion.st_index import index_folder
from airdiffusion.streaming import ROLE_PRIMARY, ROLE_SECONDARY, StreamedComponent, StreamManager, StreamSettings
from models import CausalLM, Encoder, TiedCausalLM, Tiny, ids, randomize, rounded_copy, save_checkpoint

CYCLE = (TIER_GPU, TIER_RAM, TIER_DISK)


def settings(device="cuda", **kw):
    base = dict(device=device, min_unit_mb=0.0, big_leaf_mb=0.001, io_chunk_mb=0.004, num_slots=2, num_staging=2, read_ahead=3, verbose=False, vram_reserve_gb=0.0, ram_reserve_gb=0.0)
    base.update(kw)
    return StreamSettings(**base)


def build(tmp_path, ckpt_dtype=torch.float32, compute_dtype=torch.float32, cls=Tiny, seed=0, manager=None, role=ROLE_PRIMARY, name="tiny", **skw):
    ref = cls()
    randomize(ref, seed)
    folder = str(tmp_path / f"{name}_{seed}")
    save_checkpoint(ref, folder, ckpt_dtype=ckpt_dtype, skip=("head.weight",) if isinstance(ref, Tiny) else ())
    if hasattr(ref, "alias_rows"):
        ref.alias_rows = []
    ref = rounded_copy(ref, ckpt_dtype, compute_dtype, device="cpu")
    with empty_weights():
        model = cls()
    assert all(p.is_meta for p in model.parameters())
    mgr = manager or StreamManager(settings(**skw))
    comp = StreamedComponent(name, model, index_folder(folder), mgr, role=role, compute_dtype=compute_dtype, float_buffer_dtype=compute_dtype)
    return ref, comp, mgr


def force(comp, tiers):
    comp.needs_plan = False
    comp.sched.assign_tiers(tiers)


def run_ref(ref, x):
    ref.alias_rows = [] if hasattr(ref, "alias_rows") else None
    return ref(x)


def run(comp, x):
    m = comp.model
    if hasattr(m, "alias_rows"):
        m.alias_rows = []
    out = m(x.to(comp.device))
    assert out.device == comp.device
    return out


def same(a, b):
    a, b = a.cpu(), b.cpu()
    assert a.dtype is b.dtype, (a.dtype, b.dtype)
    assert np.array_equal(a._raw(), b._raw()), np.abs(a.float()._values() - b.float()._values()).max()


@pytest.mark.parametrize(
    "ckpt,compute",
    [(torch.float32, torch.float32), (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.float16)],
)
@pytest.mark.parametrize("offset", [0, 1, 2])
def test_streamed_equals_reference_all_tiers(tmp_path, ckpt, compute, offset):
    ref, comp, mgr = build(tmp_path, ckpt, compute)
    n = len(comp.units)
    assert n == 8  # 7 blocks + the tied embedding/head table
    force(comp, [CYCLE[(i + offset) % 3] for i in range(n)])
    import gc

    gc.collect()
    base_alloc = torch.cuda.memory_allocated()
    for p in range(4):
        x = ids(p)
        want = run_ref(ref, x)
        got = run(comp, x)
        same(got, want)
        # the block that returns a view of its weights: the view must have been detached from the slot
        assert len(comp.model.alias_rows) == 1
        same(comp.model.alias_rows[0], ref.alias_rows[0])
        # outside its forward, a streamed block holds no weights (stale reads would fail loudly)
        for u in comp.units:
            ps = [t for m in u.payload.modules for t in m.parameters()]
            assert all(t.is_meta for t in ps) == (u.tier != TIER_GPU), (u.name, u.tier)
            del ps
    del got
    comp.model.alias_rows = []
    st = comp.stats()
    assert st["passes"] == 4 and st["tiers"][TIER_DISK] > 0
    assert comp.model.device == comp.device and comp.model.dtype is compute
    assert comp.model.to("cpu") is comp.model  # .to() is ignored on streamed models
    mgr.release_all()
    gc.collect()
    assert torch.cuda.memory_allocated() == base_alloc, "VRAM leaked after release_all"
    assert not torch.cuda._state["registered"], "pinned host memory leaked"
    same(run(comp, ids(9)), run_ref(ref, ids(9)))  # reloads cleanly
    mgr.close()


def test_planned_tiers_with_budgets(tmp_path):
    ref, comp, mgr = build(tmp_path, vram_budget_gb=120e3 / 2**30, ram_budget_gb=200e3 / 2**30)
    text = comp.describe()  # before the first run: a provisional plan, not "everything on disk"
    assert TIER_GPU in comp.sched.tiers and comp.needs_plan, text
    for p in range(3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    tiers = comp.sched.tiers
    assert set(tiers) == {TIER_GPU, TIER_RAM, TIER_DISK}, tiers
    mgr.close()


def test_pinning_failure_falls_back_to_pageable(tmp_path):
    torch.cuda._configure(register_ok=False)
    ref, comp, mgr = build(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    for p in range(3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    be = mgr.backend
    assert be.pin_failures >= 1 and be.pageable_bytes > 0
    mgr.close()


def test_vram_oom_during_prepare_demotes_blocks(tmp_path):
    ref, comp, mgr = build(tmp_path)
    force(comp, [TIER_GPU] * len(comp.units))
    unit = max(u.nbytes for u in comp.units)
    torch.cuda._configure(capacity=torch.cuda.memory_allocated() + 5 * unit + 64 * 1024)
    for p in range(3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    tiers = comp.sched.tiers
    assert TIER_GPU in tiers and TIER_RAM in tiers
    mgr.close()


def test_cpu_device_unified_memory(tmp_path):
    ref, comp, mgr = build(tmp_path, device="cpu", vram_budget_gb=90e3 / 2**30)
    assert mgr.backend.unified and comp.device.type == "cpu"
    for p in range(3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    assert TIER_RAM not in comp.sched.tiers
    mgr.close()


def test_cuda_unavailable_falls_back_to_cpu(tmp_path):
    torch.cuda._configure(available=False)
    mgr = StreamManager(settings(device="cuda"))
    assert mgr.backend.device.type == "cpu"
    mgr.close()


def test_two_models_share_the_gpu(tmp_path):
    import gc

    gc.collect()
    before = torch.cuda.memory_allocated()
    mgr = StreamManager(settings())
    ref_e, enc, _ = build(tmp_path, cls=Encoder, manager=mgr, role=ROLE_SECONDARY, name="text_encoder", seed=1)
    ref_d, den, _ = build(tmp_path, manager=mgr, name="transformer", seed=2)
    force(enc, [CYCLE[i % 3] for i in range(len(enc.units))])
    force(den, [CYCLE[(i + 1) % 3] for i in range(len(den.units))])
    for step in range(3):
        same(run(enc, ids(step)), ref_e(ids(step)))
        for k in range(3):
            same(run(den, ids(10 + k)), run_ref(ref_d, ids(10 + k)))
        # a secondary model gives all its memory back once the denoiser runs
        assert not enc.holds_cache()
    mgr.suspend_active()
    assert den.holds_cache() and not den.active
    same(run(den, ids(20)), run_ref(ref_d, ids(20)))
    mgr.close()
    den.model.alias_rows = []
    gc.collect()
    on_device = sum(b.nbytes for m in (enc.model, den.model) for b in m.buffers() if b.device.type == "cuda")
    assert torch.cuda.memory_allocated() - before == on_device


def test_interrupted_forward_recovers(tmp_path):
    ref, comp, mgr = build(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    blk = comp.model.blocks[4]
    orig = type(blk).forward

    def boom(self, x):
        raise KeyboardInterrupt

    type(blk).forward = boom
    try:
        with pytest.raises(KeyboardInterrupt):
            run(comp, ids(0))
    finally:
        type(blk).forward = orig
    for p in range(2):  # the next pass must work (stale in-use slots are recovered)
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    mgr.close()


def test_runtime_retier_with_bigger_unit_resizes_slots(tmp_path):
    ref, comp, mgr = build(tmp_path)
    sizes = [u.nbytes for u in comp.units]
    small = sizes.index(min(sizes))  # the embedding table
    assert sizes.count(min(sizes)) == 1 and min(sizes) < max(sizes)
    tiers = [TIER_GPU] * len(sizes)
    tiers[small] = TIER_DISK  # only the small unit streams -> slots start small
    force(comp, tiers)
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    old_slot = comp.sched.slot_bytes
    assert old_slot == min(sizes)
    # retier between passes while prepared (what an autotuner does): slots must grow
    big = sizes.index(max(sizes))
    comp._unbind(comp.units[big].payload)
    comp.sched.set_tier(comp.units[big], TIER_RAM)
    comp._after_retier()
    for p in range(3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    assert comp.sched.slot_bytes == max(sizes)
    import gc

    gc.collect()
    stale = [o for o in gc.get_objects() if isinstance(o, torch.UntypedStorage) and o.device.type == "cuda" and o.nbytes() == old_slot]
    assert not stale, "old slot buffers are still referenced (stale cached views)"
    mgr.close()


def test_hooks_survive_pipeline_style_calls(tmp_path):
    """A pipeline may call a sub-module (e.g. the embedding) directly before the model."""
    ref, comp, mgr = build(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    x = ids(3).to(comp.device)
    e = comp.model.embed(x)  # first thing ever called: must activate + bind the unit on its own
    same(e, ref.embed(ids(3)))
    same(run(comp, ids(3)), run_ref(ref, ids(3)))
    mgr.close()


def test_resident_weights_with_dtype_conversion(tmp_path):
    """Small modules (norm_out) stay resident; their bf16->fp32 conversion happens on the device."""
    ref, comp, mgr = build(tmp_path, torch.bfloat16, torch.float32)
    lay = comp.resident_layout
    assert lay is not None and lay.cast_groups and not lay.copies
    force(comp, [TIER_DISK] * len(comp.units))
    same(run(comp, ids(1)), run_ref(ref, ids(1)))
    assert mgr.backend.scratch_bytes >= lay.scratch_bytes
    mgr.close()


def test_preload_then_run(tmp_path):
    ref, comp, mgr = build(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    comp.preload()
    calls = torch.cuda._state["alloc_calls"]
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    s = comp.sched.stats
    assert s.resident_hits > 0
    assert torch.cuda._state["alloc_calls"] - calls < 400  # no per-call buffer churn beyond activations
    mgr.close()


def test_prompt_cache_and_oom_retry():
    from airdiffusion.pipeline import AirPipeline, PromptCache

    calls = itertools.count()

    def encode(prompt, n=1):
        next(calls)
        return torch.ones(2) * len(prompt)

    pc = PromptCache(encode)
    a = pc("abc", n=1)
    b = pc("abc", n=1)
    assert next(calls) == 1 and torch.equal(a, b) and a is not b
    pc(torch.ones(1))  # tensors are not cached but still work

    class FakePipe:
        def __init__(self):
            self.n = 0

        def __call__(self, generator=None):
            self.n += 1
            v = generator._rng.random()
            if self.n == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
            return v

    mgr = StreamManager(settings())
    pipe = FakePipe()
    air = AirPipeline(pipe, mgr, {})
    g = torch.Generator().manual_seed(5)
    expect = np.random.default_rng(5).random()
    assert air(generator=g) == expect  # RNG state restored before the retry
    assert pipe.n == 2 and mgr.settings.vram_reserve_gb > 0
    mgr.close()


@pytest.mark.parametrize("ckpt,compute", [(torch.float32, torch.float32), (torch.bfloat16, torch.float32), (torch.float32, torch.float16)])
def test_token_table_rows_are_gathered(tmp_path, ckpt, compute):
    ref, enc, mgr = build(tmp_path, ckpt, compute, cls=Encoder, role=ROLE_SECONDARY, name="text_encoder")
    assert len(enc.gathers) == 1 and all("tok" not in u.name for u in enc.units)
    force(enc, [CYCLE[i % 3] for i in range(len(enc.units))])
    x = torch.tensor([[5, 5, 6, 7, 95, 0], [7, 1, 2, 3, 95, 95]])  # repeats, runs, the padding id
    same(run(enc, x), ref(x))
    g = enc.gathers[0]
    assert g.calls == 1 and g.rows_read == 8  # unique ids only, never the whole table
    assert enc.model.tok.weight.is_meta and enc.model.tok.padding_idx == 95  # restored afterwards
    with pytest.raises(IndexError):
        run(enc, torch.tensor([[96]]))
    assert enc.model.tok.weight.is_meta and enc.model.tok.padding_idx == 95
    same(run(enc, ids(4)), ref(ids(4)))
    mgr.close()


def test_split_block_misuse_gives_a_clear_error(tmp_path):
    """Tiny's block 3 returns a view of fc1.weight taken in the *block's* forward: unbound when split."""
    ref, comp, mgr = build(tmp_path, max_unit_mb=20e3 / 2**20, min_unit_mb=1e-6)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    with pytest.raises(RuntimeError, match="max_unit_mb=0"):
        run(comp, ids(0))
    mgr.close()


class NoAlias(Tiny):
    def __init__(self):
        super().__init__(alias_at=-1)


def test_big_blocks_are_split_when_memory_is_tiny(tmp_path):
    ref, comp, mgr = build(tmp_path, cls=NoAlias, max_unit_mb=20e3 / 2**20, min_unit_mb=1e-6)
    assert comp.split_blocks == 7
    names = [u.name for u in comp.units]
    assert any(n.endswith(".fc1") for n in names) and not any(n == "blocks.0" for n in names)
    assert max(u.nbytes for u in comp.units) <= 20e3 + 4096
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    for p in range(3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    mgr.close()


def test_lm_head_skipped_outside_generate(tmp_path):
    ref, comp, mgr = build(tmp_path, cls=CausalLM, role=ROLE_SECONDARY, name="text_encoder", big_leaf_mb=0.001)
    assert comp.lm_head_gated
    head_units = [u for u in comp.units if u.name == "lm_head"]
    assert len(head_units) == 1 and head_units[0].payload.gate is not None
    x = ids(2, batch=1)
    out = comp.model(x.to(comp.device))
    want = ref(x)
    assert out.logits.shape[-1] == 0  # nobody reads them -> not computed, weights never moved
    for a, b in zip(out.hidden_states, want.hidden_states):
        same(a, b)
    assert comp.sched.tiers[head_units[0].idx] == TIER_DISK  # planned as unused
    assert head_units[0].calls == 0
    assert comp.model.generate(x.to(comp.device)) == ref.generate(x)  # real logits when generating
    assert head_units[0].calls == 2
    out2 = comp.model(x.to(comp.device))
    assert out2.logits.shape[-1] == 0
    mgr.close()


def test_autotune_uses_free_vram_after_first_step(tmp_path):
    torch.cuda._configure(capacity=2 << 30)
    ref, comp, mgr = build(tmp_path, vram_reserve_gb=1.999)  # pessimistic start: almost all streamed
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    assert comp.sched.tiers.count(TIER_GPU) == len(comp.units)  # measured: plenty was free
    for p in range(1, 3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    mgr.close()


def test_autotune_backs_off_when_vram_was_tight(tmp_path):
    torch.cuda._configure(capacity=1 << 30)
    ref, comp, mgr = build(tmp_path)
    force(comp, [TIER_GPU] * len(comp.units))
    comp._tune_state = 1
    torch.cuda._configure(capacity=torch.cuda.memory_allocated() + 400 * 1024)
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    assert comp.sched.tiers.count(TIER_GPU) < len(comp.units)
    for p in range(1, 3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    mgr.close()


def test_ram_watchdog_gives_memory_back(tmp_path, monkeypatch):
    import airdiffusion.streaming as S

    ref, comp, mgr = build(tmp_path)
    force(comp, [TIER_RAM] * len(comp.units))
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    monkeypatch.setattr(S, "host_memory", lambda: (16 << 30, 100 << 20))  # other apps ate the RAM
    same(run(comp, ids(1)), run_ref(ref, ids(1)))
    assert TIER_DISK in comp.sched.tiers
    assert all(u.ram_buf is None for u in comp.units if u.tier == TIER_DISK)
    same(run(comp, ids(2)), run_ref(ref, ids(2)))
    mgr.close()


def test_tied_lm_head_gate_does_not_break_the_embedding(tmp_path):
    ref = TiedCausalLM()
    randomize(ref, 5)
    folder = str(tmp_path / "tied")
    save_checkpoint(ref, folder, skip=("lm_head.weight",))
    with empty_weights():
        model = TiedCausalLM()
    mgr = StreamManager(settings(big_leaf_mb=0.001))
    comp = StreamedComponent("text_encoder", model, index_folder(folder), mgr, role=ROLE_SECONDARY, compute_dtype=torch.float32, float_buffer_dtype=torch.float32)
    assert comp.lm_head_gated and not comp.gathers
    tied = [u for u in comp.units if len(u.payload.modules) == 2]
    assert len(tied) == 1 and tied[0].payload.gate is not None
    x = ids(3, batch=1)
    out = comp.model(x.to(comp.device))
    want = ref(x)
    assert out.logits.shape[-1] == 0
    for a, b in zip(out.hidden_states, want.hidden_states):
        same(a, b)
    assert comp.sched.tiers[tied[0].idx] != TIER_DISK  # still planned normally: it is the embedding too
    assert comp.model.generate(x.to(comp.device)) == ref.generate(x)
    mgr.close()


@pytest.mark.parametrize("compute", [torch.bfloat16, torch.float16])
def test_fp32_checkpoint_ram_copies_are_converted_once(tmp_path, compute):
    """fp32 file, 16-bit compute: blocks cached in RAM hold the converted bytes (half the RAM),
    and they must equal what the GPU-side conversion of disk blocks produces, bit for bit."""
    ref, comp, mgr = build(tmp_path, torch.float32, compute)
    force(comp, [TIER_RAM if i % 2 else TIER_DISK for i in range(len(comp.units))])
    for p in range(3):
        same(run(comp, ids(p)), run_ref(ref, ids(p)))
    ram_units = [u for u in comp.units if u.tier == TIER_RAM]
    assert ram_units and all(u.ram_compact and u.ram_buf.nbytes == u.nbytes < u.host_nbytes for u in ram_units)
    assert all(u.ram_raw is None for u in comp.units)
    comp.model.alias_rows = []
    # the same blocks served from disk instead (GPU-converted) give identical results
    comp.sched.suspend()
    comp._unbind_streamed()
    comp.active = False
    force(comp, [TIER_DISK] * len(comp.units))
    same(run(comp, ids(7)), run_ref(ref, ids(7)))
    mgr.close()


def test_out_of_vram_mid_step_recovers_in_place(tmp_path):
    """An OOM inside a step moves blocks out of VRAM and re-runs that step: same result, no restart."""
    ref, comp, mgr = build(tmp_path)
    force(comp, [TIER_GPU] * (len(comp.units) - 2) + [TIER_DISK] * 2)
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    gpu_before = comp.sched.tiers.count(TIER_GPU)
    torch.cuda._configure(oom_after=3)  # a few allocations into the next step, VRAM "runs out"
    out = run(comp, ids(1))
    torch.cuda._configure(oom_after=None)
    same(out, run_ref(ref, ids(1)))
    assert comp.oom_guard.recoveries >= 1 and comp.sched.tiers.count(TIER_GPU) < gpu_before
    same(run(comp, ids(2)), run_ref(ref, ids(2)))
    mgr.close()


def test_activations_that_never_fit_give_a_clear_error(tmp_path):
    ref, comp, mgr = build(tmp_path)
    force(comp, [TIER_DISK] * len(comp.units))
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    import gc

    gc.collect()  # garbage from earlier tests must not free memory mid-step
    torch.cuda._configure(capacity=torch.cuda.memory_allocated() + 256)  # not even one activation
    with pytest.raises(RuntimeError, match="smaller image size"):
        run(comp, ids(1))
    torch.cuda._configure(capacity=8 << 30)
    same(run(comp, ids(2)), run_ref(ref, ids(2)))  # and it recovers once memory is back
    mgr.close()


def test_disk_read_errors_fail_one_call_then_recover(tmp_path):
    import random as _r

    ref, comp, mgr = build(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    reader = mgr.reader
    orig = reader._run_op
    rng = _r.Random(3)
    state = {"flaky": True, "fails": 0}

    def flaky(op, dest, direct):
        if state["flaky"] and rng.random() < 0.3:
            state["fails"] += 1
            raise OSError(5, "Input/output error (injected)")
        return orig(op, dest, direct)

    reader._run_op = flaky
    errors = 0
    for p in range(6):
        try:
            same(run(comp, ids(p)), run_ref(ref, ids(p)))
        except OSError:
            errors += 1
    assert errors and state["fails"]
    state["flaky"] = False
    for p in range(3):
        same(run(comp, ids(10 + p)), run_ref(ref, ids(10 + p)))
    reader._run_op = orig
    mgr.close()


def test_new_image_size_remeasures_vram(tmp_path):
    torch.cuda._configure(capacity=2 << 30)
    ref, comp, mgr = build(tmp_path, vram_reserve_gb=1.999)
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    assert comp._tune_state == 0  # measured once
    same(run(comp, ids(1)), run_ref(ref, ids(1)))
    assert comp._tune_state == 0  # same size: nothing to do
    same(run(comp, ids(2, seq=9)), run_ref(ref, ids(2, seq=9)))  # bigger input
    assert comp._tune_state == 1  # armed: the next step is measured again
    same(run(comp, ids(3, seq=9)), run_ref(ref, ids(3, seq=9)))
    assert comp._tune_state == 0
    mgr.close()
