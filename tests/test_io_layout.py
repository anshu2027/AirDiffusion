import json
import os
import random

import numpy as np
import pytest

from airdiffusion.casting import convert_into, f32_to_bf16_bits
from airdiffusion.layout import TensorSlot, build_layout
from airdiffusion.planner import TIER_DISK, TIER_GPU, TIER_RAM, auto_budgets, plan_tiers, spread_order
from airdiffusion.reader import RangeReader
from airdiffusion.st_index import DTYPE_SIZES, find_weight_files, index_file, index_folder, write_safetensors


def bf16_bytes(x):
    return f32_to_bf16_bits(np.asarray(x, dtype=np.float32)).tobytes()


def rand_tensor(rng, dtype, shape):
    n = int(np.prod(shape)) if shape else 1
    x = rng.standard_normal(n).astype(np.float32) * 3
    if dtype == "F32":
        return x.tobytes(), x
    if dtype == "F16":
        return x.astype(np.float16).tobytes(), x.astype(np.float16).astype(np.float32)
    if dtype == "BF16":
        b = f32_to_bf16_bits(x)
        return b.tobytes(), (b.astype(np.uint32) << 16).view(np.float32)
    raise ValueError(dtype)


def test_bf16_rounding_matches_reference():
    # values chosen around rounding boundaries; reference = c10::BFloat16 round-nearest-even
    vals = np.array([1.0, 1.00390625, 1.0078125, 1.01171875, -2.5, 3.4e38, np.inf, -np.inf, 1e-40, 0.0, -0.0], dtype=np.float32)
    bits = f32_to_bf16_bits(vals)
    u = vals.view(np.uint32)
    ref = ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)
    assert np.array_equal(bits, ref)
    nan = f32_to_bf16_bits(np.array([np.nan], dtype=np.float32))
    assert nan[0] == 0x7FC0


@pytest.mark.parametrize("src,dst", [("BF16", "F32"), ("F32", "BF16"), ("F16", "BF16"), ("BF16", "F16"), ("F32", "F16"), ("F16", "F32")])
def test_convert_into(src, dst):
    rng = np.random.default_rng(0)
    raw, ref32 = rand_tensor(rng, src, (257,))
    out = np.zeros(257 * DTYPE_SIZES[dst], dtype=np.uint8)
    convert_into(np.frombuffer(raw, dtype=np.uint8), src, out, dst)
    if dst == "F32":
        got = out.view(np.float32)
        assert np.array_equal(got, ref32)
    elif dst == "F16":
        assert np.array_equal(out.view(np.float16), ref32.astype(np.float16))
    else:
        assert np.array_equal(out.view(np.uint16), f32_to_bf16_bits(ref32))


def make_checkpoint(tmp_path, n_blocks=5, dtypes=("BF16",), shards=2, seed=0):
    rng = np.random.default_rng(seed)
    tensors = {}
    values = {}
    for b in range(n_blocks):
        for name, shape in (("attn.to_q.weight", (32, 16)), ("attn.to_q.bias", (32,)), ("ff.net.0.proj.weight", (64, 16)), ("norm.weight", (16,))):
            key = f"transformer_blocks.{b}.{name}"
            dt = dtypes[(b + len(name)) % len(dtypes)]
            raw, ref = rand_tensor(rng, dt, shape)
            tensors[key] = (dt, shape, raw)
            values[key] = (dt, ref.reshape(shape))
    for key, shape in (("proj_out.weight", (8, 16)), ("x_embedder.weight", (16, 8))):
        raw, ref = rand_tensor(rng, dtypes[0], shape)
        tensors[key] = (dtypes[0], shape, raw)
        values[key] = (dtypes[0], ref.reshape(shape))
    names = sorted(tensors)
    files = []
    weight_map = {}
    per = (len(names) + shards - 1) // shards
    for s in range(shards):
        part = {k: tensors[k] for k in names[s * per : (s + 1) * per]}
        if not part:
            continue
        fn = f"diffusion_pytorch_model-{s + 1:05d}-of-{shards:05d}.safetensors"
        write_safetensors(os.path.join(tmp_path, fn), part, metadata={"format": "pt"})
        files.append(fn)
        for k in part:
            weight_map[k] = fn
    with open(os.path.join(tmp_path, "diffusion_pytorch_model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    return tensors, values


def test_index_folder_with_index_json(tmp_path):
    tensors, _ = make_checkpoint(str(tmp_path), shards=3)
    recs = index_folder(str(tmp_path))
    assert set(recs) == set(tensors)
    for k, r in recs.items():
        dt, shape, raw = tensors[k]
        assert r.dtype == dt and r.shape == tuple(shape)
        with open(r.path, "rb") as f:
            f.seek(r.offset)
            assert f.read(r.nbytes) == raw


def test_variant_selection(tmp_path):
    write_safetensors(os.path.join(tmp_path, "model.safetensors"), {"a": ("F32", (2,), b"\0" * 8)})
    write_safetensors(os.path.join(tmp_path, "model.fp16.safetensors"), {"a": ("F16", (2,), b"\0" * 4)})
    assert [os.path.basename(p) for p in find_weight_files(str(tmp_path))] == ["model.safetensors"]
    assert [os.path.basename(p) for p in find_weight_files(str(tmp_path), "fp16")] == ["model.fp16.safetensors"]


def test_truncated_file_detected(tmp_path):
    p = os.path.join(tmp_path, "x.safetensors")
    write_safetensors(p, {"a": ("F32", (1000,), b"\1" * 4000)})
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) - 10)
    with pytest.raises(ValueError):
        index_file(p)


def _aligned_array(n):
    raw = np.zeros(n + 8192, dtype=np.uint8)
    off = (-raw.ctypes.data) % 4096
    return raw[off : off + n]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("dtypes", [("BF16",), ("BF16", "F32"), ("F32", "F16", "BF16")])
@pytest.mark.parametrize("target", ["BF16", "F32", "keep"])
def test_layout_reader_transfer_roundtrip(tmp_path, dtypes, target, direct):
    from fake_gpu import apply_transfer

    tensors, values = make_checkpoint(str(tmp_path), dtypes=dtypes, shards=2, seed=len(dtypes))
    recs = index_folder(str(tmp_path))
    reader = RangeReader(threads=3)
    try:
        for b in range(5):
            slots = []
            for k, r in recs.items():
                if k.startswith(f"transformer_blocks.{b}."):
                    dst = r.dtype if target == "keep" else target
                    slots.append(TensorSlot(k, r, dst, r.shape))
            lay = build_layout(f"b{b}", slots, max_chunk=4096)  # tiny chunks -> many parallel ops
            assert lay.nbytes % 4096 == 0 and lay.host_nbytes % 4096 == 0
            for op in lay.ops:  # unbuffered-read invariant
                assert op.dst_offset % 4096 == op.file_offset % 4096
            for t in lay.tensors:
                assert t.offset % 16 == 0
            spans = sorted((t.offset, t.offset + t.nbytes) for t in lay.tensors)
            for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
                assert a1 <= b0
            host = _aligned_array(lay.host_nbytes)
            reader.read_now(lay.ops, host, direct=direct)
            dev = np.zeros(lay.nbytes, dtype=np.uint8)
            apply_transfer(dev, host, lay)
            for t in lay.tensors:
                raw = dev[t.offset : t.offset + t.nbytes]
                src_dt, ref = values[t.key]
                if t.dst_dtype == "F32":
                    assert np.array_equal(raw.view(np.float32).reshape(t.shape), ref), t.key
                elif t.dst_dtype == "BF16":
                    assert np.array_equal(raw.view(np.uint16), f32_to_bf16_bits(ref.reshape(-1))), t.key
                elif t.dst_dtype == "F16":
                    assert np.array_equal(raw.view(np.float16).reshape(t.shape), ref.astype(np.float16)), t.key
    finally:
        reader.close()


def test_direct_reads_fall_back_or_verify(tmp_path):
    """Unbuffered reads either work (and are verified) or fall back transparently."""
    p = os.path.join(tmp_path, "big.safetensors")
    rng = np.random.default_rng(3)
    blob = rng.integers(0, 255, 3 * 1024 * 1024 + 123, dtype=np.uint8).tobytes()
    write_safetensors(p, {"a": ("U8", (len(blob),), blob)})
    rec = index_file(p)["a"]
    lay = build_layout("x", [TensorSlot("a", rec, "U8", rec.shape)], max_chunk=1 << 20)
    reader = RangeReader(threads=2)
    try:
        host = _aligned_array(lay.host_nbytes)
        reader.read_now(lay.ops, host, direct=True)
        t = lay.tensors[0]
        assert host[t.host_offset : t.host_offset + t.host_nbytes].tobytes() == blob
        # misaligned destination -> must silently use buffered reads
        mis = np.zeros(lay.host_nbytes + 1, dtype=np.uint8)[1:]
        reader.read_now(lay.ops, mis, direct=True)
        assert mis[t.host_offset : t.host_offset + t.host_nbytes].tobytes() == blob
    finally:
        reader.close()


def test_layout_coalesces_contiguous_tensors(tmp_path):
    make_checkpoint(str(tmp_path), dtypes=("BF16",), shards=1)
    recs = index_folder(str(tmp_path))
    slots = [TensorSlot(k, r, r.dtype, r.shape) for k, r in recs.items() if k.startswith("transformer_blocks.2.")]
    lay = build_layout("b2", slots)
    assert len(lay.ops) == 1, lay.ops  # one block = one read
    assert len(lay.copies) == 1 and not lay.cast_groups  # and one DMA
    assert lay.ops[0].nbytes == sum(s.record.nbytes for s in slots)


def test_huge_cast_is_split_into_bounded_pieces(monkeypatch):
    import airdiffusion.layout as L
    from fake_gpu import apply_transfer
    from airdiffusion.st_index import TensorRecord

    monkeypatch.setattr(L, "CAST_GROUP_MAX", 64 * 1024)
    rng = np.random.default_rng(0)
    vals = rng.standard_normal(100_003).astype(np.float32)  # odd size -> ragged last piece
    raw = f32_to_bf16_bits(vals).view(np.uint8)
    rec = TensorRecord("w", "f", "BF16", (vals.size,), 4096 + 6, raw.nbytes)
    lay = L.build_layout("u", [L.TensorSlot("w", rec, "F32", rec.shape)])
    assert lay.scratch_bytes <= 64 * 1024 and len(lay.cast_groups) > 3
    for g in lay.cast_groups:
        for c in g.casts:
            assert c.rel_offset % 2 == 0 and c.dev_offset % 4 == 0
    host = np.zeros(lay.host_nbytes, dtype=np.uint8)
    t0 = lay.tensors[0]
    host[t0.host_offset : t0.host_offset + raw.nbytes] = raw
    dev = np.zeros(lay.nbytes, dtype=np.uint8)
    apply_transfer(dev, host, lay)
    ref = (f32_to_bf16_bits(vals).astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(dev[t0.offset : t0.offset + t0.nbytes].view(np.float32), ref)


def test_cast_groups_are_bounded(tmp_path):
    make_checkpoint(str(tmp_path), dtypes=("BF16",), shards=1)
    recs = index_folder(str(tmp_path))
    slots = [TensorSlot(k, r, "F16", r.shape) for k, r in recs.items() if k.startswith("transformer_blocks.1.")]
    lay = build_layout("b1", slots)
    assert not lay.copies and lay.cast_groups
    assert lay.scratch_bytes == sum(s.record.nbytes for s in slots)  # contiguous -> one group


def test_spread_order_is_even():
    order = spread_order(60)
    assert sorted(order) == list(range(60))
    first = sorted(order[:20])
    gaps = [b - a for a, b in zip(first, first[1:])]
    assert max(gaps) <= 5  # 20 picks over 60 slots: no big holes


def test_plan_tiers_budgets():
    sizes = [100] * 60
    tiers = plan_tiers(sizes, gpu_budget=1150, ram_budget=2000)
    assert tiers.count(TIER_GPU) == 11
    assert tiers.count(TIER_RAM) == 20
    assert tiers.count(TIER_DISK) == 29
    disk_idx = [i for i, t in enumerate(tiers) if t == TIER_DISK]
    assert max(b - a for a, b in zip(disk_idx, disk_idx[1:])) <= 4  # disk blocks are interleaved
    assert plan_tiers([10, 10], 0, 0) == [TIER_DISK, TIER_DISK]
    assert plan_tiers([10, 10], 100, 0) == [TIER_GPU, TIER_GPU]


def test_auto_budgets_examples():
    G = 1024 ** 3
    # a 12 GB GPU with 32 GB RAM, Qwen-Image blocks ~0.68GB
    b = auto_budgets(vram_free=int(11.2 * G), ram_total=32 * G, ram_available=26 * G, max_stream_unit=int(0.68 * G),
                     resident_bytes=int(0.1 * G), vram_reserve=3 * G, ram_reserve=6 * G, num_slots=2, num_staging=3)
    assert 6 * G < b.gpu_weights < 7 * G
    assert 17 * G < b.ram_cache < 18 * G
    b2 = auto_budgets(vram_free=8 * G, ram_total=0, ram_available=0, max_stream_unit=G, resident_bytes=0,
                      vram_reserve=3 * G, ram_reserve=6 * G, num_slots=2, num_staging=2, vram_cap=G, ram_cap=5 * G)
    assert b2.gpu_weights == G and b2.ram_cache == 3 * G
