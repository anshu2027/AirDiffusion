"""Single-file (ComfyUI / original-format) checkpoints, streamed without loading them, on the fake torch.

The model below uses Qwen-Image-like names. Its "original" file format fuses q/k/v into one tensor,
renames a few modules, adds a prefix and stores the final scale/shift swapped - the same kinds of
changes diffusers' FLUX converter undoes. The streamed model must equal the reference bit-exactly.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from airdiffusion.loader import empty_weights
from airdiffusion.singlefile import SingleFileError, check_single_file, infer_base, map_single_file, trace_conversion
from airdiffusion.st_index import write_safetensors
from airdiffusion.streaming import StreamedComponent, StreamManager
from models import randomize, rounded_copy
from test_streamed import CYCLE, force, same, settings

from sf_models import D, N, PFX, QBlock, QModel, convert_original, write_original, write_same_names, _raw  # noqa: E402,F401


def reference(seed=0, dt=torch.bfloat16, compute=torch.float32):
    ref = QModel()
    randomize(ref, seed)
    return ref


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.standard_normal((3, D)).astype(np.float32)), torch.tensor(rng.standard_normal((3, D)).astype(np.float32))


def streamed(records, compute=torch.float32, **kw):
    with empty_weights():
        model = QModel()
    mgr = StreamManager(settings(**kw))
    comp = StreamedComponent("transformer", model, records, mgr, compute_dtype=compute, float_buffer_dtype=compute)
    return model, comp, mgr


def check_equal(ref_model, comp, ckpt_dt, compute, seeds=(0, 1, 2)):
    ref = rounded_copy(ref_model, ckpt_dt, compute, device="cpu")
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    for s in seeds:
        x, t = inputs(s)
        want = ref(x.to(compute), t.to(compute))
        got = comp.model(x.to(compute).to("cuda"), t.to(compute).to("cuda"))
        same(got, want)


@pytest.mark.parametrize("prefix", ["", PFX, "diffusion_model."])
@pytest.mark.parametrize("ckpt", [torch.bfloat16, torch.float32])
def test_same_names_file_streams_straight_from_the_file(tmp_path, prefix, ckpt):
    ref = reference()
    path = str(tmp_path / "qwen_image_bf16.safetensors")
    write_same_names(ref, path, dt=ckpt, prefix=prefix)
    with empty_weights():
        meta = QModel()
    m = map_single_file(path, meta, cache_dir=str(tmp_path / "cache"))
    assert not m.converted and m.cached == 0 and m.prefix == prefix
    assert all(r.path == os.path.abspath(path) for r in m.records.values())
    _, comp, mgr = streamed(m.records)
    check_equal(ref, comp, ckpt, torch.float32)
    mgr.close()
    assert not os.path.exists(tmp_path / "cache" / "singlefile") or not os.listdir(tmp_path / "cache" / "singlefile")


@pytest.mark.parametrize("compute", [torch.float32, torch.bfloat16])
def test_original_layout_is_converted_without_copying_the_weights(tmp_path, compute):
    ref = reference(seed=3)
    path = str(tmp_path / "flux_like.safetensors")
    write_original(ref, path)
    cache = str(tmp_path / "cache")
    with empty_weights():
        meta = QModel()
    m = map_single_file(path, meta, converter=convert_original, cache_dir=cache)
    assert m.converted
    # only the swapped norm_out weight + bias had to be rearranged; everything else is zero-copy
    assert m.cached == 2 and m.direct == len(m.records) - 2
    src = os.path.abspath(path)
    assert {k for k, r in m.records.items() if r.path != src} == {"norm_out.weight", "norm_out.bias"}
    # the q/k/v pieces point inside the fused tensor, in order
    recs = check_single_file(path)
    fused = recs[PFX + "blocks.2.qkv.weight"]
    q, k, v = (m.records[f"transformer_blocks.2.to_{x}.weight"] for x in "qkv")
    assert q.offset == fused.offset and k.offset == q.offset + q.nbytes and v.offset == k.offset + k.nbytes
    assert q.nbytes * 3 == fused.nbytes and q.shape == (D, D)
    _, comp, mgr = streamed(m.records, compute=compute)
    check_equal(ref, comp, torch.bfloat16, compute)
    mgr.close()


def test_cache_is_reused_and_refreshed_when_the_file_changes(tmp_path):
    ref = reference(seed=5)
    path = str(tmp_path / "flux_like.safetensors")
    write_original(ref, path)
    cache = str(tmp_path / "cache")
    with empty_weights():
        meta = QModel()
    m1 = map_single_file(path, meta, converter=convert_original, cache_dir=cache)
    cached = {r.path for k, r in m1.records.items() if k.startswith("norm_out")}
    assert len(cached) == 1
    cfile = cached.pop()
    t1 = os.stat(cfile).st_mtime_ns
    m2 = map_single_file(path, meta, converter=convert_original, cache_dir=cache)
    assert m2.records["norm_out.weight"] == m1.records["norm_out.weight"] and os.stat(cfile).st_mtime_ns == t1

    # a different model saved to the same path (same names and shapes, new weights)
    ref2 = reference(seed=6)
    write_original(ref2, path)
    os.utime(path, ns=(os.stat(path).st_atime_ns, os.stat(path).st_mtime_ns + 10_000_000))
    m3 = map_single_file(path, meta, converter=convert_original, cache_dir=cache)
    new = m3.records["norm_out.weight"].path
    assert new != cfile and not os.path.exists(cfile)  # the stale cache was replaced
    _, comp, mgr = streamed(m3.records)
    check_equal(ref2, comp, torch.bfloat16, torch.float32, seeds=(0,))
    mgr.close()

    # a corrupted cache file is rebuilt instead of being trusted
    with open(new, "r+b") as f:
        f.truncate(os.path.getsize(new) - 8)
    m4 = map_single_file(path, meta, converter=convert_original, cache_dir=cache)
    _, comp, mgr = streamed(m4.records)
    check_equal(ref2, comp, torch.bfloat16, torch.float32, seeds=(1,))
    mgr.close()


def test_conversions_that_compute_values_are_refused(tmp_path):
    ref = reference()
    path = str(tmp_path / "flux_like.safetensors")
    write_original(ref, path)

    def scaled(checkpoint, **kw):
        sd = convert_original(checkpoint)
        sd["proj_out.weight"] = sd["proj_out.weight"] * 2.0
        return sd

    with empty_weights():
        meta = QModel()
    with pytest.raises(SingleFileError, match="computes new values"):
        map_single_file(path, meta, converter=scaled, cache_dir=str(tmp_path / "c"))


def test_wrong_model_gives_a_clear_error(tmp_path):
    ref = reference()
    path = str(tmp_path / "flux_like.safetensors")
    write_original(ref, path)
    with empty_weights():
        meta = QModel()
    with pytest.raises(SingleFileError, match="does not match QModel"):
        map_single_file(path, meta, cache_dir=str(tmp_path / "c"))  # no converter for this layout

    def lossy(checkpoint, **kw):
        sd = convert_original(checkpoint)
        del sd["transformer_blocks.1.ff.weight"]
        return sd

    with pytest.raises(SingleFileError, match="even after conversion"):
        map_single_file(path, meta, converter=lossy, cache_dir=str(tmp_path / "c"))
    # a model with other shapes than the file: caught when the component is built
    small = QModel(d=8)
    write_same_names(small, str(tmp_path / "small.safetensors"))
    with empty_weights():
        meta = QModel()
    m = map_single_file(str(tmp_path / "small.safetensors"), meta, cache_dir=str(tmp_path / "c"))
    with pytest.raises(ValueError, match="expects shape"):
        streamed(m.records)


def test_tracing_leaves_torch_unpatched_and_is_thread_local(tmp_path):
    orig_cat, orig_contig = torch.cat, torch.Tensor.contiguous
    seen = {}

    def conv(checkpoint, **kw):
        import threading

        done = []

        def other():  # another thread concatenating during the trace must not be tracked
            a = torch.empty(2, 3, device="meta")
            done.append(torch.cat([a, a]))

        th = threading.Thread(target=other)
        th.start()
        th.join()
        seen["other"] = done[0]
        return {"x": torch.cat([checkpoint["a"]])}

    a = torch.empty(4, 5, device="meta")
    segs, tensors, opaque = trace_conversion(conv, {"a": a})
    assert torch.cat is orig_cat and torch.Tensor.contiguous is orig_contig
    assert "contiguous" in vars(torch.Tensor)  # restored exactly (the fake defines it on the class)
    assert opaque == [] and [s.key for s in segs["x"]] == ["a"]


def test_infer_base_from_qwen_names(tmp_path):
    ref = reference()
    keys = {
        "transformer_blocks.0.img_mod.1.weight": torch.ones(4, 2),
        "txt_norm.weight": torch.ones(2),
    }
    for name, want in [
        ("qwen_image_bf16.safetensors", "Qwen/Qwen-Image"),
        ("qwen_image_2512_bf16.safetensors", "Qwen/Qwen-Image-2512"),
        ("qwen_image_edit_2509_bf16.safetensors", "Qwen/Qwen-Image-Edit-2509"),
        ("Qwen-Image-Edit-2511-bf16.safetensors", "Qwen/Qwen-Image-Edit-2511"),
        ("qwen_image_edit_bf16.safetensors", "Qwen/Qwen-Image-Edit"),
    ]:
        for prefix in ("", PFX):
            p = str(tmp_path / name)
            write_safetensors(p, {prefix + k: _raw(v, torch.bfloat16) for k, v in keys.items()})
            assert infer_base(p) == want, (name, prefix)
    del ref


def test_concatenating_along_an_inner_dimension_or_reinterpreting_bytes_is_not_a_byte_copy(tmp_path):
    a = torch.empty(4, 6, dtype=torch.bfloat16, device="meta")
    b = torch.empty(4, 2, dtype=torch.bfloat16, device="meta")
    c = torch.empty(1, 3, 5, dtype=torch.bfloat16, device="meta")

    def conv(checkpoint, **kw):
        x, y, z = checkpoint["a"], checkpoint["b"], checkpoint["c"]
        return {
            "inner": torch.cat([x, y], dim=1),  # interleaves rows: not a concatenation of bytes
            "outer": torch.cat([x, x[1:]], dim=0),
            "lead1": torch.cat([z, z], dim=1),  # only size-1 dims before the cat dim: still bytes
            "neg": torch.cat([x, x], dim=-2),
            "reinterpreted": x.view(torch.float16),
            "promoted": torch.cat([x, torch.empty(1, 6, dtype=torch.float32, device="meta")], dim=0),
        }

    segs, tensors, opaque = trace_conversion(conv, {"a": a, "b": b, "c": c})
    assert sorted(opaque) == ["inner", "promoted", "reinterpreted"]
    assert [(s.key, s.offset, s.numel) for s in segs["outer"]] == [("a", 0, 24), ("a", 6, 18)]
    assert [(s.key, s.offset, s.numel) for s in segs["lead1"]] == [("c", 0, 15), ("c", 0, 15)]
    assert [(s.key, s.numel) for s in segs["neg"]] == [("a", 24), ("a", 24)]


def test_a_converter_that_fails_gives_a_clear_error(tmp_path):
    ref = reference()
    path = str(tmp_path / "other_layout.safetensors")
    write_original(ref, path)

    def strict(checkpoint, **kw):
        return {"x": checkpoint["double_blocks.0.img_mod.lin.weight"]}  # like FLUX's converter on a non-FLUX file

    with empty_weights():
        meta = QModel()
    with pytest.raises(SingleFileError, match="diffusers could not convert this file for QModel"):
        map_single_file(path, meta, converter=strict, cache_dir=str(tmp_path / "c"))


def test_unusual_common_prefix_is_stripped(tmp_path):
    ref = reference(seed=8)
    path = str(tmp_path / "exported.safetensors")
    write_same_names(ref, path, prefix="some.other.prefix.")
    with empty_weights():
        meta = QModel()
    m = map_single_file(path, meta, cache_dir=str(tmp_path / "c"))
    assert m.prefix == "some.other.prefix." and not m.converted
    _, comp, mgr = streamed(m.records)
    check_equal(ref, comp, torch.bfloat16, torch.float32, seeds=(0,))
    mgr.close()


class Q21MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, 3 * d, bias=False)
        self.gate_layer = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(3 * d, d, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.gate_layer(x)) * self.proj(x))


class Q21Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.img_mlp = Q21MLP(d)

    def forward(self, x):
        return x + self.img_mlp(x)


class Q21Model(nn.Module):
    _no_split_modules = ["Q21Block"]

    def __init__(self, d=D, n=N):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([Q21Block(d) for _ in range(n)])

    def forward(self, x, t=None):
        for b in self.transformer_blocks:
            x = b(x)
        return x


def convert_qwen_image21(checkpoint, **kwargs):
    """Verbatim copy of diffusers' convert_qwen_image21_transformer_checkpoint_to_diffusers (diffusers 0.44.dev)."""
    converted_state_dict = {}
    for key in list(checkpoint.keys()):
        new_key = key.replace("model.diffusion_model.", "")
        value = checkpoint.pop(key)
        if new_key.endswith("img_mlp.gate_up.weight"):
            gate, up = value.chunk(2, dim=0)
            converted_state_dict[new_key.replace("gate_up", "gate_layer")] = gate
            converted_state_dict[new_key.replace("gate_up", "proj")] = up
        else:
            converted_state_dict[new_key] = value
    return converted_state_dict


def test_comfyui_qwen_image_21_file_is_zero_copy(tmp_path):
    import torch as T

    ref = Q21Model()
    randomize(ref, 21)
    sd = ref.state_dict()
    out = {}
    for i in range(N):
        b = f"transformer_blocks.{i}.img_mlp."
        out[PFX + b + "gate_up.weight"] = _raw(T.cat([sd[b + "gate_layer.weight"], sd[b + "proj.weight"]], dim=0), T.bfloat16)  # gate rows first
        out[PFX + b + "out.weight"] = _raw(sd[b + "out.weight"], T.bfloat16)
    path = str(tmp_path / "qwen_image_2.1_bf16.safetensors")
    write_safetensors(path, out)
    with empty_weights():
        meta = Q21Model()
    m = map_single_file(path, meta, converter=convert_qwen_image21, cache_dir=str(tmp_path / "c"))
    assert m.converted and m.cached == 0 and m.direct == 3 * N
    with empty_weights():
        model = Q21Model()
    mgr = StreamManager(settings())
    comp = StreamedComponent("transformer", model, m.records, mgr, compute_dtype=T.float32, float_buffer_dtype=T.float32)
    ref_r = rounded_copy(ref, T.bfloat16, T.float32, device="cpu")
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    x, _ = inputs(4)
    same(comp.model(x.to("cuda")), ref_r(x))
    mgr.close()
