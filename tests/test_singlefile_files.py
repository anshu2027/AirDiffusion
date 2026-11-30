"""Single-file checkpoints, torch-free parts: refusing unsafe / quantized files, byte rearrangement,
and the convert-once cache."""

from __future__ import annotations

import json
import os
import struct

import numpy as np
import pytest

from airdiffusion import singlefile as sf
from airdiffusion.singlefile import Segment, SingleFileError, check_single_file, materialize, merge_segments
from airdiffusion.st_index import index_file, write_safetensors


def _t(arr, dt="F32"):
    arr = np.ascontiguousarray(arr)
    return (dt, tuple(arr.shape), arr.tobytes())


def _contig_stride(shape):
    st, acc = [], 1
    for n in reversed(shape):
        st.append(acc)
        acc *= n
    return tuple(reversed(st))


# ----------------------------------------------------------------------------- refusing files
def test_pickle_and_gguf_are_refused_before_anything_is_read(tmp_path):
    for name in ("model.ckpt", "model.pt", "model.pth", "pytorch_model.bin"):
        p = tmp_path / name
        p.write_bytes(b"\x80\x04 whatever")
        with pytest.raises(SingleFileError, match="is a pickle checkpoint"):
            check_single_file(str(p))
    p = tmp_path / "weights.pt"  # not even pickle bytes: the extension alone is enough
    p.write_bytes(b"hello, this is not a model")
    with pytest.raises(SingleFileError, match="is a pickle checkpoint"):
        check_single_file(str(p))
    p = tmp_path / "qwen-image-Q8_0.gguf"
    p.write_bytes(b"GGUF" + b"\0" * 64)
    with pytest.raises(SingleFileError, match=r"GGUF.*qwen-image-bf16\.safetensors"):
        check_single_file(str(p))


@pytest.mark.parametrize("magic,what", [(b"PK\x03\x04", "is a pickle checkpoint"), (b"\x80\x02\x8a\x0a", "is a pickle checkpoint"), (b"GGUF", "is a GGUF file")])
def test_renamed_pickle_or_gguf_is_recognised(tmp_path, magic, what):
    p = tmp_path / "model.safetensors"
    p.write_bytes(magic + b"\xff" * 100)
    with pytest.raises(SingleFileError, match=what):
        check_single_file(str(p))


def test_valid_safetensors_whose_header_size_looks_like_magic_is_accepted(tmp_path):
    # the first 8 bytes are the header length: it may well start with b"PK" or 0x80
    p = str(tmp_path / "ok.safetensors")
    for target, magic in ((0x4B50, b"PK"), (0x0280 + 0x10000, b"\x80\x02")):
        meta = {"pad": "x" * 10}
        write_safetensors(p, {"w": _t(np.ones((2, 2), np.float32))}, metadata=meta)
        n = struct.unpack("<Q", open(p, "rb").read(8))[0]
        meta["pad"] += " " * (target - n)
        write_safetensors(p, {"w": _t(np.ones((2, 2), np.float32))}, metadata=meta)
        head = open(p, "rb").read(8)
        assert struct.unpack("<Q", head)[0] == target and head[:2] == magic
        assert list(check_single_file(p)) == ["w"]


def test_quantized_files_are_refused_with_a_full_precision_hint(tmp_path):
    w = np.zeros((64, 64), np.uint8)
    cases = {
        "qwen_image_fp8_e4m3fn.safetensors": {"blocks.0.w": ("F8_E4M3", (64, 64), w.tobytes())},
        "flux_scaled.safetensors": {"blocks.0.w": _t(np.zeros((4, 4), np.float32), "F32"), "blocks.0.scale_weight": _t(np.ones(1, np.float32))},
        "model_nf4.safetensors": {"a.weight": _t(np.zeros((4, 4), np.float32)), "a.weight.absmax": _t(np.ones(2, np.float32))},
        "qwen_image_nvfp4.safetensors": {"a.weight": ("U8", (64, 64), w.tobytes()), "b.bias": _t(np.zeros(4, np.float32))},
    }
    for name, tensors in cases.items():
        p = str(tmp_path / name)
        write_safetensors(p, tensors)
        with pytest.raises(SingleFileError, match="is a quantized checkpoint") as e:
            check_single_file(p)
        if "fp8" in name or "nvfp4" in name:
            assert "qwen_image_bf16.safetensors" in str(e.value)


def test_unknown_dtype_and_truncation_are_reported_plainly(tmp_path):
    p = str(tmp_path / "x_fp4.safetensors")
    hdr = json.dumps({"w": {"dtype": "F4", "shape": [4], "data_offsets": [0, 2]}}).encode()
    hdr += b" " * ((8 - len(hdr) % 8) % 8)
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr + b"\0\0")
    with pytest.raises(SingleFileError, match="probably a quantized file"):
        check_single_file(p)
    q = str(tmp_path / "cut.safetensors")
    write_safetensors(q, {"w": _t(np.ones((256, 256), np.float32))})
    with open(q, "r+b") as f:
        f.truncate(os.path.getsize(q) - 100)
    with pytest.raises(SingleFileError, match="Was the download interrupted"):
        check_single_file(q)
    e = str(tmp_path / "empty.safetensors")
    write_safetensors(e, {})
    with pytest.raises(SingleFileError, match="no tensors"):
        check_single_file(e)
    with pytest.raises(SingleFileError, match="does not exist"):
        check_single_file(str(tmp_path / "missing.safetensors"))


def test_full_precision_name_suggestions():
    f = sf._full_precision_name
    assert f("qwen_image_fp8_e4m3fn.safetensors") == "qwen_image_bf16.safetensors"
    assert f("flux1-dev-fp8.safetensors") == "flux1-dev-bf16.safetensors"
    assert f("qwen_image_bf16.safetensors") == ""


def test_infer_base_returns_none_for_unknown_files(tmp_path):
    p = str(tmp_path / "mystery.safetensors")
    write_safetensors(p, {"some.weight": _t(np.ones((2, 2), np.float32))})
    assert sf.infer_base(p) is None  # (diffusers absent here, or it would not recognise this either)


# ----------------------------------------------------------------------------- segments
def test_merge_and_slice_segments():
    a = Segment("x", 0, (4, 3), (3, 1))
    b = Segment("x", 12, (6,), (1,))
    c = Segment("y", 0, (5,), (1,))
    m = merge_segments([a, b, c])
    assert m == [Segment("x", 0, (18,), (1,)), Segment("y", 0, (5,), (1,))]
    assert sf._slice_segments(m, 10, 10) == [Segment("x", 10, (8,), (1,)), Segment("y", 0, (2,), (1,))]
    strided = Segment("x", 0, (3, 4), (1, 3))
    assert not strided.contiguous
    assert sf._slice_segments([strided], 0, 12) == [strided]
    assert sf._slice_segments([strided], 0, 5) is None  # cannot cut a strided piece
    assert Segment("x", 7, (1, 5), (99, 1)).contiguous  # size-1 dims do not matter


def _spec_file(tmp_path, arrays, dtype="F32"):
    p = str(tmp_path / "src.safetensors")
    write_safetensors(p, {k: _t(v, dtype) for k, v in arrays.items()})
    return p, index_file(p)


@pytest.mark.parametrize("dt,npdt", [("F32", np.float32), ("BF16", np.uint16), ("F16", np.float16), ("F64", np.float64)])
def test_materialize_rearranges_bytes_exactly(tmp_path, dt, npdt):
    rng = np.random.default_rng(0)
    w = (rng.integers(0, 60000, (6, 8)).astype(npdt)) if npdt is np.uint16 else rng.standard_normal((6, 8)).astype(npdt)
    v = (rng.integers(0, 60000, (10,)).astype(npdt)) if npdt is np.uint16 else rng.standard_normal(10).astype(npdt)
    path, recs = _spec_file(tmp_path, {"w": w, "v": v}, dt)
    specs = {
        # FLUX-style swap: [shift; scale] -> [scale; shift]
        "swapped": (dt, (6, 8), [Segment("w", 24, (24,), (1,)), Segment("w", 0, (24,), (1,))]),
        # a transpose (.T.contiguous())
        "transposed": (dt, (8, 6), [Segment("w", 0, (8, 6), (1, 8))]),
        # chunk along dim 1 (a strided view), then glued to a piece of another tensor
        "mixed": (dt, (18,), [Segment("w", 4, (6, 2), (8, 1)), Segment("v", 2, (6,), (1,))]),
        # an expanded (stride 0) row
        "expanded": (dt, (3, 8), [Segment("w", 8, (3, 8), (0, 1))]),
    }
    out = materialize(path, specs, recs, cache_dir=str(tmp_path / "cache"))
    got = {k: np.frombuffer(open(r.path, "rb").read()[r.offset : r.offset + r.nbytes], dtype=npdt).reshape(r.shape) for k, r in out.items()}
    np.testing.assert_array_equal(got["swapped"], np.concatenate([w[3:], w[:3]]))
    np.testing.assert_array_equal(got["transposed"], w.T)
    np.testing.assert_array_equal(got["mixed"], np.concatenate([w[:, 4:6].reshape(-1), v[2:8]]))
    np.testing.assert_array_equal(got["expanded"], np.stack([w[1]] * 3))


def test_materialize_big_strided_piece_in_slabs(tmp_path, monkeypatch):
    monkeypatch.setattr(sf, "MiB", 1)  # force many slabs
    rng = np.random.default_rng(1)
    w = rng.standard_normal((40, 33)).astype(np.float32)
    path, recs = _spec_file(tmp_path, {"w": w})
    specs = {"t": ("F32", (33, 40), [Segment("w", 0, (33, 40), (1, 33))]), "c": ("F32", (40, 11), [Segment("w", 11, (40, 11), (33, 1))])}
    out = materialize(path, specs, recs, cache_dir=str(tmp_path / "cache"))
    rd = lambda r: np.frombuffer(open(r.path, "rb").read()[r.offset : r.offset + r.nbytes], dtype=np.float32).reshape(r.shape)  # noqa: E731
    np.testing.assert_array_equal(rd(out["t"]), w.T)
    np.testing.assert_array_equal(rd(out["c"]), w[:, 11:22])


def test_materialize_refuses_pieces_outside_the_tensor(tmp_path):
    path, recs = _spec_file(tmp_path, {"w": np.ones((4, 4), np.float32)})
    with pytest.raises(SingleFileError, match="piece lies outside"):
        materialize(path, {"bad": ("F32", (8,), [Segment("w", 12, (8,), (1,))])}, recs, cache_dir=str(tmp_path / "c"))
    assert not [n for n in os.listdir(tmp_path / "c" / "singlefile") if n.endswith(".safetensors") or ".tmp-" in n]


def test_cache_checks_disk_space_and_falls_back_when_unwritable(tmp_path, monkeypatch):
    path, recs = _spec_file(tmp_path, {"w": np.ones((4, 4), np.float32)})
    spec = {"s": ("F32", (16,), [Segment("w", 8, (8,), (1,)), Segment("w", 0, (8,), (1,))])}

    class DU:
        free = 1024

    monkeypatch.setattr(sf.shutil, "disk_usage", lambda p: DU)
    with pytest.raises(SingleFileError, match="AIRDIFFUSION_CACHE"):
        materialize(path, spec, recs, cache_dir=str(tmp_path / "c"))
    monkeypatch.undo()

    blocked = tmp_path / "ro"
    blocked.write_text("a file where the cache folder should be")
    monkeypatch.setattr(sf.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    out = materialize(path, spec, recs, cache_dir=str(blocked))
    assert out["s"].path.startswith(str(tmp_path / "tmp"))


def test_cache_root_honours_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AIRDIFFUSION_CACHE", str(tmp_path / "x"))
    assert sf.cache_root() == str(tmp_path / "x")


def test_best_prefix_prefers_full_matches():
    groups = [["a.w"], ["b.w"], ["head.w", "embed.w"]]
    keys = ["model.diffusion_model.a.w", "model.diffusion_model.b.w", "model.diffusion_model.embed.w"]
    assert sf._best_prefix(keys, groups) == ("model.diffusion_model.", 3)
    assert sf._best_prefix(["a.w", "b.w", "head.w"], groups) == ("", 3)
    assert sf._missing(["a.w", "embed.w"], groups) == ["b.w"]


def test_full_precision_models_with_scale_like_names_are_accepted(tmp_path):
    p = str(tmp_path / "vocoder_bf16.safetensors")
    write_safetensors(p, {
        "layers.0.weight": _t(np.zeros((8, 8), np.float32)),
        "layers.0.weight_scale": _t(np.ones(8, np.float32)),  # a learnable scale, not quantization
        "layers.0.input_scale": _t(np.ones(1, np.float32)),
        "norm.query_norm.scale": _t(np.ones(8, np.float32)),  # FLUX's RMSNorm weights are called "scale"
    })
    assert len(check_single_file(p)) == 4
