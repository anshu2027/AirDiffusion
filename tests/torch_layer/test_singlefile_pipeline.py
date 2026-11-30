"""AirPipeline with a single-file checkpoint, end to end (fake torch + a tiny fake diffusers)."""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

from models import randomize, rounded_copy
from sf_models import D, N, QModel, write_original, write_same_names
from test_singlefile import inputs
from test_streamed import same, settings

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def fake_diffusers(monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(HERE, "fakediffusers"))
    before = set(sys.modules)
    yield
    for name in list(sys.modules):
        if name not in before and (name == "diffusers" or name.startswith("diffusers.")):
            del sys.modules[name]


def make_base(folder, denoisers=("transformer",), cls="QModelTransformer", with_weights=None):
    os.makedirs(folder, exist_ok=True)
    index = {"_class_name": "FakePipeline", "_diffusers_version": "0.99.0", "scheduler": ["diffusers", "FakeScheduler"]}
    for d in denoisers:
        index[d] = ["diffusers", cls]
        os.makedirs(os.path.join(folder, d), exist_ok=True)
        with open(os.path.join(folder, d, "config.json"), "w") as f:
            json.dump({"_class_name": cls, "d": D, "n": N}, f)
        if with_weights is not None:
            write_same_names(with_weights, os.path.join(folder, d, "diffusion_pytorch_model.safetensors"), dt=torch.float32, prefix="")
    os.makedirs(os.path.join(folder, "scheduler"), exist_ok=True)
    with open(os.path.join(folder, "scheduler", "scheduler_config.json"), "w") as f:
        json.dump({"steps": 3}, f)
    with open(os.path.join(folder, "model_index.json"), "w") as f:
        json.dump(index, f)
    return folder


def load(path, **kw):
    from airdiffusion.pipeline import AirPipeline

    kw.setdefault("settings", settings())
    return AirPipeline.from_pretrained(path, dtype=torch.float32, device="cuda", verbose=False, **kw)


def check(air, ref, seeds=(0, 1)):
    for s in seeds:
        x, t = inputs(s)
        same(air(x.to("cuda"), t.to("cuda")), ref(x, t))


def test_single_file_with_explicit_base(tmp_path, fake_diffusers, monkeypatch):
    monkeypatch.setenv("AIRDIFFUSION_CACHE", str(tmp_path / "cache"))
    ref = QModel()
    randomize(ref, 11)
    f = str(tmp_path / "flux_like_bf16.safetensors")
    write_original(ref, f)
    base = make_base(str(tmp_path / "base"))
    air = load(f, base=base)
    assert list(air.streamed) == ["transformer"]
    assert air.model_id == base and os.path.basename(f) in air.source
    check(air, rounded_copy(ref, torch.bfloat16, torch.float32))
    air.close()


def test_base_is_recognised_from_the_file(tmp_path, fake_diffusers, monkeypatch):
    monkeypatch.setenv("AIRDIFFUSION_CACHE", str(tmp_path / "cache"))
    base = make_base(str(tmp_path / "base"))
    import diffusers.loaders.single_file_utils as u

    monkeypatch.setitem(u.DIFFUSERS_DEFAULT_PIPELINE_PATHS, "qmodel", {"pretrained_model_name_or_path": base})
    ref = QModel()
    randomize(ref, 12)
    f = str(tmp_path / "model.safetensors")
    write_original(ref, f)
    from airdiffusion.pipeline import AirPipeline

    air = AirPipeline.from_single_file(f, dtype=torch.float32, device="cuda", verbose=False, settings=settings())
    assert air.model_id == base
    check(air, rounded_copy(ref, torch.bfloat16, torch.float32))
    air.close()


def test_base_weights_are_never_used_for_the_replaced_component(tmp_path, fake_diffusers, monkeypatch):
    monkeypatch.setenv("AIRDIFFUSION_CACHE", str(tmp_path / "cache"))
    other = QModel()
    randomize(other, 99)
    base = make_base(str(tmp_path / "base"), with_weights=other)  # the base ships its own transformer
    ref = QModel()
    randomize(ref, 13)
    f = str(tmp_path / "mine.safetensors")
    write_same_names(ref, f, dt=torch.float32)
    air = load(f, base=base)
    check(air, rounded_copy(ref, torch.float32, torch.float32), seeds=(0,))
    air.close()


def test_two_denoisers_need_to_be_named(tmp_path, fake_diffusers, monkeypatch):
    monkeypatch.setenv("AIRDIFFUSION_CACHE", str(tmp_path / "cache"))
    base = make_base(str(tmp_path / "base"), denoisers=("transformer", "transformer_2"))
    hi, lo = QModel(), QModel()
    randomize(hi, 1)
    randomize(lo, 2)
    fh, fl = str(tmp_path / "high.safetensors"), str(tmp_path / "low.safetensors")
    write_same_names(hi, fh, dt=torch.float32)
    write_original(lo, fl)
    with pytest.raises(ValueError, match="2 denoisers"):
        load(fh, base=base)
    air = load(fh, base=base, component="transformer", files={"transformer_2": fl})
    assert sorted(air.streamed) == ["transformer", "transformer_2"]
    rh, rl = rounded_copy(hi, torch.float32, torch.float32), rounded_copy(lo, torch.bfloat16, torch.float32)
    for s in (0, 1):
        x, t = inputs(s)
        same(air(x.to("cuda"), t.to("cuda")), rl(rh(x, t), t))
    air.close()
    with pytest.raises(ValueError, match="not a component"):
        load(fh, base=base, component="transformer", files={"vae": fl})


def test_clear_errors(tmp_path, fake_diffusers, monkeypatch):
    from airdiffusion.singlefile import SingleFileError

    monkeypatch.setenv("AIRDIFFUSION_CACHE", str(tmp_path / "cache"))
    ref = QModel()
    randomize(ref, 3)
    f = str(tmp_path / "model.safetensors")
    write_original(ref, f)
    with pytest.raises(SingleFileError, match="could not tell which model"):
        load(f)  # the fake table has no entry for it
    other = make_base(str(tmp_path / "other"), cls="OtherTransformer")
    with pytest.raises(SingleFileError, match="does not match"):
        load(f, base=other)  # original layout, but no converter for this class
    p = tmp_path / "model.ckpt"
    p.write_bytes(b"\x80\x04junk")
    with pytest.raises(SingleFileError, match="is a pickle checkpoint"):
        load(str(p), base=other)
    with pytest.raises(ValueError, match="only used with a single-file"):
        load(other, base=other)


def test_qwen_image_21_turbo_file_name_picks_the_turbo_repo(tmp_path, fake_diffusers, monkeypatch):
    import diffusers.loaders.single_file_utils as u

    from airdiffusion.singlefile import infer_base
    from airdiffusion.st_index import write_safetensors

    monkeypatch.setattr(u, "infer_diffusers_model_type", lambda ck: "qwen-image-2.1" if any(k.endswith("txt_in.text_norm.weight") for k in ck) else "v1")
    monkeypatch.setitem(u.DIFFUSERS_DEFAULT_PIPELINE_PATHS, "qwen-image-2.1", {"pretrained_model_name_or_path": "Qwen/Qwen-Image-2.1"})
    keys = {"model.diffusion_model.txt_in.text_norm.weight": ("BF16", (4,), b"\0" * 8), "model.diffusion_model.transformer_blocks.0.img_mlp.gate_up.weight": ("BF16", (4, 2), b"\0" * 16)}
    for name, want in (("qwen_image_2.1_bf16.safetensors", "Qwen/Qwen-Image-2.1"), ("qwen_image_2.1_turbo_bf16.safetensors", "Qwen/Qwen-Image-2.1-Turbo")):
        p = str(tmp_path / name)
        write_safetensors(p, keys)
        assert infer_base(p) == want


def test_components_missing_from_the_folder_are_passed_as_none(fake_diffusers):
    from airdiffusion.pipeline import _absent_components

    class P:
        @staticmethod
        def _get_signature_keys(cls):
            return ["transformer", "vae", "text_encoder", "tokenizer", "image_encoder"], set()

    index = {"transformer": ["diffusers", "X"], "vae": ["diffusers", "Y"], "text_encoder": [None, None], "tokenizer": [None]}
    assert _absent_components(P, index) == ["text_encoder", "tokenizer", "image_encoder"]

    class Old:
        pass

    assert _absent_components(Old, index) == []
