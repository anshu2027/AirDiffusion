"""Pipeline-level safety nets and security checks, on the fake torch."""

from __future__ import annotations

import json
import os
from collections import OrderedDict

import numpy as np
import pytest
import torch
import torch.nn as nn

from airdiffusion.planner import TIER_GPU
from airdiffusion.streaming import StreamManager
from test_streamed import CYCLE, build, force, ids, run, run_ref, same, settings


class DecOut(OrderedDict):  # shaped like diffusers' BaseOutput (an OrderedDict dataclass)
    __dataclass_fields__ = {"sample": None}

    def __init__(self, sample):
        super().__init__(sample=sample)

    @property
    def sample(self):
        return self["sample"]


class FakeVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.use_tiling = False
        self.fail = 0
        self.calls = []

    def enable_tiling(self):
        self.use_tiling = True

    def decode(self, z, return_dict=True):
        self.calls.append((z.device.type, self.use_tiling))
        if self.fail > 0 and z.device.type == "cuda":
            self.fail -= 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (test)")
        return DecOut(self.lin(z))


@pytest.mark.parametrize("fails", [0, 1, 2, 3])
def test_vae_decode_is_exact_first_then_falls_back(tmp_path, fails):
    from airdiffusion.pipeline import guard_vae

    ref, comp, mgr = build(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    same(run(comp, ids(0)), run_ref(ref, ids(0)))
    assert TIER_GPU in comp.sched.tiers
    vae = FakeVAE().to("cuda")
    want = vae.lin(torch.ones(2, 4).to("cuda"))
    guard_vae(vae, mgr)
    vae.fail = fails
    out = vae.decode(torch.ones(2, 4).to("cuda"))
    assert out.sample.device.type == "cuda"
    same(out.sample, want)
    expect = [("cuda", False)] * min(fails + 1, 2)
    if fails >= 2:
        expect.append(("cuda", True))
    if fails >= 3:
        expect.append(("cpu", True))
    assert vae.calls == expect
    assert vae.lin.weight.device.type == "cuda"
    assert (TIER_GPU in comp.sched.tiers) == (fails == 0)  # VRAM caches only dropped when needed
    same(run(comp, ids(1)), run_ref(ref, ids(1)))  # the model re-plans and still works
    mgr.close()


def test_vae_non_oom_errors_propagate(tmp_path):
    from airdiffusion.pipeline import guard_vae

    mgr = StreamManager(settings())
    vae = FakeVAE().to("cuda")
    guard_vae(vae, mgr)

    def broken(z, return_dict=True):
        raise ValueError("bad latent shape")

    object.__setattr__(vae, "decode", broken)
    guard_vae(vae, mgr)
    with pytest.raises(ValueError):
        vae.decode(torch.ones(1, 4).to("cuda"))
    mgr.close()


def test_model_index_must_name_known_libraries():
    from airdiffusion.pipeline import _check_index

    ok = {"_class_name": "QwenImagePipeline", "transformer": ["diffusers", "QwenImageTransformer2DModel"], "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"], "x": [None, None]}
    _check_index(ok, allow_remote_code=False)
    with pytest.raises(ValueError):
        _check_index({**ok, "evil": ["os", "system"]}, allow_remote_code=False)
    with pytest.raises(ValueError):
        _check_index({**ok, "_class_name": ["pipeline.py", "MyPipe"]}, allow_remote_code=False)
    with pytest.raises(ValueError):
        _check_index({**ok, "transformer": ["diffusers", "os.system"]}, allow_remote_code=False)


def test_resolve_class_refuses_arbitrary_modules():
    from airdiffusion.loader import resolve_class

    for lib, kls in (("os", "system"), ("subprocess", "Popen"), ("diffusers", "../x"), ("builtins", "eval")):
        with pytest.raises(ImportError):
            resolve_class(lib, kls)


def test_auto_dtype(monkeypatch):
    from airdiffusion.pipeline import auto_dtype

    assert auto_dtype("cpu") is torch.bfloat16
    torch.cuda._configure(bf16=True)
    assert auto_dtype("cuda") is torch.bfloat16
    torch.cuda._configure(bf16=False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: bool(including_emulation) and False)
    assert auto_dtype("cuda") is torch.float16


def test_generate_helpers_apply_presets_and_save_png(tmp_path):
    from PIL import Image

    from airdiffusion import generate as G

    class Pipe:
        def __init__(self):
            self.calls = []
            self.pipe = self
            self.manager = type("M", (), {"backend": type("B", (), {"device": "cpu"})()})()

        def call_signature(self):
            return ["prompt", "negative_prompt", "num_inference_steps", "width", "height", "true_cfg_scale", "generator", "callback_on_step_end"]

        def __call__(self, **kw):
            self.calls.append(kw)
            for i in range(kw["num_inference_steps"]):
                kw["callback_on_step_end"](self, i, None, {})
            return type("Out", (), {"images": [Image.new("RGB", (kw["width"] // 16, kw["height"] // 16))]})()

    pipe = Pipe()
    kw, notes = G.call_kwargs(pipe, "Qwen/Qwen-Image-2512", "a fox", guidance=2.0)
    assert kw["num_inference_steps"] == 50 and kw["true_cfg_scale"] == 4.0 and kw["width"] == 1328
    assert kw["negative_prompt"] == " " and any("guidance_scale" in n for n in notes)
    kw, _ = G.call_kwargs(pipe, "Qwen/Qwen-Image-2512", "a fox", steps=3, width=1000, height=777)
    assert kw["width"] % 16 == 0 and kw["height"] % 16 == 0 and kw["num_inference_steps"] == 3
    seen, starts, saved = [], [], []
    res = G.run(
        pipe, kw, seed=7, count=2, out_dir=str(tmp_path), model_id="Qwen/Qwen-Image-2512", progress=lambda i, n: seen.append((i, n)),
        on_image=lambda i, n: starts.append((i, n)), on_saved=saved.append,
    )
    assert [r["seed"] for r in res] == [7, 8] and seen[-1] == (3, 3)
    assert starts == [(0, 2), (1, 2)] and saved == res  # the web page shows each image as soon as it is saved
    img = Image.open(res[0]["path"])
    meta = json.loads(img.info["parameters"])
    assert meta["seed"] == 7 and meta["prompt"] == "a fox" and meta["model"] == "Qwen/Qwen-Image-2512"

    # Stop during the 2nd image: the 1st is kept, the unfinished 2nd is neither decoded nor saved, no 3rd starts
    files_before = set(os.listdir(tmp_path))
    calls_before = len(pipe.calls)
    stop = {"now": False}

    def prog(i, n):
        if len(pipe.calls) - calls_before == 2 and i == 2:
            stop["now"] = True

    res = G.run(pipe, kw, seed=1, count=3, out_dir=str(tmp_path), progress=prog, should_stop=lambda: stop["now"])
    assert [r["seed"] for r in res] == [1]
    assert len(pipe.calls) - calls_before == 2
    assert len(set(os.listdir(tmp_path)) - files_before) == 1
