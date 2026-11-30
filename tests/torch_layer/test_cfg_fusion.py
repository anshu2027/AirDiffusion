"""Guidance-pass batching: identical results, half the weight traffic, safe fallbacks."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from airdiffusion.loader import empty_weights
from airdiffusion.planner import TIER_GPU
from airdiffusion.st_index import index_folder
from airdiffusion.streaming import StreamedComponent, StreamManager
from models import Block, randomize, save_checkpoint
from test_pipeline_layer import DecOut
from test_streamed import CYCLE, force, settings


class ToyDiT(nn.Module):
    """Takes the same keyword arguments as Qwen-Image's transformer; text is pooled with the mask,
    so zero-padding a shorter prompt (mask 0) is exactly invisible - like masked attention."""

    _no_split_modules = ["Block"]

    def __init__(self, d=32, n=5, with_mask=True):
        super().__init__()
        self.with_mask = with_mask
        self.proj_in = nn.Linear(8, d)
        self.txt_in = nn.Linear(16, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(n)])
        self.proj_out = nn.Linear(d, 8)

    def forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, timestep=None, img_shapes=None, attention_kwargs=None, return_dict=True):
        B = hidden_states.shape[0]
        assert len(img_shapes) == B and timestep.shape[0] == B and encoder_hidden_states.shape[0] == B
        x = self.proj_in(hidden_states)
        t = self.txt_in(encoder_hidden_states)
        L = encoder_hidden_states.shape[1]
        m = torch.ones((B, L), device=t.device) if encoder_hidden_states_mask is None else encoder_hidden_states_mask.float()
        ctx = (t * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        x = x + ctx[:, None, :] + timestep[:, None, None]
        for b in self.blocks:
            x = b(x)
        out = self.proj_out(x)
        return (out,) if not return_dict else DecOut(out)


class NoMaskDiT(ToyDiT):
    def forward(self, hidden_states, encoder_hidden_states=None, timestep=None, img_shapes=None, attention_kwargs=None, return_dict=True):
        return super().forward(hidden_states, encoder_hidden_states, None, timestep, img_shapes, attention_kwargs, return_dict)


def pipeline(model, dev, cond, cmask, unc, umask, steps=5, cfg=True, B=1, seed=0):
    rng = np.random.default_rng(seed)
    lat = torch.tensor(rng.standard_normal((B, 6, 8)).astype(np.float32)).to(dev)
    shapes = [(1, 2, 3)] * B
    kw_extra = {} if isinstance(model, NoMaskDiT) or getattr(model, "_nomask", False) else None
    for i in range(steps):
        t = torch.full((B,), 1.0 - i / steps).to(dev)

        def call(txt, mask):
            kw = dict(hidden_states=lat, timestep=t * 1.0, encoder_hidden_states=txt, img_shapes=shapes, attention_kwargs=None, return_dict=False)
            if kw_extra is None:
                kw["encoder_hidden_states_mask"] = mask
            return model(**kw)[0]

        a = call(cond, cmask)
        pred = a
        if cfg:
            b = call(unc, umask)
            pred = b + (a - b) * 4.0
        lat = lat - pred * 0.1
    return lat


def make(tmp_path, cls=ToyDiT, **skw):
    ref = cls()
    randomize(ref, 3)
    folder = str(tmp_path / cls.__name__)
    save_checkpoint(ref, folder, skip=())
    with empty_weights():
        model = cls()
    mgr = StreamManager(settings(**skw))
    comp = StreamedComponent("transformer", model, index_folder(folder), mgr, compute_dtype=torch.float32, float_buffer_dtype=torch.float32)
    return ref, comp, mgr


def texts(B, l1, l2, dev, pad_unc=True):
    rng = np.random.default_rng(1)
    cond = torch.tensor(rng.standard_normal((B, l1, 16)).astype(np.float32)).to(dev)
    unc = torch.tensor(rng.standard_normal((B, l2, 16)).astype(np.float32)).to(dev)
    umask = None
    if pad_unc:  # the negative prompt has 2 padding tokens at the end
        mm = np.ones((B, l2), dtype=np.int64)
        mm[:, -2:] = 0
        umask = torch.tensor(mm).to(dev)
    return cond, None, unc, umask


def close(a, b, tol=1e-5):
    a, b = a.cpu().float()._values(), b.cpu().float()._values()
    assert np.allclose(a, b, rtol=tol, atol=tol), np.abs(a - b).max()


@pytest.mark.parametrize("B,l1,l2", [(1, 7, 4), (2, 5, 5), (1, 3, 9)])
def test_batched_guidance_matches_and_halves_traffic(tmp_path, B, l1, l2):
    ref, comp, mgr = make(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    dev = comp.device
    cond, cm, unc, um = texts(B, l1, l2, dev)
    want = pipeline(ref, "cpu", cond.cpu(), cm, unc.cpu(), None if um is None else um.cpu(), B=B)
    got = pipeline(comp.model, dev, cond, cm, unc, um, B=B)
    close(got, want)
    f = comp.fusion
    assert f.enabled and f.verified and f.fused == 4 and f.served == 4, (f.reason, f.fused)
    calls = [u.calls for u in comp.units]
    assert all(c == 5 + 2 for c in calls), calls  # step 1 twice, step 2 fused + check, then once per step
    mgr.close()


def test_prompts_of_different_length_without_mask_are_not_batched(tmp_path):
    ref, comp, mgr = make(tmp_path, cls=NoMaskDiT)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    dev = comp.device
    cond, _, unc, _ = texts(1, 6, 4, dev, pad_unc=False)
    want = pipeline(ref, "cpu", cond.cpu(), None, unc.cpu(), None)
    got = pipeline(comp.model, dev, cond, None, unc, None)
    close(got, want)
    assert not comp.fusion.enabled and "different lengths" in comp.fusion.reason
    mgr.close()


def test_oom_in_batched_pass_falls_back(tmp_path):
    ref, comp, mgr = make(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    dev = comp.device
    cond, cm, unc, um = texts(1, 5, 5, dev)
    orig = comp.fusion.orig
    state = {"n": 0}

    def flaky(**kw):
        if kw["hidden_states"].shape[0] == 2 and state["n"] == 0:
            state["n"] += 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (batched pass)")
        return orig(**kw)

    comp.fusion.orig = flaky
    want = pipeline(ref, "cpu", cond.cpu(), cm, unc.cpu(), um.cpu())
    got = pipeline(comp.model, dev, cond, cm, unc, um)
    close(got, want)
    assert not comp.fusion.enabled and "VRAM" in comp.fusion.reason
    mgr.close()


def test_single_call_pipelines_are_left_alone(tmp_path):
    ref, comp, mgr = make(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    dev = comp.device
    cond, cm, unc, um = texts(1, 5, 5, dev)
    for _ in range(2):
        close(pipeline(comp.model, dev, cond, cm, unc, um, cfg=False, steps=6), pipeline(ref, "cpu", cond.cpu(), cm, unc.cpu(), um.cpu(), cfg=False, steps=6))
    assert not comp.fusion.enabled and comp.fusion.fused == 0
    mgr.close()


def test_not_used_when_everything_fits_in_vram(tmp_path):
    ref, comp, mgr = make(tmp_path)
    force(comp, [TIER_GPU] * len(comp.units))
    dev = comp.device
    cond, cm, unc, um = texts(1, 5, 3, dev)
    close(pipeline(comp.model, dev, cond, cm, unc, um), pipeline(ref, "cpu", cond.cpu(), cm, unc.cpu(), um.cpu()))
    assert comp.fusion.fused == 0 and comp.fusion.enabled
    mgr.close()


def test_unexpected_second_call_disables_and_stays_exact(tmp_path):
    """After a fused step the pipeline changes the negative prompt: never serve a stale result."""
    ref, comp, mgr = make(tmp_path)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    dev = comp.device
    cond, cm, unc, um = texts(1, 5, 5, dev)
    pipeline(comp.model, dev, cond, cm, unc, um, steps=3)
    assert comp.fusion.fused >= 1
    unc2 = unc * 0.5  # a different negative prompt in the next call (new object)
    got = pipeline(comp.model, dev, cond, cm, unc2, um, steps=3)
    want = pipeline(ref, "cpu", cond.cpu(), cm, unc2.cpu(), um.cpu(), steps=3)
    close(got, want)
    mgr.close()


class BatchMixDiT(ToyDiT):
    """Mixes information across the batch (like batch statistics): batching would change results."""

    def forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, timestep=None, img_shapes=None, attention_kwargs=None, return_dict=True):
        out = super().forward(hidden_states, encoder_hidden_states, encoder_hidden_states_mask, timestep, img_shapes, attention_kwargs, return_dict=False)[0]
        out = out + out.mean(0, keepdim=True) * 0.5
        return (out,) if not return_dict else DecOut(out)


def test_verification_catches_models_that_mix_the_batch(tmp_path):
    ref, comp, mgr = make(tmp_path, cls=BatchMixDiT)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    dev = comp.device
    cond, cm, unc, um = texts(1, 5, 5, dev)
    want = pipeline(ref, "cpu", cond.cpu(), cm, unc.cpu(), um.cpu())
    got = pipeline(comp.model, dev, cond, cm, unc, um)
    close(got, want)
    assert not comp.fusion.enabled and "differs" in comp.fusion.reason
    mgr.close()


class Cache:
    """Like Qwen-Image-2.1's QwenImage21KVCache: one stateful object per guidance branch."""

    def __init__(self):
        self.store = {}


class KVCacheDiT(ToyDiT):
    def forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None, timestep=None, img_shapes=None, attention_kwargs=None, return_dict=True, kv_cache=None, kv_cache_mode=None):
        if kv_cache is not None:
            if kv_cache_mode == "extract":
                kv_cache.store["ctx"] = encoder_hidden_states  # filled on the first step, reused later
            encoder_hidden_states = kv_cache.store["ctx"]
        return super().forward(hidden_states, encoder_hidden_states, encoder_hidden_states_mask, timestep, img_shapes, attention_kwargs, return_dict)


def test_separate_kv_caches_per_branch_are_never_batched(tmp_path):
    ref, comp, mgr = make(tmp_path, cls=KVCacheDiT)
    force(comp, [CYCLE[i % 3] for i in range(len(comp.units))])
    dev = comp.device
    cond, cm, unc, um = texts(1, 6, 4, dev)

    def run(model, dev, c, u, umask):
        rng = np.random.default_rng(0)
        lat = torch.tensor(rng.standard_normal((1, 6, 8)).astype(np.float32)).to(dev)
        caches = (Cache(), Cache())
        for i in range(5):
            t = torch.full((1,), 1.0 - i / 5).to(dev)
            mode = "extract" if i == 0 else "cached"
            kw = dict(hidden_states=lat, timestep=t * 1.0, img_shapes=[(1, 2, 3)], attention_kwargs=None, return_dict=False, kv_cache_mode=mode)
            a = model(encoder_hidden_states=c, encoder_hidden_states_mask=None, kv_cache=caches[0], **kw)[0]
            b = model(encoder_hidden_states=u, encoder_hidden_states_mask=umask, kv_cache=caches[1], **kw)[0]
            lat = lat - (b + (a - b) * 4.0) * 0.1
        return lat

    want = run(ref, "cpu", cond.cpu(), unc.cpu(), um.cpu())
    got = run(comp.model, dev, cond, unc, um)
    close(got, want)
    assert comp.fusion.fused == 0 and comp.fusion.served == 0  # different cache objects: two exact passes
    mgr.close()
