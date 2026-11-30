"""Test model + "original format" helpers for the single-file tests (shared with the fake diffusers)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from airdiffusion.st_index import write_safetensors
from airdiffusion.torch_backend import st_dtype

D, N = 16, 5
PFX = "model.diffusion_model."


class QBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.img_mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.to_q = nn.Linear(d, d)
        self.to_k = nn.Linear(d, d)
        self.to_v = nn.Linear(d, d)
        self.ff = nn.Linear(d, d)

    def forward(self, x, t):
        shift, scale = self.img_mod(t).chunk(2, dim=-1)
        h = x * (scale + 1.0) + shift
        return x + self.ff(F.gelu(self.to_q(h) * self.to_k(h) + self.to_v(h)))


class QModel(nn.Module):
    _no_split_modules = ["QBlock"]

    def __init__(self, d=D, n=N):
        super().__init__()
        self.img_in = nn.Linear(d, d)
        self.time_in = nn.Linear(d, d)
        self.transformer_blocks = nn.ModuleList([QBlock(d) for _ in range(n)])
        self.norm_out = nn.Linear(d, 2 * d)
        self.proj_out = nn.Linear(d, d)

    def forward(self, x, t):
        x, t = self.img_in(x), self.time_in(t)
        for b in self.transformer_blocks:
            x = b(x, t)
        scale, shift = self.norm_out(t).chunk(2, dim=-1)
        return self.proj_out(x * (scale + 1.0) + shift)


def _raw(t, dt):
    c = t.to(dt)
    return (st_dtype(dt), tuple(c.shape), c._bytes().tobytes())


def write_same_names(model, path, dt=torch.bfloat16, prefix=PFX, extra=None):
    """ComfyUI style: the model's own names behind a prefix."""
    tensors = {prefix + k: _raw(v, dt) for k, v in model.state_dict().items()}
    tensors.update(extra or {})
    write_safetensors(path, tensors)


def write_original(model, path, dt=torch.bfloat16):
    """An original-code layout: fused qkv, renamed modules, swapped final scale/shift, a prefix."""
    sd = model.state_dict()
    out = {PFX + "x_in.weight": _raw(sd["img_in.weight"], dt), PFX + "x_in.bias": _raw(sd["img_in.bias"], dt)}
    out[PFX + "t_in.weight"] = _raw(sd["time_in.weight"], dt)
    out[PFX + "t_in.bias"] = _raw(sd["time_in.bias"], dt)
    for i in range(N):
        b = f"transformer_blocks.{i}."
        for kind in ("weight", "bias"):
            qkv = torch.cat([sd[b + f"to_q.{kind}"], sd[b + f"to_k.{kind}"], sd[b + f"to_v.{kind}"]], dim=0)
            out[PFX + f"blocks.{i}.qkv.{kind}"] = _raw(qkv, dt)
            out[PFX + f"blocks.{i}.mod.lin.{kind}"] = _raw(sd[b + f"img_mod.1.{kind}"], dt)
            out[PFX + f"blocks.{i}.mlp.{kind}"] = _raw(sd[b + f"ff.{kind}"], dt)
    for kind in ("weight", "bias"):
        scale, shift = sd[f"norm_out.{kind}"].chunk(2, dim=0)
        out[PFX + f"final.adaLN.{kind}"] = _raw(torch.cat([shift, scale], dim=0), dt)  # stored swapped
        out[PFX + f"final.linear.{kind}"] = _raw(sd[f"proj_out.{kind}"], dt)
    out[PFX + "unused_in_diffusers.weight"] = _raw(torch.ones(4), dt)
    write_safetensors(path, out)


def convert_original(checkpoint, **kwargs):
    """Written like diffusers' convert_flux_transformer_checkpoint_to_diffusers."""
    for k in list(checkpoint.keys()):
        if PFX in k:
            checkpoint[k.replace(PFX, "")] = checkpoint.pop(k)
    n = len({k.split(".")[1] for k in checkpoint if k.startswith("blocks.")})
    sd = {}
    sd["img_in.weight"] = checkpoint.pop("x_in.weight")
    sd["img_in.bias"] = checkpoint.pop("x_in.bias")
    sd["time_in.weight"] = checkpoint.pop("t_in.weight")
    sd["time_in.bias"] = checkpoint.pop("t_in.bias")
    for i in range(n):
        b = f"transformer_blocks.{i}."
        for kind in ("weight", "bias"):
            q, k, v = torch.chunk(checkpoint.pop(f"blocks.{i}.qkv.{kind}"), 3, dim=0)
            sd[b + f"to_q.{kind}"] = torch.cat([q])  # diffusers really does this (a copy, in real torch)
            sd[b + f"to_k.{kind}"] = torch.cat([k])
            sd[b + f"to_v.{kind}"] = v
            sd[b + f"img_mod.1.{kind}"] = checkpoint.pop(f"blocks.{i}.mod.lin.{kind}")
            sd[b + f"ff.{kind}"] = checkpoint.pop(f"blocks.{i}.mlp.{kind}").view(-1).view(*([16, 16] if kind == "weight" else [16]))
    for kind in ("weight", "bias"):
        shift, scale = checkpoint.pop(f"final.adaLN.{kind}").chunk(2, dim=0)
        sd[f"norm_out.{kind}"] = torch.cat([scale, shift], dim=0)
        sd[f"proj_out.{kind}"] = checkpoint.pop(f"final.linear.{kind}")
    return sd


