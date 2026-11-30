"""Tiny models + checkpoint helpers for the torch-layer tests (run on the fake torch)."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from airdiffusion.st_index import write_safetensors
from airdiffusion.torch_backend import st_dtype


class Block(nn.Module):
    def __init__(self, d, alias=False):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.register_buffer("gate", torch.ones(d) * 0.5)  # persistent -> in the checkpoint
        self.alias = alias

    def forward(self, x):
        h = self.fc2(F.gelu(self.fc1(self.norm(x))))
        out = x + h * self.gate
        if self.alias:
            return out, self.fc1.weight[1]  # a view of this block's own weights
        return out


class Tiny(nn.Module):
    _no_split_modules = ["Block"]

    def __init__(self, vocab=96, d=32, n=7, alias_at=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, alias=(i == alias_at)) for i in range(n)])
        self.norm_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight  # tied
        self.register_buffer("pos", torch.arange(d).float() * 0.01, persistent=False)  # computed in __init__
        self.alias_rows = []

    def forward(self, ids):
        x = self.embed(ids)
        x = x + self.pos
        for b in self.blocks:
            r = b(x)
            if isinstance(r, tuple):
                x, row = r
                self.alias_rows.append(row)
            else:
                x = r
        return self.head(self.norm_out(x))


class Encoder(nn.Module):
    """A second model (plays the text encoder): untied token table with a padding_idx like Qwen2."""

    _no_split_modules = ["Block"]

    def __init__(self, vocab=96, d=32, n=4):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=vocab - 1)
        self.layers = nn.ModuleList([Block(d) for _ in range(n)])

    def forward(self, ids):
        x = self.tok(ids)
        for b in self.layers:
            x = b(x)
        return x


def randomize(model, seed):
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        p.copy_(torch.randn(p.shape, generator=g) * 0.2 + (1.0 if name.endswith("norm.weight") else 0.0))
    for name, b in model.named_buffers():
        if name.endswith("gate"):
            b.copy_(torch.rand(b.shape, generator=g))


def save_checkpoint(model, folder, ckpt_dtype=torch.float32, shards=2, skip=("head.weight",)):
    """Write model.state_dict() as sharded safetensors (tied duplicates dropped, like HF does)."""
    os.makedirs(folder, exist_ok=True)
    sd = {k: v for k, v in model.state_dict().items() if k not in skip}
    keys = sorted(sd)
    per = -(-len(keys) // shards)
    weight_map = {}
    for i in range(shards):
        part = keys[i * per : (i + 1) * per]
        if not part:
            continue
        fname = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        tensors = {}
        for k in part:
            t = sd[k]
            dt = ckpt_dtype if t.is_floating_point() else t.dtype
            c = t.to(dt).contiguous()
            tensors[k] = (st_dtype(dt), tuple(c.shape), c._bytes().tobytes())
            weight_map[k] = fname
        write_safetensors(os.path.join(folder, fname), tensors)
    with open(os.path.join(folder, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)


def rounded_copy(model, ckpt_dtype, compute_dtype, device="cpu"):
    """The reference: weights as they come out of the checkpoint, converted to the compute dtype."""
    for p in model.parameters():
        p.copy_(p.to(ckpt_dtype).to(compute_dtype).to(p.dtype))
    for n, b in model.named_buffers():
        if n.endswith("gate"):
            b.copy_(b.to(ckpt_dtype).to(compute_dtype).to(b.dtype))
    return model.to(device=device, dtype=compute_dtype)


def ids(seed=0, batch=2, seq=5, vocab=96):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.integers(0, vocab, (batch, seq)))


class Out:
    def __init__(self, logits, hidden_states):
        self.logits = logits
        self.hidden_states = hidden_states


class CausalLM(nn.Module):
    """Plays a *ForConditionalGeneration text encoder: big untied lm_head + generate()."""

    _no_split_modules = ["Block"]

    def __init__(self, vocab=96, d=32, n=3):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([Block(d) for _ in range(n)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, ids, output_hidden_states=True):
        x = self.tok(ids)
        hs = [x]
        for b in self.layers:
            x = b(x)
            hs.append(x)
        return Out(self.lm_head(x), tuple(hs))

    def generate(self, ids, steps=2):
        out = []
        for _ in range(steps):
            logits = self(ids).logits
            nxt = int(np.argmax(logits.float().cpu()._values()[0, -1]))
            out.append(nxt)
            ids = torch.tensor(np.concatenate([ids.cpu()._values(), [[nxt]]], axis=1)).to(ids.device)
        return out


class TiedCausalLM(CausalLM):
    """Like Qwen2.5-VL-3B: the token table doubles as the lm_head."""

    def __init__(self):
        super().__init__()
        self.lm_head.weight = self.tok.weight
