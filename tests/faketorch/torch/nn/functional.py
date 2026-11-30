"""torch.nn.functional stand-in (the few ops the test models use)."""

from __future__ import annotations

import numpy as np

import torch
from torch import Tensor, _compute, _from_np, _same_device


def linear(x, weight, bias=None):
    _same_device(x, weight, bias)
    if x.dtype is not weight.dtype:
        raise RuntimeError(f"mat1 and mat2 must have the same dtype, but got {x.dtype} and {weight.dtype}")
    y = np.matmul(_compute(x._values(), x.dtype), _compute(weight._values(), weight.dtype).T)
    if bias is not None:
        if bias.dtype is not x.dtype:
            raise RuntimeError("linear: bias dtype mismatch")
        y = y + _compute(bias._values(), bias.dtype)
    return _from_np(y, x.dtype, x.device)


def embedding(ids, weight, padding_idx=None, *a, **k):
    _same_device(ids, weight)
    if padding_idx is not None:  # same range check as real PyTorch
        if padding_idx > 0:
            assert padding_idx < weight.size(0), "Padding_idx must be within num_embeddings"
        elif padding_idx < 0:
            assert padding_idx >= -weight.size(0), "Padding_idx must be within num_embeddings"
    if ids.dtype.is_floating_point:
        raise RuntimeError("Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int")
    idx = ids._values().astype(np.int64)
    return _from_np(weight._raw()[idx], weight.dtype, weight.device, raw=True)


def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    _same_device(x, weight, bias)
    v = _compute(x._values(), x.dtype)
    mu = v.mean(axis=-1, keepdims=True)
    var = ((v - mu) ** 2).mean(axis=-1, keepdims=True)
    y = (v - mu) / np.sqrt(var + eps)
    if weight is not None:
        y = y * _compute(weight._values(), weight.dtype)
    if bias is not None:
        y = y + _compute(bias._values(), bias.dtype)
    return _from_np(y, x.dtype, x.device)


def gelu(x, approximate="tanh"):
    v = _compute(x._values(), x.dtype)
    y = 0.5 * v * (1.0 + np.tanh(0.7978845608028654 * (v + 0.044715 * v ** 3)))
    return _from_np(y, x.dtype, x.device)


def silu(x):
    v = _compute(x._values(), x.dtype)
    return _from_np(v / (1.0 + np.exp(-v)), x.dtype, x.device)
