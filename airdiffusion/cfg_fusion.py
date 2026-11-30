"""Classifier-free-guidance pass fusion.

Most image and video pipelines call the denoiser twice per step - once with the prompt, once with
the negative prompt - on the *same* latents. With streamed weights that means every block is read
(and uploaded) twice per step. ``CfgFusion`` learns this call pattern during the first step, then
runs both calls as one batched pass, so each block is transferred once per step, and hands out the
second result when the pipeline asks for it.

Safety: the first fused step is checked against the normal computation. Any mismatch, unexpected
call order, error or out-of-memory switches fusion off for good (the step is then computed the
normal way), so results never depend on it. Batching two prompts of different lengths is only done
for models that take a text attention mask (Qwen-Image family), where padding is mathematically
invisible.
"""

from __future__ import annotations

import gc
from typing import Optional

import torch

from .utils import logger

SMALL = 1 << 16  # tensors up to this many elements are compared by value (timesteps, guidance)
LATENT_KEYS = ("hidden_states", "sample", "x", "latents", "latent_model_input")
MASK_KEYS = ("encoder_hidden_states_mask", "encoder_attention_mask")
PER_SAMPLE_LISTS = ("img_shapes", "txt_seq_lens")
TOLERANCE = 0.03  # relative L2 error accepted between batched and separate passes (bf16 noise)


class _CannotFuse(Exception):
    pass


def _same(a, b) -> bool:
    if a is b:
        return True
    ta, tb = isinstance(a, torch.Tensor), isinstance(b, torch.Tensor)
    if ta or tb:
        if not (ta and tb):
            return False
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype or a.device != b.device:
            return False
        if a.numel() > SMALL:
            return False  # big tensors must be the very same object
        return bool(torch.equal(a, b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) or isinstance(b, dict):
        return False
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def _latent_key(kwargs) -> Optional[str]:
    for k in LATENT_KEYS:
        if isinstance(kwargs.get(k), torch.Tensor) and kwargs[k].dim() >= 2:
            return k
    return None


def _pad_seq(t, length):
    if t.shape[1] == length:
        return t
    pad = t.new_zeros((t.shape[0], length - t.shape[1]) + tuple(t.shape[2:]))
    return torch.cat([t, pad], dim=1)


def _first_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)) and x and isinstance(x[0], torch.Tensor):
        return x[0]
    if hasattr(x, "keys") and "sample" in x.keys():
        return x["sample"]
    s = getattr(x, "sample", None)
    return s if isinstance(s, torch.Tensor) else None


def _split(out, B):
    def cut(t):
        if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == 2 * B:
            return t[:B], t[B:]
        return t, t

    if isinstance(out, torch.Tensor):
        return cut(out)
    if isinstance(out, (tuple, list)):
        pairs = [cut(v) for v in out]
        return type(out)(p[0] for p in pairs), type(out)(p[1] for p in pairs)
    if hasattr(out, "keys") and "sample" in out.keys():
        a, b = cut(out["sample"])
        return type(out)(sample=a), type(out)(sample=b)
    raise _CannotFuse(f"unexpected output type {type(out).__name__}")


def _rel_err(a, ref) -> float:
    a, ref = a.float(), ref.float()
    d = a - ref
    num = (d * d).sum().item()
    den = (ref * ref).sum().item()
    return (num / den) ** 0.5 if den > 0 else (0.0 if num == 0 else float("inf"))


class CfgFusion:
    def __init__(self, comp, orig_forward):
        self.comp = comp
        self.orig = orig_forward
        self.enabled = True
        self.verified = False
        self.prev = None
        self.pair = None  # (keys that differ, values in the 1st call, values in the 2nd call)
        self.pending = None  # (expected kwargs of the 2nd call, its precomputed output)
        self.calls = 0
        self.fused = 0
        self.served = 0
        self.reason = ""
        self.last_error = None

    # ------------------------------------------------------------------ control
    def disable(self, why: str) -> None:
        if self.enabled:
            self.enabled = False
            self.reason = why
            self.pending = self.pair = self.prev = None
            logger.info(f"{self.comp.name}: guidance batching off ({why})")

    def applicable(self) -> bool:
        if not self.enabled:
            return False
        mode = self.comp.settings.cfg_fusion
        if mode in (False, "off", None):
            return False
        if getattr(self.comp.model, "is_cache_enabled", False):
            self.disable("a step cache is active")
            return False
        if mode == "auto" and not self.comp.streams_weights():
            return False  # everything is in VRAM: batching would only cost memory
        return True

    # ------------------------------------------------------------------ the forward replacement
    def __call__(self, *args, **kwargs):
        if args or not self.applicable():
            if args and self.enabled:
                self.disable("positional arguments")
            return self.orig(*args, **kwargs)
        self.calls += 1
        if self.pending is not None:
            expect, out = self.pending
            self.pending = None
            if set(expect) == set(kwargs) and all(_same(expect[k], kwargs[k]) for k in kwargs):
                self.served += 1
                self.comp._fusion_cached = True
                return out
            self.disable("the second guidance call was not the predicted one")
            return self.orig(**kwargs)
        if self.pair is not None and self._is_first(kwargs):
            res = self._run_fused(kwargs)
            if res is not None:
                return res[0]
        out = self.orig(**kwargs)
        if self.enabled:
            self._learn(kwargs)
            if self.pair is None and self.calls >= 8:
                self.disable("the pipeline does not run guidance as two calls")
        return out

    # ------------------------------------------------------------------ learning
    def _learn(self, kwargs) -> None:
        prev, self.prev = self.prev, dict(kwargs)
        if prev is None or set(prev) != set(kwargs):
            return
        lat = _latent_key(kwargs)
        if lat is None or prev[lat] is not kwargs[lat]:
            return  # not two calls of the same step
        diff = [k for k in kwargs if not _same(prev[k], kwargs[k])]
        if not diff or lat in diff:
            return
        if any(not (v is None or isinstance(v, torch.Tensor)) for k in diff for v in (prev[k], kwargs[k])):
            return
        self.pair = (diff, {k: prev[k] for k in diff}, {k: kwargs[k] for k in diff})
        self.prev = None

    def _is_first(self, kwargs) -> bool:
        diff, first, second = self.pair
        if any(k not in kwargs for k in diff) or _latent_key(kwargs) is None:
            return False
        return all(kwargs[k] is first[k] for k in diff)

    # ------------------------------------------------------------------ batching
    def _batch(self, first, second, diff, B):
        out = {}
        mask_key = next((k for k in MASK_KEYS if k in first), None)
        seq = [k for k in diff if k not in MASK_KEYS and isinstance(first[k], torch.Tensor) and first[k].dim() >= 3]
        L = None
        for k in seq:
            l1, l2 = first[k].shape[1], second[k].shape[1]
            if l1 != l2:
                if mask_key is None:
                    raise _CannotFuse("prompts of different lengths and the model takes no text mask")
                L = max(L or 0, l1, l2)
        for k, v1 in first.items():
            v2 = second[k]
            if k in MASK_KEYS and (k in diff or L is not None):
                ref = next(x for x in (v1, v2) if isinstance(x, torch.Tensor)) if any(isinstance(x, torch.Tensor) for x in (v1, v2)) else None
                lens = [first[s].shape[1] for s in seq[:1]] + [second[s].shape[1] for s in seq[:1]]
                if not lens:
                    raise _CannotFuse("mask differs but no text tensor does")
                L2 = L or lens[0]
                dt = ref.dtype if ref is not None else torch.bool
                dev = ref.device if ref is not None else first[seq[0]].device
                ms = []
                for m, n in ((v1, lens[0]), (v2, lens[1])):
                    if m is None:
                        m = torch.ones((B, n), dtype=dt, device=dev)
                    if m.shape[0] != B:
                        raise _CannotFuse("mask batch mismatch")
                    if m.shape[1] < L2:
                        m = torch.cat([m, torch.zeros((B, L2 - m.shape[1]), dtype=m.dtype, device=m.device)], dim=1)
                    ms.append(m)
                out[k] = torch.cat(ms, dim=0)
                continue
            if k in diff:
                if not (isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor)) or v1.shape[0] != B or v2.shape[0] != B:
                    raise _CannotFuse(f"{k} is not a per-sample tensor in both calls")
                if L is not None and k in seq:
                    v1, v2 = _pad_seq(v1, L), _pad_seq(v2, L)
                if tuple(v1.shape[1:]) != tuple(v2.shape[1:]):
                    raise _CannotFuse(f"{k} has different shapes")
                out[k] = torch.cat([v1, v2], dim=0)
                continue
            if isinstance(v1, torch.Tensor):
                out[k] = torch.cat([v1, v1], dim=0) if (v1.dim() >= 1 and v1.shape[0] == B) else v1
            elif isinstance(v1, (list, tuple)) and len(v1):
                if k not in PER_SAMPLE_LISTS or len(v1) != B:
                    raise _CannotFuse(f"{k} is a list")
                out[k] = type(v1)(list(v1) + list(v1))
            else:
                out[k] = v1
        return out

    def _run_fused(self, kwargs):
        diff, _first, second_vals = self.pair
        second = dict(kwargs)
        second.update(second_vals)
        B = kwargs[_latent_key(kwargs)].shape[0]
        try:
            batched = self._batch(kwargs, second, diff, B)
        except _CannotFuse as e:
            self.disable(str(e))
            return None
        err = None
        try:
            out = self.orig(**batched)
            a, b = _split(out, B)
        except Exception as e:  # noqa: BLE001
            err = e
        if err is not None:
            from .torch_backend import is_oom

            msg = "not enough VRAM for the batched pass" if is_oom(err) else f"batched pass failed: {type(err).__name__}: {err}"
            self.last_error = repr(err)
            del err
            self.disable(msg)
            gc.collect()
            self.comp.manager.backend.empty_cache()
            return None
        del batched, out
        if not self.verified:
            ref = self.orig(**kwargs)
            ta, tr = _first_tensor(a), _first_tensor(ref)
            if ta is None or tr is None or tuple(ta.shape) != tuple(tr.shape):
                self.disable("unexpected output layout")
                return (ref,)
            rel = _rel_err(ta, tr)
            if not rel <= TOLERANCE:
                self.disable(f"batched result differs from the separate one (rel. error {rel:.3g})")
                return (ref,)
            self.verified = True
            logger.info(f"{self.comp.name}: guidance passes batched (verified, rel. error {rel:.1e}): each block now moves once per step")
            a = ref
        self.fused += 1
        self.pending = (second, b)
        return (a,)
