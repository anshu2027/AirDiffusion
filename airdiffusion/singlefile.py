"""Single-file checkpoints (ComfyUI / original-format ``.safetensors``), streamed as they are.

A file like ComfyUI's ``qwen_image_bf16.safetensors`` (40.9 GB) holds one model - the transformer -
under the names its original code uses. ``diffusers.from_single_file`` converts such a file by
loading every tensor into RAM, renaming and splitting them and copying them into the model: it
needs the whole model in memory, which defeats streaming.

airdiffusion runs diffusers' *own* conversion function on ``meta`` tensors (shapes, no data) and
looks at what comes out:

* a checkpoint tensor, or a contiguous piece of one (``chunk`` / ``split`` / ``view`` / ``reshape``),
  is streamed straight from the original file - no copy, no conversion time, no extra disk space;
* a tensor glued together from such pieces (``torch.cat``, e.g. FLUX's swapped scale/shift) or a
  re-ordered copy of one (``.T.contiguous()``) is rearranged once into a small cache file - bytes
  are copied, never computed, so the result is exact;
* anything else (arithmetic on weights) is refused with a clear message.

Pickle files (.ckpt / .pt / .bin) are refused because opening them can run code, and quantized
files (fp8, NF4, GGUF, ...) are refused because airdiffusion runs full-precision weights.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
from dataclasses import dataclass
from math import prod
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

_V = TypeVar("_V")

from .st_index import DTYPE_SIZES, SafetensorsError, TensorRecord, index_file, read_header
from .utils import GiB, MiB, fmt_bytes, logger

SAFETENSORS_EXTS = (".safetensors", ".sft")
PICKLE_EXTS = (".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle")
CACHE_VERSION = 1

# Prefixes original-format files put in front of the model's own names
PREFIXES = (
    "",
    "model.diffusion_model.",
    "diffusion_model.",
    "model.",
    "transformer.",
    "unet.",
    "dit.",
    "net.",
    "module.",
    "model.model.",
)

# Tensor-name endings that only exist in quantized checkpoints. (Names like ".weight_scale" or
# ".input_scale" are left out: a full-precision model could use them, and the fp8 / packed-integer
# weights of such quantized files are caught by their dtype anyway.)
_QUANT_SUFFIXES = (
    ".scale_weight",  # ComfyUI scaled fp8
    ".absmax",  # bitsandbytes NF4 / FP4
    ".quant_map",
    ".quant_state",
    ".nested_absmax",
    ".nested_quant_map",
    ".comfy_quant",  # ComfyUI mixed-precision metadata tensors
    ".qweight",  # GPTQ / AWQ
    ".qzeros",
    ".g_idx",
)
_QUANT_NAMES = ("scaled_fp8",)
_QUANT_WORDS = re.compile(r"(fp8[_a-z0-9]*|nvfp4|mxfp4|fp4|nf4|int8|int4|q[2-8]_[0-9a-z_]+|gguf)", re.I)


class SingleFileError(ValueError):
    """A single-file checkpoint that airdiffusion cannot (or must not) open."""


# --------------------------------------------------------------------------------- file checks
def looks_like_single_file(path: str) -> bool:
    """True for an existing *file* that the user meant as a checkpoint (any weight extension)."""
    return isinstance(path, str) and os.path.isfile(path) and path.lower().endswith(SAFETENSORS_EXTS + PICKLE_EXTS + (".gguf",))


def _full_precision_name(name: str) -> str:
    """'qwen_image_fp8_e4m3fn.safetensors' -> 'qwen_image_bf16.safetensors' ('' if no hint)."""
    stem, ext = os.path.splitext(name)
    new = _QUANT_WORDS.sub("bf16", stem)
    if new == stem:
        return ""
    return new + (ext if ext.lower() in SAFETENSORS_EXTS else ".safetensors")


def check_single_file(path: str) -> Dict[str, TensorRecord]:
    """Validate ``path`` and return its tensor index, or raise SingleFileError with advice."""
    name = os.path.basename(path)
    ext = os.path.splitext(name.lower())[1]
    if not os.path.isfile(path):
        raise SingleFileError(f"{path} does not exist")
    alt = _full_precision_name(name)
    gguf = SingleFileError(
        f"{name} is a GGUF file, which stores quantized weights. airdiffusion runs full-precision models "
        "(that is the point: full quality on a small GPU) - use the bf16 / fp16 .safetensors file"
        + (f" (e.g. {alt})" if alt else "") + "."
    )
    pickle = SingleFileError(
        f"{name} is a pickle checkpoint. Opening pickle files can run any code hidden inside them, so "
        "airdiffusion only opens .safetensors files. Download the .safetensors version of this model."
    )
    if ext == ".gguf":
        raise gguf
    if ext in PICKLE_EXTS:
        raise pickle
    try:
        records = index_file(path)
    except OSError as e:
        raise SingleFileError(f"cannot read {path}: {e}") from e
    except SafetensorsError as e:
        try:
            with open(path, "rb") as f:
                magic = f.read(4)
        except OSError:
            magic = b""
        if magic == b"GGUF":
            raise gguf from e
        if magic[:2] == b"PK" or magic[:1] == b"\x80":
            raise pickle from e  # a pickle / zip archive renamed to .safetensors
        msg = str(e)
        if "unsupported dtype" in msg:
            raise SingleFileError(
                f"{name} stores weights in a format airdiffusion does not run ({msg.rsplit(' ', 1)[-1]}); "
                "it is probably a quantized file. Use the bf16 / fp16 / fp32 file" + (f" (e.g. {alt})" if alt else "") + "."
            ) from e
        raise SingleFileError(f"{name} is not a valid .safetensors file ({msg}). Was the download interrupted?") from e
    if not records:
        raise SingleFileError(f"{name} contains no tensors")
    _check_not_quantized(name, records)
    return records


def _check_not_quantized(name: str, records: Dict[str, TensorRecord]) -> None:
    why = None
    for k, r in records.items():
        if k.endswith(_QUANT_SUFFIXES) or k.rsplit(".", 1)[-1] in _QUANT_NAMES or k in _QUANT_NAMES:
            why = f"it has quantization tensors such as {k!r}"
            break
    if why is None:
        weights = [r for r in records.values() if len(r.shape) >= 2]
        f8 = [r for r in weights if r.dtype.startswith("F8")]
        packed = [r for r in weights if r.dtype in ("U8", "I8", "U16", "I16", "U32", "I32")]
        big = sum(r.nbytes for r in weights) or 1
        if f8:
            why = f"its weights are stored in {f8[0].dtype} (8-bit floating point)"
        elif sum(r.nbytes for r in packed) > big // 4:
            why = f"its weights are stored as packed {packed[0].dtype} integers"
    if why:
        alt = _full_precision_name(name)
        raise SingleFileError(
            f"{name} is a quantized checkpoint ({why}). airdiffusion runs models in full precision "
            "(bf16 / fp16 / fp32) so quality is never reduced - use the full-precision file"
            + (f" (e.g. {alt})" if alt else "") + " instead."
        )


# ------------------------------------------------------------------------------ which model is it?
def _has(keys, name: str) -> bool:
    return any((p + name) in keys for p in ("", "model.diffusion_model.", "diffusion_model."))


def meta_checkpoint(records: Dict[str, TensorRecord]) -> dict:
    import torch

    from .torch_backend import torch_dtype

    return {k: torch.empty(tuple(r.shape), dtype=torch_dtype(r.dtype), device="meta") for k, r in records.items()}


def infer_base(path: str, records: Optional[Dict[str, TensorRecord]] = None) -> Optional[str]:
    """Best-guess diffusers repo for a single-file checkpoint (None if unknown)."""
    if records is None:
        records = check_single_file(path)
    keys = set(records)
    fname = os.path.basename(path).lower()
    # Qwen-Image 20B (ComfyUI: qwen_image_bf16.safetensors, qwen_image_edit_2509_bf16.safetensors, ...).
    # diffusers cannot tell these apart from the weights; the file name can.
    if _has(keys, "transformer_blocks.0.img_mod.1.weight") and _has(keys, "txt_norm.weight") and not _has(keys, "txt_in.text_norm.weight"):
        if "edit" in fname:
            if "2511" in fname:
                return "Qwen/Qwen-Image-Edit-2511"
            if "2509" in fname:
                return "Qwen/Qwen-Image-Edit-2509"
            return "Qwen/Qwen-Image-Edit"
        if "2512" in fname:
            return "Qwen/Qwen-Image-2512"
        return "Qwen/Qwen-Image"
    try:
        from diffusers.loaders.single_file_utils import DIFFUSERS_DEFAULT_PIPELINE_PATHS, infer_diffusers_model_type
    except Exception:  # noqa: BLE001 - diffusers missing or too old
        return None
    try:
        model_type = infer_diffusers_model_type(meta_checkpoint(records))
    except Exception:  # noqa: BLE001 - a detector that needs real data
        return None
    if model_type == "v1" and not _has(keys, "input_blocks.0.0.weight"):
        return None  # "v1" is diffusers' fallback guess, not a detection
    repo = (DIFFUSERS_DEFAULT_PIPELINE_PATHS.get(model_type) or {}).get("pretrained_model_name_or_path")
    if repo == "black-forest-labs/FLUX.1-dev" and "krea" in fname:
        repo = "black-forest-labs/FLUX.1-Krea-dev"
    if repo == "Qwen/Qwen-Image-2.1" and "turbo" in fname:
        repo = "Qwen/Qwen-Image-2.1-Turbo"  # same weights layout, its own 8-step schedule
    return repo


# -------------------------------------------------------------------------- conversion tracing
@dataclass(frozen=True)
class Segment:
    """``shape``/``stride`` elements of checkpoint tensor ``key`` starting at element ``offset``."""

    key: str
    offset: int
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]

    @property
    def numel(self) -> int:
        return int(prod(self.shape)) if self.shape else 1

    @property
    def contiguous(self) -> bool:
        return _is_contiguous(self.shape, self.stride)

    @property
    def last_element(self) -> int:
        if self.numel == 0:
            return self.offset
        return self.offset + sum((s - 1) * st for s, st in zip(self.shape, self.stride))


def _is_contiguous(shape, stride) -> bool:
    expect = 1
    for s, st in zip(reversed(tuple(shape)), reversed(tuple(stride))):
        if s != 1 and st != expect:
            return False
        expect *= s
    return True


def _flat(seg: Segment) -> Segment:
    return Segment(seg.key, seg.offset, (seg.numel,), (1,))


def merge_segments(segs: Sequence[Segment]) -> List[Segment]:
    """Join neighbouring contiguous pieces of the same tensor."""
    out: List[Segment] = []
    for s in segs:
        if s.numel == 0:
            continue
        if out and s.contiguous and out[-1].contiguous and out[-1].key == s.key and out[-1].offset + out[-1].numel == s.offset:
            prev = out[-1]
            out[-1] = Segment(prev.key, prev.offset, (prev.numel + s.numel,), (1,))
            continue
        out.append(_flat(s) if s.contiguous else s)
    return out


def _slice_segments(segs: Sequence[Segment], start: int, n: int) -> Optional[List[Segment]]:
    """Elements [start, start+n) of the concatenation of ``segs`` (None if a strided piece is cut)."""
    out: List[Segment] = []
    pos = 0
    for s in segs:
        a, b = pos, pos + s.numel
        lo, hi = max(a, start), min(b, start + n)
        if lo < hi:
            if lo == a and hi == b:
                out.append(s)
            elif s.contiguous:
                out.append(Segment(s.key, s.offset + (lo - a), (hi - lo,), (1,)))
            else:
                return None
        pos = b
    return out


def _storage_key(t):
    """Identity of the memory a tensor views (shared by all views of one tensor, also on meta)."""
    try:
        st = t.untyped_storage()
    except Exception:  # noqa: BLE001 - a tensor type without storages: fall back to view bases
        base = getattr(t, "_base", None)
        return ("base", id(base if base is not None else t))
    key = getattr(st, "_cdata", None)  # the C++ StorageImpl (a new Python wrapper comes back per call)
    return ("storage", key if key is not None else id(st))


_tls = threading.local()
_patch_lock = threading.Lock()
_patch_users = 0
_originals: Dict[Tuple[object, str], Tuple[object, bool]] = {}


def _wrap_cat(orig):
    def cat(tensors, *args, **kwargs):
        out = orig(tensors, *args, **kwargs)
        tracer = getattr(_tls, "tracer", None)
        if tracer is not None and isinstance(tensors, (list, tuple)):
            dim = args[0] if args else kwargs.get("dim", kwargs.get("axis", 0))
            tracer.on_cat(list(tensors), dim, out)
        return out

    cat.__wrapped__ = orig  # type: ignore[attr-defined]
    return cat


def _wrap_copy(orig):
    def copy(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        tracer = getattr(_tls, "tracer", None)
        if tracer is not None and out is not self:
            tracer.on_copy(self, out)
        return out

    copy.__wrapped__ = orig  # type: ignore[attr-defined]
    return copy


def _install_patches() -> None:
    import torch

    global _patch_users
    with _patch_lock:
        if _patch_users == 0:
            for owner, names, wrap in ((torch, ("cat", "concat", "concatenate"), _wrap_cat), (torch.Tensor, ("contiguous", "clone"), _wrap_copy)):
                for name in names:
                    fn = getattr(owner, name, None)
                    if fn is not None:
                        _originals[(owner, name)] = (fn, name in vars(owner))
                        setattr(owner, name, wrap(fn))
        _patch_users += 1


def _remove_patches() -> None:
    global _patch_users
    with _patch_lock:
        _patch_users -= 1
        if _patch_users == 0:
            for (owner, name), (fn, own) in _originals.items():
                if own:
                    setattr(owner, name, fn)
                else:
                    delattr(owner, name)  # it was inherited (torch.Tensor methods live on TensorBase)
            _originals.clear()


class _Tracer:
    """Follows where every tensor produced by a conversion function comes from."""

    def __init__(self, checkpoint: dict):
        self.sources: Dict[Any, Tuple[str, Any]] = {}
        self.virtual: Dict[Any, Tuple[List[Segment], Any]] = {}
        self.exact: Dict[int, Tuple[List[Segment], Any]] = {}
        self.keep: list = []  # keeps every tracked tensor alive so storage keys stay unique
        for k, t in checkpoint.items():
            self.sources[_storage_key(t)] = (k, t)
            self.keep.append(t)

    def resolve(self, t) -> Optional[List[Segment]]:
        hit = self.exact.get(id(t))
        if hit is not None and hit[1] is t:
            return hit[0]
        try:
            skey = _storage_key(t)
        except Exception:  # noqa: BLE001
            return None
        src = self.sources.get(skey)
        if src is not None:
            key, base = src
            if t.dtype != base.dtype:
                return None  # a dtype-reinterpreting view
            return [Segment(key, int(t.storage_offset()), tuple(int(s) for s in t.shape), tuple(int(s) for s in t.stride()))]
        virt = self.virtual.get(skey)
        if virt is not None:
            segs, base = virt
            if t.dtype != base.dtype or not _is_contiguous(t.shape, t.stride()):
                return None
            return _slice_segments(segs, int(t.storage_offset()), int(t.numel()))
        return None

    def _register(self, out, segs: List[Segment]) -> None:
        self.keep.append(out)
        self.exact[id(out)] = (segs, out)
        if _is_contiguous(out.shape, out.stride()) and int(out.storage_offset()) == 0:
            self.virtual[_storage_key(out)] = (segs, out)

    def on_cat(self, tensors, dim, out) -> None:
        import torch

        if not isinstance(dim, int) or not isinstance(out, torch.Tensor):
            return
        segs: List[Segment] = []
        for t in tensors:
            if not isinstance(t, torch.Tensor) or t.dtype != out.dtype:
                return
            if t.numel() == 0:
                continue
            nd = t.dim()
            d = dim + nd if dim < 0 else dim
            if not 0 <= d < nd or int(prod(t.shape[:d])) != 1:
                return  # concatenating along an inner dimension interleaves the inputs
            s = self.resolve(t)
            if s is None:
                return
            segs.extend(s)
        self._register(out, merge_segments(segs))

    def on_copy(self, src, out) -> None:
        s = self.resolve(src)
        if s is not None and tuple(out.shape) == tuple(src.shape) and out.dtype == src.dtype:
            self._register(out, merge_segments(s))


def _call_converter(fn: Callable, checkpoint: dict, config) -> dict:
    params: Dict[str, inspect.Parameter]
    try:
        params = dict(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        params = {}
    kwargs = {}
    takes_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if "config" in params or takes_kw:
        kwargs["config"] = config
    if "checkpoint" in params or takes_kw:
        return fn(checkpoint=checkpoint, **kwargs)
    return fn(checkpoint, **kwargs)


def trace_conversion(fn: Callable, checkpoint: dict, config=None) -> Tuple[Dict[str, List[Segment]], Dict[str, Any], List[str]]:
    """Run ``fn`` on meta tensors. Returns (segments per output, output tensors, opaque outputs)."""
    import torch

    tracer = _Tracer(checkpoint)
    _install_patches()
    prev = getattr(_tls, "tracer", None)
    _tls.tracer = tracer
    try:
        out = _call_converter(fn, dict(checkpoint), config)
    finally:
        _tls.tracer = prev
        _remove_patches()
    if not isinstance(out, dict):
        raise SingleFileError(f"the conversion function {getattr(fn, '__name__', fn)} returned {type(out).__name__}, not a dict")
    segments: Dict[str, List[Segment]] = {}
    tensors: Dict[str, Any] = {}
    opaque: List[str] = []
    for k, t in out.items():
        if not isinstance(t, torch.Tensor):
            continue
        tensors[k] = t
        segs = tracer.resolve(t)
        if segs is None:
            opaque.append(k)
            continue
        segs = merge_segments(segs)
        if sum(s.numel for s in segs) != int(t.numel()):
            opaque.append(k)
            continue
        segments[k] = segs
    return segments, tensors, opaque


# ------------------------------------------------------------------------------ model keys
def model_key_groups(model) -> Tuple[List[List[str]], List[List[str]]]:
    """(required groups, optional groups): names of each tensor of ``model`` (tied names share a group).

    Parameters and meta buffers are required; persistent buffers that already hold a computed
    value are optional (the checkpoint may or may not carry them)."""
    groups: Dict[int, List[str]] = {}
    optional: Dict[int, List[str]] = {}
    for n, p in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(p), []).append(n)
    for n, b in model.named_buffers(remove_duplicate=False):
        mod_path, _, attr = n.rpartition(".")
        mod = model.get_submodule(mod_path) if mod_path else model
        if attr in getattr(mod, "_non_persistent_buffers_set", set()):
            continue
        (groups if b.device.type == "meta" else optional).setdefault(id(b), []).append(n)
    return list(groups.values()), list(optional.values())


def _best_prefix(keys: Iterable[str], groups: List[List[str]]) -> Tuple[str, int]:
    keys = list(keys)
    wanted = {n for g in groups for n in g}
    cands = list(PREFIXES)
    # also the longest dotted prefix shared by every key (e.g. "model.diffusion_model.")
    if keys:
        common = os.path.commonprefix(keys)
        if "." in common:
            cands.append(common[: common.rfind(".") + 1])
    best, best_n = "", -1
    for p in dict.fromkeys(cands):
        names = {k[len(p):] for k in keys if k.startswith(p)}
        n = sum(1 for g in groups if any(x in names for x in g))
        if n > best_n or (n == best_n and p == ""):
            best, best_n = p, n
    if not wanted:
        return "", 0
    return best, best_n


def _strip(mapping: Dict[str, _V], prefix: str) -> Dict[str, _V]:
    if not prefix:
        return dict(mapping)
    return {k[len(prefix):]: v for k, v in mapping.items() if k.startswith(prefix)}


def _missing(names: Iterable[str], groups: List[List[str]]) -> List[str]:
    have = set(names)
    return [g[0] for g in groups if not any(x in have for x in g)]


# ------------------------------------------------------------------------------ cache files
def cache_root() -> str:
    env = os.environ.get("AIRDIFFUSION_CACHE")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "airdiffusion", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "airdiffusion")


def _header_sha(path: str) -> str:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return hashlib.sha256(f.read(n)).hexdigest()


def _source_identity(path: str) -> dict:
    st = os.stat(path)
    return {"source": os.path.realpath(path), "size": str(st.st_size), "mtime_ns": str(st.st_mtime_ns), "header_sha256": _header_sha(path)}


def _write_cached(dst: str, specs: Dict[str, Tuple[str, Tuple[int, ...], List[Segment]]], records: Dict[str, TensorRecord], metadata: dict) -> None:
    """Write a safetensors file whose tensors are gathered from ``records`` (bytes only)."""
    import numpy as np

    header: dict = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    order = sorted(specs)
    off = 0
    for name in order:
        dtype, shape, _ = specs[name]
        n = (int(prod(shape)) if shape else 1) * DTYPE_SIZES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = f"{dst}.tmp-{os.getpid()}-{threading.get_ident()}"
    handles: Dict[str, object] = {}
    try:
        with open(tmp, "wb") as out:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            for name in order:
                dtype, shape, segs = specs[name]
                isz = DTYPE_SIZES[dtype]
                for seg in segs:
                    rec = records[seg.key]
                    if rec.dtype != dtype:
                        raise SingleFileError(f"{name}: piece of {seg.key} has dtype {rec.dtype}, expected {dtype}")
                    if seg.offset < 0 or seg.last_element >= max(1, rec.numel):
                        raise SingleFileError(f"{name}: piece lies outside {seg.key}")
                    f = handles.get(rec.path)
                    if f is None:
                        f = handles[rec.path] = open(rec.path, "rb")
                    _copy_segment(f, rec, seg, isz, out, np)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, dst)
    finally:
        for f in handles.values():
            f.close()  # type: ignore[attr-defined]
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _read_exact(f, offset: int, n: int) -> bytes:
    f.seek(offset)
    data = f.read(n)
    if len(data) != n:
        raise SingleFileError(f"{getattr(f, 'name', 'file')}: unexpected end of file (truncated download?)")
    return data


def _copy_segment(f, rec: TensorRecord, seg: Segment, isz: int, out, np) -> None:
    base = rec.offset + seg.offset * isz
    if seg.contiguous:
        left, pos = seg.numel * isz, base
        while left:
            n = min(left, 16 * MiB)
            out.write(_read_exact(f, pos, n))
            pos += n
            left -= n
        return
    # A strided piece (e.g. a transposed matrix): read it in slabs along its outermost dimension
    # in memory, gather each slab with numpy, and write the whole tensor in row-major order.
    shape, stride = list(seg.shape), list(seg.stride)
    np_dt = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[isz]
    res = np.empty(shape, dtype=np_dt)
    d = max(range(len(shape)), key=lambda i: stride[i] if shape[i] > 1 else -1)
    inner = sum((s - 1) * st for i, (s, st) in enumerate(zip(shape, stride)) if i != d) + 1
    limit = max(inner, (64 * MiB) // isz)
    per = shape[d] if stride[d] == 0 else max(1, (limit - inner) // stride[d] + 1)
    byte_strides = [st * isz for st in stride]
    for r0 in range(0, shape[d], per):
        r1 = min(shape[d], r0 + per)
        span = (r1 - r0 - 1) * stride[d] + inner
        raw = np.frombuffer(_read_exact(f, base + r0 * stride[d] * isz, span * isz), dtype=np_dt)
        sub = list(shape)
        sub[d] = r1 - r0
        idx = [slice(None)] * len(shape)
        idx[d] = slice(r0, r1)
        res[tuple(idx)] = np.lib.stride_tricks.as_strided(raw, shape=sub, strides=byte_strides, writeable=False)
    out.write(res.reshape(-1).view(np.uint8).data)


def _cache_valid(path: str, specs: Dict[str, Tuple[str, Tuple[int, ...], List[Segment]]], meta: dict) -> Optional[Dict[str, TensorRecord]]:
    try:
        recs = index_file(path)
        _, _, got_meta = read_header(path)
    except (OSError, SafetensorsError):
        return None
    for k, v in meta.items():
        if str(got_meta.get(k)) != str(v):
            return None
    if set(recs) != set(specs):
        return None
    for name, (dtype, shape, _) in specs.items():
        r = recs[name]
        if r.dtype != dtype or tuple(r.shape) != tuple(shape):
            return None
    return recs


def _cleanup_stale(folder: str) -> None:
    """Delete cache files whose source checkpoint was changed or removed."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for n in names:
        p = os.path.join(folder, n)
        if ".tmp-" in n:
            try:
                if os.path.getmtime(p) < time.time() - 86400:
                    os.remove(p)
            except OSError:
                pass
            continue
        if not n.endswith(".safetensors"):
            continue
        try:
            _, _, meta = read_header(p)
            src = meta.get("source")
            if not src or not os.path.exists(src):
                os.remove(p)
                continue
            st = os.stat(src)
            if meta.get("size") != str(st.st_size) or meta.get("mtime_ns") != str(st.st_mtime_ns):
                os.remove(p)
        except (OSError, SafetensorsError, ValueError):
            continue


def materialize(
    path: str,
    specs: Dict[str, Tuple[str, Tuple[int, ...], List[Segment]]],
    records: Dict[str, TensorRecord],
    cache_dir: Optional[str] = None,
) -> Dict[str, TensorRecord]:
    """Write (once) the re-arranged tensors of ``path`` to a cache file and index it."""
    if not specs:
        return {}
    folder = os.path.join(cache_dir or cache_root(), "singlefile")
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, f".probe-{os.getpid()}")
        with open(probe, "wb"):
            pass
        os.remove(probe)
    except OSError:
        folder = os.path.join(tempfile.gettempdir(), "airdiffusion-singlefile")
        os.makedirs(folder, exist_ok=True)
    ident = _source_identity(path)
    blob = json.dumps(
        {k: [d, list(s), [[g.key, g.offset, list(g.shape), list(g.stride)] for g in segs]] for k, (d, s, segs) in sorted(specs.items())},
        separators=(",", ":"),
    )
    meta = dict(ident, format=f"airdiffusion-singlefile-{CACHE_VERSION}", spec_sha256=hashlib.sha256(blob.encode()).hexdigest())
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:20]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(path))[0])[:60]
    dst = os.path.join(folder, f"{stem}-{key}.safetensors")
    got = _cache_valid(dst, specs, meta) if os.path.exists(dst) else None
    if got is not None:
        return got
    _cleanup_stale(folder)
    need = sum((int(prod(s)) if s else 1) * DTYPE_SIZES[d] for d, s, _ in specs.values())
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        free = None
    if free is not None and need + 256 * MiB > free:
        raise SingleFileError(
            f"{os.path.basename(path)} needs {fmt_bytes(need)} of rearranged weights cached at {folder}, but only "
            f"{fmt_bytes(free)} is free there. Free some space or set AIRDIFFUSION_CACHE to a folder on a bigger drive."
        )
    logger.info(f"{os.path.basename(path)}: rearranging {len(specs)} tensors ({fmt_bytes(need)}) once into {dst}")
    _write_cached(dst, specs, records, meta)
    got = _cache_valid(dst, specs, meta)
    if got is None:  # pragma: no cover - would mean the writer is broken
        raise SingleFileError(f"could not write a valid cache file {dst}")
    return got


# --------------------------------------------------------------------------------- the entry point
def converter_for(cls) -> Optional[Callable]:
    """diffusers' conversion function for model class ``cls`` (None if it has none)."""
    try:
        from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES, _get_single_file_loadable_mapping_class
    except Exception:  # noqa: BLE001
        return None
    try:
        name = _get_single_file_loadable_mapping_class(cls)
    except Exception:  # noqa: BLE001
        return None
    if not name:
        return None
    return (SINGLE_FILE_LOADABLE_CLASSES.get(name) or {}).get("checkpoint_mapping_fn")


@dataclass
class SingleFileMap:
    records: Dict[str, TensorRecord]  # model key -> where the bytes are
    direct: int  # tensors streamed straight from the file
    cached: int  # tensors rearranged once into the cache
    cached_bytes: int
    prefix: str
    converted: bool

    def describe(self, path: str) -> str:
        s = f"{os.path.basename(path)}: {self.direct} tensors stream straight from the file"
        if self.cached:
            s += f", {self.cached} ({fmt_bytes(self.cached_bytes)}) were rearranged once into the cache"
        return s


def map_single_file(
    path: str,
    model,
    *,
    config=None,
    converter: Optional[Callable] = None,
    records: Optional[Dict[str, TensorRecord]] = None,
    cache_dir: Optional[str] = None,
    exact_names: bool = True,
) -> SingleFileMap:
    """Map every weight of the (meta) ``model`` to bytes of the single-file checkpoint ``path``.

    exact_names: diffusers models use exactly the checkpoint names, so a mismatch is an error here;
    transformers models are matched later with the usual (renaming) rules."""
    if records is None:
        records = check_single_file(path)
    groups, optional = model_key_groups(model)
    name = os.path.basename(path)

    prefix, hit = _best_prefix(records, groups)
    direct = _strip(records, prefix)
    if not exact_names or not _missing(direct, groups):
        recs = {k: TensorRecord(k, r.path, r.dtype, r.shape, r.offset, r.nbytes) for k, r in direct.items()}
        return SingleFileMap(recs, len(recs), 0, 0, prefix, False)

    if converter is None:
        miss = _missing(direct, groups)
        raise SingleFileError(
            f"{name} does not match {type(model).__name__}: {len(miss)} of its {len(groups)} weights are not in the file "
            f"(e.g. {miss[:4]}). The file is probably a different model - pass the right base model (--base)."
        )

    try:
        segments, tensors, opaque = trace_conversion(converter, meta_checkpoint(records), config)
    except SingleFileError:
        raise
    except Exception as e:  # noqa: BLE001 - diffusers' converter met an unexpected layout
        raise SingleFileError(
            f"{name}: diffusers could not convert this file for {type(model).__name__} ({type(e).__name__}: {e}). "
            "The file is probably a different model or version - pass the right base model (--base)."
        ) from e
    out_prefix, _ = _best_prefix(list(segments) + opaque, groups)
    segments = _strip(segments, out_prefix)
    tensors = _strip(tensors, out_prefix)
    opaque = [k[len(out_prefix):] for k in opaque if k.startswith(out_prefix)]
    wanted = {n for g in groups + optional for n in g}
    opaque_needed = [k for k in opaque if k in wanted]
    if opaque_needed:
        raise SingleFileError(
            f"{name}: converting this file to {type(model).__name__} computes new values for {len(opaque_needed)} weights "
            f"(e.g. {opaque_needed[:3]}), which cannot be streamed from the file. Use the diffusers-format repository of this model."
        )
    miss = _missing(segments, groups)
    if miss:
        raise SingleFileError(
            f"{name} does not match {type(model).__name__} even after conversion: {len(miss)} weights are missing "
            f"(e.g. {miss[:4]}). The file is probably a different model or version - pass the right base model (--base)."
        )

    out: Dict[str, TensorRecord] = {}
    specs: Dict[str, Tuple[str, Tuple[int, ...], List[Segment]]] = {}
    for k, segs in segments.items():
        if k not in wanted:
            continue
        t = tensors[k]
        shape = tuple(int(s) for s in t.shape)
        src = records[segs[0].key]
        dtype = src.dtype
        if any(records[s.key].dtype != dtype for s in segs):
            raise SingleFileError(f"{name}: {k} mixes dtypes")
        if len(segs) == 1 and segs[0].contiguous:
            s = segs[0]
            isz = DTYPE_SIZES[dtype]
            n = int(prod(shape)) * isz if shape else isz
            if s.offset * isz + n > src.nbytes:
                raise SingleFileError(f"{name}: {k} points outside {s.key}")
            out[k] = TensorRecord(k, src.path, dtype, shape, src.offset + s.offset * isz, n)
        else:
            specs[k] = (dtype, shape, segs)
    cached = materialize(path, specs, records, cache_dir=cache_dir)
    nbytes = 0
    for k, r in cached.items():
        out[k] = TensorRecord(k, r.path, r.dtype, r.shape, r.offset, r.nbytes)
        nbytes += r.nbytes
    return SingleFileMap(out, len(out) - len(cached), len(cached), nbytes, prefix, True)


def single_file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def describe_file(path: str) -> str:
    """One paragraph about a single-file checkpoint (used by `airdiffusion info` / plan)."""
    recs = check_single_file(path)
    total = sum(r.nbytes for r in recs.values())
    dtypes: Dict[str, int] = {}
    for r in recs.values():
        dtypes[r.dtype] = dtypes.get(r.dtype, 0) + r.nbytes
    mix = ", ".join(f"{d} {fmt_bytes(n)}" for d, n in sorted(dtypes.items(), key=lambda x: -x[1]))
    base = infer_base(path, recs)
    return (
        f"{os.path.basename(path)}: {len(recs)} tensors, {fmt_bytes(total)} ({mix}); "
        + (f"looks like {base}" if base else "model type not recognised (pass --base)")
    )


__all__ = [
    "SingleFileError",
    "SingleFileMap",
    "check_single_file",
    "infer_base",
    "looks_like_single_file",
    "map_single_file",
    "trace_conversion",
    "materialize",
    "merge_segments",
    "Segment",
    "converter_for",
    "cache_root",
    "describe_file",
    "GiB",
]
