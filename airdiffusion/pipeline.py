"""``AirPipeline``: any diffusers pipeline, with its big models streamed.

    from airdiffusion import AirPipeline
    pipe = AirPipeline.from_pretrained("Qwen/Qwen-Image")
    image = pipe("a red fox in snow, 35mm photo", num_inference_steps=30).images[0]

Every heavy component (denoising transformer(s), text encoders) is built on the meta device and
streamed by airdiffusion; light components (VAE, tokenizers, scheduler) load normally onto the GPU.
The pipeline object itself is the regular diffusers pipeline, so every argument works as usual.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Union

import torch
import torch.nn as nn

from .hub import read_model_index, resolve_model_path
from .loader import build_component, is_diffusers_model, is_transformers_model, resolve_class, role_for
from .singlefile import SingleFileError, check_single_file, infer_base, looks_like_single_file
from .st_index import find_weight_files
from .streaming import StreamedComponent, StreamManager, StreamSettings
from .utils import GiB, fmt_bytes, logger, set_verbose

_DTYPES = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16, "fp32": torch.float32, "float32": torch.float32}


def auto_dtype(device) -> torch.dtype:
    """bfloat16 where the hardware has it (NVIDIA RTX 30xx+, AMD RDNA3+, Intel Arc, Apple, CPU);
    float16 on older NVIDIA GPUs (GTX 10xx/16xx, RTX 20xx) which have no native bfloat16."""
    device = torch.device(device)
    if device.type == "cuda":
        try:
            ok = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # older PyTorch
            ok = torch.cuda.get_device_capability(device)[0] >= 8
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            logger.warning(
                "this GPU has no native bfloat16 - computing in float16. If images come out black or "
                "noisy, load with dtype='fp32' (exact, slower)."
            )
            return torch.float16
    return torch.bfloat16


def _as_dtype(dtype, device="cpu") -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype in (None, "auto"):
        return auto_dtype(device)
    if isinstance(dtype, str) and dtype in _DTYPES:
        return _DTYPES[dtype]
    raise ValueError(f"unknown dtype {dtype!r} (use auto, bf16, fp16 or fp32)")


def _folder_bytes(folder: str, variant: Optional[str]) -> int:
    try:
        return sum(os.path.getsize(p) for p in find_weight_files(folder, variant))
    except Exception:  # noqa: BLE001
        return 0


def _is_cuda_oom(e: BaseException) -> bool:
    if isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


# ------------------------------------------------------------------------------- prompt cache
def _cache_key(obj, depth=0):
    if depth > 6:
        raise TypeError
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return (type(obj).__name__, obj)
    if isinstance(obj, (torch.device, torch.dtype)):
        return ("t", str(obj))
    if isinstance(obj, (list, tuple)):
        return ("seq", tuple(_cache_key(x, depth + 1) for x in obj))
    if isinstance(obj, dict):
        return ("map", tuple(sorted((str(k), _cache_key(v, depth + 1)) for k, v in obj.items())))
    try:
        from PIL import Image

        if isinstance(obj, Image.Image):
            h = hashlib.sha1(obj.tobytes()).hexdigest()
            return ("img", obj.size, obj.mode, h)
    except ImportError:
        pass
    raise TypeError  # tensors etc.: do not cache


def _clone(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, tuple):
        return tuple(_clone(v) for v in x)
    if isinstance(x, list):
        return [_clone(v) for v in x]
    if isinstance(x, dict):
        return {k: _clone(v) for k, v in x.items()}
    return x


class PromptCache:
    """Memoises ``pipe.encode_prompt`` so repeated prompts (new seeds) skip the text encoder."""

    def __init__(self, fn, max_items: int = 16):
        self.fn = fn
        self.max_items = max_items
        self.store: "OrderedDict[tuple, object]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __call__(self, *args, **kwargs):
        try:
            key = (_cache_key(args), _cache_key(kwargs))
        except TypeError:
            return self.fn(*args, **kwargs)
        if key in self.store:
            self.hits += 1
            self.store.move_to_end(key)
            return _clone(self.store[key])
        self.misses += 1
        out = self.fn(*args, **kwargs)
        self.store[key] = _clone(out)
        while len(self.store) > self.max_items:
            self.store.popitem(last=False)
        return out

    def clear(self) -> None:
        self.store.clear()


def _to_device(x, dev):
    if isinstance(x, torch.Tensor):
        return x.to(dev)
    if isinstance(x, tuple):
        return tuple(_to_device(v, dev) for v in x)
    if isinstance(x, list):
        return [_to_device(v, dev) for v in x]
    if isinstance(x, dict):
        moved = {k: _to_device(v, dev) for k, v in x.items()}
        if hasattr(x, "__dataclass_fields__"):
            try:
                return type(x)(**moved)  # diffusers BaseOutput
            except Exception:  # noqa: BLE001
                pass
        return moved
    return x


def guard_vae(vae, manager: StreamManager, tiling="auto") -> None:
    """Wrap ``vae.decode`` / ``vae.encode``: free the streaming buffers first, decode in one piece
    (exact) and only if VRAM really runs out fall back to - in this order - dropping cached
    transformer blocks from VRAM, tiled decoding (unless tiling=False), and finally the CPU."""
    for m in ("decode", "encode"):
        orig = getattr(vae, m, None)
        if orig is None or getattr(orig, "_airdiffusion_wrapped", False):
            continue

        def wrapper(*args, __orig=orig, **kwargs):
            manager.suspend_active()
            try:
                return __orig(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                if not _is_cuda_oom(e):
                    raise
            gc.collect()
            manager.drop_vram_caches()
            try:
                return __orig(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                if not _is_cuda_oom(e):
                    raise
            gc.collect()
            manager.backend.empty_cache()
            if tiling is not False and hasattr(vae, "enable_tiling") and not getattr(vae, "use_tiling", False):
                logger.warning("not enough VRAM to decode in one piece - decoding in tiles")
                vae.enable_tiling()
                try:
                    return __orig(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    if not _is_cuda_oom(e):
                        raise
                gc.collect()
                manager.backend.empty_cache()
            logger.warning("the GPU is out of memory even for tiles - decoding on the CPU (slow)")
            try:
                dev = next(vae.parameters()).device
            except StopIteration:
                dev = manager.backend.device
            vae.to("cpu")
            try:
                out = __orig(*_to_device(args, "cpu"), **_to_device(kwargs, "cpu"))
            finally:
                vae.to(dev)
            return _to_device(out, dev)

        wrapper._airdiffusion_wrapped = True  # type: ignore[attr-defined]
        wrapper.__doc__ = getattr(orig, "__doc__", None)
        object.__setattr__(vae, m, wrapper)


def _check_index(index: dict, allow_remote_code: bool) -> None:
    """A downloaded model_index.json must only name diffusers / transformers classes."""
    from .loader import ALLOWED_LIBRARIES

    cls = index.get("_class_name")
    if not isinstance(cls, str) or not cls.isidentifier():
        if not allow_remote_code:
            raise ValueError(f"model_index.json names a custom pipeline ({cls!r}); refusing to run downloaded code")
    for name, spec in index.items():
        if name.startswith("_") or not isinstance(spec, list) or len(spec) != 2 or spec[0] is None:
            continue
        lib, kls = spec
        if lib not in ALLOWED_LIBRARIES and not allow_remote_code:
            raise ValueError(f"component {name!r} comes from {lib!r}; only diffusers / transformers are allowed")
        if not isinstance(kls, str) or not kls.isidentifier():
            raise ValueError(f"component {name!r} has an invalid class name {kls!r}")


# ------------------------------------------------------------------------------- pipeline
def _absent_components(pipeline_class, index: dict) -> list:
    """Components the pipeline expects but the folder does not provide (missing or saved as None).

    diffusers >= 0.43 raises for these unless they are passed in explicitly as None."""
    try:
        expected, _ = pipeline_class._get_signature_keys(pipeline_class)
    except Exception:  # noqa: BLE001 - older/newer diffusers without this helper
        return []
    out = []
    for name in expected:
        spec = index.get(name)
        if spec is None or (isinstance(spec, (list, tuple)) and (len(spec) != 2 or spec[0] is None or spec[1] is None)):
            out.append(name)
    return out


def _denoiser_name(index: dict, model: str, exclude=()) -> str:
    """The pipeline component a single-file denoiser checkpoint replaces (transformer / unet / ...)."""
    cands = [
        n for n, spec in index.items()
        if not n.startswith("_") and isinstance(spec, list) and len(spec) == 2 and spec[0] == "diffusers"
        and role_for(n) == "primary" and n not in exclude
    ]
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise ValueError(f"{model} has no denoiser component for a single-file checkpoint to replace; pass component=...")
    raise ValueError(
        f"{model} has {len(cands)} denoisers ({', '.join(cands)}). Say which one the file is with component=... "
        f"(command line: --component {cands[0]}) and pass the others too, e.g. files={{'{cands[1]}': 'other.safetensors'}} "
        f"(command line: --file {cands[1]}=other.safetensors); any you leave out are downloaded from {model}."
    )


class AirPipeline:
    def __init__(self, pipe, manager: StreamManager, streamed: Dict[str, StreamedComponent], max_oom_retries: int = 2, model_id: str = "", source: str = ""):
        object.__setattr__(self, "pipe", pipe)
        object.__setattr__(self, "manager", manager)
        object.__setattr__(self, "streamed", streamed)
        object.__setattr__(self, "max_oom_retries", max_oom_retries)
        object.__setattr__(self, "prompt_cache", None)
        object.__setattr__(self, "model_id", model_id)  # the diffusers repo (presets are keyed by it)
        object.__setattr__(self, "source", source or model_id)  # what was loaded (e.g. a single file)

    # -------------------------------------------------------------- construction
    @classmethod
    def from_single_file(cls, path: str, *, base: Optional[str] = None, component: Optional[str] = None, **kwargs) -> "AirPipeline":
        """Load a single-file checkpoint (e.g. ComfyUI's ``qwen_image_bf16.safetensors``), streamed.

        base:      the diffusers repo the file belongs to (text encoder, VAE, tokenizer, settings).
                   Default: recognised from the file (Qwen-Image, FLUX, SD3, Z-Image, Wan, ...).
        component: which pipeline component the file is (default: the denoiser, e.g. "transformer").
        files:     more single files for other components, e.g. {"transformer_2": "low_noise.safetensors"}.
        Everything else is as for :meth:`from_pretrained`."""
        if not looks_like_single_file(path):
            raise FileNotFoundError(f"{path} is not a checkpoint file")
        return cls.from_pretrained(path, base=base, component=component, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        model: str,
        *,
        base: Optional[str] = None,
        component: Optional[str] = None,
        files: Optional[Dict[str, str]] = None,
        pipeline_class=None,
        dtype: Union[str, torch.dtype] = "auto",
        device: str = "auto",
        stream: Union[str, Iterable[str]] = "auto",
        min_stream_gb: float = 1.0,
        variant: Optional[str] = None,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        local_files_only: bool = False,
        vram_budget_gb: Optional[float] = None,
        vram_reserve_gb: Optional[float] = None,
        ram_budget_gb: Optional[float] = None,
        ram_reserve_gb: Optional[float] = None,
        prompt_cache: bool = True,
        vae_tiling: Union[bool, str] = "auto",
        allow_remote_code: bool = False,
        profiling: bool = False,
        verbose: bool = True,
        settings: Optional[StreamSettings] = None,
        **pipeline_kwargs,
    ) -> "AirPipeline":
        """Load a diffusers pipeline repo (Hub id or local folder) with streamed heavy models.

        model:         a Hub repo id, a local diffusers folder, or a single .safetensors checkpoint
                       file (ComfyUI / original format; see :meth:`from_single_file`).
        base / component / files: single-file options (see :meth:`from_single_file`).
        stream:        "auto" (every model >= ``min_stream_gb`` except the VAE), "all", "none",
                       or an explicit list of component names, e.g. ["transformer"].
        dtype:         "auto" (bf16, or fp16 on GPUs without bf16), "bf16", "fp16" or "fp32".
        device:        "auto" (CUDA > Intel XPU > Apple MPS > CPU) or e.g. "cuda:1".
        vram_budget_gb / ram_budget_gb: caps for cached weights (default: auto from free memory).
        vram_reserve_gb: VRAM kept free for activations (default: auto, then measured on step 1).
        vae_tiling:    "auto" decodes in one piece and tiles only if VRAM runs out; True always tiles.
        pipeline_class: use another pipeline class with the same weights (e.g. an img2img variant).
        Extra keyword arguments go to ``DiffusionPipeline.from_pretrained`` (e.g. scheduler=...).
        """
        set_verbose(verbose)
        if settings is None:
            settings = StreamSettings(
                device=device,
                vram_budget_gb=vram_budget_gb,
                vram_reserve_gb=vram_reserve_gb,
                ram_budget_gb=ram_budget_gb,
                ram_reserve_gb=ram_reserve_gb,
                profiling=profiling,
                verbose=verbose,
            )
        files = {str(k): os.path.abspath(str(v)) for k, v in (files or {}).items()}
        source = model
        single = None
        if isinstance(model, str) and looks_like_single_file(model):
            single = os.path.abspath(model)
            recs = check_single_file(single)
            if base is None:
                base = infer_base(single, recs)
                if base is None:
                    raise SingleFileError(
                        f"could not tell which model {os.path.basename(single)} is. Pass the diffusers repository it "
                        "belongs to, e.g. base='Qwen/Qwen-Image' (command line: --base Qwen/Qwen-Image)."
                    )
                logger.info(f"{os.path.basename(single)}: recognised as {base} (the text encoder, VAE and settings come from there; override with base=...)")
            source = f"{os.path.basename(single)} ({base})"
            model = base
        elif isinstance(model, str) and os.path.isfile(model):
            raise SingleFileError(f"{model} is a file but not a checkpoint airdiffusion can open (expected .safetensors)")
        elif base is not None:
            raise ValueError("base= is only used with a single-file checkpoint")
        for extra in files.values():
            check_single_file(extra)  # clear errors (pickle, quantized, broken) before any download

        index = read_model_index(model, revision=revision, token=token, cache_dir=cache_dir, local_files_only=local_files_only)
        _check_index(index, allow_remote_code)
        if single is not None:
            target = component or _denoiser_name(index, model, exclude=files)
            files[target] = single
        for n in files:
            spec = index.get(n)
            if n.startswith("_") or not isinstance(spec, list) or len(spec) != 2 or spec[0] is None:
                comps = [k for k, v in index.items() if not k.startswith("_") and isinstance(v, list) and v and v[0]]
                raise ValueError(f"{n} is not a component of {model} (it has: {', '.join(comps)})")
        path = resolve_model_path(
            model, revision=revision, token=token, cache_dir=cache_dir, local_files_only=local_files_only, variant=variant,
            skip_weights=list(files),
        )
        index_file = os.path.join(path, "model_index.json")
        if not os.path.exists(index_file):
            raise FileNotFoundError(
                f"{path} has no model_index.json - it is not a diffusers pipeline folder. "
                "Use the diffusers-format repository (e.g. black-forest-labs/FLUX.1-dev, Qwen/Qwen-Image), "
                "or airdiffusion.load_streamed() for a single model."
            )
        with open(index_file, encoding="utf-8") as f:
            index = json.load(f)
        _check_index(index, allow_remote_code)
        if not allow_remote_code:
            for k in ("trust_remote_code", "custom_pipeline"):
                if pipeline_kwargs.get(k):
                    raise ValueError(f"{k} would run code downloaded with the model; pass allow_remote_code=True if you trust it")

        import diffusers

        if pipeline_class is None:
            pipeline_class = getattr(diffusers, index["_class_name"], None)
            if pipeline_class is None:
                raise ImportError(
                    f"your diffusers ({diffusers.__version__}) has no {index['_class_name']}; upgrade with "
                    "pip install -U diffusers (or git+https://github.com/huggingface/diffusers)"
                )
        elif isinstance(pipeline_class, str):
            pipeline_class = getattr(diffusers, pipeline_class)

        manager = StreamManager(settings)
        dev = manager.backend.device
        dt = _as_dtype(dtype, dev)
        explicit = None if isinstance(stream, str) else set(stream)
        streamed: Dict[str, StreamedComponent] = {}
        for name, spec in index.items():
            if name.startswith("_") or not isinstance(spec, list) or len(spec) != 2 or spec[0] is None:
                continue
            library, class_name = spec
            folder = os.path.join(path, name)
            sf = files.get(name)
            if not os.path.isdir(folder):
                if sf is not None:
                    raise FileNotFoundError(f"{model} has no {name}/ folder with the config for {os.path.basename(sf)}")
                continue
            if sf is not None:
                wanted = True  # a single file can only be used streamed (diffusers would load it whole)
            elif explicit is not None:
                wanted = name in explicit
            elif stream == "none":
                wanted = False
            else:
                size = _folder_bytes(folder, variant)
                wanted = size > 0 and (stream == "all" or (size >= min_stream_gb * GiB and "vae" not in name.lower()))
            if not wanted:
                continue
            kls = resolve_class(library, class_name)
            if not (is_diffusers_model(kls) or is_transformers_model(kls)):
                if sf is not None:
                    raise TypeError(f"{name} ({class_name}) cannot be loaded from a single file")
                continue
            size = os.path.getsize(sf) if sf else _folder_bytes(folder, variant)
            logger.info(f"indexing {name} ({class_name}, {fmt_bytes(size)}{', from ' + os.path.basename(sf) if sf else ''})")
            comp = build_component(folder, library, class_name, manager, name=name, role=role_for(name), dtype=dt, variant=variant, single_file=sf)
            streamed[name] = comp

        kwargs = dict(pipeline_kwargs)
        kwargs.update({n: c.model for n, c in streamed.items()})
        if variant is not None:
            kwargs.setdefault("variant", variant)
        kwargs.setdefault("use_safetensors", True)  # never unpickle .bin files (they can run code)
        for name in _absent_components(pipeline_class, index):
            kwargs.setdefault(name, None)  # newer diffusers refuses a folder that leaves components out
        pipe = pipeline_class.from_pretrained(path, torch_dtype=dt, **kwargs)
        streamed_ids = {id(c.model) for c in streamed.values()}
        for name, comp in pipe.components.items():
            if isinstance(comp, nn.Module) and id(comp) not in streamed_ids:
                comp.to(dev)
        vae = getattr(pipe, "vae", None)
        if vae_tiling is True and vae is not None and hasattr(vae, "enable_tiling"):
            try:
                vae.enable_tiling()
            except Exception:  # noqa: BLE001
                pass
        if vae is not None:
            guard_vae(vae, manager, tiling=vae_tiling)
        air = cls(pipe, manager, streamed, model_id=model, source=source)
        if prompt_cache and hasattr(pipe, "encode_prompt"):
            air._install_prompt_cache()
        if verbose:
            logger.info(f"ready: {type(pipe).__name__} on {dev} with {len(streamed)} streamed model(s): {', '.join(streamed) or '-'}")
        return air

    def _install_prompt_cache(self) -> None:
        cache = PromptCache(self.pipe.encode_prompt)
        self.pipe.encode_prompt = cache  # instance attribute shadows the method
        object.__setattr__(self, "prompt_cache", cache)

    # -------------------------------------------------------------- running
    def __call__(self, *args, **kwargs):
        gens = kwargs.get("generator")
        glist = gens if isinstance(gens, (list, tuple)) else ([gens] if gens is not None else [])
        states = [g.get_state() for g in glist if isinstance(g, torch.Generator)]
        for attempt in range(self.max_oom_retries + 1):
            failed = False
            try:
                return self.pipe(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                if not _is_cuda_oom(e) or attempt >= self.max_oom_retries:
                    raise
                failed = True
            if failed:  # outside the except block so the traceback (and its tensors) is gone
                gc.collect()
                self.manager.after_oom()
                for g, s in zip([g for g in glist if isinstance(g, torch.Generator)], states):
                    g.set_state(s)
                logger.warning(f"CUDA ran out of memory - retrying ({attempt + 1}/{self.max_oom_retries})")
        raise RuntimeError("unreachable")

    def call_signature(self) -> List[str]:
        return list(inspect.signature(self.pipe.__call__).parameters)

    # -------------------------------------------------------------- control
    def preload(self) -> None:
        """Fill VRAM/RAM caches of the denoiser(s) now, so the first step runs at full speed."""
        for c in self.streamed.values():
            if c.role == "primary":
                c.preload()

    def release(self) -> None:
        """Free all VRAM and pinned RAM held by streamed models (they reload on next use)."""
        self.manager.release_all()

    def close(self) -> None:
        self.manager.close()

    def plan(self) -> str:
        return "\n".join(c.describe() for c in self.streamed.values())

    def stats(self) -> dict:
        out = {n: c.stats() for n, c in self.streamed.items()}
        be = self.manager.backend
        out["_memory"] = {"pinned_ram": be.pinned_bytes, "pageable_ram": be.pageable_bytes, "pin_failures": be.pin_failures}
        if self.prompt_cache is not None:
            out["_prompt_cache"] = {"hits": self.prompt_cache.hits, "misses": self.prompt_cache.misses}
        return out

    def print_stats(self) -> None:
        for n, c in self.streamed.items():
            s = c.stats()
            line = (
                f"{n}: passes={s['passes']} tiers={s['tiers']} disk={fmt_bytes(s['disk_bytes'])} "
                f"h2d={fmt_bytes(s['h2d_bytes'])} read-stall={s['read_stall_s']:.1f}s copy-stall={s['copy_stall_s']:.1f}s "
                f"sync-loads={s['sync_loads']} prefetch-hits={s['prefetch_hits']}"
            )
            if "avg_pass_s" in s:
                line += f" avg-pass={s['avg_pass_s']:.2f}s"
            if s.get("guidance_batched_steps"):
                line += f" guidance-batched-steps={s['guidance_batched_steps']}"
            if s.get("token_rows_read"):
                line += f" token-rows-read={s['token_rows_read']}"
            if s.get("split_blocks"):
                line += f" split-blocks={s['split_blocks']}"
            print(line)
        be = self.manager.backend
        print(f"pinned RAM in use: {fmt_bytes(be.pinned_bytes)}, unpinned: {fmt_bytes(be.pageable_bytes)}")

    def reset_stats(self) -> None:
        for c in self.streamed.values():
            c.sched.stats.reset()
            c.pass_times.clear()

    # offloading helpers of diffusers would fight with streaming
    def enable_model_cpu_offload(self, *a, **k):
        logger.info("enable_model_cpu_offload() ignored: airdiffusion already manages memory")

    def enable_sequential_cpu_offload(self, *a, **k):
        logger.info("enable_sequential_cpu_offload() ignored: airdiffusion already manages memory")

    def enable_group_offload(self, *a, **k):
        logger.info("enable_group_offload() ignored: airdiffusion already manages memory")

    def to(self, *a, **k):
        return self

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "pipe"), name)

    def __setattr__(self, name, value):
        if name in ("pipe", "manager", "streamed", "max_oom_retries", "prompt_cache"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.pipe, name, value)

    def __repr__(self) -> str:
        return f"AirPipeline({type(self.pipe).__name__}, streamed={list(self.streamed)})"
