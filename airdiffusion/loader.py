"""Build streamed components from a diffusers- or transformers-format model folder.

Nothing is loaded into RAM here: the model class is instantiated on the ``meta`` device, the
safetensors headers are indexed, and the result is wrapped in a :class:`StreamedComponent`.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import re
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .keymap import transformers_renamer
from .st_index import FLOAT_DTYPES, index_folder
from .streaming import ROLE_PRIMARY, ROLE_SECONDARY, StreamedComponent, StreamManager
from .torch_backend import torch_dtype
from .utils import logger

_BIG_INIT = 16_000_000  # create layers with >=16M params directly on meta (no temporary RAM use)


@contextlib.contextmanager
def empty_weights():
    """Parameters on ``meta``, buffers real (like ``accelerate.init_empty_weights(include_buffers=False)``).

    Buffers must stay real because many are computed in ``__init__`` and are not in the
    checkpoint (rotary ``inv_freq`` tables, position ids ...).
    """
    old_register = nn.Module.register_parameter
    old_lin, old_emb = nn.Linear.__init__, nn.Embedding.__init__

    def register_empty_parameter(module, name, param):
        old_register(module, name, param)
        if param is not None:
            p = module._parameters[name]
            if p.device.type == "meta":
                return
            cls = type(p)
            if cls is nn.Parameter:
                module._parameters[name] = nn.Parameter(p.to("meta"), requires_grad=p.requires_grad)
            else:
                try:
                    kw = dict(p.__dict__)
                    kw["requires_grad"] = p.requires_grad
                    module._parameters[name] = cls(p.to("meta"), **kw)
                except Exception:  # noqa: BLE001
                    module._parameters[name] = nn.Parameter(p.to("meta"), requires_grad=p.requires_grad)

    def lin_init(self, in_features, out_features, *args, **kwargs):
        if kwargs.get("device") is None and len(args) < 2 and in_features * out_features >= _BIG_INIT:
            kwargs["device"] = "meta"
        old_lin(self, in_features, out_features, *args, **kwargs)

    def emb_init(self, num_embeddings, embedding_dim, *args, **kwargs):
        # positional order after the sizes: padding_idx, max_norm, norm_type, scale_grad_by_freq,
        # sparse, _weight, _freeze, device, dtype
        given_weight = kwargs.get("_weight") is not None or (len(args) > 5 and args[5] is not None)
        if (
            kwargs.get("device") is None
            and len(args) < 8
            and not given_weight
            and num_embeddings * embedding_dim >= _BIG_INIT
        ):
            kwargs["device"] = "meta"
        old_emb(self, num_embeddings, embedding_dim, *args, **kwargs)

    nn.Module.register_parameter = register_empty_parameter
    nn.Linear.__init__ = lin_init
    nn.Embedding.__init__ = emb_init
    try:
        yield
    finally:
        nn.Module.register_parameter = old_register
        nn.Linear.__init__ = old_lin
        nn.Embedding.__init__ = old_emb


@contextlib.contextmanager
def default_dtype(dtype: Optional[torch.dtype]):
    old = torch.get_default_dtype()
    if dtype is not None and dtype.is_floating_point:
        torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


ALLOWED_LIBRARIES = ("diffusers", "transformers")


def resolve_class(library: str, class_name: str):
    """Look up a model class named in a repo's config. Only diffusers / transformers classes are
    resolved: a downloaded config must never make us import arbitrary modules."""
    if library in (None, "None"):
        return None
    if library not in ALLOWED_LIBRARIES or not isinstance(class_name, str) or not class_name.isidentifier():
        raise ImportError(f"refusing to load {library}.{class_name}: only diffusers / transformers classes are allowed")
    mod = None
    for name in (library, f"diffusers.pipelines.{library}"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        cls = getattr(mod, class_name, None)
        if cls is not None:
            return cls
    if library == "diffusers":
        for sub in ("diffusers.models", "diffusers.pipelines"):
            try:
                m = importlib.import_module(sub)
                cls = getattr(m, class_name, None)
                if cls is not None:
                    return cls
            except ImportError:
                pass
    raise ImportError(
        f"cannot find class {class_name} in {library}. Your {library} version may be too old for this model "
        f"- try: pip install -U {library}"
    )


def is_diffusers_model(cls) -> bool:
    try:
        from diffusers import ModelMixin
    except Exception:  # noqa: BLE001
        return False
    return isinstance(cls, type) and issubclass(cls, ModelMixin)


def is_transformers_model(cls) -> bool:
    try:
        from transformers import PreTrainedModel
    except Exception:  # noqa: BLE001
        return False
    return isinstance(cls, type) and issubclass(cls, PreTrainedModel)


def _instantiate_transformers(cls, config, dtype):
    errors = []
    for kw in (
        {"dtype": dtype, "attn_implementation": "sdpa"},
        {"torch_dtype": dtype, "attn_implementation": "sdpa"},
        {"dtype": dtype},
        {"torch_dtype": dtype},
        {},
    ):
        try:
            with default_dtype(dtype):
                return cls._from_config(config, **kw)
        except (TypeError, ValueError, ImportError, AttributeError) as e:
            errors.append(f"{kw}: {type(e).__name__}: {e}")
    raise RuntimeError(f"could not build {cls.__name__} from its config:\n  " + "\n  ".join(errors))


def _legacy_fp32_plan(model, dtype):
    plan = {}
    keep = getattr(model, "_keep_in_fp32_modules", None) or []
    if dtype == torch.float16:
        for m in keep:
            plan[m] = torch.float32
    for m in getattr(model, "_keep_in_fp32_modules_strict", None) or []:
        if dtype in (torch.float16, torch.bfloat16):
            plan[m] = torch.float32
    return plan


def build_component(
    folder: str,
    library: str,
    class_name: str,
    manager: StreamManager,
    *,
    name: str,
    role: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
    variant: Optional[str] = None,
    no_split: Optional[Sequence[str]] = None,
    single_file: Optional[str] = None,
) -> StreamedComponent:
    """Create a streamed model from ``folder`` (one component of a diffusers repo, or a model repo).

    single_file: take the weights from this .safetensors file (ComfyUI / original format) instead
    of the folder; the folder then only needs the model's config.json."""
    if role is None:
        role = role_for(name)
    cls = resolve_class(library, class_name)

    def weights(model, exact: bool):
        if single_file is None:
            return index_folder(folder, variant)
        from .singlefile import converter_for, map_single_file

        m = map_single_file(single_file, model, config=config, converter=converter_for(cls) if exact else None, exact_names=exact)
        logger.info(m.describe(single_file))
        return m.records

    if is_diffusers_model(cls):
        config = cls.load_config(folder)
        with empty_weights():
            model = cls.from_config(config)
        records = weights(model, True)
        keep = list(getattr(cls, "_keep_in_fp32_modules", None) or [])

        def target(key, ckpt_dt, ph):
            if ckpt_dt not in FLOAT_DTYPES:
                return torch_dtype(ckpt_dt)
            if keep and any(m in key.split(".") for m in keep):
                return torch.float32
            return dtype

        return StreamedComponent(
            name,
            model,
            records,
            manager,
            role=role,
            compute_dtype=dtype,
            target_dtype=target,
            no_split=no_split,
            float_buffer_dtype=None if keep else dtype,
        )

    if is_transformers_model(cls):
        from transformers import AutoConfig

        config_cls = getattr(cls, "config_class", None) or AutoConfig
        try:
            config = config_cls.from_pretrained(folder)
        except Exception:  # noqa: BLE001
            config = AutoConfig.from_pretrained(folder)
        with empty_weights():
            model = _instantiate_transformers(cls, config, dtype)
        try:
            model.tie_weights()
        except Exception:  # noqa: BLE001
            pass
        records = weights(model, False)
        try:
            plan = model._get_dtype_plan(dtype)
        except Exception:  # noqa: BLE001
            plan = _legacy_fp32_plan(model, dtype)
        plan_rx = [(re.compile(str(k).replace("*", ".*")), v) for k, v in (plan or {}).items()]

        def target(key, ckpt_dt, ph):
            if ckpt_dt not in FLOAT_DTYPES:
                return torch_dtype(ckpt_dt)
            for rx, dt in plan_rx:
                if rx.search(key):
                    return dt
            return ph.dtype if ph.is_floating_point() else dtype

        regex_mapping = getattr(model, "_checkpoint_conversion_mapping", None) or None
        return StreamedComponent(
            name,
            model,
            records,
            manager,
            role=role,
            compute_dtype=dtype,
            target_dtype=target,
            renamer=transformers_renamer(model),
            regex_mapping=regex_mapping if isinstance(regex_mapping, dict) else None,
            no_split=no_split,
        )

    raise TypeError(f"{class_name} is neither a diffusers ModelMixin nor a transformers PreTrainedModel")


def role_for(component_name: str) -> str:
    n = component_name.lower()
    if n.startswith(("transformer", "unet", "prior", "controlnet", "decoder", "denoiser")):
        return ROLE_PRIMARY
    return ROLE_SECONDARY


def load_streamed(
    path: str,
    subfolder: Optional[str] = None,
    *,
    base: Optional[str] = None,
    library: Optional[str] = None,
    class_name: Optional[str] = None,
    manager: Optional[StreamManager] = None,
    dtype="auto",
    role: Optional[str] = None,
    **settings,
):
    """Stream a single model, e.g. ``load_streamed("Qwen/Qwen-Image", "transformer")``.

    Returns the (meta-device, hook-driven) ``nn.Module``; pass it to any diffusers pipeline as a
    component. ``module._airdiffusion_component`` gives access to stats / preload / release.
    The class is read from the folder's ``config.json`` (``_class_name`` for diffusers,
    ``architectures`` for transformers) unless given.

    ``path`` may also be a single-file checkpoint, e.g.
    ``load_streamed("qwen_image_bf16.safetensors")``: the config comes from ``base`` (recognised
    from the file if not given), the weights stream straight from the file.
    """
    import json

    from .hub import read_model_index, resolve_model_path
    from .singlefile import SingleFileError, check_single_file, infer_base, looks_like_single_file
    from .streaming import StreamSettings

    single = None
    if looks_like_single_file(path):
        single = os.path.abspath(path)
        recs = check_single_file(single)
        base = base or infer_base(single, recs)
        if base is None:
            raise SingleFileError(f"could not tell which model {os.path.basename(single)} is; pass base='owner/repo'")
        if subfolder is None:
            from .pipeline import _denoiser_name

            subfolder = _denoiser_name(read_model_index(base), base)
        path = base
    root = resolve_model_path(path, subfolder=subfolder, skip_weights=[subfolder] if single and subfolder else ())
    folder = os.path.join(root, subfolder) if subfolder else root
    if class_name is None:
        with open(os.path.join(folder, "config.json")) as f:
            cfg = json.load(f)
        if "_class_name" in cfg:
            library, class_name = library or "diffusers", cfg["_class_name"]
        elif cfg.get("architectures"):
            library, class_name = library or "transformers", cfg["architectures"][0]
        else:
            raise ValueError(f"cannot tell which class to use for {folder}; pass class_name=")
    if manager is None:
        manager = StreamManager(StreamSettings(**settings))
    elif settings:
        logger.warning("settings are ignored when an existing manager is passed")
    from .pipeline import _as_dtype

    dt = _as_dtype(dtype, manager.backend.device)
    comp = build_component(folder, library, class_name, manager, name=subfolder or os.path.basename(folder), role=role, dtype=dt, single_file=single)
    return comp.model
