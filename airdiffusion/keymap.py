"""Match model parameter names to checkpoint tensor names.

Diffusers checkpoints use exactly the module names. Transformers checkpoints often do not
(e.g. Qwen2.5-VL stores ``model.layers.*`` while the module is ``model.language_model.layers.*``).
We try, in order:

1. exact name
2. transformers' own conversion rules (v5 ``conversion_mapping``), when available
3. transformers v4 ``_checkpoint_conversion_mapping`` regexes
4. a conservative normalised match that ignores ``model.`` / ``language_model.`` path segments
   and is only used when it is unambiguous
5. tied weights: a parameter that shares storage with an already mapped one reuses its source
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_IGNORED_SEGMENTS = ("model", "language_model", "base_model", "text_model")


def normalize_key(key: str) -> str:
    parts = [p for p in key.split(".") if p not in _IGNORED_SEGMENTS]
    return ".".join(parts)


def map_keys(
    model_keys: Sequence[str],
    ckpt_keys: Iterable[str],
    renamer: Optional[Callable[[str], Optional[str]]] = None,
    regex_mapping: Optional[Dict[str, str]] = None,
    tied_groups: Optional[Sequence[Sequence[str]]] = None,
) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Return (mapping model_key -> ckpt_key, missing model keys, unused checkpoint keys)."""
    model_set = set(model_keys)
    ckpt_list = list(ckpt_keys)
    ckpt_set = set(ckpt_list)
    mapping: Dict[str, str] = {}

    for k in model_keys:
        if k in ckpt_set:
            mapping[k] = k

    def _claim(model_key: str, ckpt_key: str) -> None:
        if model_key in model_set and model_key not in mapping:
            mapping[model_key] = ckpt_key

    if len(mapping) < len(model_set) and renamer is not None:
        for ck in ckpt_list:
            try:
                new = renamer(ck)
            except Exception:  # noqa: BLE001 - renaming is best effort
                new = None
            if new and new != ck:
                _claim(new, ck)

    if len(mapping) < len(model_set) and regex_mapping:
        compiled = [(re.compile(p), r) for p, r in regex_mapping.items()]
        for ck in ckpt_list:
            for pat, rep in compiled:
                new, n = pat.subn(rep, ck)
                if n:
                    _claim(new, ck)
                    break

    if len(mapping) < len(model_set):
        used = set(mapping.values())
        norm_ckpt: Dict[str, List[str]] = {}
        for ck in ckpt_list:
            if ck in used:
                continue
            norm_ckpt.setdefault(normalize_key(ck), []).append(ck)
        norm_model: Dict[str, List[str]] = {}
        for mk in model_keys:
            if mk in mapping:
                continue
            norm_model.setdefault(normalize_key(mk), []).append(mk)
        for nk, mks in norm_model.items():
            cks = norm_ckpt.get(nk)
            if cks and len(cks) == 1 and len(mks) == 1:
                mapping[mks[0]] = cks[0]

    if tied_groups:
        for group in tied_groups:
            src = next((mapping[k] for k in group if k in mapping), None)
            if src is None:
                continue
            for k in group:
                if k not in mapping and k in model_set:
                    mapping[k] = src

    missing = [k for k in model_keys if k not in mapping]
    used = set(mapping.values())
    unused = [k for k in ckpt_list if k not in used]
    return mapping, missing, unused


def transformers_renamer(model) -> Optional[Callable[[str], Optional[str]]]:
    """Build a checkpoint-key renamer from transformers' own (v5) conversion rules, if present."""
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping  # type: ignore
        from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key  # type: ignore
    except Exception:  # noqa: BLE001 - older transformers
        return None
    try:
        transforms = get_model_conversion_mapping(model)
    except Exception:  # noqa: BLE001
        return None
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]
    try:
        meta_sd = {k: True for k in model.state_dict().keys()}
    except Exception:  # noqa: BLE001
        meta_sd = None
    prefix = getattr(model, "base_model_prefix", None)

    def rename(key: str) -> Optional[str]:
        new, conv = rename_source_key(key, renamings, converters, prefix, meta_sd)
        if conv is not None:
            # this key needs a tensor transform (merge/split) - byte-range streaming cannot do it
            return None
        return new

    return rename
