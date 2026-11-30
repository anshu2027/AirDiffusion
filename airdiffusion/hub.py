"""Hugging Face Hub helpers (download only what streaming needs; read headers remotely)."""

from __future__ import annotations

import fnmatch
import json
import os
import struct
from typing import Dict, List, Optional, Sequence

from .st_index import DTYPE_SIZES, TensorRecord, find_weight_files
from .utils import logger

# Weight formats we never use (we read safetensors only)
IGNORE_PATTERNS = [
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.onnx_data",
    "*.msgpack",
    "*.h5",
    "*.gguf",
    "*.ot",
    "*.mlmodel",
    "*.tflite",
    "*.mlpackage/*",
]


def _variant_files_to_ignore(files: List[str], variant: Optional[str]) -> List[str]:
    """If both x.safetensors and x.<variant>.safetensors exist, keep only the requested one."""
    ignore = []
    st = [f for f in files if f.endswith(".safetensors") or f.endswith(".json")]
    tags = ("fp16", "bf16", "fp32", "fp8", "non_ema", "ema")
    for f in st:
        for t in tags:
            if f".{t}." in os.path.basename(f) or os.path.basename(f).endswith(f".{t}.json"):
                if variant != t:
                    ignore.append(f)
    if variant:
        # drop the default files that have a variant twin
        for f in st:
            base = f.replace(f".{variant}.", ".")
            if base != f and base in st:
                ignore.append(base)
    return ignore


_NO_WEIGHTS = ("Scheduler", "Tokenizer", "Processor", "FeatureExtractor")


def _selected(name: str, allow, ignore) -> bool:
    from fnmatch import fnmatch

    return any(fnmatch(name, a) for a in allow) and not any(fnmatch(name, i) for i in ignore)


def _check_disk_space(model: str, sizes: Dict[str, int], allow, ignore, revision, cache_dir) -> None:
    """Refuse to start a download that cannot fit (a full disk breaks far more than this app)."""
    import shutil

    from .utils import GiB, fmt_bytes, hf_cache_dir

    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover
        try_to_load_from_cache = None
    need = 0
    for name, n in sizes.items():
        if not _selected(name, allow, ignore):
            continue
        if try_to_load_from_cache is not None:
            try:
                hit = try_to_load_from_cache(model, name, cache_dir=cache_dir, revision=revision)
                if isinstance(hit, str) and os.path.exists(hit):
                    continue
            except Exception:  # noqa: BLE001
                pass
        need += n
    where = cache_dir or hf_cache_dir()
    try:
        os.makedirs(where, exist_ok=True)
        free = shutil.disk_usage(where).free
    except OSError:
        return
    if need + 2 * GiB > free:
        raise RuntimeError(
            f"{model} needs {fmt_bytes(need)} more disk space but only {fmt_bytes(free)} is free at {where}. "
            "Free some space, or set the environment variable HF_HOME to a folder on a bigger drive."
        )
    if need > 0:
        logger.info(f"downloading {fmt_bytes(need)} for {model} ({fmt_bytes(free - need)} will remain free)")


def _looks_complete(path: str, subfolder: Optional[str] = None, variant: Optional[str] = None, skip_weights: Sequence[str] = ()) -> bool:
    """True if a cached snapshot has every weight file it needs (interrupted downloads are not).

    skip_weights: components whose weights come from elsewhere (a single-file checkpoint): only
    their config is needed."""
    try:
        if subfolder:
            if subfolder in skip_weights:
                return os.path.exists(os.path.join(path, subfolder, "config.json"))
            return bool(find_weight_files(os.path.join(path, subfolder), variant))
        mi = os.path.join(path, "model_index.json")
        if not os.path.exists(mi):
            return bool(find_weight_files(path, variant))
        with open(mi, encoding="utf-8") as f:
            idx = json.load(f)
        for name, spec in idx.items():
            if name.startswith("_") or not isinstance(spec, list) or len(spec) != 2 or spec[0] is None:
                continue
            d = os.path.join(path, name)
            if not os.path.isdir(d):
                return False
            if name in skip_weights:
                if not os.path.exists(os.path.join(d, "config.json")):
                    return False
                continue
            if any(t in str(spec[1]) for t in _NO_WEIGHTS):
                continue
            if os.path.exists(os.path.join(d, "config.json")) and not find_weight_files(d, variant):
                return False
        return True
    except Exception:  # noqa: BLE001 - missing shards etc.
        return False


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")


def models_dirs() -> List[str]:
    """Folders searched for already-downloaded models, in order: AIRDIFFUSION_MODELS (separated by ';'
    on Windows, ':' elsewhere, as for PATH), the "models" folder next to the airdiffusion program
    (e.g. C:\\airdiffusion\\models), next to its .venv, and in the current folder."""
    import sys

    out = [d for d in (os.environ.get("AIRDIFFUSION_MODELS") or "").split(os.pathsep) if d.strip()]
    out.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
    if os.path.basename(os.path.normpath(sys.prefix)).lower() in (".venv", "venv"):
        out.append(os.path.join(os.path.dirname(os.path.normpath(sys.prefix)), "models"))
    out.append(os.path.join(os.getcwd(), "models"))
    seen, uniq = set(), []
    for d in out:
        key = os.path.normcase(os.path.abspath(d.strip()))
        if key not in seen:
            seen.add(key)
            uniq.append(os.path.abspath(d.strip()))
    return uniq


def local_copy(model: str) -> Optional[str]:
    """A local folder holding repo ``model`` (owner/name -> <models>/name), if one exists."""
    if not isinstance(model, str) or os.path.isdir(model) or model.count("/") != 1:
        return None
    name = model.split("/")[1]
    if not name or name in (".", ".."):
        return None
    for d in models_dirs():
        cand = os.path.join(d, name)
        if os.path.isfile(os.path.join(cand, "model_index.json")):
            return os.path.abspath(cand)
    return None


def in_hf_cache(repo: str) -> bool:
    """True when the Hugging Face download cache holds (part of) repo ``repo``."""
    if not isinstance(repo, str) or repo.count("/") != 1:
        return False
    from .utils import hf_cache_dir

    snaps = os.path.join(hf_cache_dir(), "models--" + repo.replace("/", "--"), "snapshots")
    try:
        return any(os.path.isfile(os.path.join(snaps, s, "model_index.json")) for s in os.listdir(snaps))
    except OSError:
        return False


# sub-folders (ComfyUI layout) whose .safetensors files are whole models or denoisers
_CHECKPOINT_SUBDIRS = ("checkpoints", "diffusion_models", "unet")


def list_local_models(limit: int = 300) -> List[dict]:
    """Models already on this PC in the models folder(s): diffusers folders (with model_index.json)
    and single .safetensors checkpoints (directly in the folder, or in checkpoints / diffusion_models /
    unet sub-folders as ComfyUI keeps them). Only directory listings and file sizes are read."""
    out: List[dict] = []
    seen = set()

    def size_of(folder: str) -> int:
        total = 0
        for root, dirs, files in os.walk(folder):
            if root[len(folder):].count(os.sep) >= 2:
                dirs[:] = []
            for f in files:
                if f.endswith(".safetensors"):
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
        return total

    def add(path: str, kind: str, nbytes: int) -> None:
        key = os.path.normcase(os.path.abspath(path))
        if key in seen or len(out) >= limit:
            return
        seen.add(key)
        out.append({"name": os.path.basename(path), "path": os.path.abspath(path), "kind": kind, "bytes": nbytes})

    def scan(folder: str, depth: int) -> None:
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name.lower())
        except OSError:
            return
        for e in entries:
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir():
                    if os.path.isfile(os.path.join(e.path, "model_index.json")):
                        add(e.path, "folder", size_of(e.path))
                    elif depth == 0 and e.name.lower() in _CHECKPOINT_SUBDIRS:
                        scan(e.path, 1)
                elif e.is_file() and e.name.lower().endswith(".safetensors"):
                    add(e.path, "file", e.stat().st_size)
            except OSError:
                continue

    for d in models_dirs():
        scan(d, 0)
    return out


def resolve_model_path(
    model: str,
    *,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    variant: Optional[str] = None,
    skip_weights: Sequence[str] = (),
) -> str:
    """Return a local folder for ``model`` (a path or a Hub repo id), downloading if needed.

    Only the component sub-folders are fetched: diffusers repos often also ship a single-file
    checkpoint at the root (e.g. ``flux1-dev.safetensors``), which would double the download.
    skip_weights: components whose weights the user already has as a single file - only their
    config files are downloaded.
    """
    if os.path.isdir(model):
        return os.path.abspath(model)
    local = local_copy(model)
    if local is not None and (not subfolder or os.path.isdir(os.path.join(local, subfolder))):
        logger.info(f"using the copy of {model} in {local} (nothing to download)")
        return local
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as e:
        raise ImportError("huggingface_hub is required to download models: pip install huggingface_hub") from e

    allow = ["model_index.json", "*/*"] if subfolder is None else [f"{subfolder}/*", "model_index.json"]
    ignore = list(IGNORE_PATTERNS)
    for c in skip_weights:
        ignore += [f"{c}/*.safetensors", f"{c}/*.safetensors.index.json"]
    # 1) already downloaded: use it without touching the network at all
    try:
        cached = snapshot_download(
            model, revision=revision, token=token, cache_dir=cache_dir, local_files_only=True,
            allow_patterns=allow, ignore_patterns=ignore,
        )
        if _looks_complete(cached, subfolder, variant, skip_weights):
            return cached
    except Exception:  # noqa: BLE001 - not in the cache
        pass
    if local_files_only or _offline():
        raise FileNotFoundError(
            f"{model} is not fully downloaded and offline mode is on. Download it once with: "
            f"python -m airdiffusion download {model}"
        )
    # 2) download (only safetensors + configs; resumes interrupted downloads)
    sizes: Dict[str, int] = {}
    try:
        info = HfApi().model_info(model, revision=revision, token=token, files_metadata=True)
        sizes = {sb.rfilename: int(sb.size or 0) for sb in (info.siblings or [])}
        files = list(sizes)
        if "model_index.json" not in files and subfolder is None:
            allow = ["*"]  # a plain model repo (weights at the root)
        ignore += _variant_files_to_ignore(files, variant)
    except Exception as e:  # noqa: BLE001 - offline or gated: let snapshot_download report it
        if not local_files_only:
            logger.info(f"could not list files of {model} ({type(e).__name__}); downloading with default filters")
    if sizes:
        _check_disk_space(model, sizes, allow, ignore, revision, cache_dir)
    try:
        return snapshot_download(
            model,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            allow_patterns=allow,
            ignore_patterns=ignore,
        )
    except Exception as e:  # noqa: BLE001
        _raise_friendly(model, e)
        raise


def _raise_friendly(model: str, e: BaseException) -> None:
    msg = str(e)
    if "401" in msg or "403" in msg or "gated" in msg.lower():
        raise RuntimeError(
            f"{model} is gated or private. Accept its license on huggingface.co and log in with "
            "`hf auth login` (or set HF_TOKEN, or pass token=...)."
        ) from e
    kind = type(e).__name__
    if "EntryNotFound" in kind:
        raise RuntimeError(
            f"{model} has no model_index.json, so it is not a diffusers pipeline repository. For a single-file "
            "checkpoint (e.g. from a ComfyUI repo), download the .safetensors file and pass its path instead."
        ) from e
    if "RepositoryNotFound" in kind or "404" in msg:
        raise RuntimeError(f"{model} was not found on huggingface.co - check the spelling (it looks like 'owner/name').") from e


def read_model_index(
    model: str,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
) -> dict:
    """model_index.json of a pipeline folder or Hub repo (downloads just that small file)."""
    model = local_copy(model) or model
    if os.path.isdir(model):
        p = os.path.join(model, "model_index.json")
        if not os.path.exists(p):
            raise FileNotFoundError(f"{model} has no model_index.json - it is not a diffusers pipeline folder")
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError("huggingface_hub is required to download models: pip install huggingface_hub") from e
    try:
        p = hf_hub_download(model, "model_index.json", revision=revision, token=token, cache_dir=cache_dir, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet
        if local_files_only or _offline():
            raise FileNotFoundError(
                f"{model} is not downloaded and offline mode is on. Download it once with: python -m airdiffusion download {model}"
            ) from None
        try:
            p = hf_hub_download(model, "model_index.json", revision=revision, token=token, cache_dir=cache_dir)
        except Exception as e:  # noqa: BLE001
            _raise_friendly(model, e)
            raise
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------- remote headers (planning)
def remote_safetensors_index(repo_id: str, revision: Optional[str] = None, token: Optional[str] = None) -> Dict[str, Dict[str, TensorRecord]]:
    """Read every safetensors header of a repo over HTTP range requests (a few MB, no weights).

    Returns {subfolder ("" for root): {tensor_name: TensorRecord(path=remote path)}}.
    """
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=token)
    root = repo_id if revision is None else f"{repo_id}@{revision}"
    out: Dict[str, Dict[str, TensorRecord]] = {}
    files = [f for f in fs.glob(f"{root}/**/*.safetensors")] + [f for f in fs.glob(f"{root}/*.safetensors")]
    seen = set()
    for f in files:
        if f in seen:
            continue
        seen.add(f)
        rel = f[len(root) + 1 :] if f.startswith(root + "/") else f.split("/", 2)[-1]
        sub = os.path.dirname(rel)
        with fs.open(f, "rb", block_size=1 << 20) as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n).decode("utf-8"))
        header.pop("__metadata__", None)
        recs = out.setdefault(sub, {})
        for name, info in header.items():
            b, e = info["data_offsets"]
            if info["dtype"] not in DTYPE_SIZES:
                continue
            recs[name] = TensorRecord(name, rel, info["dtype"], tuple(info["shape"]), 8 + n + b, e - b)
    return out


def remote_json(repo_id: str, path: str, revision: Optional[str] = None, token: Optional[str] = None) -> Optional[dict]:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=token)
    root = repo_id if revision is None else f"{repo_id}@{revision}"
    try:
        with fs.open(f"{root}/{path}", "r") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return None
