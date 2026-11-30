"""Torch-free safetensors indexing.

We never load a checkpoint with ``safetensors.load_file``. Instead we parse each file's JSON
header and record, for every tensor, the absolute byte range it occupies on disk. That lets the
streaming engine read any block straight into its own (pinned) buffer with a few large reads,
without ever materialising the whole model, and without a second "split" copy on disk.
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass
from math import prod
from typing import Dict, Iterable, List, Optional, Tuple

# safetensors dtype string -> item size in bytes
DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "C64": 8,
}

FLOAT_DTYPES = {"F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2", "F8_E8M0"}

MAX_HEADER_BYTES = 200 * 1024 * 1024  # sanity bound

# Variant tags used by diffusers / transformers, e.g. diffusion_pytorch_model.fp16.safetensors
_VARIANT_RE = re.compile(r"\.(fp16|bf16|fp32|fp8|fp8_e4m3fn|non_ema|ema)(?=\.safetensors$|\.)")


@dataclass(frozen=True)
class TensorRecord:
    """Where one tensor lives on disk."""

    name: str
    path: str
    dtype: str
    shape: Tuple[int, ...]
    offset: int  # absolute byte offset inside the file
    nbytes: int

    @property
    def numel(self) -> int:
        return int(prod(self.shape)) if self.shape else 1

    @property
    def itemsize(self) -> int:
        return DTYPE_SIZES[self.dtype]


class SafetensorsError(ValueError):
    pass


def read_header(path: str) -> Tuple[dict, int, dict]:
    """Return (tensor_entries, data_start, metadata) for a safetensors file."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SafetensorsError(f"{path}: file too small to be safetensors")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > MAX_HEADER_BYTES:
            raise SafetensorsError(f"{path}: implausible header size {n}")
        header_bytes = f.read(n)
        if len(header_bytes) != n:
            raise SafetensorsError(f"{path}: truncated header")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise SafetensorsError(f"{path}: invalid header json ({e})") from e
    metadata = header.pop("__metadata__", None) or {}
    return header, 8 + n, metadata


def index_file(path: str) -> Dict[str, TensorRecord]:
    path = os.path.abspath(path)
    header, data_start, _ = read_header(path)
    size = os.path.getsize(path)
    out: Dict[str, TensorRecord] = {}
    if not isinstance(header, dict):
        raise SafetensorsError(f"{path}: malformed header")
    for name, info in header.items():
        try:
            dtype = info["dtype"]
            shape = tuple(int(s) for s in info["shape"])
            begin, end = (int(x) for x in info["data_offsets"])
        except (KeyError, TypeError, ValueError) as e:
            raise SafetensorsError(f"{path}: malformed entry for tensor {name!r}") from e
        if not isinstance(name, str) or not isinstance(dtype, str):
            raise SafetensorsError(f"{path}: malformed entry for tensor {name!r}")
        if begin < 0 or end < begin or any(d < 0 for d in shape):
            raise SafetensorsError(f"{path}: tensor {name} has invalid offsets/shape")
        nbytes = end - begin
        if dtype in DTYPE_SIZES:
            numel = int(prod(shape)) if shape else 1
            expect = numel * DTYPE_SIZES[dtype]
            if expect != nbytes:
                raise SafetensorsError(
                    f"{path}: tensor {name} has {nbytes} bytes but shape {shape} x {dtype} needs {expect}"
                )
        else:
            raise SafetensorsError(f"{path}: tensor {name} uses unsupported dtype {dtype}")
        if data_start + end > size:
            raise SafetensorsError(f"{path}: tensor {name} extends past end of file (truncated download?)")
        out[name] = TensorRecord(name, path, dtype, shape, data_start + begin, nbytes)
    return out


def _safe_shard_name(folder: str, name) -> str:
    """Shard names come from a JSON file in the model folder: never let them point elsewhere."""
    if (
        not isinstance(name, str)
        or not name.endswith(".safetensors")
        or name != os.path.basename(name)
        or "/" in name
        or "\\" in name
        or name.startswith(".")
        or ":" in name
    ):
        raise SafetensorsError(f"{folder}: index lists an unsafe shard file name {name!r}")
    return name


def _variant_of(filename: str) -> Optional[str]:
    m = _VARIANT_RE.search(filename)
    return m.group(1) if m else None


def find_weight_files(folder: str, variant: Optional[str] = None) -> List[str]:
    """Pick the safetensors files that make up one component's weights."""
    folder = os.path.abspath(folder)
    names = sorted(os.listdir(folder))
    # 1) an index json names the shards explicitly
    index_candidates = [n for n in names if n.endswith(".safetensors.index.json") or re.search(r"\.safetensors\.index\.[^.]+\.json$", n)]
    wanted_index = None
    for n in index_candidates:
        v = None
        m = re.search(r"\.safetensors\.index\.([^.]+)\.json$", n)
        if m:
            v = m.group(1)
        if (variant is None and v is None) or (variant is not None and v == variant):
            wanted_index = n
            break
    if wanted_index is not None:
        with open(os.path.join(folder, wanted_index), encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map")
        if not isinstance(weight_map, dict):
            raise SafetensorsError(f"{folder}: {wanted_index} has no weight_map")
        files = sorted({_safe_shard_name(folder, v) for v in weight_map.values()})
        missing = [x for x in files if not os.path.exists(os.path.join(folder, x))]
        if missing:
            raise FileNotFoundError(f"{folder}: index {wanted_index} lists missing shard(s): {missing[:4]}")
        return [os.path.join(folder, x) for x in files]
    # 2) otherwise every *.safetensors of the requested variant
    st = [n for n in names if n.endswith(".safetensors")]
    if variant is not None:
        chosen = [n for n in st if _variant_of(n) == variant]
    else:
        chosen = [n for n in st if _variant_of(n) is None]
        if not chosen and st:
            # only variant files exist (e.g. a repo that ships just fp16) - accept them
            chosen = st
    return [os.path.join(folder, n) for n in chosen]


def index_folder(folder: str, variant: Optional[str] = None) -> Dict[str, TensorRecord]:
    files = find_weight_files(folder, variant)
    if not files:
        raise FileNotFoundError(f"no .safetensors weights found in {folder}")
    return index_files(files)


def index_files(files: Iterable[str]) -> Dict[str, TensorRecord]:
    out: Dict[str, TensorRecord] = {}
    for p in files:
        for name, rec in index_file(p).items():
            if name in out and out[name].path != rec.path:
                raise SafetensorsError(
                    f"tensor {name} appears in two files: {out[name].path} and {rec.path}. "
                    "Pass variant=... or remove the duplicate file."
                )
            out[name] = rec
    return out


def total_bytes(records: Iterable[TensorRecord]) -> int:
    return sum(r.nbytes for r in records)


def write_safetensors(path: str, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]], metadata: Optional[dict] = None) -> None:
    """Minimal writer (used by tests and tools). tensors: name -> (dtype, shape, raw_bytes)."""
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    order = sorted(tensors.keys())
    for name in order:
        dtype, shape, raw = tensors[name]
        expect = (int(prod(shape)) if shape else 1) * DTYPE_SIZES[dtype]
        if len(raw) != expect:
            raise ValueError(f"{name}: {len(raw)} bytes but expected {expect}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - len(hb) % 8) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for name in order:
            f.write(tensors[name][2])
