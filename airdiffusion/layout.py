"""Byte layouts for streamed units (torch-free).

A *unit* is a group of weights moved together (a transformer block, or a single Linear layer in
low-VRAM mode). Each unit has two layouts:

* **host image** - the raw bytes exactly as stored in the safetensors file(s). Reads are plain
  copies (no CPU work besides the I/O itself). Every contiguous file run is placed at the same
  offset modulo 4096 as in the file, with page padding around it, so the same layout also works
  for unbuffered (O_DIRECT / FILE_FLAG_NO_BUFFERING) reads that DMA straight into pinned memory.
* **device image** - every tensor in its *final* dtype at a >=16-byte aligned offset (runs start
  256-byte aligned), so each tensor can be viewed in place by the model.

The transfer plan turns one into the other on the GPU: contiguous same-dtype runs are single
copies; tensors whose dtype must change (e.g. bf16 weights on an fp16-only GPU) are uploaded raw to
a small scratch buffer and converted by a GPU kernel - the CPU never converts anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .st_index import DTYPE_SIZES, TensorRecord
from .utils import align_up

HOST_ALIGN = 4096  # page / sector alignment for unbuffered reads
RUN_START_ALIGN = 256  # device runs start 256-byte aligned
MIN_TENSOR_ALIGN = 16  # tensors continuing a device run must still be >= 16-byte aligned
UNIT_ALIGN = 4096
CAST_GROUP_MAX = 64 * 1024 * 1024  # raw bytes uploaded at once for GPU-side conversion


@dataclass
class TensorSlot:
    """One tensor of a unit."""

    key: str  # model state_dict name
    record: TensorRecord  # where it lives on disk
    dst_dtype: str  # dtype the model computes with
    shape: Tuple[int, ...]
    offset: int = 0  # device-image offset
    nbytes: int = 0  # device-image bytes
    host_offset: int = 0  # host-image offset of the raw bytes

    @property
    def needs_cast(self) -> bool:
        return self.record.dtype != self.dst_dtype

    @property
    def host_nbytes(self) -> int:
        return self.record.nbytes


@dataclass
class ReadOp:
    """Read ``nbytes`` at ``file_offset`` of ``path`` into the host image at ``dst_offset``.

    Invariant: ``dst_offset % HOST_ALIGN == file_offset % HOST_ALIGN`` and the page-rounded superset
    of the range only touches padding, so unbuffered readers may read the aligned superset.
    """

    path: str
    file_offset: int
    nbytes: int
    dst_offset: int


@dataclass
class CopyOp:
    host_offset: int
    dev_offset: int
    nbytes: int


@dataclass
class CastOp:
    rel_offset: int  # offset of the raw bytes inside its group
    src_dtype: str
    dev_offset: int
    dst_dtype: str
    numel: int

    @property
    def src_nbytes(self) -> int:
        return self.numel * DTYPE_SIZES[self.src_dtype]

    @property
    def dst_nbytes(self) -> int:
        return self.numel * DTYPE_SIZES[self.dst_dtype]


@dataclass
class CastGroup:
    host_offset: int
    nbytes: int
    casts: List[CastOp] = field(default_factory=list)


@dataclass
class UnitLayout:
    name: str
    tensors: List[TensorSlot] = field(default_factory=list)
    nbytes: int = 0  # device image size
    host_nbytes: int = 0  # host image size
    ops: List[ReadOp] = field(default_factory=list)
    copies: List[CopyOp] = field(default_factory=list)
    cast_groups: List[CastGroup] = field(default_factory=list)

    @property
    def payload_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def raw_bytes(self) -> int:
        return sum(t.host_nbytes for t in self.tensors)

    @property
    def scratch_bytes(self) -> int:
        return max((g.nbytes for g in self.cast_groups), default=0)


def _runs(ordered: Sequence[TensorSlot]) -> List[List[TensorSlot]]:
    """Group tensors whose bytes are adjacent in the same file."""
    runs: List[List[TensorSlot]] = []
    for s in ordered:
        if runs:
            last = runs[-1][-1]
            if last.record.path == s.record.path and last.record.offset + last.record.nbytes == s.record.offset:
                runs[-1].append(s)
                continue
        runs.append([s])
    return runs


def build_layout(name: str, slots: Sequence[TensorSlot], max_chunk: int = 64 * 1024 * 1024) -> UnitLayout:
    from .casting import can_cast

    for s in slots:
        if not can_cast(s.record.dtype, s.dst_dtype):
            raise TypeError(
                f"{s.key}: checkpoint dtype {s.record.dtype} cannot be converted to {s.dst_dtype}. "
                "Quantized checkpoints are not supported; use the full-precision repository."
            )
    ordered = sorted(slots, key=lambda s: (s.record.path, s.record.offset, s.key))
    runs = _runs(ordered)

    # ---- host image: raw runs, file-phase aligned, page padded --------------------------------
    ops: List[ReadOp] = []
    cursor = 0
    max_chunk = max(HOST_ALIGN, max_chunk // HOST_ALIGN * HOST_ALIGN)
    for run in runs:
        f0 = run[0].record.offset
        f1 = run[-1].record.offset + run[-1].record.nbytes
        phase = f0 % HOST_ALIGN
        h0 = align_up(cursor, HOST_ALIGN) + phase
        for s in run:
            s.host_offset = h0 + (s.record.offset - f0)
        # chunk at file offsets that are multiples of max_chunk-aligned page boundaries
        pos = f0
        while pos < f1:
            nxt = min(f1, (pos // max_chunk + 1) * max_chunk)
            ops.append(ReadOp(run[0].record.path, pos, nxt - pos, h0 + (pos - f0)))
            pos = nxt
        cursor = align_up(h0 + (f1 - f0), HOST_ALIGN)
    host_nbytes = max(HOST_ALIGN, align_up(cursor, HOST_ALIGN))

    # ---- device image: final dtypes, aligned, mirroring host contiguity when possible ------
    dcur = 0
    prev: Optional[TensorSlot] = None
    for s in ordered:
        s.nbytes = s.record.numel * DTYPE_SIZES[s.dst_dtype]
        contiguous = (
            prev is not None
            and not prev.needs_cast
            and not s.needs_cast
            and prev.record.path == s.record.path
            and prev.record.offset + prev.record.nbytes == s.record.offset
        )
        if contiguous and dcur % MIN_TENSOR_ALIGN == 0 and dcur % DTYPE_SIZES[s.dst_dtype] == 0:
            s.offset = dcur
        else:
            s.offset = align_up(dcur, RUN_START_ALIGN)
        dcur = s.offset + s.nbytes
        prev = s
    nbytes = max(UNIT_ALIGN, align_up(dcur, UNIT_ALIGN))

    # ---- transfer plan --------------------------------------------------------------------
    copies: List[CopyOp] = []
    groups: List[CastGroup] = []
    for s in ordered:
        if not s.needs_cast:
            last = copies[-1] if copies else None
            if last is not None and last.host_offset + last.nbytes == s.host_offset and last.dev_offset + last.nbytes == s.offset:
                last.nbytes += s.nbytes
            else:
                copies.append(CopyOp(s.host_offset, s.offset, s.nbytes))
            continue
        # dtype change: upload raw bytes to a bounded GPU scratch buffer and convert there.
        # Huge tensors (embedding tables) are converted in pieces so the scratch stays small.
        ssz, dsz = DTYPE_SIZES[s.record.dtype], DTYPE_SIZES[s.dst_dtype]
        piece = max(256, (CAST_GROUP_MAX // ssz) // 256 * 256)  # elements; keeps pieces aligned
        e0, numel = 0, s.record.numel
        while e0 < numel:
            n = min(piece, numel - e0)
            h, nb = s.host_offset + e0 * ssz, n * ssz
            g = groups[-1] if groups else None
            if (
                g is not None
                and g.host_offset + g.nbytes == h
                and g.nbytes + nb <= CAST_GROUP_MAX
                and (h - g.host_offset) % ssz == 0
            ):
                g.casts.append(CastOp(h - g.host_offset, s.record.dtype, s.offset + e0 * dsz, s.dst_dtype, n))
                g.nbytes += nb
            else:
                groups.append(CastGroup(h, nb, [CastOp(0, s.record.dtype, s.offset + e0 * dsz, s.dst_dtype, n)]))
            e0 += n
    return UnitLayout(name=name, tensors=list(ordered), nbytes=nbytes, host_nbytes=host_nbytes, ops=ops, copies=copies, cast_groups=groups)


def raw_layout(nbytes: int, name: str = "raw") -> UnitLayout:
    """A layout that copies ``nbytes`` verbatim (benchmarks, self-tests)."""
    n = align_up(max(1, int(nbytes)), UNIT_ALIGN)
    return UnitLayout(name=name, nbytes=n, host_nbytes=n, copies=[CopyOp(0, 0, int(nbytes))])


def apply_on_host(dev, host, layout: UnitLayout) -> None:
    """Build a unit's device image on the CPU from its raw host image: the same bytes the GPU
    transfer produces (plain copies + round-to-nearest-even dtype conversion)."""
    from .casting import convert_into

    for c in layout.copies:
        dev[c.dev_offset : c.dev_offset + c.nbytes] = host[c.host_offset : c.host_offset + c.nbytes]
    for g in layout.cast_groups:
        for k in g.casts:
            a = g.host_offset + k.rel_offset
            convert_into(host[a : a + k.src_nbytes], k.src_dtype, dev[k.dev_offset : k.dev_offset + k.dst_nbytes], k.dst_dtype)


def compact_worthwhile(layout: UnitLayout) -> bool:
    """Is the converted image clearly smaller than the raw file bytes (e.g. fp32 file, bf16 compute)?"""
    return bool(layout.cast_groups) and layout.nbytes * 10 <= layout.host_nbytes * 9
