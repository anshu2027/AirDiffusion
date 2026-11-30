"""Turn a meta-device ``nn.Module`` into a disk/RAM/VRAM streamed module.

Like AirLLM, the real model class (diffusers / transformers) is instantiated on the ``meta``
device and keeps owning the forward pass. We attach forward hooks to every *unit* (a transformer
block, a decoder layer, a large embedding table) that bind the unit's weights right before it
runs and release them right after. Unlike AirLLM, weights are not re-read from disk every time:
each unit lives in the fastest tier that fits (VRAM, pinned RAM, or disk) and the next units are
prefetched in the background while the current one computes.
"""

from __future__ import annotations

import gc
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .keymap import map_keys
from .layout import ReadOp, TensorSlot, UnitLayout, build_layout
from .planner import TIER_DISK, TIER_GPU, TIER_RAM, auto_budgets, plan_tiers, spread_order, summarize
from .reader import RangeReader
from .scheduler import DeviceOOM, StreamScheduler, Unit
from .st_index import TensorRecord
from .torch_backend import TorchBackend, default_device, is_oom, st_dtype, torch_dtype
from .utils import GiB, MiB, fmt_bytes, host_memory, logger

ROLE_PRIMARY = "primary"  # denoisers: transformer, transformer_2, unet, controlnet ...
ROLE_SECONDARY = "secondary"  # run once per prompt: text encoders, image encoders ...


@dataclass
class StreamSettings:
    device: str = "auto"  # "auto" = cuda > xpu > mps > cpu
    vram_budget_gb: Optional[float] = None  # cap on VRAM used for cached blocks (None = auto)
    vram_reserve_gb: Optional[float] = None  # VRAM kept free for activations (None = auto, then measured)
    ram_budget_gb: Optional[float] = None  # cap on pinned RAM used for cached blocks (None = auto)
    ram_reserve_gb: Optional[float] = None  # RAM left for the OS and other apps (None = auto)
    ram_fraction: float = 0.6  # never auto-use more than this share of total RAM
    num_slots: int = 2  # GPU streaming slots (double buffering)
    num_staging: int = 3  # pinned host staging buffers for disk reads
    read_ahead: int = 4  # how many blocks ahead disk reads are issued
    h2d_ahead: int = 1  # how many blocks ahead GPU copies are issued
    io_threads: int = 4
    io_chunk_mb: float = 64.0
    min_unit_mb: float = 4.0  # blocks smaller than this stay resident
    max_unit_mb: Optional[float] = None  # split bigger blocks into sub-modules (None = auto, 0 = never)
    big_leaf_mb: float = 64.0  # standalone Embedding/Linear modules larger than this are streamed
    pin_memory: bool = True
    direct_io: bool = True  # unbuffered (O_DIRECT) reads when re-read blocks cannot stay in the file cache
    compact_ram: bool = True  # RAM copies of wider files (fp32 file, bf16 compute) are converted once
    cache_secondary_in_vram: bool = True  # text encoders may use VRAM while the denoiser isn't loaded
    autotune: bool = True  # after the first step, use the measured activation peak to keep more in VRAM
    ram_watchdog: bool = True  # if the PC runs low on RAM, give cached blocks back (stream them from disk)
    gather_embeddings: bool = True  # token tables: upload only the rows a prompt uses
    skip_unused_lm_head: bool = True  # text encoders: skip vocabulary logits nobody reads (not in generate)
    cfg_fusion: str = "auto"  # batch the prompt / negative-prompt passes of a step ("auto": when streaming)
    profiling: bool = False
    verbose: bool = True

    def vram_reserve(self, total: int) -> int:
        if self.vram_reserve_gb is not None:
            return int(self.vram_reserve_gb * GiB)
        return int(min(3 * GiB, max(0.75 * GiB, 0.2 * total)))

    def ram_reserve(self, total: int) -> int:
        if self.ram_reserve_gb is not None:
            return int(self.ram_reserve_gb * GiB)
        return int(min(6 * GiB, max(2.5 * GiB, 0.2 * total)))

    @staticmethod
    def gb(v: Optional[float]) -> Optional[int]:
        return None if v is None else int(v * GiB)


class _Binding:
    __slots__ = ("offset", "nbytes", "dtype", "shape", "locations")

    def __init__(self, offset, nbytes, dtype, shape, locations):
        self.offset = offset
        self.nbytes = nbytes
        self.dtype = dtype
        self.shape = shape
        self.locations = locations  # [(module, attr, is_buffer)]


class _Payload:
    __slots__ = ("modules", "bindings", "placeholders", "views", "bound_buf", "gate", "skipped")

    def __init__(self, modules):
        self.modules: List[nn.Module] = list(modules)  # several when modules share (tied) weights
        self.bindings: List[_Binding] = []
        self.placeholders: List[Tuple[nn.Module, str, bool, torch.Tensor]] = []
        self.views: Dict[int, list] = {}
        self.bound_buf = None
        self.gate: Optional[Tuple[nn.Module, Callable[[], bool]]] = None  # (module, fn): fn() False -> skip that module's call
        self.skipped = 0


# --------------------------------------------------------------------------------------- discovery
def collect_no_split_names(model: nn.Module) -> set:
    names = set()
    for m in model.modules():
        ns = getattr(m, "_no_split_modules", None)
        if ns:
            names.update(ns)
    return names


def discover_units(model: nn.Module, no_split: Optional[Sequence[str]] = None) -> List[Tuple[str, nn.Module]]:
    """Blocks to stream: instances of the model's ``_no_split_modules`` classes (not nested)."""
    names = set(no_split) if no_split else collect_no_split_names(model)
    units: List[Tuple[str, nn.Module]] = []
    covered: List[str] = []
    seen_ids = set()

    def inside(qn: str) -> bool:
        return any(qn.startswith(c + ".") for c in covered)

    if names:
        for qn, m in model.named_modules():
            if qn and type(m).__name__ in names and not inside(qn) and id(m) not in seen_ids:
                units.append((qn, m))
                covered.append(qn)
                seen_ids.add(id(m))
    if not units:
        # fallback: elements of ModuleLists of identical, reasonably large blocks
        for qn, m in model.named_modules():
            if isinstance(m, nn.ModuleList) and len(m) >= 2 and not inside(qn):
                if len({type(c) for c in m}) == 1 and sum(p.numel() for p in m[0].parameters()) >= 1_000_000:
                    for i, c in enumerate(m):
                        units.append((f"{qn}.{i}" if qn else str(i), c))
                    covered.append(qn)
    return units


# --------------------------------------------------------------------------------------- component
def _split_module(qn: str, mod: nn.Module, limit: int, bytes_under, min_piece: int) -> List[Tuple[str, List[nn.Module]]]:
    """Cover a too-big block with sub-modules of at most ``limit`` bytes (recursively).

    Sub-modules below ``min_piece`` (norm weights, small biases) and the block's own direct
    parameters are left out: they stay resident on the GPU. Containers without a forward of their
    own (ModuleList / ModuleDict) are never units - their children are.
    """
    containers = tuple(c for c in (getattr(nn, "ModuleList", None), getattr(nn, "ModuleDict", None)) if c is not None)
    out: List[Tuple[str, List[nn.Module]]] = []
    for cname, child in mod.named_children():
        cq = f"{qn}.{cname}"
        b = bytes_under(cq)
        if b == 0:
            continue
        container = isinstance(child, containers)
        if container or (b > limit and any(True for _ in child.named_children())):
            sub = _split_module(cq, child, limit, bytes_under, min_piece)
            if sub or container:
                out.extend(sub)
                continue
        if b >= min_piece:
            out.append((cq, [child]))
    covered = sum(bytes_under(q) for q, _ in out)
    if bytes_under(qn) - covered > max(limit // 2, min_piece):
        return []  # too much would be left resident: keep the block whole instead
    return out


_SPLIT_HINT = (
    "this block reads its sub-modules' weights outside their own forward, so it cannot be streamed "
    "piece by piece. Load it with max_unit_mb=0 (streams whole blocks; needs a bit more VRAM/RAM)."
)


def _split_guard(comp_name: str, qn: str):
    """Post-hook on a block that is streamed in pieces: unbound weights must not leak out."""

    def check(x, depth=0) -> bool:
        if isinstance(x, torch.Tensor):
            return x.device.type == "meta"
        if depth < 3 and isinstance(x, (tuple, list)):
            return any(check(v, depth + 1) for v in x)
        if depth < 3 and isinstance(x, dict):
            return any(check(v, depth + 1) for v in x.values())
        return False

    def post(module, args, output):
        if check(output):
            raise RuntimeError(f"{comp_name}.{qn}: {_SPLIT_HINT}")
        return None

    return post


def _gather_candidate(m: dict, objs: dict) -> Optional[int]:
    """The tensor id if this big leaf is a plain token table that can be row-gathered."""
    if len(m["g"]) != 1:
        return None
    (k,) = m["g"].keys()
    o = objs[k]
    if o["is_buffer"] or len(o["tensor"].shape) != 2:
        return None
    mods = {id(x) for x in m["mods"]}
    for mod, attr, _is_buf, _q in o["locs"]:
        if attr != "weight" or id(mod) not in mods or not isinstance(mod, nn.Embedding):
            return None  # tied to a Linear (lm_head) or used elsewhere: needs the whole table
        if type(mod).forward is not nn.Embedding.forward or getattr(mod, "max_norm", None) is not None:
            return None  # custom lookup logic: stay exact by streaming the whole table
    return k


class _Gather:
    """A token-embedding table that is never uploaded whole.

    Each call reads only the rows its token ids need (a few KB per token instead of 1-2 GB for the
    big text encoders), uploads them, and looks the tokens up in that small table. The result is
    bit-identical to the full lookup.
    """

    def __init__(self, comp: "StreamedComponent", key: str, rec: TensorRecord, dtype: torch.dtype, modules):
        self.comp = comp
        self.key = key
        self.rec = rec
        self.dtype = dtype
        self.modules = list(modules)
        self.rows = int(rec.shape[0])
        self.row_shape = tuple(int(x) for x in rec.shape[1:])
        self.row_bytes = rec.nbytes // max(1, self.rows)
        self.src_dtype = torch_dtype(rec.dtype)
        self.placeholder: Optional[torch.Tensor] = None
        self.calls = 0
        self.rows_read = 0
        self._saved: Dict[int, object] = {}

    def install_placeholders(self) -> None:
        ph = nn.Parameter(torch.empty(tuple(self.rec.shape), dtype=self.dtype, device="meta"), requires_grad=False)
        self.placeholder = ph
        for m in self.modules:
            m._parameters["weight"] = ph

    def _table(self, ids: np.ndarray):
        flat = ids.reshape(-1).astype(np.int64, copy=False)
        uniq, inv = np.unique(flat, return_inverse=True)
        if uniq.size and (uniq[0] < 0 or uniq[-1] >= self.rows):
            raise IndexError(f"{self.comp.name}: token id out of range for {self.key} ({self.rows} rows)")
        n = int(uniq.size)
        rb = self.row_bytes
        host = np.empty(max(1, n) * rb, dtype=np.uint8)
        if n:
            brk = np.flatnonzero(np.diff(uniq) != 1) + 1
            starts = np.concatenate(([0], brk))
            ends = np.concatenate((brk, [n]))
            ops = [
                ReadOp(self.rec.path, self.rec.offset + int(uniq[a]) * rb, int(b - a) * rb, int(a) * rb)
                for a, b in zip(starts.tolist(), ends.tolist())
            ]
            self.comp.manager.reader.read_now(ops, host)
        raw = torch.from_numpy(host).to(self.comp.device)
        table = raw[: max(1, n) * rb].view(self.src_dtype).view((max(1, n),) + self.row_shape)
        if table.dtype != self.dtype:
            table = table.to(self.dtype)
        self.calls += 1
        self.rows_read += n
        return table, inv.reshape(ids.shape)

    def pre(self, module, args, kwargs):
        ids = args[0] if args else kwargs.get("input")
        if not isinstance(ids, torch.Tensor):
            return None
        table, inv = self._table(ids.detach().to("cpu").numpy())
        module._parameters["weight"] = nn.Parameter(table, requires_grad=False)
        # padding_idx only matters for training; the small table would fail its range check
        self._saved[id(module)] = module.padding_idx
        module.padding_idx = None
        new = torch.from_numpy(inv.astype(np.int64)).to(ids.device)
        if args:
            return (new,) + tuple(args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["input"] = new
        return args, kwargs

    def post(self, module, args, kwargs, output):
        module._parameters["weight"] = self.placeholder
        if id(module) in self._saved:
            module.padding_idx = self._saved.pop(id(module))
        return None


class _OOMGuard:
    """VRAM ran out in the middle of a step (a bigger image, another program took VRAM ...):
    move some cached blocks out of VRAM and run the same step again instead of failing the image.
    It also re-measures VRAM when the input size changes."""

    def __init__(self, comp: "StreamedComponent", orig):
        self.comp = comp
        self.orig = orig
        self.recoveries = 0
        self._sig = None

    def __call__(self, *args, **kwargs):
        comp = self.comp
        sig = tuple(tuple(v.shape) for v in list(args) + list(kwargs.values()) if isinstance(v, torch.Tensor))
        if sig != self._sig:
            if self._sig is not None and comp._tune_enabled():
                comp._tune_state = 1  # new size: measure again on the next step
            self._sig = sig
        attempt = 0
        while True:
            try:
                return self.orig(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or attempt >= 3:
                    raise
            attempt += 1
            gc.collect()  # the failed attempt's activations are garbage now
            if not comp._recover_from_oom(first=attempt == 1):
                raise RuntimeError(
                    f"{comp.name}: out of VRAM even with every block streamed - the activations of this "
                    "step alone do not fit. Try a smaller image size, or close programs that use the GPU."
                )
            self.recoveries += 1


class StreamedComponent:
    def __init__(
        self,
        name: str,
        model: nn.Module,
        records: Dict[str, TensorRecord],
        manager: "StreamManager",
        role: str = ROLE_PRIMARY,
        compute_dtype: torch.dtype = torch.bfloat16,
        target_dtype: Optional[Callable[[str, str, torch.Tensor], torch.dtype]] = None,
        renamer=None,
        regex_mapping=None,
        no_split: Optional[Sequence[str]] = None,
        float_buffer_dtype: Optional[torch.dtype] = None,
    ):
        self.name = name
        self.model = model
        self.manager = manager
        self.settings = manager.settings
        self.role = role
        self.compute_dtype = compute_dtype
        self.device = manager.backend.device
        self.active = False
        self.needs_plan = True
        self.resident_buf = None
        self.resident_layout: Optional[UnitLayout] = None
        self.resident_payload: Optional[_Payload] = None
        self.resident_loaded = False
        self.hooks: list = []
        self._warned_to = False
        self.passes = 0
        self.pass_times: deque = deque(maxlen=500)
        self._pass_t0: Optional[float] = None
        self._generating = 0
        self._tune_state = 0  # 0 off/done, 1 armed, 2 measuring
        self._ram_warned = False
        self.lm_head_gated = False
        self._split_roots: List[Tuple[str, nn.Module]] = []
        self.fusion = None
        self._fusion_cached = False
        if target_dtype is None:
            def target_dtype(key, ckpt_dt, ph):
                return compute_dtype if ph.is_floating_point() else torch_dtype(ckpt_dt)

        model.eval()
        model.requires_grad_(False)
        t0 = time.perf_counter()

        # ---- 1. every tensor (and every place it is attached) ------------------------------
        objs: Dict[int, dict] = {}
        order: List[int] = []

        def add(qname: str, t: torch.Tensor, is_buffer: bool) -> None:
            mod_path, _, attr = qname.rpartition(".")
            mod = model.get_submodule(mod_path) if mod_path else model
            key = id(t)
            o = objs.get(key)
            if o is None:
                o = {"tensor": t, "names": [], "locs": [], "is_buffer": is_buffer, "skip": False}
                objs[key] = o
                order.append(key)
            o["names"].append(qname)
            if not any(m is mod and a == attr for (m, a, _, _) in o["locs"]):
                o["locs"].append((mod, attr, is_buffer, qname))

        for qn, p in model.named_parameters(remove_duplicate=False):
            add(qn, p, False)
        real_buffers: List[Tuple[nn.Module, str, torch.Tensor]] = []
        for qn, b in model.named_buffers(remove_duplicate=False):
            mod_path, _, attr = qn.rpartition(".")
            mod = model.get_submodule(mod_path) if mod_path else model
            if attr in getattr(mod, "_non_persistent_buffers_set", set()):
                if not any(m is mod and a == attr for (m, a, _) in real_buffers):
                    real_buffers.append((mod, attr, b))
            else:
                add(qn, b, True)

        model_keys = [n for k in order for n in objs[k]["names"]]
        tied = [objs[k]["names"] for k in order if len(objs[k]["names"]) > 1]
        mapping, missing, unused = map_keys(model_keys, records.keys(), renamer=renamer, regex_mapping=regex_mapping, tied_groups=tied)

        def ckpt_key(k: int) -> Optional[str]:
            for n in objs[k]["names"]:
                if n in mapping:
                    return mapping[n]
            return None

        missing_params: List[str] = []
        for k in order:
            o = objs[k]
            if ckpt_key(k) is not None:
                continue
            if o["is_buffer"] and o["tensor"].device.type != "meta":
                o["skip"] = True  # persistent buffer not in the file: keep its computed value
                for mod, attr, _, _ in o["locs"]:
                    real_buffers.append((mod, attr, o["tensor"]))
                continue
            missing_params.extend(o["names"])
        if missing_params:
            raise KeyError(
                f"{name}: {len(missing_params)} weights are missing from the checkpoint, e.g. {missing_params[:6]}. "
                "The folder probably does not match this model class/config."
            )
        if unused and self.settings.verbose:
            ignore = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or []
            shown = [u for u in unused if not any(pat in u for pat in ignore)]
            if shown:
                logger.info(f"{name}: {len(shown)} checkpoint tensors are not used by this model (e.g. {shown[:3]})")

        # ---- 2. assign every location to a unit (or to the resident set) -------------------
        def nbytes_of(k: int) -> int:
            return records[ckpt_key(k)].nbytes  # type: ignore[index]

        loc_list = [(loc[3], k) for k in order if not objs[k]["skip"] for loc in objs[k]["locs"]]

        def bytes_under(prefix: str) -> int:
            pre = prefix + "."
            return sum(nbytes_of(k) for k in {k for q, k in loc_list if q.startswith(pre)})

        min_unit = int(self.settings.min_unit_mb * MiB)
        limit = self._unit_limit()
        found: List[Tuple[str, List[nn.Module]]] = []
        self.split_blocks = 0
        for qn, m in discover_units(model, no_split):
            if limit and bytes_under(qn) > limit:
                # low-memory mode: stream the block's big sub-modules separately so slots and
                # staging buffers stay small; the block's tiny leftovers stay on the GPU
                pieces = _split_module(qn, m, limit, bytes_under, max(1, min_unit))
                if pieces:
                    found.extend(pieces)
                    self.split_blocks += 1
                    self._split_roots.append((qn, m))
                    continue
            found.append((qn, [m]))
        prefixes = [qn for qn, _ in found]

        def owner_of(qname: str) -> Optional[str]:
            best = None
            for p in prefixes:
                if qname.startswith(p + ".") and (best is None or len(p) > len(best)):
                    best = p
            return best

        groups: Dict[Optional[str], Dict[int, list]] = {}
        for k in order:
            o = objs[k]
            if o["skip"]:
                continue
            for loc in o["locs"]:
                groups.setdefault(owner_of(loc[3]), {}).setdefault(k, []).append(loc)

        # large standalone Embedding / Linear modules (token tables, lm_head, big projections)
        big = int(self.settings.big_leaf_mb * MiB)
        resident = groups.setdefault(None, {})
        per_module: Dict[int, dict] = {}
        for k, locs in resident.items():
            for loc in locs:
                mod = loc[0]
                if mod is model or not isinstance(mod, (nn.Embedding, nn.Linear)):
                    continue
                e = per_module.setdefault(id(mod), {"mod": mod, "path": loc[3].rpartition(".")[0], "g": {}})
                e["g"].setdefault(k, []).append(loc)
        # modules holding the very same tensors (tied embeddings, e.g. T5 `shared` and
        # `encoder.embed_tokens`) become ONE unit with hooks on each module
        merged: Dict[frozenset, dict] = {}
        for e in per_module.values():
            if sum(nbytes_of(k) for k in e["g"]) < big:
                continue
            m = merged.setdefault(frozenset(e["g"]), {"path": e["path"], "mods": [], "g": {}})
            m["mods"].append(e["mod"])
            for k, locs in e["g"].items():
                m["g"].setdefault(k, []).extend(locs)

        def take_from_resident(g: Dict[int, list]) -> None:
            for k, locs in g.items():
                rest = [l for l in resident.get(k, []) if not any(l is x for x in locs)]
                if rest:
                    resident[k] = rest
                else:
                    resident.pop(k, None)

        self.gathers: List[_Gather] = []
        for m in merged.values():
            gk = _gather_candidate(m, objs) if self.settings.gather_embeddings else None
            if gk is not None:
                # token tables: only the rows a prompt uses are read and uploaded
                o = objs[gk]
                rec = records[ckpt_key(gk)]  # type: ignore[index]
                if tuple(o["tensor"].shape) != tuple(rec.shape):
                    raise ValueError(f"{name}: {o['names'][0]} expects shape {tuple(o['tensor'].shape)} but the checkpoint has {rec.shape}")
                tdt = target_dtype(o["names"][0], rec.dtype, o["tensor"])
                self.gathers.append(_Gather(self, o["names"][0], rec, tdt, m["mods"]))
                take_from_resident(m["g"])
                continue
            groups[m["path"]] = m["g"]
            found.append((m["path"], m["mods"]))
            take_from_resident(m["g"])

        pos = {}
        for i, (qn, mod) in enumerate(model.named_modules()):
            pos.setdefault(id(mod), i)
        found.sort(key=lambda x: min(pos.get(id(mm), 1 << 30) for mm in x[1]))

        def make_slots(g: Dict[int, list]):
            out = []
            for k, locs in g.items():
                o = objs[k]
                rec = records[ckpt_key(k)]  # type: ignore[index]
                ph = o["tensor"]
                if tuple(ph.shape) != tuple(rec.shape):
                    raise ValueError(
                        f"{name}: {o['names'][0]} expects shape {tuple(ph.shape)} but the checkpoint has {rec.shape}. "
                        "Wrong config for these weights?"
                    )
                tdt = target_dtype(o["names"][0], rec.dtype, ph)
                out.append((TensorSlot(o["names"][0], rec, st_dtype(tdt), rec.shape), tdt, locs))
            return out

        chunk = max(4096, int(self.settings.io_chunk_mb * MiB))
        units: List[Unit] = []
        for qn, mods in found:
            g = groups.get(qn)
            if not g:
                continue
            items = make_slots(g)
            lay = build_layout(qn, [s for s, _, _ in items], max_chunk=chunk)
            if lay.payload_bytes < min_unit:
                for k, locs in g.items():  # too small to bother streaming
                    resident.setdefault(k, []).extend(locs)
                continue
            units.append(Unit(len(units), qn, lay, self._make_payload(mods, lay, items)))
        self.units = units
        if not self.settings.compact_ram:
            for u in units:
                u.set_compact(False)

        if resident:
            items = make_slots(resident)
            self.resident_layout = build_layout(f"{name}.resident", [s for s, _, _ in items], max_chunk=chunk)
            self.resident_payload = self._make_payload([model], self.resident_layout, items)

        # ---- 3. placeholders (meta tensors with the final dtype) + real buffers on device ---
        for u in units:
            self._install_placeholders(u.payload)
        if self.resident_payload is not None:
            self._install_placeholders(self.resident_payload)
        for gth in self.gathers:
            gth.install_placeholders()
        for mod, attr, b in real_buffers:
            if b.device.type == "meta":
                raise RuntimeError(f"{name}: buffer '{attr}' of {type(mod).__name__} has no data")
            nb = b.to(self.device)
            if float_buffer_dtype is not None and nb.is_floating_point():
                nb = nb.to(float_buffer_dtype)
            mod._buffers[attr] = nb

        self.total_bytes = sum(u.nbytes for u in units)
        self.sched = StreamScheduler(
            units,
            manager.backend,
            manager.reader,
            num_slots=self.settings.num_slots,
            num_staging=self.settings.num_staging,
            read_ahead=self.settings.read_ahead,
            h2d_ahead=self.settings.h2d_ahead,
            name=name,
        )
        self._patch_class()
        self._install_hooks()
        self._install_lm_head_gate()
        if role == ROLE_PRIMARY and self.settings.cfg_fusion not in (False, "off", None):
            from .cfg_fusion import CfgFusion

            self.fusion = CfgFusion(self, self.model.forward)
            self.model.forward = self.fusion  # instance attribute: nn.Module.__call__ uses it
        self.oom_guard = _OOMGuard(self, self.model.forward)  # outermost: fusion handles its own OOM first
        self.model.forward = self.oom_guard
        manager.register(self)
        if self.settings.verbose:
            res = self.resident_layout.payload_bytes if self.resident_layout else 0
            logger.info(
                f"{name}: {len(units)} streamed blocks ({fmt_bytes(self.total_bytes)}) + "
                f"{fmt_bytes(res)} kept on the GPU, indexed in {time.perf_counter() - t0:.1f}s"
            )

    def _unit_limit(self) -> int:
        """Largest block size streamed as one piece (bigger blocks are split into sub-modules)."""
        s = self.settings
        if s.max_unit_mb is not None:
            return int(s.max_unit_mb * MiB) if s.max_unit_mb > 0 else 0
        be = self.manager.backend
        ram_total, _ = host_memory()
        lim_ram = max(64 * MiB, int(0.05 * ram_total)) if ram_total else 0  # ~3 staging buffers <= 15% RAM
        if be.unified:
            return lim_ram
        try:
            lim_v = max(64 * MiB, int(0.12 * be.mem_total()))  # 2 slots <= ~25% of VRAM
        except Exception:  # noqa: BLE001
            return lim_ram
        return min(lim_v, lim_ram) if lim_ram else lim_v

    # ------------------------------------------------------------------ binding
    @staticmethod
    def _make_payload(modules: List[nn.Module], lay: UnitLayout, items) -> _Payload:
        p = _Payload(modules)
        info = {id(s): (tdt, locs) for s, tdt, locs in items}
        for t in lay.tensors:  # same TensorSlot objects, now with offsets
            tdt, locs = info[id(t)]
            p.bindings.append(_Binding(t.offset, t.nbytes, tdt, tuple(t.shape), [(m, a, b) for (m, a, b, _) in locs]))
        return p

    @staticmethod
    def _install_placeholders(p: _Payload) -> None:
        p.placeholders = []
        for b in p.bindings:
            ph_t = torch.empty(b.shape, dtype=b.dtype, device="meta")
            for mod, attr, is_buf in b.locations:
                ph = ph_t if is_buf else nn.Parameter(ph_t, requires_grad=False)
                p.placeholders.append((mod, attr, is_buf, ph))
                if is_buf:
                    mod._buffers[attr] = ph
                else:
                    mod._parameters[attr] = ph

    @staticmethod
    def _views(p: _Payload, buf) -> list:
        v = p.views.get(buf.id)
        if v is None:
            v = []
            base = buf.t
            for b in p.bindings:
                t = base[b.offset : b.offset + b.nbytes].view(b.dtype).view(b.shape)
                for mod, attr, is_buf in b.locations:
                    v.append((mod, attr, is_buf, t if is_buf else nn.Parameter(t, requires_grad=False)))
            p.views[buf.id] = v
        return v

    def _bind(self, p: _Payload, buf) -> None:
        if p.bound_buf is buf:
            return
        for mod, attr, is_buf, t in self._views(p, buf):
            if is_buf:
                mod._buffers[attr] = t
            else:
                mod._parameters[attr] = t
        p.bound_buf = buf

    @staticmethod
    def _unbind(p: _Payload) -> None:
        if p.bound_buf is None:
            return
        for mod, attr, is_buf, ph in p.placeholders:
            if is_buf:
                mod._buffers[attr] = ph
            else:
                mod._parameters[attr] = ph
        p.bound_buf = None

    # ------------------------------------------------------------------ hooks
    def _install_hooks(self) -> None:
        comp = self

        def root_pre(module, args):
            comp._ensure_active()
            comp.sched.on_pass_start()
            comp.passes += 1
            if comp.settings.ram_watchdog:
                comp._watch_ram()
            if comp._tune_state:
                comp.manager.backend.reset_peak()
                comp._tune_state = 2
            if comp.settings.profiling:
                comp.manager.backend.synchronize()
            comp._pass_t0 = time.perf_counter()

        def root_post(module, args, output):
            cached = comp._fusion_cached  # served from a batched pass: no weights moved
            comp._fusion_cached = False
            if cached:
                comp.passes -= 1
            if comp.settings.profiling:
                comp.manager.backend.synchronize()
            if comp._pass_t0 is not None:
                if not cached:
                    comp.pass_times.append(time.perf_counter() - comp._pass_t0)
                comp._pass_t0 = None
            if comp._tune_state == 2 and not cached and comp._tune_ready():
                comp._tune_state = 0
                comp._autotune()
            return None

        def activate_pre(module, args):
            if not comp.active:
                comp._ensure_active()

        self.hooks.append(_register_pre(self.model, root_pre))
        self.hooks.append(self.model.register_forward_hook(root_post))
        unit_modules = set()
        for u in self.units:
            pre, post = self._unit_hooks(u)
            for mod in u.payload.modules:
                self.hooks.append(_register_pre(mod, pre))
                self.hooks.append(mod.register_forward_hook(post))
                unit_modules.add(id(mod))
        for qn, blk in self._split_roots:
            self.hooks.append(blk.register_forward_hook(_split_guard(self.name, qn)))
        for gth in self.gathers:
            for mod in gth.modules:
                self.hooks.append(mod.register_forward_pre_hook(gth.pre, with_kwargs=True))
                try:
                    self.hooks.append(mod.register_forward_hook(gth.post, with_kwargs=True, always_call=True))
                except TypeError:  # PyTorch < 2.1
                    self.hooks.append(mod.register_forward_hook(gth.post, with_kwargs=True))
                unit_modules.add(id(mod))
        if self.resident_payload is not None:
            # if a pipeline calls a sub-module directly, still make sure this model is loaded
            seen = set()
            for b in self.resident_payload.bindings:
                for mod, _, _ in b.locations:
                    if id(mod) in seen or id(mod) in unit_modules or mod is self.model:
                        continue
                    seen.add(id(mod))
                    self.hooks.append(_register_pre(mod, activate_pre))

    def _unit_hooks(self, u: Unit):
        comp = self
        p = u.payload

        def pre(module, args):
            if p.gate is not None and module is p.gate[0] and not p.gate[1]():
                p.skipped += 1  # e.g. lm_head outside generate(): its output is never read
                return
            if not comp.active:
                comp._ensure_active()
            buf = comp.sched.begin(u)
            comp._bind(p, buf)

        def post(module, args, output):
            if p.skipped and p.gate is not None and module is p.gate[0]:
                p.skipped -= 1
                return None
            buf = p.bound_buf
            streamed = u.tier != TIER_GPU
            if streamed:
                comp._unbind(p)
            comp.sched.end(u)
            if streamed and buf is not None:
                return _detach_aliases(output, buf.t)
            return None

        return pre, post

    def remove_hooks(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks = []
        fwd = self.model.__dict__.get("forward")
        if fwd is not None and (fwd is self.fusion or fwd is getattr(self, "oom_guard", None)):
            del self.model.__dict__["forward"]
        self.fusion = None

    def streams_weights(self) -> bool:
        return any(u.tier != TIER_GPU for u in self.units)

    def _tune_ready(self) -> bool:
        """Measure VRAM on a representative step: wait for the first batched step if one is coming."""
        f = self.fusion
        if f is None or not f.enabled or f.fused > 0 or not f.applicable():
            return True
        return f.pair is None and self.passes >= 4

    # ------------------------------------------------------------------ class patch
    def _patch_class(self) -> None:
        comp = self
        base = type(self.model)
        if getattr(base, "_airdiffusion_streamed", False):
            base = base.__mro__[1]
        device, dtype = self.device, self.compute_dtype

        def _ignore(self_, *args, **kwargs):
            comp._warn_to()
            return self_

        ns = {
            "device": property(lambda self_: device),
            "dtype": property(lambda self_: dtype),
            "to": _ignore,
            "cuda": _ignore,
            "cpu": _ignore,
            "half": _ignore,
            "float": _ignore,
            "bfloat16": _ignore,
            "_airdiffusion_streamed": True,
            "__module__": base.__module__,
            "__qualname__": base.__qualname__,
            "__doc__": base.__doc__,
        }
        self.model.__class__ = type(base.__name__, (base,), ns)
        self.model._airdiffusion_component = comp

    def _warn_to(self) -> None:
        if not self._warned_to:
            self._warned_to = True
            logger.info(f"{self.name}: ignoring .to()/.cuda() - airdiffusion manages where these weights live")

    # ------------------------------------------------------------------ lifecycle
    def _tune_enabled(self) -> bool:
        s = self.settings
        return bool(s.autotune) and self.manager.backend.is_cuda and self.role == ROLE_PRIMARY and self.manager.mode != "joint"

    def _recover_from_oom(self, first: bool) -> bool:
        """Free VRAM after an out-of-memory error inside a step. False if nothing is left to free."""
        be = self.manager.backend
        gpu_units = [u for u in self.units if u.tier == TIER_GPU]
        if not gpu_units and not first:
            return False
        self.sched.suspend()
        self._unbind_streamed()
        order = [self.units[i] for i in spread_order(len(self.units))]
        drop = max(1, (len(gpu_units) + 2) // 3) if gpu_units else 0
        moved = 0
        for u in reversed(order):
            if moved >= drop:
                break
            if u.tier != TIER_GPU:
                continue
            self._unbind(u.payload)
            u.payload.views.clear()
            self.sched.set_tier(u, TIER_DISK if be.unified else TIER_RAM)
            moved += 1
        self._after_retier()
        be.free_scratch()
        be.empty_cache()
        self._tune_state = 0
        self.active = False
        self._activate()
        logger.warning(
            f"{self.name}: VRAM ran out during a step - "
            + (f"moved {moved} blocks out of VRAM and" if moved else "cleared the memory cache and")
            + " ran the step again"
        )
        return True

    def _install_lm_head_gate(self) -> None:
        """Text encoders are used for their hidden states; the vocabulary projection (often
        1-2 GB, plus a huge logits tensor) is computed and thrown away. Skip it, except inside
        ``generate()`` (prompt rewriting), where logits are really needed."""
        if self.role != ROLE_SECONDARY or not self.settings.skip_unused_lm_head:
            return
        model = self.model
        get_out = getattr(model, "get_output_embeddings", None)
        gen = getattr(model, "generate", None)
        if not callable(get_out) or not callable(gen):
            return
        try:
            head = get_out()
        except Exception:  # noqa: BLE001
            return
        if not isinstance(head, nn.Linear):
            return
        comp = self
        orig_forward = head.forward

        def gated_forward(*args, **kwargs):
            if comp._generating:
                return orig_forward(*args, **kwargs)
            x = args[0] if args else next(iter(kwargs.values()))
            return x.new_zeros(tuple(x.shape[:-1]) + (0,))

        def generate(*args, **kwargs):
            comp._generating += 1
            try:
                return gen(*args, **kwargs)
            finally:
                comp._generating -= 1

        head.forward = gated_forward
        model.generate = generate
        self.lm_head_gated = True
        for u in self.units:
            if any(m is head for m in u.payload.modules):
                u.payload.gate = (head, lambda: comp._generating > 0)
        self.needs_plan = True

    def _watch_ram(self) -> None:
        """Give pinned RAM back before the PC starts swapping (other apps grew)."""
        cached = [u for u in self.units if u.tier == TIER_RAM and u.ram_buf is not None]
        if not cached:
            return
        total, avail = host_memory()
        if not total:
            return
        low = max(int(0.5 * GiB), int(0.04 * total))
        if avail >= low:
            return
        need, freed, moved = 2 * low - avail, 0, 0
        for u in reversed(cached):
            if freed >= need:
                break
            self.sched.set_tier(u, TIER_DISK)
            freed += u.ram_nbytes
            moved += 1
        self._after_retier()
        if not self._ram_warned or moved:
            self._ram_warned = True
            logger.warning(f"{self.name}: system RAM is running low - {moved} blocks ({fmt_bytes(freed)}) now stream from disk instead")

    def _autotune(self) -> None:
        """After the first step: the real activation peak is known, so use the VRAM that stayed
        free to keep more blocks resident (or give some back if it was too tight)."""
        be = self.manager.backend
        try:
            peak, now, free_now, total = be.peak_allocated(), be.allocated(), be.mem_free(), be.mem_total()
        except Exception:  # noqa: BLE001
            return
        if peak is None or now is None:
            return
        s = self.settings
        min_free = free_now - max(0, peak - now)  # VRAM never touched during the step
        keep = max(int(0.6 * GiB), int(0.08 * total))  # fragmentation, VAE, other apps
        order = [self.units[i] for i in spread_order(len(self.units))]
        moved, moved_bytes = 0, 0
        if min_free > keep:
            spare = min_free - keep
            cap = s.gb(s.vram_budget_gb)
            if cap is not None:
                spare = min(spare, max(0, cap - sum(u.nbytes for u in self.units if u.tier == TIER_GPU)))
            cands = [u for u in order if u.tier == TIER_DISK] + [u for u in order if u.tier == TIER_RAM]
            for u in cands:
                if u.nbytes > spare or (u.payload.gate is not None and len(u.payload.modules) == 1):
                    continue
                try:
                    self.sched.set_tier(u, TIER_GPU)
                except DeviceOOM:
                    break
                spare -= u.nbytes
                moved += 1
                moved_bytes += u.nbytes
            if moved and s.verbose:
                logger.info(f"{self.name}: {fmt_bytes(min_free)} of VRAM stayed free during the first step - keeping {moved} more blocks ({fmt_bytes(moved_bytes)}) in VRAM")
        elif min_free < keep // 3:
            need = keep // 2 - min_free
            for u in reversed(order):
                if need <= 0:
                    break
                if u.tier != TIER_GPU:
                    continue
                self._unbind(u.payload)
                u.payload.views.clear()
                self.sched.set_tier(u, TIER_DISK if be.unified else TIER_RAM)
                need -= u.nbytes
                moved += 1
            self._after_retier()
            be.empty_cache()
            if moved and s.verbose:
                logger.info(f"{self.name}: VRAM was nearly full during the first step - streaming {moved} more blocks to stay safe")

    def _ensure_active(self) -> None:
        if not self.active:
            self.manager.activate(self)

    def holds_cache(self) -> bool:
        return self.resident_loaded or any(u.dev_buf is not None or u.ram_buf is not None for u in self.units)

    def cache_bytes(self) -> Tuple[int, int]:
        v, r = self.sched.resident_bytes()
        if self.resident_buf is not None:
            v += self.resident_buf.nbytes
        return v, r

    def _load_resident(self) -> None:
        if self.resident_loaded:
            return
        lay = self.resident_layout
        if lay is None:
            self.resident_loaded = True
            return
        be = self.manager.backend
        reader = self.manager.reader
        dev = None
        host = be.alloc_host(lay.host_nbytes, pinned=be.is_cuda)
        try:
            reader.read_now(lay.ops, host.np, direct=reader.can_direct(host.np))
            dev = be.alloc_device(lay.nbytes)
            ev = be.h2d(dev, host, lay, None)
            be.event_sync(ev)
        except BaseException:
            if dev is not None:
                be.free_device(dev)
            raise
        finally:
            be.free_host(host)
        self.resident_buf = dev
        self._bind(self.resident_payload, dev)
        self.resident_loaded = True

    def _free_resident(self) -> None:
        if self.resident_payload is not None:
            self._unbind(self.resident_payload)
            self.resident_payload.views.clear()
        if self.resident_buf is not None:
            self.manager.backend.free_device(self.resident_buf)
            self.resident_buf = None
        self.resident_loaded = False

    def _scratch_need(self) -> int:
        n = max((u.layout.scratch_bytes for u in self.units), default=0)
        if self.resident_layout is not None:
            n = max(n, self.resident_layout.scratch_bytes)
        return n

    def _plan(self, log: bool = True) -> None:
        s = self.settings
        be = self.manager.backend
        sizes = [u.nbytes for u in self.units]
        host_sizes = [u.host_nbytes for u in self.units]  # raw file bytes (disk reads, staging)
        ram_sizes = [u.ram_nbytes for u in self.units]  # what a RAM copy costs (converted once if smaller)
        self.needs_plan = False
        if not sizes:
            return
        max_unit = max(sizes)
        max_host = max(host_sizes)
        share, extra_v, extra_r = self.manager.plan_context(self)
        ram_total, ram_avail = host_memory()
        ram_res = s.ram_reserve(ram_total)
        # a skipped lm_head is only needed inside generate(); a tied table is also the embedding
        never = [u.payload.gate is not None and len(u.payload.modules) == 1 for u in self.units]
        if not be.unified:
            vram_free = be.mem_free()
            common = dict(
                ram_total=ram_total,
                max_stream_unit=max_unit,
                max_host_unit=max_host,
                scratch_bytes=self._scratch_need(),
                resident_bytes=0,
                vram_reserve=s.vram_reserve(be.mem_total()),
                ram_reserve=ram_res,
                num_slots=s.num_slots,
                num_staging=s.num_staging,
                vram_cap=s.gb(s.vram_budget_gb),
                ram_cap=s.gb(s.ram_budget_gb),
                ram_fraction=s.ram_fraction,
            )
            now = auto_budgets(vram_free=vram_free, ram_available=ram_avail, **common)
            pool = auto_budgets(vram_free=vram_free + extra_v, ram_available=ram_avail + extra_r, **common)
            gpu_budget = min(int(pool.gpu_weights * share), now.gpu_weights)
            ram_budget = min(int(pool.ram_cache * share), now.ram_cache)
            allow_gpu = self.role == ROLE_PRIMARY or s.cache_secondary_in_vram
            tiers = plan_tiers(sizes, gpu_budget, ram_budget, allow_gpu=allow_gpu, allow_ram=True, host_sizes=ram_sizes, never_called=never)
        else:
            # CPU / Apple unified memory: "device" memory is system RAM, a RAM tier would be a 2nd copy
            budget = ram_avail - ram_res - s.num_slots * max_unit - s.num_staging * max_host
            cap = s.gb(s.vram_budget_gb) if s.vram_budget_gb is not None else s.gb(s.ram_budget_gb)
            if cap is not None:
                budget = min(budget, cap)
            ram_budget = 0
            tiers = plan_tiers(sizes, int(max(0, budget) * share), 0, allow_gpu=True, allow_ram=False, host_sizes=ram_sizes, never_called=never)
        self.sched.assign_tiers(tiers)
        self._after_retier()
        # Disk-tier blocks are re-read every pass. If they cannot stay in the OS file cache anyway,
        # read them unbuffered: the SSD DMAs straight into pinned memory, with no CPU copy at all.
        disk_bytes = sum(h for h, t in zip(host_sizes, tiers) if t == TIER_DISK)
        spare_cache = ram_avail - ram_budget - s.num_staging * max_host - ram_res
        self.sched.direct_disk = bool(s.direct_io) and disk_bytes > max(0, spare_cache) // 2
        self._tune_state = 1 if self._tune_enabled() else 0
        if s.verbose and log:
            msg = summarize(sizes, tiers).describe(fmt_bytes)
            if disk_bytes and self.sched.direct_disk:
                msg += " (unbuffered reads)"
            logger.info(f"{self.name}: {msg}")

    def _after_retier(self) -> None:
        """Slot buffers were reallocated: cached views of the old ones must go (they pin VRAM)."""
        if self.sched.slots_changed:
            self.sched.slots_changed = False
            for u in self.units:
                if u.tier != TIER_GPU:
                    self._unbind(u.payload)
                    u.payload.views.clear()

    def _activate(self) -> None:
        self._load_resident()
        if self.needs_plan:
            self._plan()
        attempts = 0
        while True:
            try:
                self.sched.prepare()
                self.manager.backend.reserve_scratch(self._scratch_need())
                break
            except DeviceOOM:
                attempts += 1
                gpu_units = [u for u in self.units if u.tier == TIER_GPU]
                if attempts > 6 or not gpu_units:
                    raise
                drop = max(1, len(gpu_units) // 3)
                tiers = self.sched.tiers
                for u in gpu_units[-drop:]:
                    self._unbind(u.payload)
                    u.payload.views.clear()
                    tiers[u.idx] = TIER_DISK if self.manager.backend.unified else TIER_RAM
                self.sched.suspend()
                self._unbind_streamed()
                self.sched.assign_tiers(tiers)
                self._after_retier()
                self.manager.backend.empty_cache()
                logger.warning(f"{self.name}: VRAM was tighter than planned; moved {drop} blocks out of VRAM")
        self.active = True

    def _unbind_streamed(self) -> None:
        for u in self.units:
            if u.tier != TIER_GPU or u.dev_buf is None:
                self._unbind(u.payload)
                u.payload.views.clear()

    def _suspend(self) -> None:
        if self.role == ROLE_SECONDARY:
            self._release()
            return
        self.sched.suspend()
        self._unbind_streamed()
        self.active = False

    def _drop_vram(self) -> None:
        if self.active:
            self._suspend()
        for u in self.units:
            if u.tier == TIER_GPU:
                self._unbind(u.payload)
                u.payload.views.clear()
                self.sched.set_tier(u, TIER_DISK)
                self.needs_plan = True

    def _release(self) -> None:
        self.sched.release()
        for u in self.units:
            self._unbind(u.payload)
            u.payload.views.clear()
        self._free_resident()
        self.active = False
        self.needs_plan = True

    def preload(self) -> None:
        """Fill the VRAM and RAM caches now (otherwise this happens during the first step)."""
        self._ensure_active()
        self.sched.preload()

    # ------------------------------------------------------------------ reporting
    def describe(self) -> str:
        sizes = [u.nbytes for u in self.units]
        if not sizes:
            return f"{self.name}: nothing to stream"
        provisional = self.needs_plan and not self.active
        if provisional:  # show the plan for the memory free right now; it is redone when the model runs
            self._plan(log=False)
            self.needs_plan = True
        extra = []
        if self.split_blocks:
            extra.append(f"{self.split_blocks} big blocks streamed in pieces")
        if self.gathers:
            extra.append("token table read row by row")
        if self.lm_head_gated:
            extra.append("unused lm_head skipped")
        txt = summarize(sizes, self.sched.tiers).describe(fmt_bytes)
        return f"{self.name}: {txt}" + (f" [{'; '.join(extra)}]" if extra else "")

    def stats(self) -> dict:
        d = self.sched.stats.snapshot()
        d["name"] = self.name
        tiers = self.sched.tiers
        d["tiers"] = {t: tiers.count(t) for t in (TIER_GPU, TIER_RAM, TIER_DISK)}
        d["passes"] = self.passes
        if self.pass_times:
            d["avg_pass_s"] = sum(self.pass_times) / len(self.pass_times)
            d["last_pass_s"] = self.pass_times[-1]
        f = self.fusion
        if f is not None:
            d["guidance_batched_steps"] = f.fused
            if f.reason:
                d["guidance_batching"] = f"off: {f.reason}"
        if self.gathers:
            d["token_rows_read"] = sum(g.rows_read for g in self.gathers)
        if self.split_blocks:
            d["split_blocks"] = self.split_blocks
        return d


def _register_pre(module: nn.Module, fn):
    try:
        return module.register_forward_pre_hook(fn, prepend=True)
    except TypeError:  # torch < 2.0
        return module.register_forward_pre_hook(fn)


def _detach_aliases(output, slot_tensor: Optional[torch.Tensor]):
    """If a block returns a view of its own weights, copy it before the slot is reused."""
    if slot_tensor is None:
        return None
    try:
        sptr = slot_tensor.untyped_storage().data_ptr()
    except Exception:  # noqa: BLE001
        return None

    def aliased(x) -> bool:
        if not isinstance(x, torch.Tensor):
            return False
        try:
            return x.untyped_storage().data_ptr() == sptr
        except Exception:  # noqa: BLE001
            return False

    if isinstance(output, torch.Tensor):
        return output.clone() if aliased(output) else None
    if isinstance(output, (tuple, list)) and any(aliased(x) for x in output):
        items = [x.clone() if aliased(x) else x for x in output]
        return items if isinstance(output, list) else tuple(items)
    return None


# --------------------------------------------------------------------------------------- manager
class StreamManager:
    """Owns the backend/reader and decides which component may hold memory at a time.

    * Only one component computes at a time.
    * Denoisers ("primary") keep their VRAM/RAM caches while a text encoder runs; the text encoder
      plans with whatever is left and gives everything back when it is done.
    * If two primaries alternate every step (e.g. ControlNet + transformer), both stay cached with
      budgets split by size. If they alternate rarely (Wan 2.2 high/low-noise experts), the inactive
      one is released so the active one gets the whole budget.
    """

    def __init__(self, settings: Optional[StreamSettings] = None):
        self.settings = settings or StreamSettings()
        dev = str(self.settings.device or "auto")
        if dev == "auto":
            dev = default_device()
        elif dev.startswith("cuda") and not torch.cuda.is_available():
            alt = default_device()
            logger.warning(f"CUDA is not available in this PyTorch build - using {alt}" + (" (very slow, but it works)" if alt == "cpu" else ""))
            dev = alt
        self.settings.device = dev
        self._disk_checked = False
        self.backend = TorchBackend(dev, pin_memory=self.settings.pin_memory)
        self.reader = RangeReader(self.settings.io_threads)
        self.components: List[StreamedComponent] = []
        self.active: Optional[StreamedComponent] = None
        self.mode = "exclusive"
        self._switches: deque = deque(maxlen=32)

    def register(self, comp: StreamedComponent) -> None:
        self.components.append(comp)
        if not self._disk_checked and comp.units:
            self._disk_checked = True
            from .utils import is_rotational

            if is_rotational(comp.units[0].layout.ops[0].path if comp.units[0].layout.ops else "") is True:
                self.reader.set_threads(1)  # parallel reads make a hard disk seek back and forth
                logger.warning("the model is on a spinning hard disk: reading sequentially. An SSD makes streaming many times faster.")

    def plan_context(self, comp: StreamedComponent) -> Tuple[float, int, int]:
        """(budget share, VRAM held by other primaries, RAM held by other primaries)."""
        if comp.role != ROLE_PRIMARY or self.mode != "joint":
            return 1.0, 0, 0
        prims = [c for c in self.components if c.role == ROLE_PRIMARY and c.total_bytes > 0]
        total = sum(c.total_bytes for c in prims) or 1
        held_v = held_r = 0
        for c in prims:
            if c is not comp:
                v, r = c.cache_bytes()
                held_v += v
                held_r += r
        return comp.total_bytes / total, held_v, held_r

    def _note_switch(self) -> None:
        now = time.time()
        self._switches.append(now)
        if self.mode == "exclusive" and sum(1 for t in self._switches if now - t < 180) >= 6:
            logger.info("two large models alternate every step - keeping both cached with split budgets")
            self.mode = "joint"

    def activate(self, comp: StreamedComponent) -> None:
        if self.active is comp and comp.active:
            return
        prev = self.active
        if prev is not None and prev is not comp and prev.active:
            prev._suspend()
            if prev.role == ROLE_SECONDARY:
                self.backend.empty_cache()  # hand a clean allocator to the next model
        if comp.role == ROLE_PRIMARY:
            others = [c for c in self.components if c is not comp and c.role == ROLE_PRIMARY and c.holds_cache()]
            if others:
                self._note_switch()
                if self.mode == "exclusive":
                    for c in others:
                        c._release()
                elif comp.needs_plan:
                    for c in others:  # re-plan everybody with split budgets
                        c._release()
                self.backend.empty_cache()
        self.active = comp
        try:
            comp._activate()
        except DeviceOOM:
            logger.warning(f"{comp.name}: out of VRAM while loading - freeing other models and retrying")
            for c in self.components:
                if c is not comp:
                    c._release()
            comp._release()
            self.backend.empty_cache()
            comp._activate()

    def suspend_active(self) -> None:
        """Free the active denoiser's streaming buffers (e.g. before the VAE runs); caches stay."""
        if self.active is not None and self.active.active and self.active.role == ROLE_PRIMARY:
            self.active._suspend()
            self.active = None
            self.backend.free_scratch()
            self.backend.empty_cache()

    def drop_vram_caches(self) -> None:
        """Free every VRAM-cached block of every streamed model (e.g. so a big VAE decode fits).
        RAM caches stay; the models re-plan (and refill VRAM) the next time they run."""
        for c in self.components:
            c._drop_vram()
        self.active = None
        self.backend.free_scratch()
        self.backend.empty_cache()

    def release_all(self) -> None:
        for c in self.components:
            c._release()
        self.active = None
        self.backend.free_scratch()
        self.backend.empty_cache()

    def after_oom(self) -> None:
        """Called after a CUDA OOM during generation: keep more VRAM free and re-plan."""
        cur = self.settings.vram_reserve(self.backend.mem_total()) / GiB
        self.settings.vram_reserve_gb = cur + 1.5
        for c in self.components:
            c._tune_state = 0  # the measurement was too optimistic; stay with the safer plan
        logger.warning(f"keeping {self.settings.vram_reserve_gb:.1f} GB of VRAM free for activations from now on")
        self.release_all()

    def close(self) -> None:
        self.release_all()
        self.reader.close()
