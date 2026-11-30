"""Dry-run planning (torch-free): how would a model be placed on a given machine?

Reads only safetensors headers (locally, or over HTTP range requests for Hub repos), groups the
tensors into blocks the same way the streaming engine does, and prints the VRAM / RAM / disk split
plus the I/O each denoising pass needs. Nothing is downloaded or loaded.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .planner import TIER_DISK, TIER_GPU, TIER_RAM, auto_budgets, plan_tiers, summarize
from .st_index import TensorRecord, index_folder
from .utils import GiB, MiB, fmt_bytes, host_memory

_BLOCK_RE = re.compile(r"^(.*?\.\d+)\.")
_PRIMARY = ("transformer", "unet", "prior", "controlnet", "decoder", "denoiser")


@dataclass
class ComponentInfo:
    name: str
    class_name: str
    total: int
    blocks: List[Tuple[str, int]]
    resident: int

    @property
    def primary(self) -> bool:
        return self.name.lower().startswith(_PRIMARY)


def group_blocks(records: Dict[str, TensorRecord], big_leaf: int = 64 * MiB, min_unit: int = 4 * MiB) -> Tuple[List[Tuple[str, int]], int]:
    blocks: Dict[str, int] = {}
    order: List[str] = []
    resident = 0
    for name in sorted(records, key=lambda n: (records[n].path, records[n].offset)):
        r = records[name]
        m = _BLOCK_RE.match(name)
        key = m.group(1) if m else (name.rsplit(".", 1)[0] if r.nbytes >= big_leaf else None)
        if key is None:
            resident += r.nbytes
            continue
        if key not in blocks:
            blocks[key] = 0
            order.append(key)
        blocks[key] += r.nbytes
    out = []
    for k in order:
        if blocks[k] < min_unit:
            resident += blocks[k]
        else:
            out.append((k, blocks[k]))

    def natural(s):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s[0])]

    out.sort(key=natural)
    return out, resident


def _single_file_components(path: str, token: Optional[str], base: Optional[str]) -> Tuple[str, List[ComponentInfo]]:
    from .singlefile import check_single_file, infer_base

    recs = check_single_file(path)
    base = base or infer_base(path, recs)
    others: List[ComponentInfo] = []
    pipe_cls, name = "single file", "transformer"
    if base:
        try:
            pipe_cls, others = gather_components(base, token=token)
        except Exception:  # noqa: BLE001 - offline: plan the file alone
            others = []
        prim = [c for c in others if c.primary]
        if prim:
            name = prim[0].name
            others = [c for c in others if c.name != name]
    if not any(name.lower().startswith(p) for p in _PRIMARY):
        name = "transformer"
    blocks, res = group_blocks(recs)
    label = f"{name} <- {os.path.basename(path)}"
    comp = ComponentInfo(label, base or "?", sum(r.nbytes for r in recs.values()), blocks, res)
    return pipe_cls, [comp] + others


def gather_components(model: str, token: Optional[str] = None, base: Optional[str] = None) -> Tuple[str, List[ComponentInfo]]:
    """Return (pipeline class, components) for a local folder, a Hub repo id or a single file."""
    from .singlefile import looks_like_single_file

    if looks_like_single_file(model):
        return _single_file_components(model, token, base)
    comps: List[ComponentInfo] = []
    if os.path.isdir(model):
        idx_path = os.path.join(model, "model_index.json")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                index = json.load(f)
            for name, spec in index.items():
                if name.startswith("_") or not isinstance(spec, list) or spec[0] is None:
                    continue
                folder = os.path.join(model, name)
                if not os.path.isdir(folder):
                    continue
                try:
                    recs = index_folder(folder)
                except FileNotFoundError:
                    continue
                blocks, res = group_blocks(recs)
                comps.append(ComponentInfo(name, spec[1], sum(r.nbytes for r in recs.values()), blocks, res))
            return index.get("_class_name", "?"), comps
        recs = index_folder(model)
        blocks, res = group_blocks(recs)
        return "model", [ComponentInfo(os.path.basename(model.rstrip("/\\")), "?", sum(r.nbytes for r in recs.values()), blocks, res)]

    from .hub import remote_json, remote_safetensors_index

    index = remote_json(model, "model_index.json", token=token) or {}
    by_sub = remote_safetensors_index(model, token=token)
    for sub, recs in sorted(by_sub.items()):
        if index and (sub == "" or sub not in index):
            continue  # root-level single-file duplicates of pipeline repos are not used
        # drop variant duplicates (x.fp16.safetensors next to x.safetensors)
        paths = {r.path for r in recs.values()}
        if any(".fp16." in p for p in paths) and any(".fp16." not in p for p in paths):
            recs = {k: r for k, r in recs.items() if ".fp16." not in r.path}
        blocks, res = group_blocks(recs)
        cls = index.get(sub, [None, "?"])[1] if index else "?"
        comps.append(ComponentInfo(sub or model, cls, sum(r.nbytes for r in recs.values()), blocks, res))
    return index.get("_class_name", "model"), comps


def detect_vram_gb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / GiB
    except Exception:  # noqa: BLE001
        pass
    try:
        import subprocess

        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return float(out.stdout.strip().splitlines()[0]) / 1024.0
    except Exception:  # noqa: BLE001
        pass
    return None


def plan_report(
    model: str,
    vram_gb: Optional[float] = None,
    ram_gb: Optional[float] = None,
    vram_reserve_gb: Optional[float] = None,
    ram_reserve_gb: Optional[float] = None,
    disk_gbps: float = 3.0,
    pcie_gbps: float = 20.0,
    token: Optional[str] = None,
    base: Optional[str] = None,
) -> str:
    pipe_cls, comps = gather_components(model, token=token, base=base)
    if vram_gb is None:
        vram_gb = detect_vram_gb() or 12.0
    if ram_gb is None:
        tot, _ = host_memory()
        ram_gb = tot / GiB if tot else 32.0
    vram_free = int(vram_gb * GiB * 0.94)  # driver / desktop / CUDA context
    ram_total = int(ram_gb * GiB)
    vres = int(vram_reserve_gb * GiB) if vram_reserve_gb is not None else int(min(3 * GiB, max(0.75 * GiB, 0.2 * vram_gb * GiB)))
    rres = int(ram_reserve_gb * GiB) if ram_reserve_gb is not None else int(min(6 * GiB, max(2.5 * GiB, 0.2 * ram_total)))
    ram_avail = int(ram_total * 0.8)
    lines = [f"{model}  ({pipe_cls})", f"machine: {vram_gb:.1f} GB VRAM, {ram_gb:.1f} GB RAM; assumed SSD {disk_gbps:g} GB/s", ""]
    grand = 0
    for c in comps:
        grand += c.total
        sizes = [b for _, b in c.blocks]
        lines.append(f"[{c.name}] {c.class_name}: {fmt_bytes(c.total)} in {len(sizes)} blocks (largest {fmt_bytes(max(sizes) if sizes else 0)}), {fmt_bytes(c.resident)} small weights kept on GPU")
        if not sizes or c.total < 1 * GiB:
            lines.append("    small enough to load normally" if c.total < GiB else "")
            continue
        b = auto_budgets(
            vram_free=vram_free - c.resident,
            ram_total=ram_total,
            ram_available=ram_avail,
            max_stream_unit=max(sizes),
            resident_bytes=0,
            vram_reserve=vres,
            ram_reserve=rres,
            num_slots=2,
            num_staging=3,
        )
        tiers = plan_tiers(sizes, b.gpu_weights, b.ram_cache)
        s = summarize(sizes, tiers)
        lines.append("    " + s.describe(fmt_bytes))
        h2d = s.ram_bytes + s.disk_bytes
        if c.primary:
            lines.append(
                f"    per denoising pass: {fmt_bytes(s.disk_bytes)} from SSD (>= {s.disk_bytes / (disk_gbps * GiB):.1f}s if not hidden "
                f"behind compute), {fmt_bytes(h2d)} over PCIe (>= {h2d / (pcie_gbps * GiB):.2f}s, overlapped with compute)"
            )
            if s.disk_bytes == 0:
                lines.append("    -> no SSD traffic after the first step: expect close to normal GPU speed")
        else:
            lines.append(f"    runs once per new prompt: ~{c.total / (disk_gbps * GiB):.0f}s the first time (SSD bound), cached prompts are free")
    lines.append("")
    lines.append(f"total weights: {fmt_bytes(grand)}  (disk space needed: same; no extra copy is made)")
    return "\n".join(l for l in lines if l is not None)
