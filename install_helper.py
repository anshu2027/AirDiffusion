"""Helper for install.bat / install.sh (standard library only).

    python install_helper.py torch-candidates   -> PyTorch wheel indexes to try, best first ("<url> <kind>")
    python install_helper.py check <kind>       -> exit 0 if the installed PyTorch can use that hardware
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

BASE = "https://download.pytorch.org/whl/"


def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return out.stdout if out.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def nvidia():
    """(compute capability, driver major) of the first NVIDIA GPU, or None."""
    if not shutil.which("nvidia-smi"):
        return None
    line = _run(["nvidia-smi", "--query-gpu=compute_cap,driver_version", "--format=csv,noheader"]).strip().splitlines()
    cc, drv = 0.0, 0
    if line:
        parts = [p.strip() for p in line[0].split(",")]
        try:
            cc = float(parts[0])
        except (ValueError, IndexError):
            cc = 0.0
        try:
            drv = int(parts[1].split(".")[0])
        except (ValueError, IndexError):
            drv = 0
    else:  # very old driver: no compute_cap query
        if not _run(["nvidia-smi", "-L"]).strip():
            return None
    return cc, drv


def windows_gpu_names():
    out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"])
    if not out:
        out = _run(["wmic", "path", "win32_VideoController", "get", "name"])
    return out.lower()


def candidates():
    if sys.platform == "darwin":
        return [("pypi", "mps" if platform.machine() == "arm64" else "cpu")]
    nv = nvidia()
    out = []
    if nv is not None:
        cc, drv = nv
        if drv >= 580 and (cc == 0 or cc >= 7.5):
            out.append("cu130")
        if drv >= 570 and (cc == 0 or cc >= 7.0):
            out.append("cu128")
        out += ["cu126", "cu124", "cu118"]
        if cc and cc < 7.0:  # Pascal / Maxwell: newest builds dropped them
            out = [c for c in out if c not in ("cu130", "cu128")]
        return [(BASE + c, "cuda") for c in dict.fromkeys(out)] + [(BASE + "cpu", "cpu")]
    if sys.platform.startswith("linux") and os.path.exists("/dev/kfd"):
        return [(BASE + r, "rocm") for r in ("rocm7.1", "rocm7.0", "rocm6.4", "rocm6.3")] + [(BASE + "cpu", "cpu")]
    names = windows_gpu_names() if sys.platform == "win32" else _run(["sh", "-c", "lspci 2>/dev/null | grep -i -E 'vga|display|3d'"]).lower()
    if "arc" in names and "intel" in names:
        return [(BASE + "xpu", "xpu"), (BASE + "cpu", "cpu")]
    return [(BASE + "cpu", "cpu")]


def check(kind: str) -> int:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        print(f"PyTorch does not import: {e}")
        return 1
    ok = True
    if kind in ("cuda", "rocm"):
        ok = torch.cuda.is_available()
        if ok:
            torch.zeros(1, device="cuda").add_(1)  # a real kernel launch, not just a device count
            print(f"PyTorch {torch.__version__} sees {torch.cuda.get_device_name(0)}")
    elif kind == "xpu":
        ok = hasattr(torch, "xpu") and torch.xpu.is_available()
    elif kind == "mps":
        ok = torch.backends.mps.is_available()
    if not ok:
        print(f"PyTorch {torch.__version__} cannot use the {kind} device with this build/driver")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "torch-candidates":
        for url, kind in candidates():
            print(url, kind)
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2]))
    print(__doc__)
    sys.exit(2)
