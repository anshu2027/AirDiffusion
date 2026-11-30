"""Small torch-free helpers: sizes, logging and host-memory queries."""

from __future__ import annotations

import logging
import os

# Everything runs locally: no usage telemetry from the Hugging Face libraries.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
import sys

GiB = 1024 ** 3
MiB = 1024 ** 2

logger = logging.getLogger("airdiffusion")
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("[airdiffusion] %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def set_verbose(verbose: bool) -> None:
    logger.setLevel(logging.INFO if verbose else logging.WARNING)


def fmt_bytes(n: float) -> str:
    """Human readable size using 1024-based units (what Task Manager / nvidia-smi show)."""
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            if unit in ("B", "KB"):
                return f"{n:.0f} {unit}"
            return f"{n:.2f} {unit}" if unit != "MB" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TB"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def host_memory() -> tuple[int, int]:
    """Return (total_bytes, available_bytes) of system RAM. Works without psutil."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k.strip()] = int(v.strip().split()[0]) * 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            return total, avail
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
        except Exception:
            pass
    return 0, 0


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


_VIRTUAL_DISK_WORDS = ("qemu", "virtual", "vmware", "vbox", "msft", "xen", "google", "amazon", "0x1af4")


def is_rotational(path: str, _sys: str = "/sys"):
    """True if ``path`` is on a spinning hard disk, False for SSD/NVMe, None if unknown (Linux only).

    Virtual disks (VMs, WSL2, cloud) are reported as unknown: their "rotational" flag says nothing
    about the real drive behind them (virtio disks often claim to spin even on NVMe)."""
    try:
        st = os.stat(path)
        major, minor = os.major(st.st_dev), os.minor(st.st_dev)
        base = os.path.realpath(f"{_sys}/dev/block/{major}:{minor}")
        disk = base if os.path.exists(os.path.join(base, "queue")) else os.path.dirname(base)
        name = os.path.basename(disk)
        if name.startswith(("vd", "xvd")) or "/virtio" in disk:
            return None
        for attr in ("device/vendor", "device/model"):
            try:
                with open(os.path.join(disk, attr)) as fh:
                    text = fh.read().lower()
                if any(w in text for w in _VIRTUAL_DISK_WORDS):
                    return None
            except OSError:
                pass
        cand = os.path.join(disk, "queue", "rotational")
        if os.path.exists(cand):
            with open(cand) as f:
                return f.read().strip() == "1"
    except Exception:  # noqa: BLE001
        pass
    return None


def hf_cache_dir() -> str:
    try:
        from huggingface_hub import constants

        return str(constants.HF_HUB_CACHE)
    except Exception:  # noqa: BLE001
        home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        return os.path.join(home, "hub")
