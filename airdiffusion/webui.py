"""A small local web UI (Python standard library only - no extra installs, nothing online).

    python -m airdiffusion ui            # opens http://127.0.0.1:7860 in your browser

Security: it listens on 127.0.0.1 only, every request needs a random per-session token (the
browser gets it once from the link that is printed / opened), POSTs need it in a header (so other
web sites cannot drive it), and the Host header is checked (blocks DNS-rebinding attacks). The page
loads nothing from the internet (its Content-Security-Policy forbids it).

The page itself lives in webui.html next to this file.
"""

from __future__ import annotations

import base64
import binascii
import gc
import hmac
import html
import io
import json
import logging
import math
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__
from .presets import PRESETS, model_page, preset_for
from .utils import fmt_bytes, host_memory, logger

MAX_BODY = 160 * 1024 * 1024  # up to MAX_REFS reference images arrive base64-encoded in JSON
MAX_REFS = 10  # reference images per request
MAX_SIDE = 4096  # largest width / height accepted
MAX_PIXELS = 64_000_000  # largest reference image accepted
MAX_SEED = 2**53 - 1 - 16  # seeds stay exact in JavaScript, and seed + image index still fits
MAX_COUNT = 16  # images per Generate
DTYPES = ("auto", "bf16", "fp16", "fp32")
MEMORY_KEYS = {
    "vram_budget_gb": "VRAM limit",
    "vram_reserve_gb": "VRAM kept free",
    "ram_budget_gb": "RAM limit",
    "ram_reserve_gb": "RAM kept free",
}
OUTPUT_EXT = (".png", ".mp4")
THUMB_SIDE = 192
PAGE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webui.html")
CSP = (
    "default-src 'self'; img-src 'self' data: blob:; media-src 'self'; style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)


def page_html() -> str:
    try:
        with open(PAGE_FILE, encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        return (
            "<!doctype html><meta charset=utf-8><title>airdiffusion</title>"
            f"<p>The page file could not be read ({html.escape(str(e))}). Reinstall airdiffusion.</p>"
        )


class _LogTap(logging.Handler):
    def __init__(self, lines: deque):
        super().__init__(logging.INFO)
        self.lines = lines
        self.count = 0

    def emit(self, record):
        try:
            level = "ERROR " if record.levelno >= logging.ERROR else "WARNING " if record.levelno >= logging.WARNING else ""
            self.lines.append(time.strftime("%H:%M:%S ") + level + record.getMessage())
            self.count += 1
        except Exception:  # noqa: BLE001
            pass


def _png_info(path: str) -> dict:
    """seed / prompt / seconds from the metadata airdiffusion writes into its PNGs (else {})."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            raw = im.info.get("parameters")
        meta = json.loads(raw) if raw else {}
        if not isinstance(meta, dict):
            return {}
        out = {"seed": meta.get("seed"), "seconds": meta.get("seconds"), "prompt": str(meta.get("prompt") or "")[:4000]}
        return {k: v for k, v in out.items() if v not in (None, "")}
    except Exception:  # noqa: BLE001 - not ours, damaged, or no Pillow: no details
        return {}


def _friendly(e: BaseException) -> str:
    text = f"{type(e).__name__}: {e}"
    low = text.lower()
    if "out of memory" in low and ("cuda" in low or "hip" in low or "outofmemory" in low.replace(" ", "")):
        return text + "\n\nThe GPU ran out of memory. Try a smaller image size or fewer reference images, or raise \"VRAM kept free\" in Model options and load the model again."
    if isinstance(e, MemoryError):
        return text + "\n\nThe computer ran out of RAM. Close other programs, or set \"RAM limit\" in Model options and load the model again."
    if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
        return text + "\n\nThe disk is full. Free some space and try again."
    return text


def _number(req: dict, key: str, lo: float, hi: float, label: str, kind: Callable = float):
    v = req.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, bool):
        raise ValueError(f"{label} must be a number")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number") from None
    if not math.isfinite(f):
        raise ValueError(f"{label} must be a number")
    if kind is int:
        if f != int(f):
            raise ValueError(f"{label} must be a whole number")
        f = int(f)
    if f < lo or f > hi:
        raise ValueError(f"{label} must be between {lo:g} and {hi:g}")
    return f


class App:
    def __init__(self, out_dir: str):
        self.out_dir = os.path.abspath(out_dir)
        os.makedirs(self.out_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.pipe = None
        self.model_id: Optional[str] = None  # diffusers repo (presets)
        self.source: Optional[str] = None  # what was loaded, for display / image metadata
        self.model_input: Optional[str] = None  # what the user typed
        self.task: Optional[str] = None  # "loading" | "generating" | "unloading" | None
        self.task_t0 = 0.0
        self.progress = (0, 0)
        self.job: Optional[dict] = None
        self.error: Optional[str] = None
        self.error_n = 0
        self.stop = False
        self.log: deque = deque(maxlen=300)
        self.recent: deque = deque(maxlen=60)
        self._tap = _LogTap(self.log)
        logger.addHandler(self._tap)
        self._cache: dict = {}
        self._gpu: Optional[dict] = None
        self._gpu_started = False
        self._thumbs: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._thumb_lock = threading.Lock()
        self._load_recent()

    def _load_recent(self) -> None:
        try:
            entries = [
                e for e in os.scandir(self.out_dir)
                if e.is_file() and e.name.lower().endswith(OUTPUT_EXT) and not e.name.startswith(".")
            ]
            entries.sort(key=lambda e: (e.stat().st_mtime, e.name))
        except OSError:
            entries = []
        for e in entries[-24:]:
            item = {"name": e.name, "seed": None, "seconds": None, "prompt": ""}
            if e.name.lower().endswith(".png"):
                item.update(_png_info(e.path))
            self.recent.append(item)

    # ---------------------------------------------------------------- background tasks
    def _start(self, task: str, fn) -> Optional[str]:
        with self.lock:
            if self.task is not None:
                return f"busy ({self.task}) - wait until it has finished"
            self.task, self.error, self.stop, self.progress, self.job = task, None, False, (0, 0), None
            self.task_t0 = time.time()

        def runner():
            try:
                fn()
            except BaseException as e:  # noqa: BLE001 - report everything to the page
                self.error = _friendly(e)
                self.error_n += 1
                self.log.append(time.strftime("%H:%M:%S ") + "ERROR " + f"{type(e).__name__}: {e}")
                logger.debug(traceback.format_exc())
            finally:
                self.job = None
                self.task = None

        threading.Thread(target=runner, daemon=True, name=f"airdiffusion-{task}").start()
        return None

    def _drop_pipe(self) -> None:
        old, self.pipe = self.pipe, None
        self.model_id, self.source, self.model_input = None, None, None
        if old is not None:
            old.close()
            del old
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def load(self, model: str, dtype: str = "auto", base: Optional[str] = None, memory: Optional[dict] = None) -> Optional[str]:
        model = (model or "").strip().strip('"').strip()
        base = (base or "").strip().strip('"').strip() or None
        if not model:
            return "enter a model: a Hugging Face id, a model folder, or a .safetensors file"
        dtype = (dtype or "auto").strip().lower()
        if dtype not in DTYPES:
            return f"unknown precision {dtype!r} - use one of: {', '.join(DTYPES)}"
        mem = {}
        for key, label in MEMORY_KEYS.items():
            try:
                v = _number(memory or {}, key, 0, 4096, f"{label} (GB)")
            except ValueError as e:
                return str(e)
            if v is not None:
                mem[key] = v
        if base is not None and not os.path.isfile(model):
            return "the base model is only used with a single .safetensors file - clear it for model folders and Hub ids"

        def work():
            from .pipeline import AirPipeline

            if self.pipe is not None:
                logger.info("unloading the previous model")
                self._drop_pipe()
            logger.info(f"loading {model} (the first time this can take a while - downloads show their progress in the console window)")
            pipe = AirPipeline.from_pretrained(model, dtype=dtype, base=base, **mem)
            self.pipe = pipe
            self.model_id, self.source, self.model_input = pipe.model_id, pipe.source, model
            logger.info(pipe.plan())
            logger.info("ready - write a prompt and press Generate")

        return self._start("loading", work)

    def unload(self) -> Optional[str]:
        def work():
            self._drop_pipe()
            logger.info("model unloaded - its memory is free again")

        return self._start("unloading", work)

    def _short_name(self) -> str:
        name = (self.source or self.model_id or "this model").replace("\\", "/").rstrip("/")
        return name.split("/")[-1] or name

    def _decode_image(self, data) -> "object":
        from PIL import Image, ImageOps

        s = str(data or "")
        if s.startswith("data:"):
            head, _, s = s.partition(",")
            if ";base64" not in head:
                raise ValueError("it is not base64 data")
        try:
            raw = base64.b64decode(s, validate=False)
        except (binascii.Error, ValueError):
            raise ValueError("it could not be decoded") from None
        if not raw:
            raise ValueError("it is empty")
        try:
            img = Image.open(io.BytesIO(raw))
            if img.width * img.height > MAX_PIXELS:
                raise ValueError(f"it is too large ({img.width}x{img.height}); use at most 64 megapixels")
            img.load()
            img = ImageOps.exif_transpose(img)  # phone photos: apply the rotation the browser showed
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"it is not a readable image ({type(e).__name__})") from None
        has_alpha = "A" in img.getbands() or (img.mode == "P" and "transparency" in img.info)
        keep_alpha = has_alpha and type(getattr(self.pipe, "pipe", self.pipe)).__name__.startswith("QwenImage21")
        return img.convert("RGBA" if keep_alpha else "RGB")  # Qwen-Image-2.1 edits transparency

    def generate(self, req: dict) -> Optional[str]:
        if self.pipe is None:
            return "load a model first"
        prompt = req.get("prompt")
        prompt = prompt if isinstance(prompt, str) else ""
        if not prompt.strip():
            return "write a prompt first"
        try:
            steps = _number(req, "steps", 1, 500, "steps", int)
            width = _number(req, "width", 256, MAX_SIDE, "width", int)
            height = _number(req, "height", 256, MAX_SIDE, "height", int)
            count = _number(req, "count", 1, MAX_COUNT, "number of images", int) or 1
            seed = _number(req, "seed", 0, MAX_SEED, "seed", int)
            guidance = _number(req, "guidance", 0, 100, "guidance")
            true_cfg = _number(req, "true_cfg", 0, 100, "true CFG scale")
        except ValueError as e:
            return str(e)
        if seed is None:
            seed = secrets.randbelow(2**32)
        negative = req.get("negative_prompt")
        negative = negative if isinstance(negative, str) else None
        raw_images = req.get("images") or []
        if not isinstance(raw_images, list):
            return "images must be a list"
        if len(raw_images) > MAX_REFS:
            return f"use at most {MAX_REFS} reference images"
        caps = self._caps() or {}
        rules = caps.get("images")
        name = self._short_name()
        if raw_images and rules is None:
            return f"{name} does not use reference images - remove them, or load a model that edits images"
        if rules:
            if len(raw_images) < rules["min"]:
                return f"add a reference image - {name} edits images" if rules["min"] == 1 else f"add at least {rules['min']} reference images"
            if len(raw_images) > rules["max"]:
                return f"{name} uses at most {rules['max']} reference image{'s' if rules['max'] != 1 else ''} - remove {len(raw_images) - rules['max']}"
        images = []
        for n, data in enumerate(raw_images, 1):
            try:
                images.append(self._decode_image(data))
            except ValueError as e:
                return f"reference image {n} could not be used: {e}"

        def work():
            from . import generate as G

            kw, notes = G.call_kwargs(
                self.pipe,
                self.model_id or "",
                prompt,
                negative_prompt=negative,
                steps=steps,
                width=width,
                height=height,
                guidance=guidance,
                true_cfg=true_cfg,
                images=images or None,
            )
            for n in notes:
                logger.info("note: " + n)
            total = int(kw.get("num_inference_steps") or 0)
            now = time.time()
            job = {"image": 0, "count": count, "step": 0, "steps": total, "t0": now, "t_img": now, "t_ref": None, "k_ref": 0, "sps": None, "done": []}
            self.job = job
            self.progress = (0, total)

            def on_image(i, n):
                job.update(image=i, step=0, t_img=time.time(), t_ref=None, k_ref=0)
                self.progress = (0, total)

            def on_step(i, n):
                t = time.time()
                job["step"], job["steps"] = i, (n or total)
                if job["t_ref"] is None:
                    job["t_ref"], job["k_ref"] = t, i  # the first step also includes the prompt encoding
                elif i > job["k_ref"]:
                    job["sps"] = (t - job["t_ref"]) / (i - job["k_ref"])
                self.progress = (i, n)

            def on_saved(r):
                job["done"].append(r["seconds"])
                self.recent.append({
                    "name": os.path.basename(r["path"]), "seed": r["seed"], "seconds": round(r["seconds"], 1), "prompt": prompt[:4000],
                })

            res = G.run(
                self.pipe, kw, seed=seed, count=count, out_dir=self.out_dir, model_id=self.source or self.model_id or "",
                progress=on_step, should_stop=lambda: self.stop, on_image=on_image, on_saved=on_saved,
            )
            if self.stop:
                logger.info(f"stopped - {len(res)} of {count} image{'s' if count != 1 else ''} saved")

        return self._start("generating", work)

    def request_stop(self) -> None:
        busy = self.task == "generating" and not self.stop
        self.stop = True
        if busy:
            logger.info("stopping after the current step ...")

    def open_outputs(self) -> Optional[str]:
        """Show the outputs folder in the file manager (always this folder - nothing else can be opened)."""
        try:
            if sys.platform.startswith("win"):
                os.startfile(self.out_dir)  # type: ignore[attr-defined]  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", self.out_dir], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603,S607
            else:
                subprocess.Popen(["xdg-open", self.out_dir], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603,S607
        except Exception as e:  # noqa: BLE001
            return f"could not open the folder ({e}) - it is {self.out_dir}"
        return None

    # ---------------------------------------------------------------- outputs
    def output_path(self, rel: str) -> Optional[str]:
        """The file in the outputs folder called ``rel``, or None (no sub-folders, no other files)."""
        name = os.path.basename(rel)
        if (
            not rel
            or name != rel
            or "/" in rel
            or "\\" in rel
            or "\x00" in rel
            or ":" in rel
            or not name.lower().endswith(OUTPUT_EXT)
            or name.startswith(".")
        ):
            return None
        path = os.path.join(self.out_dir, name)
        return path if os.path.isfile(path) else None

    def thumbnail(self, path: str) -> Optional[tuple]:
        """(bytes, content type) of a small preview of an output image, cached in memory."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = (path, st.st_mtime_ns, st.st_size)
        with self._thumb_lock:
            hit = self._thumbs.get(key)
            if hit is not None:
                self._thumbs.move_to_end(key)
                return hit
        try:
            from PIL import Image

            with Image.open(path) as im:
                if im.width * im.height > MAX_PIXELS:
                    return None
                im.thumbnail((THUMB_SIDE, THUMB_SIDE))
                alpha = "A" in im.getbands() or (im.mode == "P" and "transparency" in im.info)
                buf = io.BytesIO()
                if alpha:
                    im.convert("RGBA").save(buf, "PNG", optimize=True)
                    out = (buf.getvalue(), "image/png")
                else:
                    im.convert("RGB").save(buf, "JPEG", quality=85)
                    out = (buf.getvalue(), "image/jpeg")
        except Exception:  # noqa: BLE001
            return None
        with self._thumb_lock:
            self._thumbs[key] = out
            while len(self._thumbs) > 240:
                self._thumbs.popitem(last=False)
        return out

    # ---------------------------------------------------------------- status for the page
    def _cached(self, key: str, ttl: float, fn):
        hit = self._cache.get(key)
        now = time.time()
        if hit is not None and now - hit[0] < ttl:
            return hit[1]
        try:
            value = fn()
        except Exception:  # noqa: BLE001
            value = hit[1] if hit is not None else None
        self._cache[key] = (now, value)
        return value

    def _presets_view(self) -> dict:
        def build():
            from .hub import in_hf_cache, local_copy

            out = {}
            for k, v in PRESETS.items():
                where = "models" if local_copy(k) else ("cache" if in_hf_cache(k) else None)
                out[k] = {
                    "kind": v["kind"], "note": v["note"], "size": v["size"], "steps": v["steps"], "call": v.get("call") or {},
                    "license": v.get("license"), "gated": bool(v.get("gated")), "images": v.get("images"),
                    "url": model_page(k), "where": where,
                }
            return out

        return self._cached("presets", 20, build) or {}

    def _local_models(self) -> list:
        def build():
            from .hub import list_local_models

            return list_local_models()

        return self._cached("local", 10, build) or []

    def _caps(self) -> Optional[dict]:
        """What the loaded pipeline accepts, so the page only shows controls that do something."""
        pipe = self.pipe
        if pipe is None:
            return None
        try:
            sig = set(pipe.call_signature())
        except Exception:  # noqa: BLE001
            sig = set()
        preset = preset_for(self.model_id or "") or {}
        images = None
        if "image" in sig or "images" in sig:
            rule = dict(preset.get("images") or {})
            mx = max(1, min(MAX_REFS, int(rule.get("max", MAX_REFS))))
            images = {
                "min": max(0, min(mx, int(rule.get("min", 0)))),
                "best": max(1, min(mx, int(rule.get("best", mx)))),
                "max": mx,
            }
        try:
            from .generate import size_multiple

            mult = size_multiple(pipe)
        except Exception:  # noqa: BLE001
            mult = 16
        return {
            "negative": "negative_prompt" in sig,
            "guidance": "guidance_scale" in sig,
            "true_cfg": "true_cfg_scale" in sig,
            "size": "width" in sig and "height" in sig,
            "steps": "num_inference_steps" in sig,
            "images": images,
            "size_multiple": mult,
        }

    def _takes_images(self) -> bool:
        """Kept for callers of earlier versions: the loaded pipeline accepts input images."""
        caps = self._caps()
        return bool(caps and caps["images"] is not None)

    def _job_view(self) -> Optional[dict]:
        job = self.job
        if not job or self.task != "generating":
            return None
        steps, step, k, count, sps = job["steps"], job["step"], job["image"], job["count"], job["sps"]
        eta = None
        if sps:
            if job["done"]:
                per_image = sum(job["done"]) / len(job["done"])
            else:
                first = (job["t_ref"] - job["t_img"]) if job["t_ref"] else sps
                per_image = steps * sps + max(0.0, first - sps)
            eta = max(0, steps - step) * sps + max(0, count - k - 1) * per_image
        return {
            "image": k + 1, "count": count, "step": step, "steps": steps,
            "elapsed": round(time.time() - job["t0"], 1), "eta": None if eta is None else round(eta, 1),
        }

    def _gpu_view(self) -> Optional[dict]:
        if self._gpu is None and not self._gpu_started:
            self._gpu_started = True

            def detect():
                info = {}
                try:
                    import torch

                    if torch.cuda.is_available():
                        p = torch.cuda.get_device_properties(0)
                        info = {"name": p.name, "vram": fmt_bytes(p.total_memory)}
                    elif getattr(getattr(torch, "xpu", None), "is_available", lambda: False)():
                        info = {"name": "Intel GPU (XPU)", "vram": None}
                    elif getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)():
                        info = {"name": "Apple GPU (MPS)", "vram": None}
                except Exception:  # noqa: BLE001
                    info = {}
                self._gpu = info

            threading.Thread(target=detect, daemon=True, name="airdiffusion-gpu").start()
        return self._gpu

    def state(self) -> dict:
        from .hub import _offline

        total, avail = host_memory()
        gpu = self._gpu_view()
        task = self.task
        return {
            "version": __version__,
            "task": task,
            "elapsed": round(time.time() - self.task_t0, 1) if task else None,
            "stopping": bool(self.stop and task == "generating"),
            "job": self._job_view(),
            "progress": list(self.progress),
            "error": self.error,
            "error_n": self.error_n,
            "model": self.source,
            "model_id": self.model_id,
            "model_input": self.model_input,
            "preset": preset_for(self.model_id or "") or None,
            "caps": self._caps(),
            "takes_images": self._takes_images(),
            "log": list(self.log)[-120:],
            "log_n": self._tap.count,
            "recent": list(self.recent)[::-1],
            "presets": self._presets_view(),
            "local_models": self._local_models(),
            "out_dir": self.out_dir,
            "limits": {"refs": MAX_REFS, "side": MAX_SIDE, "count": MAX_COUNT, "seed": MAX_SEED},
            "system": {
                "gpu": gpu,
                "gpu_pending": gpu is None,
                "ram": fmt_bytes(total) if total else None,
                "ram_free": fmt_bytes(avail) if avail else None,
                "offline": _offline(),
            },
        }

    def close(self):
        logger.removeHandler(self._tap)
        if self.pipe is not None:
            self.pipe.close()


def _handler(app: App, token: str, allowed_hosts: set):
    class H(BaseHTTPRequestHandler):
        server_version = "airdiffusion"
        sys_version = ""

        def log_message(self, fmt, *args):  # keep the console for real messages
            pass

        def _send(self, code, body: bytes, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if not (extra and "Cache-Control" in extra):
                self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy", CSP)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode())

        def _host_ok(self) -> bool:
            return (self.headers.get("Host") or "").lower() in allowed_hosts

        def _cookie_token(self) -> Optional[str]:
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == "adt":
                    return v
            return None

        def _authed(self, need_header=False) -> bool:
            if need_header:
                t = self.headers.get("X-Token") or ""
                origin = self.headers.get("Origin")
                if origin and origin.lower().split("://", 1)[-1] not in allowed_hosts:
                    return False
            else:
                t = self._cookie_token() or ""
            return hmac.compare_digest(t.encode(), token.encode())

        def _file(self, data: bytes, ctype: str, etag: str):
            if etag in [t.strip() for t in (self.headers.get("If-None-Match") or "").split(",")]:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "private, no-cache")
                self.end_headers()
                return None
            return self._send(200, data, ctype, {"ETag": etag, "Cache-Control": "private, no-cache"})

        def do_GET(self):  # noqa: N802
            if not self._host_ok():
                return self._send(403, b"bad host", "text/plain")
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/" and q.get("token", [""])[0]:
                if hmac.compare_digest(q["token"][0].encode(), token.encode()):
                    return self._send(
                        303, b"", "text/plain",
                        {"Location": "/", "Set-Cookie": f"adt={token}; HttpOnly; SameSite=Strict; Path=/"},
                    )
                return self._send(403, b"wrong token - use the link printed in the console", "text/plain")
            if not self._authed():
                return self._send(403, b"open the link printed in the console (it contains the access token)", "text/plain")
            if u.path == "/":
                return self._send(200, page_html().replace("__TOKEN__", token).encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                try:
                    return self._json(200, app.state())
                except Exception as e:  # noqa: BLE001 - show it on the page instead of "connection lost"
                    logger.error("status update failed:\n" + traceback.format_exc())
                    return self._json(500, {"error": f"status update failed: {type(e).__name__}: {e}"})
            for prefix in ("/outputs/", "/thumbs/"):
                if u.path.startswith(prefix):
                    path = app.output_path(unquote(u.path[len(prefix):]))
                    try:
                        if path is None:
                            raise FileNotFoundError
                        st = os.stat(path)
                        etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}{"-t" if prefix == "/thumbs/" else ""}"'
                        if prefix == "/thumbs/":
                            th = app.thumbnail(path) if path.lower().endswith(".png") else None
                            if th is None:
                                return self._send(404, b"no preview", "text/plain")
                            return self._file(th[0], th[1], etag)
                        with open(path, "rb") as f:
                            data = f.read()
                    except OSError:
                        return self._send(404, b"not found", "text/plain")
                    return self._file(data, "image/png" if path.lower().endswith(".png") else "video/mp4", etag)
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            if not self._host_ok():
                return self._send(403, b"bad host", "text/plain")
            if not self._authed(need_header=True):
                return self._json(403, {"error": "not authorised"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json(400, {"error": "bad request"})
            if n < 0 or n > MAX_BODY:
                return self._json(413, {"error": "request too large - use fewer or smaller reference images"})
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError
            except Exception:  # noqa: BLE001
                return self._json(400, {"error": "bad request"})
            path = urlparse(self.path).path
            if path == "/api/load":
                mem = req.get("memory") if isinstance(req.get("memory"), dict) else {}
                err = app.load(str(req.get("model") or ""), str(req.get("dtype") or "auto"), str(req.get("base") or ""), mem)
            elif path == "/api/generate":
                err = app.generate(req)
            elif path == "/api/stop":
                app.request_stop()
                err = None
            elif path == "/api/unload":
                err = app.unload()
            elif path == "/api/open-outputs":
                err = app.open_outputs()
            else:
                return self._json(404, {"error": "unknown endpoint"})
            return self._json(200 if err is None else 409, {"ok": err is None, "error": err})

    return H


def serve(port: int = 7860, open_browser: bool = True, out_dir: str = "outputs", model: Optional[str] = None) -> int:
    app = App(out_dir)
    token = secrets.token_urlsafe(24)
    httpd = None
    for p in range(port, port + 20):
        try:
            hosts = {f"127.0.0.1:{p}", f"localhost:{p}"}
            httpd = ThreadingHTTPServer(("127.0.0.1", p), _handler(app, token, hosts))
            port = p
            break
        except OSError:
            continue
    if httpd is None:
        print(f"could not open a port between {port} and {port + 19}")
        return 1
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{port}/?token={token}"
    print(
        f"\n  airdiffusion {__version__} is running on this computer only. Open this link in your browser:\n\n    {url}\n\n"
        f"  Images are saved in {app.out_dir}\n  Keep this window open while you use the page; press Ctrl+C here to quit.\n\n"
        "  airdiffusion comes with no warranty. You are responsible for how you use it and what you create,\n"
        "  and for following the license and usage terms of every model you load.\n"
    )
    if model:
        app.load(model)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nstopping ...")
    finally:
        httpd.server_close()
        app.close()
    return 0
