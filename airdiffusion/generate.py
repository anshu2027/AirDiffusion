"""Shared generation helpers for the command line and the local web UI."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable, List, Optional, Sequence

from .presets import preset_for
from .utils import logger


def _round16(v: Optional[int]) -> Optional[int]:
    return _round_to(v, 16)


def _round_to(v: Optional[int], m: int) -> Optional[int]:
    if v is None:
        return None
    return max(256, int(round(int(v) / float(m))) * m)


def size_multiple(pipe) -> int:
    """Image sides must be a multiple of this: 2 x the VAE's downscale (16 for most models, 32 for
    Qwen-Image-2.1, whose VAE compresses 16x)."""
    p = getattr(pipe, "pipe", pipe)
    try:
        vsf = int(getattr(p, "vae_scale_factor", 8) or 8)
    except (TypeError, ValueError):
        vsf = 8
    return max(16, 2 * vsf)


def call_kwargs(
    pipe,
    model_id: str,
    prompt: str,
    negative_prompt: Optional[str] = None,
    steps: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    guidance: Optional[float] = None,
    true_cfg: Optional[float] = None,
    images: Optional[Sequence] = None,
    frames: Optional[int] = None,
    extra: Optional[dict] = None,
):
    """Pipeline arguments from user input + the model's preset (user input wins)."""
    preset = preset_for(model_id) or {}
    accepted = set(pipe.call_signature())
    kw: dict = {}
    notes: List[str] = []

    def put(name, value):
        if value is None:
            return
        if name in accepted:
            kw[name] = value
        else:
            notes.append(f"{type(pipe.pipe).__name__} does not take '{name}' - ignored")

    put("prompt", prompt)
    neg = negative_prompt if negative_prompt not in (None, "") else preset.get("negative")
    if neg is not None and "negative_prompt" in accepted:
        kw["negative_prompt"] = neg
    put("num_inference_steps", steps or preset.get("steps"))
    if width or height:
        m = size_multiple(pipe)
        w, h = _round_to(width, m), _round_to(height, m)
        if (w and w != int(width)) or (h and h != int(height)):
            notes.append(f"image size rounded to {w or 'auto'}x{h or 'auto'} (this model needs multiples of {m})")
        put("width", w)
        put("height", h)
    elif preset.get("size") and not images:
        put("width", preset["size"][0])
        put("height", preset["size"][1])
    for k, v in (preset.get("call") or {}).items():
        if k in accepted:
            kw[k] = v
    put("guidance_scale", guidance)
    put("true_cfg_scale", true_cfg)
    put("num_frames", frames)
    if images:
        imgs = list(images)
        put("image", imgs[0] if len(imgs) == 1 else imgs)
    for k, v in (extra or {}).items():
        kw[k] = v
    return kw, notes


class Stopped(Exception):
    """Raised from the step callback when the user pressed Stop."""


def png_metadata(meta: dict):
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("parameters", json.dumps(meta, ensure_ascii=False, default=str))
    info.add_text("Software", "airdiffusion")
    return info


def safe_stem(text: str, n: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", text or "image").strip("-").lower()
    return (s[:n] or "image").rstrip("-")


def run(
    pipe,
    kw: dict,
    *,
    seed: int = 0,
    count: int = 1,
    out_dir: str = "outputs",
    model_id: str = "",
    out_name: Optional[str] = None,
    fps: int = 16,
    cpu_generator: bool = True,
    progress: Optional[Callable[[int, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    on_image: Optional[Callable[[int, int], None]] = None,
    on_saved: Optional[Callable[[dict], None]] = None,
) -> List[dict]:
    """Generate ``count`` images (seed, seed+1, ...), save them, return [{path, seed, seconds}].

    progress(step, steps) after every denoising step; on_image(index, count) before each image;
    on_saved(result) after each saved image. When should_stop() turns true the current image is
    abandoned after its current step (it is not decoded or saved) and no further images are made.
    """
    import torch

    os.makedirs(out_dir, exist_ok=True)
    accepted = set(pipe.call_signature())
    results = []
    total = int(kw.get("num_inference_steps") or 0)
    for i in range(int(count)):
        if should_stop is not None and should_stop():
            break
        if on_image is not None:
            on_image(i, int(count))
        s = int(seed) + i
        gen_device = "cpu" if cpu_generator else pipe.manager.backend.device
        call = dict(kw)
        call["generator"] = torch.Generator(device=gen_device).manual_seed(s)
        if "callback_on_step_end" in accepted and (progress is not None or should_stop is not None):

            def cb(p, step, timestep, cb_kwargs):
                if progress is not None:
                    progress(step + 1, total)
                if should_stop is not None and should_stop():
                    raise Stopped()  # between steps: nothing is half-done, and no time goes into decoding
                return cb_kwargs

            call["callback_on_step_end"] = cb
        t0 = time.time()
        try:
            out = pipe(**call)
        except Stopped:
            logger.info("stopped - the unfinished image was not saved")
            break
        dt = time.time() - t0
        meta = {k: v for k, v in kw.items() if isinstance(v, (str, int, float, bool)) or v is None}
        meta.update(model=model_id, seed=s, seconds=round(dt, 1))
        if out_name:
            stem = out_name if int(count) == 1 else f"{out_name}_{s}"
        else:
            stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{safe_stem(kw.get('prompt', ''))}_{s}"
        if getattr(out, "images", None) is not None:
            path = os.path.join(out_dir, stem + ".png")
            img = out.images[0]
            img.save(path, pnginfo=png_metadata(meta))
        elif getattr(out, "frames", None) is not None:
            from diffusers.utils import export_to_video

            path = os.path.join(out_dir, stem + ".mp4")
            export_to_video(out.frames[0], path, fps=fps)
        else:
            raise RuntimeError(f"the pipeline returned neither images nor frames ({type(out).__name__})")
        logger.info(f"saved {path} ({dt:.1f}s, seed {s})")
        res = {"path": path, "seed": s, "seconds": dt}
        results.append(res)
        if on_saved is not None:
            on_saved(res)
    return results
